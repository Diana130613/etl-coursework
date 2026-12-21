"""Приемочные замеры ETL и реального HTTP API на отдельных временных БД."""

import argparse
from contextlib import contextmanager
import csv
import ctypes
from datetime import datetime, timezone
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import socket
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from urllib.request import urlopen

from app.config import PROJECT_ROOT, SOURCE_DIR, SOURCE_FILES, STORAGE_PATH
from app.etl import run_etl
from app.ml import MODEL_DIR, load_model, sha256
from app import storage
from scripts.generate_data import generate_data


VOLUMES = (1000, 6000, 20000)
ITERATIONS = 5
HTTP_SAMPLES = 20
WARMUP = 3


def nearest_rank(values: list[float], percentile: float = .95) -> float:
    if not values or not 0 < percentile <= 1:
        raise ValueError("Нужна непустая выборка и 0 < percentile <= 1")
    if any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("Длительности должны быть конечными и >= 0")
    return sorted(values)[math.ceil(percentile * len(values)) - 1]


def summary(values: list[float]) -> dict:
    return {
        "count": len(values), "min": min(values), "max": max(values),
        "mean": statistics.mean(values),
        "median": statistics.median(values), "p95": nearest_rank(values),
    }


def hardware() -> dict:
    result = {
        "os": platform.platform(), "architecture": platform.machine(),
        "cpu": platform.processor(), "logical_cpus": os.cpu_count(),
        "ram_bytes": None,
    }
    if os.name == "nt":
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
                            ) as key:
            result["cpu"] = winreg.QueryValueEx(
                key, "ProcessorNameString",
            )[0].strip()

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong),
                        ("load", ctypes.c_ulong)] + [
                (name, ctypes.c_ulonglong) for name in (
                    "total_phys", "avail_phys", "total_page", "avail_page",
                    "total_virtual", "avail_virtual", "avail_extended",
                )
            ]

        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(
            ctypes.byref(status),
        ):
            raise OSError("Не удалось определить RAM")
        result["ram_bytes"] = status.total_phys
        result["ram_available_at_start_bytes"] = status.avail_phys
    elif hasattr(os, "sysconf"):
        result["ram_bytes"] = (os.sysconf("SC_PHYS_PAGES")
                               * os.sysconf("SC_PAGE_SIZE"))
    return result


def source_hashes(paths: dict) -> dict:
    return {source: sha256(path) for source, path in paths.items()}


def sales_digest(target: Path) -> str:
    import hashlib

    with storage.connect(target, readonly=True) as connection:
        rows = [tuple(row) for row in connection.execute(
            "SELECT * FROM sales ORDER BY id",
        )]
    return hashlib.sha256(json.dumps(
        rows, ensure_ascii=False, allow_nan=False,
    ).encode("utf-8")).hexdigest()


def check_counts(report: dict, records: int, mode: str) -> None:
    expected = [records + 90, records if mode == "first" else 0,
                30, 60 if mode == "first" else records + 60]
    actual = [report[name] for name in (
        "read_rows", "loaded_rows", "rejected_rows", "duplicate_rows",
    )]
    if report["status"] != "success" or actual != expected:
        raise RuntimeError(f"Неожиданный итог {records}/{mode}: {actual}")


def measure_etl(target: Path, paths: dict, records: int, iteration: int,
                mode: str) -> dict:
    if mode == "first" and target.exists():
        raise ValueError("Первичная загрузка требует отсутствующей БД")
    started = perf_counter()
    report = run_etl(model_loader=load_model, storage_path=target,
                     source_paths=paths)
    elapsed = perf_counter() - started
    check_counts(report, records, mode)
    if elapsed < report["total_seconds"]:
        raise RuntimeError("Внешний замер короче времени журнала")
    return {"kind": "etl", "records": records, "iteration": iteration,
            "mode": mode, "elapsed_seconds": elapsed, **report}


@contextmanager
def http_server(target: Path, log_path: Path):
    # Динамический порт; готовность проверяется только у живого процесса.
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    command = [sys.executable, "-m", "scripts.benchmark",
               "--serve-db", str(target), "--port", str(port)]
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command, cwd=PROJECT_ROOT, stdout=log, stderr=log,
            creationflags=(subprocess.CREATE_NO_WINDOW
                           if os.name == "nt" else 0),
        )
        base = f"http://127.0.0.1:{port}"
        try:
            deadline = perf_counter() + 30
            while True:
                if process.poll() is not None:
                    raise RuntimeError("Проверочный API завершился")
                try:
                    with urlopen(base + "/api/runs/latest", timeout=.5):
                        break
                except OSError:
                    if perf_counter() >= deadline:
                        raise TimeoutError("Проверочный API не готов")
                    sleep(.1)
            yield base
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def measure_http(base: str, route: str, iteration: int) -> tuple:
    started = perf_counter()
    with urlopen(base + route, timeout=10) as response:
        body = response.read()
        status = response.status
    elapsed = perf_counter() - started
    if status != 200:
        raise RuntimeError(f"Неуспешный HTTP-ответ: {status}")
    return ({"kind": "http", "records": 6000, "iteration": iteration,
             "route": route, "http_status": status,
             "response_bytes": len(body), "elapsed_seconds": elapsed},
            json.loads(body))


def validate_http(route: str, data: dict, metrics: dict) -> None:
    if route.startswith("/api/sales"):
        valid = data["total"] == 6000 and len(data["items"]) == 100
    elif route == "/api/runs/latest":
        valid = data["status"] == "success" and data["read_rows"] == 6090
    else:
        valid = data["test"] == {
            key: metrics["test"][key] for key in (
                "size", "anomalies", "precision", "recall", "f1",
            )
        }
    if not valid:
        raise RuntimeError(f"Ответ {route} не соответствует данным")


def write_results(output: Path, rows: list[dict], report: dict) -> None:
    output.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (output / "performance.csv").open(
        "w", encoding="utf-8", newline="",
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (output / "performance.json").write_text(json.dumps(
        report, ensure_ascii=False, indent=2, allow_nan=False,
    ) + "\n", encoding="utf-8")


def benchmark(output: Path) -> dict:
    started_at = datetime.now(timezone.utc).isoformat()
    storage_existed = STORAGE_PATH.exists()
    standard = {key: SOURCE_DIR / name for key, name in SOURCE_FILES.items()}
    before = source_hashes(standard)
    artifacts = {name: sha256(MODEL_DIR / name) for name in (
        "isolation_forest.pkl", "metadata.json",
    )}
    environment = hardware()
    environment["python"] = platform.python_version()
    environment["sqlite"] = storage.sqlite3.sqlite_version
    environment["packages"] = {name: version(name) for name in (
        "pandas", "numpy", "scikit-learn", "fastapi", "pydantic",
        "starlette", "uvicorn",
    )}
    rows, inputs, etl_summary = [], {}, {}
    metadata = json.loads((MODEL_DIR / "metadata.json").read_text(
        encoding="utf-8",
    ))
    metrics = json.loads((PROJECT_ROOT / "reports/ml_metrics.json")
                         .read_text(encoding="utf-8"))
    with TemporaryDirectory(prefix="etl_benchmark_") as directory:
        temporary = Path(directory)
        for records in VOLUMES:
            if records == 6000:
                paths = standard
                manifest_path = (PROJECT_ROOT / "data/evaluation"
                                 / "split_manifest.json")
            else:
                data_dir = temporary / f"input_{records}"
                generate_data(data_dir, records, 42)
                paths = {key: data_dir / "sources" / name
                         for key, name in SOURCE_FILES.items()}
                manifest_path = data_dir / "evaluation/split_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            hashes = source_hashes(paths)
            if (manifest["unique_records"] != records
                    or manifest["seed"] != 42
                    or manifest["source_sha256"] != hashes):
                raise RuntimeError("Источники не соответствуют манифесту")
            inputs[str(records)] = {
                "seed": manifest["seed"], "unique_records": records,
                "input_rows": records + 90, "synthetic": True,
                "anomaly_rate": manifest["anomaly_rate"],
                "anomaly_counts": manifest["anomaly_counts"],
                "invalid_rows": 18, "conflict_rows": 12,
                "exact_duplicates": 60,
                "defect_fraction": 30 / (records + 90),
                "duplicate_fraction": 60 / (records + 90),
                "source_sha256": hashes,
            }
            for iteration in range(1, ITERATIONS + 1):
                target = temporary / f"target_{records}_{iteration}.db"
                first = measure_etl(target, paths, records, iteration,
                                    "first")
                digest = sales_digest(target)
                repeat = measure_etl(target, paths, records, iteration,
                                     "repeat")
                if digest != sales_digest(target):
                    raise RuntimeError("Повтор изменил сохраненные продажи")
                rows.extend([first, repeat])
                if records == 6000 and iteration == 1:
                    api_target = target
                    with storage.connect(target, readonly=True) as conn:
                        environment["journal_mode"] = conn.execute(
                            "PRAGMA journal_mode",
                        ).fetchone()[0]
                        environment["synchronous"] = conn.execute(
                            "PRAGMA synchronous",
                        ).fetchone()[0]
            if hashes != source_hashes(paths):
                raise RuntimeError("ETL изменил проверочные источники")
            etl_summary[str(records)] = {
                mode: summary([row["elapsed_seconds"] for row in rows
                               if row["records"] == records
                               and row["mode"] == mode])
                for mode in ("first", "repeat")
            }
            print(f"ETL {records}: 5 первых и 5 повторных запусков готовы",
                  flush=True)
        http_summary = {}
        with http_server(api_target, temporary / "server.log") as base:
            for route in ("/api/sales?limit=100", "/api/runs/latest",
                          "/api/ml/metrics"):
                for _ in range(WARMUP):
                    _, data = measure_http(base, route, 0)
                    validate_http(route, data, metrics)
                samples = []
                for iteration in range(1, HTTP_SAMPLES + 1):
                    row, data = measure_http(base, route, iteration)
                    validate_http(route, data, metrics)
                    rows.append(row)
                    samples.append(row["elapsed_seconds"])
                http_summary[route] = summary(samples)
    if before != source_hashes(standard) or artifacts != {
        name: sha256(MODEL_DIR / name) for name in artifacts
    }:
        raise RuntimeError("Стандартные источники или модель изменились")
    nf01 = etl_summary["6000"]["first"]["max"] <= 30
    nf02 = all(value["p95"] <= 1 for value in http_summary.values())
    report = {
        "started_at_utc": started_at,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": environment, "inputs": inputs,
        "model": {"sha256": artifacts, "features": metadata["features"],
                  "parameters": metadata["parameters"],
                  "threshold": metadata["threshold"]},
        "conditions": {
            "etl_iterations_per_mode_and_volume": ITERATIONS,
            "etl_first": "Отсутствующая целевая БД перед каждым вызовом",
            "etl_repeat": "Те же источники и БД сразу после первого вызова",
            "etl_timer": "Весь run_etl, включая окончательную запись отчета",
            "excluded": "Генерация, обучение, импорты, контрольные суммы",
            "etl_warmup": 0, "http_warmup_per_route": WARMUP,
            "http_samples_per_route": HTTP_SAMPLES,
            "http_timer": "От urlopen до чтения всего тела и закрытия ответа",
            "http_transport": "urllib, HTTP/1.1, отдельное соединение",
            "http_concurrency": 1, "parallel_etl_during_http": False,
            "server_workers": 1, "host": "127.0.0.1",
            "p95": "sorted(samples)[ceil(0.95*N)-1], N=20, ранг 19",
            "os_cache": "Кеш ОС не очищался; это не замер холодного диска",
            "background_load": "Другие приложения не останавливались",
            "extra_volumes": "Измерена скорость с фиксированной моделью; "
                             "качество ML на новых объемах не оценивалось",
        },
        "etl": etl_summary, "http": http_summary,
        "acceptance": {"NF01": {"threshold_seconds": 30, "passed": nf01},
                       "NF02": {"threshold_seconds": 1, "passed": nf02}},
        "sources_unchanged": True, "model_unchanged": True,
        "all_repeats_preserved_sales": True,
        "production_storage_created": (
            not storage_existed and STORAGE_PATH.exists()
        ),
    }
    write_results(output, rows, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT_ROOT / "reports")
    parser.add_argument("--serve-db", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--port", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.serve_db is not None:
        import uvicorn
        from app.main import create_app

        uvicorn.run(create_app(storage_path=args.serve_db), host="127.0.0.1",
                    port=args.port, workers=1, log_level="warning")
        return
    report = benchmark(args.output_dir)
    print(json.dumps(report["acceptance"], ensure_ascii=False, indent=2))
    if not all(item["passed"] for item in report["acceptance"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
