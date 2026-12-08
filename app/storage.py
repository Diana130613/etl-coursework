"""Транзакционная загрузка и чтение отдельного хранилища SQLite."""

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from time import perf_counter

import pandas as pd

from app.config import PROJECT_ROOT, SOURCE_DIR, SOURCE_FILES, STORAGE_PATH
from app.transform import BUSINESS_COLUMNS, REJECTED_COLUMNS, VALID_COLUMNS


STAGE_SECONDS = (
    "model_load_seconds", "extract_seconds", "transform_seconds",
    "predict_seconds",
)
SALE_COLUMNS = BUSINESS_COLUMNS + ["anomaly_score", "is_anomaly"]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(
        timespec="milliseconds"
    ).replace("+00:00", "Z")


def _target_path(path: Path) -> Path:
    target = Path(path).resolve()
    for filename in SOURCE_FILES.values():
        source = SOURCE_DIR / filename
        if target == source.resolve() or (
            target.exists() and source.exists() and target.samefile(source)
        ):
            raise ValueError("Целевое хранилище совпадает с источником")
    return target


@contextmanager
def connect(path: Path = STORAGE_PATH, *, readonly: bool = False):
    """Открыть соединение с явными транзакциями и внешними ключами."""
    target = _target_path(path)
    if readonly:
        connection = sqlite3.connect(
            target.as_uri() + "?mode=ro", uri=True, isolation_level=None,
        )
    else:
        connection = sqlite3.connect(target, isolation_level=None)
    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        yield connection
    finally:
        connection.close()


def initialize_storage(path: Path = STORAGE_PATH) -> None:
    target = _target_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    schema = (PROJECT_ROOT / "app" / "schema.sql").read_text(encoding="utf-8")
    with connect(target) as connection:
        connection.executescript(schema)


def start_run(path: Path = STORAGE_PATH) -> int:
    with connect(path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        try:
            run_id = connection.execute(
                "INSERT INTO etl_runs (started_at) VALUES (?)", (utc_now(),),
            ).lastrowid
            connection.commit()
        except Exception:
            connection.rollback()
            raise
    return run_id


def _require_running(connection, run_id: int) -> None:
    row = connection.execute(
        "SELECT status FROM etl_runs WHERE id = ?", (run_id,),
    ).fetchone()
    if row is None or row["status"] != "running":
        raise ValueError("Запуск не найден или уже завершен")
    for table in ("sales", "rejected_rows"):
        if connection.execute(
            f"SELECT 1 FROM {table} WHERE run_id = ? LIMIT 1", (run_id,),
        ).fetchone():
            raise ValueError("Незавершенный запуск уже содержит записи")


def fail_run(
    run_id: int, error: Exception, path: Path = STORAGE_PATH, *,
    read_rows: int | None = None, duplicate_rows: int | None = None,
    timings: dict | None = None,
) -> None:
    values = {
        "finished_at": utc_now(), "error_message": str(error).strip()
        or type(error).__name__, "read_rows": read_rows,
        "duplicate_rows": duplicate_rows,
    }
    allowed = STAGE_SECONDS + ("load_seconds", "total_seconds")
    values.update({key: value for key, value in (timings or {}).items()
                   if key in allowed})
    assignments = ", ".join(f"{key} = ?" for key in values)
    with connect(path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        try:
            _require_running(connection, run_id)
            connection.execute(
                f"UPDATE etl_runs SET status = 'failed', {assignments} "
                "WHERE id = ?", (*values.values(), run_id),
            )
            connection.commit()
        except Exception:
            connection.rollback()
            raise


def _records(frame: pd.DataFrame, columns: list) -> list[tuple]:
    selected = frame.loc[:, columns].astype(object)
    return list(selected.where(pd.notna(selected), None).itertuples(
        index=False, name=None,
    ))


def load_batch(
    run_id: int, sales: pd.DataFrame, rejected: pd.DataFrame,
    read_rows: int, duplicate_rows: int, path: Path = STORAGE_PATH, *,
    timings: dict | None = None,
) -> dict:
    """Загрузить уникальную партию с готовыми ML-оценками и вернуть счетчики.

    Инициализация и start_run выполняются заранее. Длительности загрузки
    и полного ETL сохраняются отдельно после COMMIT и подготовки отчета.
    """
    started = perf_counter()
    input_duplicates = duplicate_rows
    stage_times = {key: value for key, value in (timings or {}).items()
                   if key in STAGE_SECONDS}
    with connect(path) as connection:
        # Ошибка состояния не должна менять уже завершенный запуск.
        _require_running(connection, run_id)
        try:
            connection.execute("BEGIN IMMEDIATE")
            _require_running(connection, run_id)
            for name, value in (("read_rows", read_rows),
                                ("duplicate_rows", duplicate_rows)):
                if type(value) is not int or value < 0:
                    raise ValueError(f"{name}: требуется целое число >= 0")
            if read_rows != len(sales) + len(rejected) + duplicate_rows:
                raise ValueError("Нарушен баланс входных строк партии")
            if sales.duplicated(["source", "external_id"]).any():
                raise ValueError("До загрузки требуется дедупликация партии")
            candidates = _records(sales, VALID_COLUMNS + [
                "anomaly_score", "is_anomaly",
            ])
            rejected_records = _records(rejected, REJECTED_COLUMNS)
            business_fields = ", ".join(BUSINESS_COLUMNS)
            insert_fields = ", ".join(SALE_COLUMNS + ["run_id"])
            marks = ", ".join("?" for _ in SALE_COLUMNS + ["run_id"])
            for row in candidates:
                business = row[:len(BUSINESS_COLUMNS)]
                existing = connection.execute(
                    f"SELECT {business_fields} FROM sales "
                    "WHERE source = ? AND external_id = ?", row[:2],
                ).fetchone()
                if existing is None:
                    connection.execute(
                        f"INSERT INTO sales ({insert_fields}) "
                        f"VALUES ({marks})", (*business, *row[-2:], run_id),
                    )
                elif tuple(existing) == business:
                    duplicate_rows += 1
                else:
                    rejected_records.append((
                        row[0], row[1], row[8], "conflicting_key",
                        "Ключ уже сохранен с другими бизнес-значениями",
                        row[9],
                    ))
            fields = ", ".join(REJECTED_COLUMNS + ["run_id"])
            marks = ", ".join("?" for _ in REJECTED_COLUMNS + ["run_id"])
            connection.executemany(
                f"INSERT INTO rejected_rows ({fields}) VALUES ({marks})",
                [(*row, run_id) for row in rejected_records],
            )
            counts = {"read_rows": read_rows, "duplicate_rows": duplicate_rows}
            for key, table in (("loaded_rows", "sales"),
                               ("rejected_rows", "rejected_rows")):
                counts[key] = connection.execute(
                    f"SELECT COUNT(*) FROM {table} WHERE run_id = ?",
                    (run_id,),
                ).fetchone()[0]
            if read_rows != sum(counts[key] for key in (
                "loaded_rows", "rejected_rows", "duplicate_rows",
            )):
                raise ValueError(
                    "Счетчики не соответствуют сохраненным строкам"
                )
            values = {**counts, **stage_times, "finished_at": utc_now()}
            assignments = ", ".join(f"{key} = ?" for key in values)
            connection.execute(
                f"UPDATE etl_runs SET status = 'success', {assignments} "
                "WHERE id = ?", (*values.values(), run_id),
            )
            connection.commit()
        except Exception as error:
            connection.rollback()
            try:
                fail_run(
                    run_id, error, path,
                    read_rows=(read_rows if type(read_rows) is int
                               and read_rows >= 0 else None),
                    duplicate_rows=(input_duplicates
                                    if type(input_duplicates) is int
                                    and input_duplicates >= 0 else None),
                    timings={**stage_times,
                             "load_seconds": perf_counter() - started},
                )
            except Exception as log_error:
                error.add_note(f"Не удалось записать failed: {log_error}")
            raise
    return {**counts, "load_seconds": perf_counter() - started}


def finish_run_timings(
    run_id: int, load_seconds: float, total_seconds: float,
    path: Path = STORAGE_PATH,
) -> None:
    """Записать замеры после COMMIT, не меняя статус успешной партии."""
    with connect(path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        try:
            cursor = connection.execute(
                "UPDATE etl_runs SET load_seconds = ?, total_seconds = ? "
                "WHERE id = ? AND status = 'success'",
                (load_seconds, total_seconds, run_id),
            )
            if cursor.rowcount != 1:
                raise ValueError("Успешный запуск не найден")
            connection.commit()
        except Exception:
            connection.rollback()
            raise


def get_run(
    run_id: int | None = None, path: Path = STORAGE_PATH,
) -> dict | None:
    with connect(path, readonly=True) as connection:
        if run_id is None:
            row = connection.execute(
                "SELECT * FROM etl_runs ORDER BY id DESC LIMIT 1"
            ).fetchone()
        else:
            row = connection.execute(
                "SELECT * FROM etl_runs WHERE id = ?", (run_id,),
            ).fetchone()
    return dict(row) if row is not None else None


def list_sales(
    path: Path = STORAGE_PATH, *, source: str | None = None,
    is_anomaly: int | None = None, limit: int = 100, offset: int = 0,
) -> dict:
    if source is not None and source not in SOURCE_FILES:
        raise ValueError("Неизвестный источник")
    if is_anomaly is not None and (
        type(is_anomaly) is not int or is_anomaly not in (0, 1)
    ):
        raise ValueError("is_anomaly должен быть 0 или 1")
    _validate_page(limit, offset)
    clauses, values = [], []
    for key, value in (("source", source), ("is_anomaly", is_anomaly)):
        if value is not None:
            clauses.append(f"{key} = ?")
            values.append(value)
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    with connect(path, readonly=True) as connection:
        connection.execute("BEGIN")
        total = connection.execute(
            f"SELECT COUNT(*) FROM sales{where}", values,
        ).fetchone()[0]
        rows = connection.execute(
            f"SELECT * FROM sales{where} ORDER BY id LIMIT ? OFFSET ?",
            (*values, limit, offset),
        ).fetchall()
    return {"total": total, "items": [dict(row) for row in rows]}


def _validate_page(limit: int, offset: int) -> None:
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("limit должен быть целым числом от 1 до 100")
    if type(offset) is not int or offset < 0:
        raise ValueError("offset должен быть неотрицательным целым числом")


def list_rejections(
    run_id: int, path: Path = STORAGE_PATH, *,
    limit: int = 100, offset: int = 0,
) -> dict:
    _validate_page(limit, offset)
    with connect(path, readonly=True) as connection:
        connection.execute("BEGIN")
        total = connection.execute(
            "SELECT COUNT(*) FROM rejected_rows WHERE run_id = ?", (run_id,),
        ).fetchone()[0]
        rows = connection.execute(
            "SELECT * FROM rejected_rows WHERE run_id = ? "
            "ORDER BY id LIMIT ? OFFSET ?", (run_id, limit, offset),
        ).fetchall()
    return {"total": total, "items": [dict(row) for row in rows]}
