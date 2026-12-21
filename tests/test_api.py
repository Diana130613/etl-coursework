"""Проверки HTTP-контрактов и полного ETL через API на временной БД."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.config import PROJECT_ROOT, SOURCE_DIR, SOURCE_FILES
from app.main import create_app
from app.ml import load_model
from app import storage
from app.schemas import Sale


class APITests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.target = self.root / "target.db"
        self.app = create_app(storage_path=self.target)
        self.client = TestClient(self.app)
        self.addCleanup(self.client.close)

    def test_initial_reads_do_not_create_database(self):
        self.assertIsNone(self.client.get("/api/runs/latest").json())
        self.assertEqual(self.client.get("/api/sales").json(), {
            "total": 0, "items": [],
        })
        self.assertFalse(self.target.exists())

    def test_unknown_run_returns_404(self):
        response = self.client.get("/api/runs/99/rejections")
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["detail"]["code"], "run_not_found")

    def test_empty_storage_file_can_be_initialized_by_first_run(self):
        self.target.touch()
        self.assertIsNone(self.client.get("/api/runs/latest").json())
        self.assertEqual(self.client.get("/api/sales").json()["total"], 0)
        response = self.client.get("/api/runs/1/rejections")
        self.assertEqual(response.status_code, 404)
        self.assertEqual(self.target.stat().st_size, 0)
        result = self.client.post("/api/etl/run")
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()["loaded_rows"], 6000)

    def test_invalid_queries_are_rejected_before_storage_access(self):
        queries = ["source=unknown", "source=' OR 1=1 --", "is_anomaly=2",
                   "is_anomaly=true", "limit=0", "limit=101", "offset=-1",
                   "offset=word", f"offset={2**63}"]
        for query in queries:
            with self.subTest(query=query):
                response = self.client.get(f"/api/sales?{query}")
                self.assertEqual(response.status_code, 422)
                self.assertEqual(response.json()["detail"]["code"],
                                 "invalid_parameters")
        for url in ["/api/runs/0/rejections", "/api/runs/x/rejections",
                    "/api/runs/1/rejections?limit=101",
                    f"/api/runs/{2**63}/rejections",
                    f"/api/runs/1/rejections?offset={2**63}"]:
            self.assertEqual(self.client.get(url).status_code, 422)
        self.assertFalse(self.target.exists())

    def test_maximum_sqlite_integer_is_valid_for_offset_and_run_id(self):
        storage.initialize_storage(self.target)
        run_id = storage.start_run(self.target)
        maximum = 2**63 - 1
        for route in ["/api/sales", f"/api/runs/{run_id}/rejections"]:
            response = self.client.get(route, params={"offset": maximum})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), {"total": 0, "items": []})
        response = self.client.get(f"/api/runs/{maximum}/rejections")
        self.assertEqual(response.status_code, 404)

    def test_openapi_exposes_typed_responses_and_filters(self):
        document = self.client.get("/openapi.json").json()
        schema = document["components"]["schemas"]
        self.assertIn("RunReport", schema)
        self.assertIn("MLMetrics", schema)
        for field in ["quantity", "price", "total"]:
            self.assertEqual(schema["Sale"]["properties"][field]["type"],
                             "string")
        parameters = document["paths"]["/api/sales"]["get"]["parameters"]
        self.assertEqual({value["name"] for value in parameters}, {
            "source", "is_anomaly", "limit", "offset",
        })

    def test_sales_serialize_exact_integers_as_decimal_strings(self):
        storage.initialize_storage(self.target)
        run_id = storage.start_run(self.target)
        rows = []
        for index, value in enumerate([1, 2**53 + 1, 2**63 - 1]):
            rows.extend([
                (f"quantity-{index}", value, 1, value),
                (f"price-{index}", 1, value, value),
            ])
        with storage.connect(self.target) as connection:
            connection.executemany(
                "INSERT INTO sales (source, external_id, sale_date, product, "
                "quantity, price, discount, total, anomaly_score, "
                "is_anomaly, run_id) "
                "VALUES ('retail_csv', ?, '2026-01-01', 'Товар', ?, ?, "
                "0, ?, 0.4, 0, ?)",
                [(*row, run_id) for row in rows],
            )
        response = self.client.get("/api/sales")
        self.assertEqual(response.status_code, 200)
        actual = response.json()
        self.assertEqual(actual["total"], len(rows))
        for sale, expected in zip(actual["items"], rows, strict=True):
            with self.subTest(external_id=expected[0]):
                self.assertEqual(sale["external_id"], expected[0])
                self.assertEqual(
                    [sale[key] for key in ["quantity", "price", "total"]],
                    [str(value) for value in expected[1:]],
                )
                self.assertIs(type(sale["discount"]), int)
                self.assertIs(type(sale["is_anomaly"]), int)
        for stored in storage.list_sales(self.target)["items"]:
            contract = Sale.model_validate(stored)
            for field in ["quantity", "price", "total"]:
                self.assertIs(type(getattr(contract, field)), int)
                self.assertEqual(contract.model_dump()[field], stored[field])

    def test_metrics_match_saved_test_and_do_not_train(self):
        expected = json.loads((PROJECT_ROOT / "reports/ml_metrics.json")
                              .read_text(encoding="utf-8"))
        response = self.client.get("/api/ml/metrics")
        self.assertEqual(response.status_code, 200)
        actual = response.json()
        for key in ["precision", "recall", "f1", "size", "anomalies"]:
            self.assertEqual(actual["test"][key], expected["test"][key])
        self.assertTrue(actual["synthetic"])
        self.assertIn("реальных", actual["limitation"])

    def test_missing_corrupt_or_nonfinite_metrics_return_503(self):
        path = self.root / "metrics.json"
        with TestClient(create_app(storage_path=self.target,
                                   metrics_path=path)) as client:
            for content in [None, "{broken", '{"test":{"f1":NaN}}']:
                with self.subTest(content=content):
                    if content is not None:
                        path.write_text(content, encoding="utf-8")
                    response = client.get("/api/ml/metrics")
                    self.assertEqual(response.status_code, 503)
                    self.assertEqual(response.json()["detail"]["code"],
                                     "metrics_unavailable")

    def test_corrupt_storage_returns_clear_error(self):
        self.target.write_bytes(b"not a SQLite database")
        with self.assertLogs("app.main", level="ERROR"):
            for url in ["/api/sales", "/api/runs/latest",
                        "/api/runs/1/rejections"]:
                response = self.client.get(url)
                self.assertEqual(response.status_code, 503)
                self.assertEqual(response.json()["detail"]["code"],
                                 "storage_unavailable")

    def test_missing_model_records_failed_and_releases_lock(self):
        with patch("app.main.load_model", side_effect=FileNotFoundError(
            "Не найден файл сохраненной модели",
        )), self.assertLogs("app.main", level="ERROR"):
            response = self.client.post("/api/etl/run")
        self.assertEqual(response.status_code, 500)
        self.assertFalse(response.json()["detail"]["committed"])
        report = self.client.get("/api/runs/latest").json()
        self.assertEqual(report["status"], "failed")
        self.assertIsNone(report["read_rows"])
        self.assertEqual(report["loaded_rows"], 0)
        self.assertEqual(response.json()["detail"]["run_id"], report["id"])
        self.assertTrue(self.app.state.run_lock.acquire(blocking=False))
        self.app.state.run_lock.release()

    def test_failure_before_start_does_not_claim_previous_run(self):
        storage.initialize_storage(self.target)
        previous = storage.start_run(self.target)
        storage.fail_run(previous, RuntimeError("Предыдущая ошибка"),
                         self.target)
        with patch("app.main.run_etl", side_effect=OSError("Нет доступа")), \
                self.assertLogs("app.main", level="ERROR"):
            response = self.client.post("/api/etl/run")
        self.assertIsNone(response.json()["detail"]["run_id"])
        self.assertEqual(storage.get_run(path=self.target)["id"], previous)

    def test_missing_source_does_not_create_partial_sales(self):
        sources = {key: SOURCE_DIR / name
                   for key, name in SOURCE_FILES.items()}
        sources["online_json"] = self.root / "missing.json"
        with TestClient(create_app(storage_path=self.target,
                                   source_paths=sources)) as client:
            with self.assertLogs("app.main", level="ERROR"):
                response = client.post("/api/etl/run")
            self.assertEqual(response.status_code, 500)
            self.assertEqual(client.get("/api/sales").json()["total"], 0)
            self.assertEqual(client.get("/api/runs/latest")
                             .json()["status"], "failed")

    def test_real_etl_filters_pagination_and_repeat_preserve_sales(self):
        before = {name: hashlib.sha256((SOURCE_DIR / name).read_bytes())
                  .hexdigest() for name in SOURCE_FILES.values()}
        first = self.client.post("/api/etl/run")
        self.assertEqual(first.status_code, 200)
        report = first.json()
        self.assertEqual([report[key] for key in [
            "read_rows", "loaded_rows", "rejected_rows", "duplicate_rows",
        ]], [6090, 6000, 30, 60])
        self.assertGreater(report["total_seconds"], 0)
        self.assertGreater(report["load_seconds"], 0)
        original = storage.list_sales(self.target)["items"]
        first_page = self.client.get("/api/sales?limit=100").json()
        second_page = self.client.get("/api/sales?limit=100&offset=100").json()
        self.assertEqual(first_page["total"], 6000)
        self.assertEqual(len(first_page["items"]), 100)
        self.assertTrue({row["id"] for row in first_page["items"]}.isdisjoint(
            {row["id"] for row in second_page["items"]},
        ))
        for source in SOURCE_FILES:
            data = self.client.get("/api/sales", params={
                "source": source, "is_anomaly": 1,
            }).json()
            self.assertGreater(data["total"], 0)
            self.assertTrue(all(row["source"] == source
                                and row["is_anomaly"] == 1
                                for row in data["items"]))
        data = self.client.get("/api/sales?offset=6000").json()
        self.assertEqual(data, {"total": 6000, "items": []})
        rejected = self.client.get(
            f"/api/runs/{report['id']}/rejections?limit=1&offset=1",
        ).json()
        self.assertEqual(rejected["total"], 30)
        self.assertEqual(len(rejected["items"]), 1)
        self.assertIsInstance(json.loads(rejected["items"][0]["raw_data"]),
                              dict)
        repeat = self.client.post("/api/etl/run").json()
        self.assertEqual([repeat[key] for key in [
            "read_rows", "loaded_rows", "rejected_rows", "duplicate_rows",
        ]], [6090, 0, 30, 6060])
        self.assertEqual(original, storage.list_sales(self.target)["items"])
        after = {name: hashlib.sha256((SOURCE_DIR / name).read_bytes())
                 .hexdigest() for name in SOURCE_FILES.values()}
        self.assertEqual(before, after)

    def test_report_failure_after_commit_keeps_success_and_sales(self):
        with patch("app.storage.finish_run_timings",
                   side_effect=OSError("Ошибка окончательного отчета")):
            response = self.client.post("/api/etl/run")
        self.assertEqual(response.status_code, 500)
        detail = response.json()["detail"]
        self.assertTrue(detail["committed"])
        self.assertEqual(detail["code"], "report_finalization_failed")
        report = self.client.get("/api/runs/latest").json()
        self.assertEqual(report["id"], detail["run_id"])
        self.assertEqual(report["status"], "success")
        self.assertIsNone(report["total_seconds"])
        self.assertEqual(self.client.get("/api/sales").json()["total"], 6000)

    def test_concurrent_post_is_rejected_and_running_report_is_readable(self):
        entered, release = Event(), Event()

        def delayed_loader():
            entered.set()
            if not release.wait(10):
                raise TimeoutError("Тест не освободил загрузчик")
            return load_model()

        with patch("app.main.load_model", delayed_loader):
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(self.client.post, "/api/etl/run")
                try:
                    self.assertTrue(entered.wait(10))
                    current = self.client.get("/api/runs/latest").json()
                    self.assertEqual(current["status"], "running")
                    second = self.client.post("/api/etl/run")
                    self.assertEqual(second.status_code, 409)
                    self.assertEqual(second.json()["detail"]["code"],
                                     "etl_running")
                finally:
                    release.set()
                self.assertEqual(future.result(timeout=30).status_code, 200)
        self.assertEqual(storage.get_run(path=self.target)["id"], 1)


if __name__ == "__main__":
    unittest.main()
