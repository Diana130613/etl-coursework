"""Проверки загрузчика на временном хранилище, без обучения ML."""

import hashlib
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from app.config import SOURCE_DIR, SOURCE_FILES
from app.extractors import create_extractor
from app import storage
from app.transform import (
    REJECTED_COLUMNS, SQLITE_MAX, VALID_COLUMNS, deduplicate_sales,
    normalize_source,
)


def sales_frame(**changes):
    row = {
        "source": "retail_csv", "external_id": "000001",
        "sale_date": "2026-01-01", "product": "Бумага А4",
        "quantity": 1, "price": 50000, "discount": 0, "total": 50000,
        "row_number": 1, "raw_data": '{"sale_no": "000001"}',
        "anomaly_score": 0.4, "is_anomaly": 0,
    }
    row.update(changes)
    return pd.DataFrame([row])


def rejected_frame():
    return pd.DataFrame([{
        "source": "retail_csv", "external_id": None, "row_number": 2,
        "error_code": "invalid_row", "reason": "Пустой идентификатор",
        "raw_data": '{"sale_no": ""}',
    }], columns=REJECTED_COLUMNS)


class StorageTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="etl_storage_test_")
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "target" / "storage.db"
        storage.initialize_storage(self.path)
        self.sales = sales_frame()
        self.rejected = rejected_frame()

    def load(self, sales=None, rejected=None, duplicates=0, **kwargs):
        sales = self.sales if sales is None else sales
        rejected = self.rejected if rejected is None else rejected
        run_id = storage.start_run(self.path)
        result = storage.load_batch(
            run_id, sales, rejected, len(sales) + len(rejected) + duplicates,
            duplicates, self.path, **kwargs,
        )
        return run_id, result

    def execute(self, sql):
        with storage.connect(self.path) as connection:
            connection.executescript(sql)

    def assert_counts(self, run_id, loaded, rejected, duplicates):
        run = storage.get_run(run_id, self.path)
        self.assertEqual(run["status"], "success")
        self.assertEqual(
            [run[key] for key in (
                "loaded_rows", "rejected_rows", "duplicate_rows",
            )], [loaded, rejected, duplicates],
        )
        self.assertEqual(run["read_rows"], loaded + rejected + duplicates)
        with storage.connect(self.path, readonly=True) as connection:
            for table, count in (("sales", loaded),
                                 ("rejected_rows", rejected)):
                self.assertEqual(connection.execute(
                    f"SELECT COUNT(*) FROM {table} WHERE run_id = ?",
                    (run_id,),
                ).fetchone()[0], count)

    def test_initialization_preserves_data_and_enables_foreign_keys(self):
        self.load()
        storage.initialize_storage(self.path)
        self.assertEqual(storage.list_sales(self.path)["total"], 1)
        for _ in range(2):
            with storage.connect(self.path) as connection:
                self.assertFalse(connection.in_transaction)
                self.assertEqual(connection.execute(
                    "PRAGMA foreign_keys",
                ).fetchone()[0], 1)
                with self.assertRaises(sqlite3.IntegrityError):
                    connection.execute("DELETE FROM etl_runs")

    def test_source_cannot_be_used_as_target(self):
        source = SOURCE_DIR / SOURCE_FILES["warehouse_sqlite"]
        before = source.read_bytes()
        with self.assertRaisesRegex(ValueError, "совпадает"):
            storage.initialize_storage(source)
        self.assertEqual(before, source.read_bytes())

    def test_missing_readonly_storage_is_not_created(self):
        path = self.path.parent / "missing.db"
        with self.assertRaises(sqlite3.OperationalError):
            storage.get_run(path=path)
        self.assertFalse(path.exists())

    def test_running_has_unknown_counts_and_times(self):
        run_id = storage.start_run(self.path)
        run = storage.get_run(run_id, self.path)
        self.assertEqual(run["status"], "running")
        self.assertEqual((run["loaded_rows"], run["rejected_rows"]), (0, 0))
        for key in ("finished_at", "read_rows", "duplicate_rows",
                    "load_seconds", "total_seconds", *storage.STAGE_SECONDS):
            self.assertIsNone(run[key])
        self.assertRegex(run["started_at"], r"T\d{2}:\d{2}:\d{2}\.\d{3}Z$")

    def test_first_batch_preserves_diagnostics_and_measured_times_only(self):
        before = self.sales.copy(deep=True)
        run_id, result = self.load(
            duplicates=2, timings={"extract_seconds": 0.2},
        )
        self.assert_counts(run_id, 1, 1, 2)
        row = storage.list_sales(self.path)["items"][0]
        self.assertEqual(row["external_id"], "000001")
        self.assertEqual(row["price"], 50000)
        self.assertEqual(row["run_id"], run_id)
        rejection = storage.list_rejections(run_id, self.path)["items"][0]
        self.assertIsNone(rejection["external_id"])
        self.assertEqual(
            rejection["raw_data"], self.rejected.iloc[0]["raw_data"],
        )
        run = storage.get_run(run_id, self.path)
        self.assertEqual(run["extract_seconds"], 0.2)
        self.assertIsNone(run["predict_seconds"])
        self.assertIsNone(run["load_seconds"])
        self.assertGreaterEqual(result["load_seconds"], 0)
        storage.finish_run_timings(
            run_id, result["load_seconds"], 0.5, self.path,
        )
        run = storage.get_run(run_id, self.path)
        self.assertEqual(run["total_seconds"], 0.5)
        self.assertEqual(run["load_seconds"], result["load_seconds"])
        pd.testing.assert_frame_equal(before, self.sales)

    def test_repeat_ignores_new_ml_score_and_preserves_original_run(self):
        first, _ = self.load()
        original = storage.list_sales(self.path)["items"]
        second, _ = self.load(sales=sales_frame(
            anomaly_score=0.99, is_anomaly=1, row_number=99, raw_data="other",
        ))
        self.assert_counts(second, 0, 1, 1)
        self.assertEqual(storage.list_sales(self.path)["items"], original)
        self.assertEqual(original[0]["run_id"], first)

    def test_conflict_rejects_changed_business_fields_without_overwrite(self):
        self.load()
        original = storage.list_sales(self.path)["items"]
        second, _ = self.load(sales=sales_frame(
            price=60000, total=60000, anomaly_score=0.9, is_anomaly=1,
        ))
        self.assert_counts(second, 0, 2, 0)
        items = storage.list_rejections(second, self.path)["items"]
        conflict = next(row for row in items
                        if row["error_code"] == "conflicting_key")
        self.assertEqual(conflict["external_id"], "000001")
        self.assertEqual(conflict["row_number"], 1)
        self.assertEqual(conflict["raw_data"], self.sales.iloc[0]["raw_data"])
        self.assertEqual(storage.list_sales(self.path)["items"], original)

    def test_sources_with_same_external_id_remain_independent(self):
        rows = pd.concat([
            self.sales, sales_frame(source="online_json", is_anomaly=1),
        ], ignore_index=True)
        run_id, _ = self.load(rows)
        self.assert_counts(run_id, 2, 1, 0)
        result = storage.list_sales(
            self.path, source="online_json", is_anomaly=1,
        )
        self.assertEqual(result["total"], 1)
        self.assertEqual(result["items"][0]["source"], "online_json")
        self.assertEqual(storage.list_sales(
            self.path, source="online_json", is_anomaly=0,
        )["total"], 0)

    def test_large_integer_values_are_not_converted_to_float_or_blob(self):
        rows = sales_frame(
            quantity=SQLITE_MAX, price=SQLITE_MAX, discount=10000, total=0,
        )
        for column in ("quantity", "price", "discount", "total"):
            rows[column] = pd.array(rows[column], dtype="Int64")
        self.load(rows)
        with storage.connect(self.path) as connection:
            row = connection.execute(
                "SELECT quantity, price, total, typeof(price) FROM sales",
            ).fetchone()
        self.assertEqual(tuple(row), (SQLITE_MAX, SQLITE_MAX, 0, "integer"))

    def test_empty_batch_is_a_successful_zero_count_run(self):
        run_id, _ = self.load(self.sales.iloc[:0], self.rejected.iloc[:0])
        self.assert_counts(run_id, 0, 0, 0)

    def test_write_failure_rolls_back_both_tables_and_preserves_old_sales(
        self,
    ):
        self.load()
        original = storage.list_sales(self.path)["items"]
        self.execute("""
            CREATE TRIGGER reject_success BEFORE UPDATE OF status ON etl_runs
            WHEN NEW.status = 'success'
            BEGIN SELECT RAISE(ABORT, 'test failure after inserts'); END;
        """)
        run_id = storage.start_run(self.path)
        with self.assertRaisesRegex(sqlite3.IntegrityError, "after inserts"):
            storage.load_batch(
                run_id, sales_frame(external_id="000002"), self.rejected,
                2, 0, self.path,
            )
        run = storage.get_run(run_id, self.path)
        self.assertEqual(run["status"], "failed")
        self.assertEqual((run["loaded_rows"], run["rejected_rows"]), (0, 0))
        self.assertEqual(run["read_rows"], 2)
        self.assertIsNone(run["predict_seconds"])
        self.assertGreaterEqual(run["load_seconds"], 0)
        self.assertIn("after inserts", run["error_message"])
        self.assertEqual(
            storage.list_rejections(run_id, self.path)["total"], 0,
        )
        self.assertEqual(storage.list_sales(self.path)["items"], original)

    def test_commit_failure_rolls_back_batch_before_recording_failed(self):
        real_connect = sqlite3.connect

        class FailCommit(sqlite3.Connection):
            def commit(connection):
                if connection.execute(
                    "SELECT 1 FROM etl_runs WHERE status = 'success'",
                ).fetchone():
                    raise sqlite3.OperationalError("test COMMIT failure")
                super().commit()

        def faulty_connect(*args, **kwargs):
            return real_connect(*args, **kwargs, factory=FailCommit)

        run_id = storage.start_run(self.path)
        with patch.object(
            storage.sqlite3, "connect", side_effect=faulty_connect,
        ):
            with self.assertRaisesRegex(sqlite3.OperationalError, "COMMIT"):
                storage.load_batch(
                    run_id, self.sales, self.rejected, 2, 0, self.path,
                )
        self.assertEqual(
            storage.get_run(run_id, self.path)["status"], "failed",
        )
        self.assertEqual(storage.list_sales(self.path)["total"], 0)
        self.assertEqual(
            storage.list_rejections(run_id, self.path)["total"], 0,
        )

    def test_failure_to_record_error_is_reported_and_leaves_running(self):
        self.execute("""
            CREATE TRIGGER reject_status BEFORE UPDATE OF status ON etl_runs
            BEGIN SELECT RAISE(ABORT, 'journal unavailable'); END;
        """)
        run_id = storage.start_run(self.path)
        with self.assertRaises(sqlite3.IntegrityError) as caught:
            storage.load_batch(
                run_id, self.sales, self.rejected, 2, 0, self.path,
            )
        self.assertTrue(any("failed" in note
                            for note in caught.exception.__notes__))
        self.assertEqual(
            storage.get_run(run_id, self.path)["status"], "running",
        )
        self.assertEqual(storage.list_sales(self.path)["total"], 0)
        self.assertEqual(
            storage.list_rejections(run_id, self.path)["total"], 0,
        )

    def test_timing_write_failure_does_not_change_success_or_save_half_times(
        self,
    ):
        run_id, _ = self.load()
        with self.assertRaises(sqlite3.IntegrityError):
            storage.finish_run_timings(run_id, 0.1, -1.0, self.path)
        run = storage.get_run(run_id, self.path)
        self.assertEqual(run["status"], "success")
        self.assertIsNone(run["load_seconds"])
        self.assertIsNone(run["total_seconds"])
        self.assertEqual(storage.list_sales(self.path)["total"], 1)

    def test_finished_run_cannot_be_loaded_or_failed_again(self):
        run_id, _ = self.load()
        original = storage.get_run(run_id, self.path)
        with self.assertRaises(ValueError):
            storage.load_batch(
                run_id, self.sales, self.rejected, 2, 0, self.path,
            )
        with self.assertRaises(ValueError):
            storage.fail_run(run_id, ValueError("other"), self.path)
        self.assertEqual(storage.get_run(run_id, self.path), original)

    def test_failure_before_read_keeps_unknown_counts_null(self):
        run_id = storage.start_run(self.path)
        storage.fail_run(run_id, FileNotFoundError("source"), self.path)
        run = storage.get_run(path=self.path)
        self.assertEqual(run["id"], run_id)
        self.assertEqual(run["status"], "failed")
        self.assertIsNone(run["read_rows"])
        self.assertIsNone(run["duplicate_rows"])
        self.assertIsNone(run["total_seconds"])

    def test_wrong_input_balance_or_missing_prediction_fails_without_sales(
        self,
    ):
        for rows, count in (
            (self.sales, 100),
            (self.sales.drop(columns="anomaly_score"), 2),
        ):
            with self.subTest(count=count):
                run_id = storage.start_run(self.path)
                with self.assertRaises((ValueError, KeyError)):
                    storage.load_batch(
                        run_id, rows, self.rejected, count, 0, self.path,
                    )
                self.assertEqual(
                    storage.get_run(run_id, self.path)["status"], "failed",
                )
                self.assertEqual(storage.list_sales(self.path)["total"], 0)

    def test_batch_keys_must_be_unique_before_storage(self):
        run_id = storage.start_run(self.path)
        with self.assertRaisesRegex(ValueError, "дедупликация"):
            storage.load_batch(
                run_id, pd.concat([self.sales, self.sales], ignore_index=True),
                self.rejected, 3, 0, self.path,
            )
        self.assertEqual(
            storage.get_run(run_id, self.path)["status"], "failed",
        )
        self.assertEqual(storage.list_sales(self.path)["total"], 0)

    def test_sales_and_rejections_have_stable_pagination(self):
        self.load(pd.concat([
            sales_frame(external_id="000001"),
            sales_frame(external_id="000002"),
        ], ignore_index=True), pd.concat([
            self.rejected, self.rejected,
        ], ignore_index=True))
        first = storage.list_sales(self.path, limit=1)
        second = storage.list_sales(self.path, limit=1, offset=1)
        self.assertEqual(first["total"], 2)
        self.assertNotEqual(first["items"][0]["id"], second["items"][0]["id"])
        last = storage.list_rejections(1, self.path, limit=1, offset=1)
        self.assertEqual(last["total"], 2)
        self.assertEqual(len(last["items"]), 1)
        self.assertEqual(storage.list_sales(self.path, offset=2)["items"], [])
        self.assertIsNone(storage.get_run(999, self.path))

    def test_invalid_query_filters_and_pages_are_rejected(self):
        for kwargs in (
            {"source": "unknown"}, {"is_anomaly": 2},
            {"is_anomaly": "0"}, {"limit": 0}, {"limit": 101},
            {"offset": -1}, {"limit": 1.5},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                storage.list_sales(self.path, **kwargs)
        with self.assertRaises(ValueError):
            storage.list_rejections(1, self.path, limit=0)

    def test_saved_sources_load_twice_with_expected_counts_and_unchanged_files(
        self,
    ):
        paths = {source: SOURCE_DIR / filename
                 for source, filename in SOURCE_FILES.items()}
        before = {source: hashlib.sha256(path.read_bytes()).hexdigest()
                  for source, path in paths.items()}
        valid_parts, rejected_parts = [], []
        read_rows = 0
        for source, path in paths.items():
            extracted = create_extractor(source, path).extract()
            read_rows += len(extracted)
            valid, rejected = normalize_source(source, extracted)
            valid_parts.append(valid)
            rejected_parts.append(rejected)
        invalid = pd.concat(rejected_parts, ignore_index=True)
        ready, conflicts, duplicates = deduplicate_sales(
            pd.concat(valid_parts, ignore_index=True), invalid,
        )
        rejected = pd.concat([invalid, conflicts], ignore_index=True)
        self.assertEqual(list(ready.columns), VALID_COLUMNS)
        # Фиксированные значения проверяют хранение, это не прогноз ML.
        ready = ready.assign(anomaly_score=0.4, is_anomaly=0)
        for loaded, duplicate_count in ((6000, 60), (0, 6060)):
            run_id = storage.start_run(self.path)
            storage.load_batch(
                run_id, ready, rejected, read_rows, duplicates, self.path,
            )
            self.assert_counts(run_id, loaded, 30, duplicate_count)
        self.assertEqual(before, {
            source: hashlib.sha256(path.read_bytes()).hexdigest()
            for source, path in paths.items()
        })


if __name__ == "__main__":
    unittest.main()
