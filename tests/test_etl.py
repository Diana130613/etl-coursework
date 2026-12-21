"""Оркестрация с подменной функцией прогноза, без приемки ML."""

import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pandas as pd

from app.config import SOURCE_DIR, SOURCE_FILES
from app import etl, storage
from app.extractors import create_extractor


def fixture_predictor(frame):
    # Только тест соединения этапов, оценки не являются прогнозом ML.
    return pd.DataFrame({
        "anomaly_score": [0.4] * len(frame),
        "is_anomaly": [0] * len(frame),
    }, index=frame.index)


class EtlTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="etl_pipeline_test_")
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "target.db"
        self.frames = {
            source: create_extractor(source).extract().iloc[:1].copy()
            for source in SOURCE_FILES
        }

    def factory(self, source, path):
        return SimpleNamespace(extract=lambda: self.frames[source].copy())

    def run_etl(self, **kwargs):
        arguments = {
            "storage_path": self.path,
            "model_loader": lambda: fixture_predictor,
            "extractor_factory": self.factory,
        }
        arguments.update(kwargs)
        return etl.run_etl(**arguments)

    def test_pipeline_loads_model_once_then_sources_then_predicts(self):
        calls = []

        def loader():
            calls.append("model")

            def predict(frame):
                calls.append("predict")
                self.assertEqual(len(frame), 3)
                self.assertNotIn("is_anomaly", frame)
                self.assertNotIn("split", frame)
                return fixture_predictor(frame)

            return predict

        def factory(source, path):
            calls.append(source)
            return self.factory(source, path)

        report = self.run_etl(model_loader=loader, extractor_factory=factory)
        self.assertEqual(calls, ["model", *SOURCE_FILES, "predict"])
        self.assertEqual(report, storage.get_run(path=self.path))
        self.assertEqual(report["status"], "success")
        self.assertEqual(report["loaded_rows"], 3)
        self.assertEqual(report["rejected_rows"], 0)
        self.assertEqual(report["duplicate_rows"], 0)
        for key in (*storage.STAGE_SECONDS, "load_seconds", "total_seconds"):
            self.assertGreaterEqual(report[key], 0)
        self.assertGreaterEqual(report["total_seconds"], sum(
            report[key] for key in (*storage.STAGE_SECONDS, "load_seconds")
        ))

    def test_repeated_pipeline_adds_no_sales_and_keeps_old_values(self):
        first = self.run_etl()
        original = storage.list_sales(self.path)
        second = self.run_etl()
        self.assertNotEqual(first["id"], second["id"])
        self.assertEqual(second["loaded_rows"], 0)
        self.assertEqual(second["duplicate_rows"], 3)
        self.assertEqual(storage.list_sales(self.path), original)

    def test_valid_row_conflicting_with_invalid_is_not_loaded_or_predicted(
        self,
    ):
        source = "retail_csv"
        invalid = self.frames[source].copy()
        invalid["qty"] = "0"
        invalid["row_number"] = 2
        self.frames[source] = pd.concat(
            [self.frames[source], invalid], ignore_index=True,
        )

        def predict(frame):
            self.assertNotIn(source, frame["source"].tolist())
            return fixture_predictor(frame)

        report = self.run_etl(model_loader=lambda: predict)
        self.assertEqual(report["read_rows"], 4)
        self.assertEqual(report["loaded_rows"], 2)
        self.assertEqual(report["rejected_rows"], 2)
        self.assertEqual(report["duplicate_rows"], 0)
        reasons = storage.list_rejections(report["id"], self.path)["items"]
        self.assertEqual({row["error_code"] for row in reasons}, {
            "invalid_row", "conflicting_key",
        })

    def test_same_batch_exact_repeat_is_counted_before_storage(self):
        source = "retail_csv"
        self.frames[source] = pd.concat(
            [self.frames[source], self.frames[source]], ignore_index=True,
        )
        first = self.run_etl()
        self.assertEqual(first["read_rows"], 4)
        self.assertEqual(first["loaded_rows"], 3)
        self.assertEqual(first["duplicate_rows"], 1)
        second = self.run_etl()
        self.assertEqual(second["loaded_rows"], 0)
        self.assertEqual(second["duplicate_rows"], 4)

    def test_model_load_failure_is_logged_before_extraction(self):
        def loader():
            raise FileNotFoundError("trained model missing")

        with patch.object(self, "factory") as factory:
            with self.assertRaises(FileNotFoundError):
                self.run_etl(model_loader=loader, extractor_factory=factory)
        factory.assert_not_called()
        run = storage.get_run(path=self.path)
        self.assertEqual(run["status"], "failed")
        self.assertIsNone(run["read_rows"])
        self.assertIsNone(run["duplicate_rows"])
        self.assertIsNone(run["extract_seconds"])
        self.assertGreaterEqual(run["model_load_seconds"], 0)
        self.assertGreaterEqual(run["total_seconds"], 0)
        self.assertIn("trained model missing", run["error_message"])

    def test_loader_must_return_callable(self):
        with self.assertRaisesRegex(TypeError, "функцию прогноза"):
            self.run_etl(model_loader=lambda: None)
        self.assertEqual(storage.get_run(path=self.path)["status"], "failed")

    def test_extraction_failure_does_not_report_partial_count_as_total(self):
        def factory(source, path):
            if source == "online_json":
                raise ValueError("bad source structure")
            return self.factory(source, path)

        with self.assertRaisesRegex(ValueError, "structure"):
            self.run_etl(extractor_factory=factory)
        run = storage.get_run(path=self.path)
        self.assertEqual(run["status"], "failed")
        self.assertIsNone(run["read_rows"])
        self.assertIsNone(run["duplicate_rows"])
        self.assertGreaterEqual(run["extract_seconds"], 0)
        self.assertIsNone(run["transform_seconds"])
        self.assertEqual(storage.list_sales(self.path)["total"], 0)

    def test_transform_failure_retains_complete_read_count(self):
        self.frames["retail_csv"] = self.frames["retail_csv"].drop(
            columns="qty",
        )
        with self.assertRaises(ValueError):
            self.run_etl()
        run = storage.get_run(path=self.path)
        self.assertEqual(run["status"], "failed")
        self.assertEqual(run["read_rows"], 3)
        self.assertIsNone(run["duplicate_rows"])
        self.assertGreaterEqual(run["transform_seconds"], 0)
        self.assertIsNone(run["predict_seconds"])

    def test_predict_failure_is_logged_without_loading_any_rows(self):
        def predict(frame):
            raise RuntimeError("prediction failed")

        with self.assertRaisesRegex(RuntimeError, "prediction failed"):
            self.run_etl(model_loader=lambda: predict)
        run = storage.get_run(path=self.path)
        self.assertEqual(run["status"], "failed")
        self.assertEqual(run["read_rows"], 3)
        self.assertEqual(run["duplicate_rows"], 0)
        self.assertGreaterEqual(run["predict_seconds"], 0)
        self.assertIsNone(run["load_seconds"])
        self.assertEqual(storage.list_sales(self.path)["total"], 0)

    def test_invalid_predictions_fail_instead_of_saving_substitute_values(
        self,
    ):
        for kind in ("short", "index", "columns", "nan", "inf", "flag",
                     "float_flag", "text_score", "not_frame"):
            with self.subTest(kind=kind):
                def predict(frame):
                    result = fixture_predictor(frame)
                    if kind == "short":
                        return result.iloc[:1]
                    if kind == "index":
                        result.index = result.index + 1
                    if kind == "columns":
                        return result.rename(columns={"is_anomaly": "flag"})
                    if kind == "nan":
                        result.loc[0, "anomaly_score"] = float("nan")
                    if kind == "inf":
                        result.loc[0, "anomaly_score"] = float("inf")
                    if kind == "flag":
                        result.loc[0, "is_anomaly"] = 2
                    if kind == "float_flag":
                        result["is_anomaly"] = 0.5
                    if kind == "text_score":
                        result["anomaly_score"] = "0.4"
                    if kind == "not_frame":
                        return None
                    return result

                with self.assertRaises(ValueError):
                    self.run_etl(model_loader=lambda: predict)
                run = storage.get_run(path=self.path)
                self.assertEqual(run["status"], "failed")
                self.assertEqual(storage.list_sales(self.path)["total"], 0)

    def test_predictor_cannot_change_business_fields_in_ready_sales(self):
        original = self.frames["retail_csv"].copy(deep=True)

        def predict(frame):
            frame["product"] = "changed by model"
            frame["price"] = 1
            return fixture_predictor(frame)

        self.run_etl(model_loader=lambda: predict)
        rows = storage.list_sales(self.path)["items"]
        self.assertNotIn("changed by model", [row["product"] for row in rows])
        pd.testing.assert_frame_equal(original, self.frames["retail_csv"])

    def test_empty_sources_skip_predict_but_still_load_model(self):
        self.frames = {source: frame.iloc[:0]
                       for source, frame in self.frames.items()}
        with patch(__name__ + ".fixture_predictor") as predict:
            report = self.run_etl(model_loader=lambda: predict)
        predict.assert_not_called()
        self.assertEqual(report["status"], "success")
        self.assertEqual(report["read_rows"], 0)
        self.assertEqual(report["loaded_rows"], 0)
        self.assertEqual(report["rejected_rows"], 0)

    def test_no_model_loader_is_not_a_valid_pipeline_call(self):
        with self.assertRaises(TypeError):
            etl.run_etl(storage_path=self.path)
        self.assertFalse(self.path.exists())

    def test_custom_source_path_cannot_be_target(self):
        source = self.path.parent / "source.db"
        source.write_bytes(b"source must stay unchanged")
        paths = {key: SOURCE_DIR / name for key, name in SOURCE_FILES.items()}
        paths["warehouse_sqlite"] = source
        with self.assertRaisesRegex(ValueError, "совпадает"):
            self.run_etl(storage_path=source, source_paths=paths)
        self.assertEqual(source.read_bytes(), b"source must stay unchanged")

    def test_all_three_fixed_sources_are_required(self):
        with self.assertRaisesRegex(ValueError, "три"):
            self.run_etl(source_paths={})
        self.assertFalse(self.path.exists())

    def test_csv_extra_field_preserves_balance_and_conflict_rule(self):
        paths = {key: SOURCE_DIR / name for key, name in SOURCE_FILES.items()}
        text = paths["retail_csv"].read_text(encoding="utf-8-sig")
        lines = text.splitlines()
        # У первой продажи есть точная копия в записи 2001.
        lines[1] += ";"
        csv_path = self.path.parent / "retail.csv"
        csv_path.write_text("\n".join(lines), encoding="utf-8")
        paths["retail_csv"] = csv_path
        before = csv_path.read_bytes()
        for loaded, duplicates in ((5999, 59), (0, 6058)):
            report = self.run_etl(
                extractor_factory=create_extractor, source_paths=paths,
            )
            self.assertEqual(report["status"], "success")
            self.assertEqual(report["read_rows"], 6090)
            self.assertEqual(report["loaded_rows"], loaded)
            self.assertEqual(report["rejected_rows"], 32)
            self.assertEqual(report["duplicate_rows"], duplicates)
            sales = storage.list_sales(self.path, source="retail_csv")
            self.assertEqual(sales["total"], 1999)
            self.assertEqual(sales["items"][0]["external_id"], "000002")
            errors = storage.list_rejections(report["id"], self.path)["items"]
            pair = {e["row_number"]: e for e in errors
                    if e["external_id"] == "000001"}
            self.assertEqual(pair[1]["error_code"], "invalid_row")
            self.assertEqual(json.loads(pair[1]["raw_data"])["csv"], lines[1])
            self.assertEqual(pair[2001]["error_code"], "conflicting_key")
        self.assertEqual(csv_path.read_bytes(), before)

    def test_csv_unclosed_quote_stops_batch_before_loading(self):
        paths = {key: SOURCE_DIR / name for key, name in SOURCE_FILES.items()}
        path = self.path.parent / "retail.csv"
        path.write_text(
            "sale_no;sale_date;item;qty;unit_price;discount\n"
            "000001;12.02.2026;Бумага;1;20,00;0%\n"
            '000002;12.02.2026;"Ручка;1;10,00;0%\n',
            encoding="utf-8",
        )
        paths["retail_csv"] = path
        with self.assertRaisesRegex(ValueError, "CSV.*3"):
            self.run_etl(
                extractor_factory=create_extractor, source_paths=paths,
            )
        report = storage.get_run(path=self.path)
        self.assertEqual(report["status"], "failed")
        self.assertEqual(storage.list_sales(self.path)["total"], 0)
        errors = storage.list_rejections(report["id"], self.path)
        self.assertEqual(errors["total"], 0)

    def test_batch_failure_keeps_failed_and_does_not_finalize_report(self):
        storage.initialize_storage(self.path)
        with storage.connect(self.path) as connection:
            connection.executescript("""
                CREATE TRIGGER reject_insert BEFORE INSERT ON sales
                BEGIN SELECT RAISE(ABORT, 'batch insert failure'); END;
            """)
        with patch.object(storage, "finish_run_timings") as finish:
            with self.assertRaisesRegex(sqlite3.IntegrityError, "insert"):
                self.run_etl()
        finish.assert_not_called()
        run = storage.get_run(path=self.path)
        self.assertEqual(run["status"], "failed")
        self.assertEqual(run["read_rows"], 3)
        self.assertEqual(run["loaded_rows"], 0)

    def test_report_write_failure_keeps_committed_success_and_explicit_error(
        self,
    ):
        with patch.object(storage, "finish_run_timings", side_effect=
                          sqlite3.OperationalError("timing journal failed")):
            with self.assertRaises(etl.ReportFinalizationError) as caught:
                self.run_etl()
        run = storage.get_run(path=self.path)
        self.assertEqual(caught.exception.run_id, run["id"])
        self.assertEqual(run["status"], "success")
        self.assertEqual(run["loaded_rows"], 3)
        self.assertEqual(storage.list_sales(self.path)["total"], 3)
        self.assertIsNone(run["load_seconds"])
        self.assertIsNone(run["total_seconds"])
        self.assertIn("timing journal", str(caught.exception.__cause__))

    def test_report_read_failure_after_commit_keeps_success(self):
        with patch.object(storage, "get_run", side_effect=
                          sqlite3.OperationalError("report read failed")):
            with self.assertRaises(etl.ReportFinalizationError):
                self.run_etl()
        self.assertEqual(storage.get_run(path=self.path)["status"], "success")
        self.assertEqual(storage.list_sales(self.path)["total"], 3)

    def test_failure_logging_problem_is_visible_in_original_error(self):
        def loader():
            raise FileNotFoundError("model")

        with patch.object(storage, "fail_run", side_effect=
                          sqlite3.OperationalError("journal failed")):
            with self.assertRaisesRegex(FileNotFoundError, "model") as caught:
                self.run_etl(model_loader=loader)
        self.assertTrue(any("failed" in note
                            for note in caught.exception.__notes__))
        self.assertEqual(storage.get_run(path=self.path)["status"], "running")

    def test_saved_sources_use_pipeline_twice_with_fixture_predictions(
        self,
    ):
        paths = [SOURCE_DIR / name for name in SOURCE_FILES.values()]
        before = [hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in paths]
        first = self.run_etl(extractor_factory=create_extractor)
        second = self.run_etl(extractor_factory=create_extractor)
        expected = ((first, 6000, 60), (second, 0, 6060))
        for report, loaded, duplicates in expected:
            self.assertEqual(report["read_rows"], 6090)
            self.assertEqual(report["loaded_rows"], loaded)
            self.assertEqual(report["rejected_rows"], 30)
            self.assertEqual(report["duplicate_rows"], duplicates)
        self.assertEqual(before, [
            hashlib.sha256(path.read_bytes()).hexdigest() for path in paths
        ])


if __name__ == "__main__":
    unittest.main()
