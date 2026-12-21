"""Проверки ML-контрактов и интеграции реального Isolation Forest."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from app import ml, storage
from app.config import DATA_DIR, PROJECT_ROOT
from app.etl import run_etl
from scripts.train_model import load_training_data, train_experiment


SMALL_GRID = ({"n_estimators": 10, "max_samples": 16},)


def sample_data():
    rng = np.random.default_rng(42)
    frame = pd.DataFrame({
        "quantity": rng.integers(1, 6, 80),
        "price": rng.integers(10000, 50001, 80),
        "discount": rng.choice([0, 500, 1000], 80),
    })
    frame.loc[[16, 17, 18, 19, 76, 77, 78, 79], "quantity"] = 100
    frame["total"] = (
        frame["quantity"] * frame["price"] * (10000 - frame["discount"])
        + 5000
    ) // 10000
    return frame


class MlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = sample_data()
        cls.train = cls.frame.iloc[:60].copy()
        cls.validation = cls.frame.iloc[60:].copy()
        cls.labels = cls.validation["quantity"].ge(80).astype(int)
        cls.model, cls.selection, cls.candidates = ml.select_model(
            cls.train, cls.validation, cls.labels, parameter_grid=SMALL_GRID,
        )

    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="etl_ml_test_")
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def save(self):
        return ml.save_model(self.model, self.selection, self.folder)

    def change_metadata(self, **changes):
        path = self.folder / "metadata.json"
        metadata = json.loads(path.read_text(encoding="utf-8"))
        metadata.update(changes)
        path.write_text(json.dumps(metadata), encoding="utf-8")

    def test_features_use_rubles_and_fraction_and_preserve_index(self):
        frame = pd.DataFrame({
            "quantity": [2], "price": [125050], "discount": [1000],
            "total": [225090], "is_anomaly": [1], "split": ["test"],
        }, index=[17])
        original = frame.copy(deep=True)
        prepared = ml.prepare_features(frame, ml.FEATURE_SETS[1])
        self.assertEqual(prepared.index.tolist(), [17])
        self.assertEqual(list(prepared.columns), list(ml.FEATURE_SETS[1]))
        np.testing.assert_array_equal(
            prepared.to_numpy(), [[2, 1250.5, 0.1, 2250.9]],
        )
        pd.testing.assert_frame_equal(original, frame)

    def test_labels_and_metadata_do_not_change_features(self):
        extended = self.frame.assign(
            source="retail_csv", external_id="000001", is_anomaly=1,
            anomaly_kind="high_quantity", split="test", raw_data="metadata",
        )
        pd.testing.assert_frame_equal(
            ml.prepare_features(self.frame, ml.FEATURE_SETS[0]),
            ml.prepare_features(extended, ml.FEATURE_SETS[0]),
        )

    def test_invalid_or_unapproved_features_fail(self):
        for field, value in (("price", np.nan), ("quantity", np.inf),
                             ("quantity", 0), ("price", -1),
                             ("discount", 10001), ("total", -1)):
            with self.subTest(field=field, value=value):
                frame = self.frame.copy().astype(float)
                frame.loc[0, field] = value
                with self.assertRaises(ValueError):
                    ml.prepare_features(frame, ml.FEATURE_SETS[1])
        with self.assertRaises(ValueError):
            ml.prepare_features(self.frame, ("product", "price"))
        with self.assertRaises(ValueError):
            ml.prepare_features(
                self.frame.assign(price=True), ml.FEATURE_SETS[0],
            )
        with self.assertRaises(KeyError):
            ml.prepare_features(
                self.frame.drop(columns="price"), ml.FEATURE_SETS[0],
            )

    def test_threshold_maximizes_f1_with_inclusive_comparison_and_tied_scores(
        self,
    ):
        labels = np.array([0, 0, 1, 1, 1])
        scores = np.array([0.1, 0.3, 0.3, 0.7, 0.9])
        threshold = ml.select_threshold(labels, scores)
        actual = ml.evaluate_predictions(labels, scores >= threshold)
        best = max(ml.evaluate_predictions(labels, scores >= value)["f1"]
                   for value in np.unique(scores))
        self.assertEqual(actual["f1"], best)
        self.assertEqual(threshold, 0.3)

    def test_equal_f1_prefers_higher_precision(self):
        labels = [0, 0, 1, 1, 1, 0, 0, 1]
        scores = [.8, .7, .6, .5, .4, .3, .2, .1]
        # Оба порога дают F1 = 2/3. При 0,4 точность 3/5 вместо 4/8.
        self.assertEqual(ml.select_threshold(labels, scores), .4)

    def test_threshold_rejects_missing_class_and_invalid_scores(self):
        for labels, scores in (([0, 0], [0.1, 0.2]), ([0, 1], [0.1, np.inf]),
                               ([0, 1], [0.1]), ([], [])):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                ml.select_threshold(labels, scores)

    def test_metrics_use_anomaly_as_positive_class(self):
        metrics = ml.evaluate_predictions([0, 0, 1, 1], [0, 1, 0, 1])
        self.assertEqual(metrics["confusion_matrix"], [[1, 1], [1, 1]])
        self.assertEqual(metrics["precision"], 0.5)
        self.assertEqual(metrics["recall"], 0.5)
        self.assertEqual(metrics["f1"], 0.5)
        self.assertEqual(
            ml.evaluate_predictions([0, 1], [0, 0])["precision"], 0,
        )
        with self.assertRaises(ValueError):
            ml.evaluate_predictions([0, 1], [0, -1])

    def test_selection_fits_only_train_and_the_two_allowed_feature_sets(self):
        fit = IsolationForest.fit
        calls = []

        def checked_fit(model, frame, *args, **kwargs):
            calls.append(tuple(frame.columns))
            self.assertEqual(len(frame), len(self.train))
            self.assertEqual(frame.index.tolist(), self.train.index.tolist())
            return fit(model, frame, *args, **kwargs)

        with patch.object(IsolationForest, "fit", checked_fit):
            _, selected, candidates = ml.select_model(
                self.train.assign(is_anomaly=1, split="train"),
                self.validation, self.labels, parameter_grid=SMALL_GRID,
            )
        self.assertEqual(calls, list(ml.FEATURE_SETS))
        self.assertEqual(len(candidates), 2)
        self.assertIn(selected, candidates)
        self.assertEqual(selected["parameters"]["random_state"], 42)

    def test_selection_is_reproducible_with_same_data_and_seed(self):
        model, selection, candidates = ml.select_model(
            self.train, self.validation, self.labels,
            parameter_grid=SMALL_GRID,
        )
        self.assertEqual(selection, self.selection)
        self.assertEqual(candidates, self.candidates)
        features = tuple(selection["features"])
        np.testing.assert_array_equal(
            model.score_samples(ml.prepare_features(self.frame, features)),
            self.model.score_samples(ml.prepare_features(
                self.frame, features,
            )),
        )

    def test_save_and_load_preserve_scores_flags_and_input_index(self):
        metadata = self.save()
        predictor = ml.load_model(self.folder)
        actual = predictor(self.validation)
        expected = ml.predict_sales(
            self.validation, model=self.model,
            features=tuple(self.selection["features"]),
            threshold=self.selection["threshold"],
        )
        pd.testing.assert_frame_equal(actual, expected)
        self.assertEqual(list(actual.columns), ["anomaly_score", "is_anomaly"])
        self.assertEqual(actual.index.tolist(), self.validation.index.tolist())
        self.assertTrue(actual["is_anomaly"].isin([0, 1]).all())
        self.assertFalse(metadata["test_used_for_selection"])
        self.assertEqual(metadata["fit_split"], "train")
        self.assertEqual(metadata["selection_split"], "validation")

    def test_score_sign_and_threshold_boundary_match_contract(self):
        x = ml.prepare_features(self.validation, self.selection["features"])
        scores = -self.model.score_samples(x)
        threshold = scores[0]
        predicted = ml.predict_sales(
            self.validation, model=self.model,
            features=tuple(self.selection["features"]), threshold=threshold,
        )
        np.testing.assert_array_equal(predicted["anomaly_score"], scores)
        self.assertEqual(predicted.iloc[0]["is_anomaly"], 1)
        np.testing.assert_array_equal(
            predicted["is_anomaly"], (scores >= threshold).astype(int),
        )

    def test_empty_frame_returns_empty_predictions(self):
        self.save()
        result = ml.load_model(self.folder)(self.frame.iloc[:0])
        self.assertTrue(result.empty)
        self.assertEqual(list(result.columns), ["anomaly_score", "is_anomaly"])

    def test_model_hash_is_checked_before_unpickling(self):
        self.save()
        path = self.folder / "isolation_forest.pkl"
        path.write_bytes(path.read_bytes() + b"changed")
        with patch.object(ml.pickle, "loads") as loads:
            with self.assertRaisesRegex(ValueError, "сумма"):
                ml.load_model(self.folder)
        loads.assert_not_called()

    def test_incompatible_metadata_is_rejected(self):
        for changes in (
            {"features": ["price"]}, {"threshold": float("nan")},
            {"format_version": 99}, {"versions": {"scikit_learn": "0.0"}},
            {"parameters": {}},
        ):
            with self.subTest(changes=changes):
                self.save()
                self.change_metadata(**changes)
                with self.assertRaises(ValueError):
                    ml.load_model(self.folder)

    def test_missing_model_is_reported_without_creating_files(self):
        with self.assertRaises(FileNotFoundError):
            ml.load_model(self.folder)
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_real_model_integrates_with_full_etl_and_repeat_preserves_sales(
        self,
    ):
        self.save()
        target = self.folder / "storage.db"
        loader = lambda: ml.load_model(self.folder)
        first = run_etl(model_loader=loader, storage_path=target)
        before = storage.list_sales(target)["items"]
        second = run_etl(model_loader=loader, storage_path=target)
        self.assertEqual(first["loaded_rows"], 6000)
        self.assertEqual(first["rejected_rows"], 30)
        self.assertEqual(first["duplicate_rows"], 60)
        self.assertEqual(second["loaded_rows"], 0)
        self.assertEqual(second["rejected_rows"], 30)
        self.assertEqual(second["duplicate_rows"], 6060)
        self.assertEqual(before, storage.list_sales(target)["items"])
        self.assertTrue(all(
            np.isfinite(row["anomaly_score"]) for row in before
        ))


class TrainingDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset, cls.provenance = load_training_data()

    def test_fixed_split_is_disjoint_and_covers_all_unique_sales(self):
        self.assertEqual(len(self.dataset), 6000)
        self.assertEqual(self.dataset["split"].value_counts().to_dict(), {
            "train": 3600, "validation": 1200, "test": 1200,
        })
        keys = self.dataset[["source", "external_id"]]
        self.assertFalse(keys.duplicated().any())
        for split, size in (("train", 180), ("validation", 60), ("test", 60)):
            self.assertEqual(self.dataset.loc[
                self.dataset["split"].eq(split), "is_anomaly",
            ].sum(), size)

    def test_changed_source_or_label_hash_is_rejected(self):
        with patch("scripts.train_model.sha256", return_value="changed"):
            with self.assertRaisesRegex(ValueError, "манифеста"):
                load_training_data(DATA_DIR)

    def test_split_key_conflict_is_rejected(self):
        manifest_path = DATA_DIR / "evaluation" / "split_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["records"][0] = dict(manifest["records"][1])
        with patch("scripts.train_model.json.loads", return_value=manifest):
            with self.assertRaises(pd.errors.MergeError):
                load_training_data()

    def test_sources_match_previous_sha256_report(self):
        path = PROJECT_ROOT / "reports" / "schema_validation.json"
        previous = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(
            self.provenance["source_sha256"], previous["source_sha256"],
        )


class TrainingExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="etl_experiment_test_")
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.model_dir = cls.root / "models"
        cls.report_dir = cls.root / "reports"
        cls.frozen = {}

        def checked_loader(model_dir):
            predictor = ml.load_model(model_dir)

            def checked_predictor(frame):
                # Итоговая оценка test идет после фиксации решения.
                assert set(frame["split"]) == {"test"}
                assert (cls.report_dir / "feature_comparison.csv").is_file()
                assert not (cls.report_dir / "ml_metrics.json").exists()
                cls.frozen["metadata"] = ml.sha256(
                    cls.model_dir / "metadata.json"
                )
                return predictor(frame)

            return checked_predictor

        with patch("scripts.train_model.load_model", checked_loader):
            cls.metrics = train_experiment(
                DATA_DIR, cls.model_dir, cls.report_dir,
            )

    def test_selection_is_saved_before_test_and_is_not_changed_after_it(self):
        self.assertEqual(self.frozen["metadata"], ml.sha256(
            self.model_dir / "metadata.json"
        ))
        self.assertEqual(self.metrics["candidate_count"], 8)
        self.assertFalse(self.metrics["test_used_for_selection"])
        self.assertFalse(self.metrics["refit_after_selection"])
        comparison = pd.read_csv(self.report_dir / "feature_comparison.csv")
        self.assertEqual(comparison["selected"].sum(), 1)
        self.assertEqual(comparison["size"].unique().tolist(), [1200])

    def test_saved_model_reproduces_test_metrics_and_error_counts(self):
        dataset, _ = load_training_data()
        test = dataset.loc[dataset["split"].eq("test")]
        predictions = ml.load_model(self.model_dir)(test)
        metrics = ml.evaluate_predictions(
            test["is_anomaly"], predictions["is_anomaly"],
        )
        self.assertEqual(metrics, self.metrics["test"])
        errors = pd.read_csv(self.report_dir / "ml_errors.csv")
        self.assertEqual(len(errors), metrics["fp"] + metrics["fn"])
        self.assertGreaterEqual(metrics["f1"], 0.80)
        for name in ("confusion_matrix.png", "feature_comparison.png"):
            self.assertTrue((self.report_dir / name).is_file())

    def test_refitting_same_fixed_model_reproduces_all_predictions(self):
        dataset, _ = load_training_data()
        train = dataset.loc[dataset["split"].eq("train")]
        parameters = self.metrics["parameters"]
        features = tuple(self.metrics["features"])
        model = IsolationForest(**parameters)
        model.fit(ml.prepare_features(train, features))
        repeated = ml.predict_sales(
            dataset, model=model, features=features,
            threshold=self.metrics["threshold"],
        )
        saved = ml.load_model(self.model_dir)(dataset)
        pd.testing.assert_frame_equal(repeated, saved, check_exact=True)


if __name__ == "__main__":
    unittest.main()
