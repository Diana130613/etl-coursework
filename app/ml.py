"""Признаки, выбор Isolation Forest и загрузка сохраненного прогноза."""

from functools import partial
import hashlib
import json
import math
from pathlib import Path
import pickle
import platform

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    confusion_matrix, precision_recall_curve, precision_recall_fscore_support,
)

from app.config import PROJECT_ROOT


MODEL_DIR = PROJECT_ROOT / "models"
FEATURE_SETS = (
    ("quantity", "price", "discount"),
    ("quantity", "price", "discount", "total"),
)
PARAMETER_GRID = tuple(
    {"n_estimators": trees, "max_samples": samples}
    for trees in (100, 200) for samples in (256, 512)
)


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def versions() -> dict:
    return {
        "python": platform.python_version(), "numpy": np.__version__,
        "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
    }


def prepare_features(frame: pd.DataFrame, features: tuple) -> pd.DataFrame:
    features = tuple(features)
    if features not in FEATURE_SETS:
        raise ValueError("Неизвестный набор ML-признаков")
    result = frame.loc[:, list(features)].copy()
    for name in features:
        values = result[name]
        if (not pd.api.types.is_numeric_dtype(values.dtype)
                or pd.api.types.is_bool_dtype(values.dtype)):
            raise ValueError(f"{name}: требуется числовой столбец")
    result = result.astype("float64")
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("ML-признаки содержат пропуски или бесконечности")
    if (result[["quantity", "price"]].le(0).any().any()
            or not result["discount"].between(0, 10000).all()
            or ("total" in result and result["total"].lt(0).any())):
        raise ValueError("ML-признаки выходят за допустимые диапазоны")
    result["price"] /= 100
    result["discount"] /= 10000
    if "total" in result:
        result["total"] /= 100
    return result


def evaluate_predictions(labels, predictions) -> dict:
    labels = np.asarray(labels)
    predictions = np.asarray(predictions)
    if (labels.ndim != 1 or predictions.shape != labels.shape
            or labels.size == 0
            or not np.isin(labels, [0, 1]).all()
            or not np.isin(predictions, [0, 1]).all()):
        raise ValueError("Требуются непустые двоичные метки и прогнозы")
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", pos_label=1, zero_division=0,
    )
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    tn, fp, fn, tp = map(int, matrix.ravel())
    return {
        "size": int(labels.size), "anomalies": int(labels.sum()),
        "precision": float(precision), "recall": float(recall),
        "f1": float(f1), "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "confusion_matrix": matrix.tolist(),
    }


def select_threshold(labels, scores) -> float:
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    if (labels.ndim != 1 or scores.shape != labels.shape
            or set(labels.tolist()) != {0, 1}
            or not np.isfinite(scores).all()):
        raise ValueError("Для порога нужны оба класса и конечные оценки")
    precision, recall, thresholds = precision_recall_curve(
        labels, scores, pos_label=1,
    )
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(
        2 * precision[:-1] * recall[:-1], denominator,
        out=np.zeros_like(denominator), where=denominator > 0,
    )
    index = max(range(len(thresholds)), key=lambda i: (
        f1[i], precision[i], recall[i], thresholds[i],
    ))
    return float(thresholds[index])


def select_model(
    train: pd.DataFrame, validation: pd.DataFrame, validation_labels,
    seed: int = 42, *, parameter_grid: tuple = PARAMETER_GRID,
) -> tuple:
    """Выбрать признаки, параметры и порог без доступа к test."""
    if train.empty or validation.empty or not parameter_grid:
        raise ValueError("Нужны train, validation и параметры эксперимента")
    candidates = []
    best_model, best_selection, best_key = None, None, None
    for features in FEATURE_SETS:
        train_x = prepare_features(train, features)
        validation_x = prepare_features(validation, features)
        for parameters in parameter_grid:
            model = IsolationForest(
                **parameters, max_features=1.0, contamination="auto",
                bootstrap=False, random_state=seed, n_jobs=1,
            )
            model.fit(train_x)
            scores = -model.score_samples(validation_x)
            threshold = select_threshold(validation_labels, scores)
            metrics = evaluate_predictions(
                validation_labels, (scores >= threshold).astype(int),
            )
            selection = {
                "features": list(features), "parameters": model.get_params(),
                "threshold": threshold, "validation": metrics,
            }
            candidates.append(selection)
            key = (
                metrics["f1"], metrics["precision"], metrics["recall"],
                -len(features), -parameters["n_estimators"],
                -parameters["max_samples"],
            )
            if best_key is None or key > best_key:
                best_model, best_selection, best_key = model, selection, key
    return best_model, best_selection, candidates


def predict_sales(
    frame: pd.DataFrame, *, model: IsolationForest,
    features: tuple, threshold: float,
) -> pd.DataFrame:
    prepared = prepare_features(frame, features)
    scores = (-model.score_samples(prepared) if not frame.empty
              else np.empty(0, dtype=float))
    return pd.DataFrame({
        "anomaly_score": scores,
        "is_anomaly": (scores >= threshold).astype("int64"),
    }, index=frame.index)


def save_model(
    model: IsolationForest, selection: dict, model_dir: Path = MODEL_DIR,
    *, provenance: dict | None = None,
) -> dict:
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "isolation_forest.pkl"
    model_path.write_bytes(pickle.dumps(
        model, protocol=pickle.HIGHEST_PROTOCOL,
    ))
    metadata = {
        "format_version": 1, **selection, "versions": versions(),
        "score_definition": "-score_samples; higher means more anomalous",
        "flag_rule": "anomaly_score >= threshold",
        "selection_split": "validation", "fit_split": "train",
        "selection_rule": (
            "max validation F1, precision, recall; then fewer features, "
            "fewer trees, smaller max_samples"
        ),
        "threshold_tie_rule": "max F1, precision, recall, threshold",
        "model_sha256": sha256(model_path),
        "provenance": provenance or {},
        "test_used_for_selection": False,
    }
    (model_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False)
        + "\n", encoding="utf-8",
    )
    return metadata


def load_model(model_dir: Path = MODEL_DIR):
    """Загрузить собственный артефакт и вернуть прогноз для run_etl."""
    model_dir = Path(model_dir)
    metadata = json.loads((model_dir / "metadata.json").read_text(
        encoding="utf-8",
    ))
    model_path = model_dir / "isolation_forest.pkl"
    features = tuple(metadata["features"])
    threshold = metadata["threshold"]
    if (metadata.get("format_version") != 1 or features not in FEATURE_SETS
            or type(threshold) not in (int, float)
            or not math.isfinite(threshold)):
        raise ValueError("Неверные метаданные модели")
    if metadata["versions"]["scikit_learn"] != sklearn.__version__:
        raise ValueError("Версия scikit-learn отличается от версии обучения")
    if sha256(model_path) != metadata["model_sha256"]:
        raise ValueError("Контрольная сумма модели не совпадает с метаданными")
    model = pickle.loads(model_path.read_bytes())
    if (not isinstance(model, IsolationForest)
            or tuple(model.feature_names_in_) != features
            or model.get_params() != metadata["parameters"]):
        raise ValueError("Модель не соответствует метаданным")
    return partial(
        predict_sales, model=model, features=features, threshold=threshold,
    )
