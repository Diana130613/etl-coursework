"""Отдельная команда обучения и оценки синтетического ML-эксперимента."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from app.config import DATA_DIR, PROJECT_ROOT, SOURCE_FILES
from app.extractors import create_extractor
from app.ml import (
    MODEL_DIR, evaluate_predictions, load_model, save_model, select_model,
    sha256,
)
from app.transform import (
    KEY_COLUMNS, deduplicate_sales, normalize_source,
)


REPORT_DIR = PROJECT_ROOT / "reports"


def load_training_data(data_dir: Path = DATA_DIR) -> tuple:
    """Сопоставить очищенные продажи, разметку и фиксированное разбиение."""
    data_dir = Path(data_dir)
    manifest_path = data_dir / "evaluation" / "split_manifest.json"
    labels_path = data_dir / "evaluation" / "labels.csv"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    hashes = {name: sha256(data_dir / "sources" / name)
              for name in SOURCE_FILES.values()}
    expected_hashes = {name: manifest["source_sha256"][source]
                       for source, name in SOURCE_FILES.items()}
    if (hashes != expected_hashes
            or sha256(labels_path) != manifest["labels_sha256"]):
        raise ValueError("Источники или разметка отличаются от манифеста")
    valid_parts, rejected_parts = [], []
    for source, name in SOURCE_FILES.items():
        frame = create_extractor(source, data_dir / "sources" / name).extract()
        valid, rejected = normalize_source(source, frame)
        valid_parts.append(valid)
        rejected_parts.append(rejected)
    ready, _, _ = deduplicate_sales(
        pd.concat(valid_parts, ignore_index=True),
        pd.concat(rejected_parts, ignore_index=True),
    )
    labels = pd.read_csv(
        labels_path, dtype={"external_id": str}, keep_default_na=False,
    )
    splits = pd.DataFrame(manifest["records"])
    dataset = ready
    for other in (labels, splits):
        dataset = dataset.merge(
            other, on=KEY_COLUMNS, how="outer", validate="one_to_one",
            indicator=True,
        )
        if not dataset["_merge"].eq("both").all():
            raise ValueError("Ключи продаж, разметки и разбиения различаются")
        dataset = dataset.drop(columns="_merge")
    if (len(dataset) != manifest["unique_records"]
            or set(dataset["split"]) != {"train", "validation", "test"}
            or not dataset["is_anomaly"].isin([0, 1]).all()
            or not dataset["is_anomaly"].eq(
                dataset["anomaly_kind"].ne("normal").astype(int)
            ).all()):
        raise ValueError("Неверные размеры, классы или разбиение данных")
    sizes = dataset["split"].value_counts().to_dict()
    if sizes != manifest["split_sizes"]:
        raise ValueError("Размеры выборок отличаются от манифеста")
    for split in ("train", "validation", "test"):
        labels_in_split = dataset.loc[dataset["split"].eq(split), "is_anomaly"]
        if set(labels_in_split) != {0, 1}:
            raise ValueError(f"В выборке {split} должны быть оба класса")
    provenance = {
        "seed": manifest["seed"],
        "generator_version": manifest["generator_version"],
        "synthetic": True, "source_sha256": hashes,
        "labels_sha256": sha256(labels_path),
        "split_manifest_sha256": sha256(manifest_path), "split_sizes": sizes,
    }
    return dataset, provenance


def _comparison_rows(candidates: list, selected: dict) -> pd.DataFrame:
    rows = []
    for candidate in candidates:
        rows.append({
            "features": ",".join(candidate["features"]),
            "n_estimators": candidate["parameters"]["n_estimators"],
            "max_samples": candidate["parameters"]["max_samples"],
            "seed": candidate["parameters"]["random_state"],
            "threshold": candidate["threshold"],
            **candidate["validation"],
            "selected": candidate is selected,
        })
    return pd.DataFrame(rows).drop(columns="confusion_matrix")


def _error_analysis(test: pd.DataFrame, predictions: pd.DataFrame) -> tuple:
    details = test.loc[:, [
        "source", "external_id", "product", "quantity", "price", "discount",
        "total", "is_anomaly", "anomaly_kind",
    ]].rename(columns={"is_anomaly": "actual"}).join(
        predictions.rename(columns={"is_anomaly": "predicted"})
    )
    by_kind = {}
    for kind, group in details.groupby("anomaly_kind", sort=True):
        positive = group["actual"].eq(1)
        predicted = group["predicted"].eq(1)
        by_kind[kind] = {
            "size": len(group),
            "true_positives": int((positive & predicted).sum()),
            "false_negatives": int((positive & ~predicted).sum()),
            "false_positives": int((~positive & predicted).sum()),
        }
    errors = details.loc[details["actual"].ne(details["predicted"])].copy()
    return by_kind, errors


def _plot_results(metrics: dict, comparison: pd.DataFrame, report_dir: Path):
    figure, axes = plt.subplots(figsize=(6.6, 4.8), layout="constrained")
    matrix = np.asarray(metrics["test"]["confusion_matrix"])
    axes.imshow(matrix, cmap="Blues")
    axes.set(
        xticks=[0, 1], yticks=[0, 1],
        xticklabels=["Обычная", "Аномалия"],
        yticklabels=["Обычная", "Аномалия"],
        xlabel="Прогноз", ylabel="Истинный класс",
        title="Матрица ошибок на test",
    )
    for (row, column), value in np.ndenumerate(matrix):
        axes.text(
            column, row, str(value), ha="center", va="center", fontsize=16,
            color="white" if value > matrix.max() / 2 else "black",
        )
    figure.savefig(report_dir / "confusion_matrix.png", dpi=180)
    plt.close(figure)

    figure, axes = plt.subplots(figsize=(7, 4.5), layout="constrained")
    best = comparison.groupby("features", sort=False)["f1"].max()
    labels = [f"{len(name.split(','))} признака" for name in best.index]
    bars = axes.bar(labels, best.values,
                    color=["#2978a0", "#e69b35"], width=0.5)
    axes.bar_label(bars, fmt="%.3f", padding=4)
    axes.set(ylim=(0, 1.08), ylabel="Лучший F1 на validation",
             title="Сравнение двух согласованных наборов признаков")
    axes.spines[["top", "right"]].set_visible(False)
    figure.savefig(report_dir / "feature_comparison.png", dpi=180)
    plt.close(figure)


def train_experiment(
    data_dir: Path = DATA_DIR, model_dir: Path = MODEL_DIR,
    report_dir: Path = REPORT_DIR,
) -> dict:
    dataset, provenance = load_training_data(data_dir)
    train = dataset.loc[dataset["split"].eq("train")]
    validation = dataset.loc[dataset["split"].eq("validation")]
    model, selection, candidates = select_model(
        train, validation, validation["is_anomaly"], provenance["seed"],
    )
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    comparison = _comparison_rows(candidates, selection)
    comparison.to_csv(report_dir / "feature_comparison.csv", index=False)
    # Модель и решение сохраняются до первого прогноза на test.
    metadata = save_model(model, selection, model_dir, provenance=provenance)
    predictor = load_model(model_dir)
    test = dataset.loc[dataset["split"].eq("test")]
    predictions = predictor(test)
    test_metrics = evaluate_predictions(
        test["is_anomaly"], predictions["is_anomaly"],
    )
    by_kind, errors = _error_analysis(test, predictions)
    errors.to_csv(report_dir / "ml_errors.csv", index=False)
    current_hashes = {name: sha256(Path(data_dir) / "sources" / name)
                      for name in SOURCE_FILES.values()}
    if current_hashes != provenance["source_sha256"]:
        raise RuntimeError("Исходные файлы изменились во время обучения")
    metrics = {
        "synthetic": True, "positive_class": "anomaly",
        "features": selection["features"],
        "parameters": selection["parameters"],
        "threshold": selection["threshold"],
        "validation": selection["validation"], "test": test_metrics,
        "by_anomaly_kind": by_kind,
        "target_f1": 0.80, "target_met": test_metrics["f1"] >= 0.80,
        "test_used_for_selection": False, "refit_after_selection": False,
        "candidate_count": len(candidates), "provenance": provenance,
        "versions": metadata["versions"],
        "model_sha256": metadata["model_sha256"],
        "sources_unchanged": True,
        "limitation": (
            "Качество измерено на синтетических продажах с фиксированными "
            "типами аномалий и не доказывает качество на реальных данных."
        ),
    }
    (report_dir / "ml_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False)
        + "\n", encoding="utf-8",
    )
    _plot_results(metrics, comparison, report_dir)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    arguments = parser.parse_args()
    metrics = train_experiment(
        arguments.data_dir, arguments.model_dir, arguments.report_dir,
    )
    print(json.dumps({
        "features": metrics["features"], "threshold": metrics["threshold"],
        "test": metrics["test"], "target_met": metrics["target_met"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
