"""Последовательность ETL с явным подключением сохраненной ML-модели."""

from contextlib import contextmanager
import math
from pathlib import Path
from time import perf_counter
from typing import Callable

import pandas as pd

from app.config import SOURCE_DIR, SOURCE_FILES, STORAGE_PATH
from app.extractors import create_extractor
from app import storage
from app.transform import (
    deduplicate_sales, normalize_source,
)


PREDICTION_COLUMNS = ["anomaly_score", "is_anomaly"]


class ReportFinalizationError(RuntimeError):
    """Партия сохранена, но окончательный отчет не удалось подтвердить."""

    def __init__(self, run_id: int):
        self.run_id = run_id
        super().__init__(
            f"Партия запуска {run_id} сохранена со статусом success, "
            "но окончательный отчет не удалось подтвердить"
        )


@contextmanager
def _measure(timings: dict, key: str):
    started = perf_counter()
    try:
        yield
    finally:
        timings[key] = perf_counter() - started


def _source_paths(source_paths: dict | None, storage_path: Path) -> dict:
    paths = ({source: SOURCE_DIR / filename
              for source, filename in SOURCE_FILES.items()}
             if source_paths is None else source_paths)
    if set(paths) != set(SOURCE_FILES):
        raise ValueError("Требуются три согласованных источника")
    target = Path(storage_path).resolve()
    result = {}
    for source in SOURCE_FILES:
        path = Path(paths[source]).resolve()
        if target == path or (
            target.exists() and path.exists() and target.samefile(path)
        ):
            raise ValueError("Целевое хранилище совпадает с источником")
        result[source] = path
    return result


def _transform_frames(frames: dict) -> tuple:
    valid_parts, rejected_parts = [], []
    for source, frame in frames.items():
        valid, rejected = normalize_source(source, frame)
        valid_parts.append(valid)
        rejected_parts.append(rejected)
    invalid_rows = pd.concat(rejected_parts, ignore_index=True)
    combined = pd.concat(valid_parts, ignore_index=True)
    ready, conflicts, duplicates = deduplicate_sales(combined, invalid_rows)
    rejected = pd.concat([invalid_rows, conflicts], ignore_index=True)
    return ready, rejected, duplicates


def _predict_sales(ready: pd.DataFrame, predictor: Callable) -> pd.DataFrame:
    if ready.empty:
        return ready.assign(
            anomaly_score=pd.Series(dtype=float),
            is_anomaly=pd.Series(dtype="int64"),
        )
    predictions = predictor(ready.copy(deep=True))
    if not isinstance(predictions, pd.DataFrame):
        raise ValueError("Модель должна вернуть DataFrame оценок")
    if (list(predictions.columns) != PREDICTION_COLUMNS
            or not predictions.index.equals(ready.index)):
        raise ValueError("Оценки модели не соответствуют строкам продаж")
    scores = predictions["anomaly_score"]
    flags = predictions["is_anomaly"]
    if (not pd.api.types.is_numeric_dtype(scores.dtype)
            or pd.api.types.is_bool_dtype(scores.dtype)
            or scores.isna().any() or not scores.map(math.isfinite).all()):
        raise ValueError("Оценки модели должны быть конечными числами")
    if (not pd.api.types.is_integer_dtype(flags.dtype)
            or pd.api.types.is_bool_dtype(flags.dtype)
            or flags.isna().any() or not flags.isin([0, 1]).all()):
        raise ValueError("Флаги аномалий должны быть целыми 0 или 1")
    return ready.join(predictions)


def run_etl(
    *, model_loader: Callable[[], Callable],
    storage_path: Path = STORAGE_PATH,
    source_paths: dict | None = None,
    extractor_factory: Callable = create_extractor,
) -> dict:
    """Выполнить ETL с загрузчиком модели, возвращающим функцию прогноза.

    Прогноз принимает нормализованные уникальные продажи и возвращает
    только anomaly_score и is_anomaly с тем же индексом. Обучение и
    подстановка фиктивных оценок здесь не выполняются.
    """
    started = perf_counter()
    paths = _source_paths(source_paths, storage_path)
    storage.initialize_storage(storage_path)
    run_id = storage.start_run(storage_path)
    timings = {}
    read_rows, duplicate_rows = None, None
    try:
        with _measure(timings, "model_load_seconds"):
            predictor = model_loader()
            if not callable(predictor):
                raise TypeError(
                    "Загрузчик модели должен вернуть функцию прогноза"
                )
        with _measure(timings, "extract_seconds"):
            frames = {source: extractor_factory(source, path).extract()
                      for source, path in paths.items()}
            read_rows = sum(len(frame) for frame in frames.values())
        with _measure(timings, "transform_seconds"):
            ready, rejected, duplicate_rows = _transform_frames(frames)
        with _measure(timings, "predict_seconds"):
            scored = _predict_sales(ready, predictor)
    except Exception as error:
        try:
            storage.fail_run(
                run_id, error, storage_path, read_rows=read_rows,
                duplicate_rows=duplicate_rows,
                timings={**timings, "total_seconds": perf_counter() - started},
            )
        except Exception as log_error:
            error.add_note(f"Не удалось записать failed: {log_error}")
        raise

    result = storage.load_batch(
        run_id, scored, rejected, read_rows, duplicate_rows, storage_path,
        timings=timings,
    )
    # После COMMIT ошибка отчета не должна превращать партию в failed.
    try:
        report = storage.get_run(run_id, storage_path)
        if report is None or report["status"] != "success":
            raise RuntimeError("Не найден успешный запуск после COMMIT")
        report["load_seconds"] = result["load_seconds"]
        report["total_seconds"] = perf_counter() - started
        storage.finish_run_timings(
            run_id, report["load_seconds"], report["total_seconds"],
            storage_path,
        )
    except Exception as error:
        raise ReportFinalizationError(run_id) from error
    return report
