"""Чтение источников без изменения исходных файлов."""

import json
import sqlite3
from pathlib import Path

import pandas as pd

from app.config import SOURCE_COLUMNS, SOURCE_DIR, SOURCE_FILES


def _prepare_frame(
    frame: pd.DataFrame,
    source: str,
    raw_records: list[dict] | None = None,
) -> pd.DataFrame:
    required = list(SOURCE_COLUMNS[source].values())
    if source == "online_json" and len(frame) == 0:
        frame = frame.reindex(columns=required)
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(
            f"{source}: отсутствуют обязательные поля: {', '.join(missing)}"
        )
    frame = frame.copy().reset_index(drop=True)
    if raw_records is None:
        raw_records = frame.astype(object).where(
            pd.notna(frame), None
        ).to_dict(orient="records")
    frame["raw_data"] = [
        json.dumps(record, ensure_ascii=False, default=str)
        for record in raw_records
    ]
    if source == "warehouse_sqlite":
        frame["row_number"] = frame["row_id"]
    else:
        frame["row_number"] = range(1, len(frame) + 1)
    return frame


class CsvExtractor:
    source = "retail_csv"

    def __init__(self, path: Path):
        self.path = Path(path)

    def extract(self) -> pd.DataFrame:
        frame = pd.read_csv(
            self.path, sep=";", encoding="utf-8-sig", dtype=str,
            keep_default_na=False,
        )
        return _prepare_frame(frame, self.source)


class JsonExtractor:
    source = "online_json"

    def __init__(self, path: Path):
        self.path = Path(path)

    def extract(self) -> pd.DataFrame:
        with self.path.open(encoding="utf-8-sig") as stream:
            first = next(
                (char for char in iter(lambda: stream.read(1), "")
                 if not char.isspace()),
                "",
            )
            if first != "[":
                raise ValueError(
                    "JSON-источник должен содержать массив записей."
                )
            stream.seek(0)
            raw = pd.read_json(
                stream, orient="records", dtype=False,
                precise_float=True,
            )
        records = raw.astype(object).where(
            pd.notna(raw), None
        ).to_dict(orient="records")
        frame = pd.json_normalize(records)
        return _prepare_frame(frame, self.source, records)


class SQLiteExtractor:
    source = "warehouse_sqlite"

    def __init__(self, path: Path):
        self.path = Path(path)

    def extract(self) -> pd.DataFrame:
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        uri = self.path.resolve().as_uri() + "?mode=ro"
        connection = sqlite3.connect(uri, uri=True)
        try:
            frame = pd.read_sql_query(
                "SELECT * FROM sales ORDER BY row_id", connection
            )
        finally:
            connection.close()
        return _prepare_frame(frame, self.source)


EXTRACTORS = {
    "retail_csv": CsvExtractor,
    "online_json": JsonExtractor,
    "warehouse_sqlite": SQLiteExtractor,
}


def create_extractor(source: str, path: Path | None = None):
    try:
        extractor_type = EXTRACTORS[source]
    except KeyError:
        raise ValueError(f"Неизвестный источник: {source}") from None
    if path is None:
        path = SOURCE_DIR / SOURCE_FILES[source]
    return extractor_type(Path(path))
