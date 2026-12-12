"""Чтение источников без изменения исходных файлов."""

import json
import sqlite3
from decimal import Decimal
from pathlib import Path

import pandas as pd

from app.config import SOURCE_COLUMNS, SOURCE_DIR, SOURCE_FILES


def _prepare_frame(
    frame: pd.DataFrame,
    source: str,
    raw_data: list[str] | None = None,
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
    if raw_data is None:
        raw_records = frame.astype(object).where(
            pd.notna(frame), None
        ).to_dict(orient="records")
        raw_data = [
            json.dumps(record, ensure_ascii=False, default=str)
            for record in raw_records
        ]
    frame["raw_data"] = raw_data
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
        text = self.path.read_text(encoding="utf-8-sig")
        records, raw_data = _json_records(text)
        frame = pd.json_normalize(records)
        return _prepare_frame(frame, self.source, raw_data)


def _json_records(text: str) -> tuple[list[dict], list[str]]:
    # Decimal сохраняет числа до pandas, фрагменты сохраняют диагностику.
    decoder = json.JSONDecoder(
        parse_int=Decimal, parse_float=Decimal, parse_constant=Decimal,
    )

    def skip_whitespace(position: int) -> int:
        while position < len(text) and text[position] in " \t\r\n":
            position += 1
        return position

    position = skip_whitespace(0)
    if text[position:position + 1] != "[":
        raise ValueError("JSON-источник должен содержать массив записей.")
    position = skip_whitespace(position + 1)
    records, raw_data = [], []
    while position < len(text) and text[position] != "]":
        if records:
            if text[position] != ",":
                raise ValueError("Между JSON-записями требуется запятая.")
            position = skip_whitespace(position + 1)
        record, end = decoder.raw_decode(text, position)
        if not isinstance(record, dict):
            raise ValueError("Элемент JSON-массива должен быть объектом.")
        records.append(record)
        raw_data.append(text[position:end])
        position = skip_whitespace(end)
    if (text[position:position + 1] != "]"
            or text[position + 1:].strip(" \t\r\n")):
        raise ValueError("Некорректное завершение JSON-массива.")
    return records, raw_data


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
