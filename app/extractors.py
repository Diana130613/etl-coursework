"""Чтение источников без изменения исходных файлов."""

import csv
import json
import sqlite3
from decimal import Decimal
from io import StringIO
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


def _csv_records(path: Path):
    """Вернуть поля и исходный текст каждой непустой записи CSV."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        lines = file.readlines()
    reader = csv.reader(lines, delimiter=";", strict=True)
    start = 0
    try:
        for fields in reader:
            # Одно поле в кавычках может занимать несколько строк файла.
            raw = "".join(lines[start:reader.line_num])
            start = reader.line_num
            if raw.strip():
                yield fields, raw
    except csv.Error as error:
        raise ValueError(
            f"CSV: ошибка чтения записи со строки {start + 1}. "
            "Проверьте кавычки и границы записи."
        ) from error


def _checked_csv(path: Path) -> tuple[StringIO, dict]:
    records = _csv_records(path)
    header, raw_header = next(records, ([], ""))
    columns = SOURCE_COLUMNS["retail_csv"]
    if sorted(header) != sorted(columns.values()):
        raise ValueError(
            "CSV: заголовок должен содержать обязательные поля без повторов: "
            + ", ".join(columns.values())
        )
    id_column = columns["external_id"]
    id_index = header.index(id_column)
    checked = StringIO(newline="")
    checked.write(raw_header)
    errors = {}
    for number, (fields, raw) in enumerate(records, start=1):
        if len(fields) == len(header):
            checked.write(raw)
        else:
            errors[number] = {
                id_column: fields[id_index] if id_index < len(fields) else "",
                "csv_error": (f"CSV: ожидалось {len(header)} полей, "
                              f"получено {len(fields)}"),
                "raw_data": json.dumps(
                    {"csv": raw.rstrip("\r\n")}, ensure_ascii=False,
                ),
            }
    checked.seek(0)
    return checked, errors


class CsvExtractor:
    source = "retail_csv"

    def __init__(self, path: Path):
        self.path = Path(path)

    def extract(self) -> pd.DataFrame:
        checked, errors = _checked_csv(self.path)
        with checked:
            frame = pd.read_csv(
                checked, sep=";", dtype=str, keep_default_na=False,
                index_col=False,
            )
        frame = _prepare_frame(frame, self.source)
        if errors:
            # Вернуть отклонения на их места для учёта всех входных записей.
            numbers = pd.RangeIndex(1, len(frame) + len(errors) + 1)
            frame.index = numbers.drop(list(errors))
            broken = pd.DataFrame.from_dict(errors, orient="index")
            frame = pd.concat([frame, broken]).sort_index()
            frame["row_number"] = frame.index
            frame = frame.reset_index(drop=True)
        return frame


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
