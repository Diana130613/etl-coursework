"""Приведение источников к общей схеме и проверка записей."""

from decimal import Decimal, DecimalException, Underflow, localcontext

import pandas as pd

from app.config import MOSCOW, SOURCE_COLUMNS


SQLITE_MIN = -(2 ** 63)
SQLITE_MAX = 2 ** 63 - 1
KEY_COLUMNS = ["source", "external_id"]
BUSINESS_COLUMNS = [
    "source", "external_id", "sale_date", "product",
    "quantity", "price", "discount", "total",
]
VALID_COLUMNS = BUSINESS_COLUMNS + ["row_number", "raw_data"]
REJECTED_COLUMNS = [
    "source", "external_id", "row_number", "error_code", "reason", "raw_data",
]


def _scaled_integer(value, scale: int = 1) -> int | None:
    try:
        number = Decimal(str(value).strip())
        if not number.is_finite():
            return None
        with localcontext() as context:
            context.prec = max(28, len(number.as_tuple().digits) + 6)
            context.traps[Underflow] = True
            scaled = number * scale
        if scaled != scaled.to_integral_value():
            return None
        if not SQLITE_MIN <= scaled <= SQLITE_MAX:
            return None
        return int(scaled)
    except (DecimalException, TypeError, ValueError):
        return None


def _integer_column(values: pd.Series, scale: int = 1) -> pd.Series:
    parsed = [_scaled_integer(value, scale) for value in values]
    return pd.Series(pd.array(parsed, dtype="Int64"), index=values.index)


def _clean_text(value) -> str | None:
    if not isinstance(value, str):
        return None
    return value.strip() or None


def _base_frame(source: str, frame: pd.DataFrame) -> pd.DataFrame:
    fields = SOURCE_COLUMNS[source]
    columns = list(fields.values()) + ["row_number", "raw_data"]
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Не хватает полей для преобразования: {missing}")
    renamed = {original: name for name, original in fields.items()}
    renamed[fields["sold_at"]] = "sale_date"
    return frame.loc[:, columns].rename(
        columns=renamed
    ).reset_index(drop=True).copy()


def _rejected_rows(
    frame: pd.DataFrame, code: str, reasons: pd.Series | str,
) -> pd.DataFrame:
    rejected = frame.loc[:, [
        "source", "external_id", "row_number", "raw_data"
    ]].copy()
    rejected["error_code"] = code
    rejected["reason"] = reasons
    rejected = rejected.loc[:, REJECTED_COLUMNS].astype(object)
    return rejected.where(pd.notna(rejected), None).reset_index(drop=True)


def _validate(frame: pd.DataFrame, source: str) -> tuple:
    frame["source"] = source
    frame["external_id"] = frame["external_id"].map(_clean_text)
    frame["product"] = frame["product"].map(_clean_text)
    frame["quantity"] = _integer_column(frame["quantity"])
    reasons = pd.Series("", index=frame.index, dtype="string")
    checks = (
        (frame["external_id"].isna(), "external_id: пустой или нестроковый"),
        (frame["sale_date"].isna(), "sale_date: некорректная дата"),
        (frame["product"].isna(), "product: пустое или нестроковое название"),
        (
            frame["quantity"].isna() | frame["quantity"].le(0),
            "quantity: требуется положительное целое число",
        ),
        (
            frame["price"].isna() | frame["price"].le(0),
            "price: требуется положительная цена с точностью до копейки",
        ),
        (
            frame["discount"].isna()
            | ~frame["discount"].between(0, 10000),
            "discount: требуется скидка от 0 до 10000 базисных пунктов",
        ),
    )
    for bad, message in checks:
        reasons.loc[bad] += message + "; "

    candidates = frame.loc[reasons.eq("")]
    # Целочисленная формула соответствует ROUND_HALF_UP.
    totals = [
        (int(quantity) * int(price) * (10000 - int(discount)) + 5000)
        // 10000
        for quantity, price, discount in zip(
            candidates["quantity"], candidates["price"], candidates["discount"]
        )
    ]
    frame["total"] = pd.Series(None, index=frame.index, dtype=object)
    frame.loc[candidates.index, "total"] = pd.Series(
        totals, index=candidates.index, dtype=object
    )
    overflow = pd.Series(
        [total > SQLITE_MAX for total in totals],
        index=candidates.index, dtype=bool,
    )
    overflow_reason = "total: превышен диапазон SQLite; "
    reasons.loc[overflow.index[overflow]] += overflow_reason

    invalid = reasons.ne("")
    rejected = _rejected_rows(
        frame.loc[invalid], "invalid_row",
        reasons.loc[invalid].str.rstrip("; ")
    )
    valid = frame.loc[~invalid, VALID_COLUMNS].copy()
    for column in ("quantity", "price", "discount", "total"):
        valid[column] = pd.array(valid[column], dtype="Int64")
    return valid.reset_index(drop=True), rejected


def normalize_csv(frame: pd.DataFrame) -> tuple:
    result = _base_frame("retail_csv", frame)
    malformed = None
    if "csv_error" in frame:
        # У записи с неверным числом полей нельзя надёжно проверять значения.
        reasons = frame["csv_error"].reset_index(drop=True)
        broken = result.loc[reasons.notna()].copy()
        broken["source"] = "retail_csv"
        broken["external_id"] = broken["external_id"].map(_clean_text)
        malformed = _rejected_rows(broken, "invalid_row", reasons)
        result = result.loc[reasons.isna()].copy()
    result["sale_date"] = pd.to_datetime(
        result["sale_date"].astype("string").str.strip(),
        format="%d.%m.%Y", errors="coerce",
    ).dt.strftime("%Y-%m-%d")
    prices = result["price"].astype("string").str.replace(
        " ", "", regex=False
    ).str.replace(",", ".", regex=False)
    result["price"] = _integer_column(prices, 100)
    discounts = result["discount"].astype("string").str.strip()
    discounts = discounts.str[:-1].where(discounts.str.endswith("%"))
    result["discount"] = _integer_column(discounts, 100)
    valid, rejected = _validate(result, "retail_csv")
    if malformed is not None:
        rejected = pd.concat([malformed, rejected], ignore_index=True)
        rejected = rejected.sort_values("row_number", ignore_index=True)
    return valid, rejected


def normalize_json(frame: pd.DataFrame) -> tuple:
    result = _base_frame("online_json", frame)
    dates = result["sale_date"].astype("string").str.strip()
    with_timezone = dates.str.contains(
        r"(?:Z|[+-]\d{2}:?\d{2})$", na=False
    )
    result["sale_date"] = pd.to_datetime(
        dates.where(with_timezone), format="ISO8601", utc=True,
        errors="coerce",
    ).dt.tz_convert(MOSCOW).dt.strftime("%Y-%m-%d")
    result["price"] = _integer_column(result["price"], 100)
    result["discount"] = _integer_column(result["discount"], 10000)
    return _validate(result, "online_json")


def normalize_sqlite(frame: pd.DataFrame) -> tuple:
    result = _base_frame("warehouse_sqlite", frame)
    timestamps = _integer_column(result["sale_date"])
    result["sale_date"] = pd.to_datetime(
        timestamps, unit="s", utc=True, errors="coerce"
    ).dt.tz_convert(MOSCOW).dt.strftime("%Y-%m-%d")
    result["price"] = _integer_column(result["price"])
    result["discount"] = _integer_column(result["discount"])
    return _validate(result, "warehouse_sqlite")


TRANSFORMERS = {
    "retail_csv": normalize_csv,
    "online_json": normalize_json,
    "warehouse_sqlite": normalize_sqlite,
}


def normalize_source(source: str, frame: pd.DataFrame) -> tuple:
    try:
        strategy = TRANSFORMERS[source]
    except KeyError:
        raise ValueError(f"Неизвестный источник: {source}") from None
    return strategy(frame)


def deduplicate_sales(
    frame: pd.DataFrame, invalid_rows: pd.DataFrame | None = None,
) -> tuple:
    """Вернуть продажи, конфликтующие строки и число точных повторов."""
    if frame.empty:
        return (
            frame.copy().reset_index(drop=True),
            pd.DataFrame(columns=REJECTED_COLUMNS),
            0,
        )
    distinct = frame.drop_duplicates(subset=BUSINESS_COLUMNS)
    conflict_keys = distinct.loc[
        distinct.duplicated(subset=KEY_COLUMNS, keep=False), KEY_COLUMNS
    ].drop_duplicates()
    conflicting = pd.MultiIndex.from_frame(frame[KEY_COLUMNS]).isin(
        pd.MultiIndex.from_frame(conflict_keys)
    )
    if invalid_rows is not None and not invalid_rows.empty:
        invalid_keys = invalid_rows.dropna(subset=KEY_COLUMNS)[KEY_COLUMNS]
        conflicting |= pd.MultiIndex.from_frame(frame[KEY_COLUMNS]).isin(
            pd.MultiIndex.from_frame(invalid_keys)
        )
    rejected = _rejected_rows(
        frame.loc[conflicting], "conflicting_key",
        "Ключ имеет разные значения или связан с некорректной строкой",
    )
    candidates = frame.loc[~conflicting]
    duplicates = candidates.duplicated(subset=BUSINESS_COLUMNS, keep="first")
    valid = candidates.loc[~duplicates].copy().reset_index(drop=True)
    return valid, rejected, int(duplicates.sum())
