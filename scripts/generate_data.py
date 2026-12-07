"""Создание трех синтетических источников и отдельной разметки."""

import argparse
import copy
import hashlib
import json
import os
import platform
import random
import sqlite3
import tempfile
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from app.config import DATA_DIR, DEFAULT_RECORDS, DEFAULT_SEED, SOURCE_FILES


MOSCOW = timezone(timedelta(hours=3))
ANOMALY_RATE = 0.05
ANOMALY_KINDS = ("high_quantity", "high_price", "high_discount")
PRODUCTS = (
    ("Бумага А4", 45000, 90000),
    ("Шариковая ручка", 2000, 8000),
    ("Тетрадь", 8000, 30000),
    ("Картридж", 120000, 350000),
    ("Степлер", 25000, 110000),
    ("Папка", 4000, 20000),
)
SOURCE_COLUMNS = {
    "retail_csv": {
        "external_id": "sale_no",
        "sold_at": "sale_date",
        "product": "item",
        "quantity": "qty",
        "price": "unit_price",
        "discount": "discount",
    },
    "online_json": {
        "external_id": "order_id",
        "sold_at": "created_at",
        "product": "product.title",
        "quantity": "units",
        "price": "product.price",
        "discount": "discount_rate",
    },
    "warehouse_sqlite": {
        "external_id": "operation_id",
        "sold_at": "date_epoch",
        "product": "product_name",
        "quantity": "quantity",
        "price": "price_kopecks",
        "discount": "discount_bps",
    },
}


def build_sales(records: int, seed: int) -> list[dict]:
    if records < 30:
        raise ValueError("Количество продаж должно быть не менее 30.")

    rng = random.Random(seed)
    anomaly_indices = sorted(
        rng.sample(range(records), int(records * ANOMALY_RATE))
    )
    anomaly_kinds = {
        index: ANOMALY_KINDS[position % len(ANOMALY_KINDS)]
        for position, index in enumerate(anomaly_indices)
    }
    sources = tuple(SOURCE_FILES)
    start = datetime(2026, 1, 1, tzinfo=MOSCOW)
    sales = []

    for index in range(records):
        product, min_price, max_price = rng.choice(PRODUCTS)
        quantity = rng.choices(
            (1, 2, 3, 4, 5, 10, 20),
            weights=(25, 25, 20, 10, 10, 8, 2),
        )[0]
        price = rng.randint(min_price, max_price)
        discount = rng.choice((0, 0, 0, 500, 1000, 1500, 2000))
        sold_at = start + timedelta(
            days=rng.randrange(180), seconds=rng.randrange(86400)
        )
        kind = anomaly_kinds.get(index, "normal")
        if kind == "high_quantity":
            quantity = rng.randint(80, 180)
        elif kind == "high_price":
            price = rng.randint(max_price * 5, max_price * 9)
        elif kind == "high_discount":
            discount = rng.randint(6000, 9000)
            discount -= discount % 100

        sales.append(
            {
                "source": sources[index % len(sources)],
                "external_id": f"{index // len(sources) + 1:06d}",
                "sold_at": sold_at,
                "product": product,
                "quantity": quantity,
                "price": price,
                "discount": discount,
                "is_anomaly": int(kind != "normal"),
                "anomaly_kind": kind,
            }
        )

    return sales


def format_price(kopecks: int) -> str:
    rubles, remainder = divmod(kopecks, 100)
    rubles_text = f"{rubles:,}".replace(",", " ")
    return f"{rubles_text},{remainder:02d}"


def to_source_row(sale: dict) -> dict:
    if sale["source"] == "retail_csv":
        return {
            "sale_no": sale["external_id"],
            "sale_date": sale["sold_at"].strftime("%d.%m.%Y"),
            "item": sale["product"],
            "qty": sale["quantity"],
            "unit_price": format_price(sale["price"]),
            "discount": f"{sale['discount'] // 100}%",
        }
    if sale["source"] == "online_json":
        return {
            "order_id": sale["external_id"],
            "created_at": sale["sold_at"].isoformat(timespec="seconds"),
            "product": {
                "title": sale["product"],
                "price": sale["price"] / 100,
            },
            "units": sale["quantity"],
            "discount_rate": sale["discount"] / 10000,
        }
    return {
        "operation_id": sale["external_id"],
        "date_epoch": int(sale["sold_at"].timestamp()),
        "product_name": sale["product"],
        "quantity": sale["quantity"],
        "price_kopecks": sale["price"],
        "discount_bps": sale["discount"],
    }


def set_source_value(row: dict, source: str, field: str, value) -> None:
    parts = SOURCE_COLUMNS[source][field].split(".")
    container = row
    for part in parts[:-1]:
        container = container[part]
    container[parts[-1]] = value


def add_test_rows(rows: list[dict], source: str) -> tuple[list[dict], dict]:
    result = copy.deepcopy(rows)
    duplicates = min(20, len(rows))
    result.extend(copy.deepcopy(rows[:duplicates]))
    bad_price = "-1,00" if source == "retail_csv" else -100
    bad_discount = {
        "retail_csv": "200%",
        "online_json": 2.0,
        "warehouse_sqlite": 20000,
    }[source]
    defects = (
        ("empty_id", "external_id", ""),
        ("invalid_date", "sold_at", "bad-date"),
        ("empty_product", "product", ""),
        ("invalid_quantity", "quantity", 0),
        ("invalid_price", "price", bad_price),
        ("invalid_discount", "discount", bad_discount),
    )
    for name, field, value in defects:
        row = copy.deepcopy(rows[0])
        set_source_value(row, source, "external_id", f"error-{name}")
        set_source_value(row, source, field, value)
        result.append(row)

    for index in range(2):
        first = copy.deepcopy(rows[index])
        set_source_value(
            first, source, "external_id", f"conflict-{index + 1:04d}"
        )
        second = copy.deepcopy(first)
        set_source_value(second, source, "product", "Другой товар")
        result.extend((first, second))

    return result, {
        "unique_sales": len(rows),
        "exact_duplicate_rows": duplicates,
        "invalid_rows": len(defects),
        "invalid_kinds": [defect[0] for defect in defects],
        "conflict_keys": 2,
        "conflict_rows": 4,
        "raw_rows": len(result),
    }


def write_sqlite(path: Path, rows: list[dict]) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix="warehouse_sales_", suffix=".db", dir=path.parent
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        connection = sqlite3.connect(temporary_path)
        try:
            connection.execute(
                "CREATE TABLE sales ("
                "row_id INTEGER PRIMARY KEY, "
                "operation_id TEXT, date_epoch INTEGER, product_name TEXT, "
                "quantity INTEGER, price_kopecks INTEGER, "
                "discount_bps INTEGER)"
            )
            with connection:
                connection.executemany(
                    "INSERT INTO sales (operation_id, date_epoch, "
                    "product_name, quantity, price_kopecks, discount_bps) "
                    "VALUES (:operation_id, :date_epoch, :product_name, "
                    ":quantity, :price_kopecks, :discount_bps)",
                    rows,
                )
        finally:
            connection.close()
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def build_splits(sales: list[dict], seed: int) -> tuple[list[dict], dict]:
    rng = random.Random(seed + 1)
    assignments = {}
    for label in (0, 1):
        keys = [
            (sale["source"], sale["external_id"])
            for sale in sales
            if sale["is_anomaly"] == label
        ]
        rng.shuffle(keys)
        train_end = int(len(keys) * 0.6)
        validation_end = train_end + int(len(keys) * 0.2)
        for position, key in enumerate(keys):
            if position < train_end:
                split = "train"
            elif position < validation_end:
                split = "validation"
            else:
                split = "test"
            assignments[key] = split

    records = [
        {
            "source": sale["source"],
            "external_id": sale["external_id"],
            "split": assignments[(sale["source"], sale["external_id"])],
        }
        for sale in sales
    ]
    counts = dict(Counter(record["split"] for record in records))
    return records, counts


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def generate_data(
    data_dir: Path = DATA_DIR,
    records: int = DEFAULT_RECORDS,
    seed: int = DEFAULT_SEED,
) -> dict:
    sales = build_sales(records, seed)
    sources_dir = data_dir / "sources"
    evaluation_dir = data_dir / "evaluation"
    sources_dir.mkdir(parents=True, exist_ok=True)
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    source_summary = {}

    for source, filename in SOURCE_FILES.items():
        rows = [
            to_source_row(sale) for sale in sales if sale["source"] == source
        ]
        rows, summary = add_test_rows(rows, source)
        path = sources_dir / filename
        if source == "retail_csv":
            pd.DataFrame(rows).to_csv(
                path, sep=";", index=False,
                encoding="utf-8", lineterminator="\n"
            )
        elif source == "online_json":
            text = pd.DataFrame(rows).to_json(
                orient="records", force_ascii=False,
                indent=2, double_precision=2
            )
            path.write_text(text + "\n", encoding="utf-8", newline="\n")
        else:
            write_sqlite(path, rows)
        source_summary[source] = summary

    labels = [
        {
            "source": sale["source"],
            "external_id": sale["external_id"],
            "is_anomaly": sale["is_anomaly"],
            "anomaly_kind": sale["anomaly_kind"],
        }
        for sale in sales
    ]
    labels_path = evaluation_dir / "labels.csv"
    pd.DataFrame(labels).to_csv(
        labels_path, index=False, encoding="utf-8", lineterminator="\n"
    )
    split_records, split_sizes = build_splits(sales, seed)
    manifest = {
        "generator_version": 1,
        "synthetic": True,
        "seed": seed,
        "unique_records": records,
        "anomaly_rate": ANOMALY_RATE,
        "anomaly_counts": dict(
            Counter(sale["anomaly_kind"] for sale in sales)
        ),
        "split_method": "stratified_by_label",
        "split_ratio": {"train": 0.6, "validation": 0.2, "test": 0.2},
        "split_sizes": split_sizes,
        "source_summary": source_summary,
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "sqlite": sqlite3.sqlite_version,
        },
        "source_sha256": {
            source: sha256(sources_dir / filename)
            for source, filename in SOURCE_FILES.items()
        },
        "labels_sha256": sha256(labels_path),
        "records": split_records,
    }
    manifest_path = evaluation_dir / "split_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    summary_keys = (
        "seed", "unique_records", "anomaly_counts",
        "split_sizes", "source_summary"
    )
    return {key: manifest[key] for key in summary_keys}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=int, default=DEFAULT_RECORDS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    try:
        summary = generate_data(args.data_dir, args.records, args.seed)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
