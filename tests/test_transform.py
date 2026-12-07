import hashlib
import json
import tempfile
import unittest
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from app.config import SOURCE_FILES
from app.extractors import create_extractor
from app.transform import (
    BUSINESS_COLUMNS,
    REJECTED_COLUMNS,
    SQLITE_MAX,
    TRANSFORMERS,
    VALID_COLUMNS,
    deduplicate_sales,
    normalize_source,
)
from scripts.generate_data import generate_data


def input_frame(source: str = "retail_csv", **changes) -> pd.DataFrame:
    timestamp = int(
        datetime(2026, 1, 15, 9, tzinfo=timezone.utc).timestamp()
    )
    rows = {
        "retail_csv": {
            "sale_no": "000007", "sale_date": "15.01.2026",
            "item": "Бумага А4", "qty": "2",
            "unit_price": "1 250,50", "discount": "10%",
        },
        "online_json": {
            "order_id": "000007", "created_at": "2026-01-15T12:00:00+03:00",
            "product.title": "Бумага А4", "product.price": 1250.50,
            "units": 2, "discount_rate": 0.10,
        },
        "warehouse_sqlite": {
            "operation_id": "000007", "date_epoch": timestamp,
            "product_name": "Бумага А4", "quantity": 2,
            "price_kopecks": 125050, "discount_bps": 1000,
        },
    }
    row = {**rows[source], **changes}
    raw_data = json.dumps(row, ensure_ascii=False)
    return pd.DataFrame([{**row, "row_number": 1, "raw_data": raw_data}])


class TransformTests(unittest.TestCase):
    def test_strategies_produce_equivalent_business_values(self):
        expected = {
            "external_id": "000007", "sale_date": "2026-01-15",
            "product": "Бумага А4", "quantity": 2,
            "price": 125050, "discount": 1000, "total": 225090,
        }
        for source in SOURCE_FILES:
            with self.subTest(source=source):
                original = input_frame(source)
                valid, rejected = normalize_source(source, original)
                self.assertEqual(len(rejected), 0)
                self.assertEqual(valid.columns.tolist(), VALID_COLUMNS)
                self.assertEqual(valid.iloc[0]["source"], source)
                self.assertEqual(
                    valid.iloc[0][list(expected)].to_dict(), expected
                )
                self.assertEqual(
                    valid.iloc[0]["raw_data"], original.iloc[0]["raw_data"]
                )

    def test_json_and_unix_dates_use_moscow_day(self):
        timestamp = int(
            datetime(2026, 1, 1, 22, 30, tzinfo=timezone.utc).timestamp()
        )
        cases = (
            ("online_json", {"created_at": "2026-01-01T22:30:00Z"}),
            ("warehouse_sqlite", {"date_epoch": timestamp}),
        )
        for source, changes in cases:
            with self.subTest(source=source):
                valid, rejected = normalize_source(
                    source, input_frame(source, **changes)
                )
                self.assertEqual(len(rejected), 0)
                self.assertEqual(valid.iloc[0]["sale_date"], "2026-01-02")

    def test_json_date_without_timezone_is_rejected(self):
        valid, rejected = normalize_source(
            "online_json",
            input_frame("online_json", created_at="2026-01-15T12:00:00"),
        )
        self.assertTrue(valid.empty)
        self.assertIn("sale_date", rejected.iloc[0]["reason"])

    def test_half_kopeck_rounds_up_and_full_discount_is_allowed(self):
        for discount, expected_total in (("50%", 1), ("100%", 0)):
            with self.subTest(discount=discount):
                valid, rejected = normalize_source(
                    "retail_csv",
                    input_frame(qty="1", unit_price="0,01", discount=discount),
                )
                self.assertEqual(len(rejected), 0)
                self.assertEqual(valid.iloc[0]["total"], expected_total)

    def test_invalid_values_are_rejected_with_field_name(self):
        cases = (
            ({"sale_no": ""}, "external_id"),
            ({"item": "  "}, "product"),
            ({"sale_date": "31.02.2026"}, "sale_date"),
            ({"qty": "0"}, "quantity"),
            ({"qty": "2.5"}, "quantity"),
            ({"unit_price": "-1,00"}, "price"),
            ({"unit_price": "0,001"}, "price"),
            ({"unit_price": "NaN"}, "price"),
            ({"unit_price": "Infinity"}, "price"),
            ({"discount": "101%"}, "discount"),
            ({"discount": "-1%"}, "discount"),
            ({"discount": "10"}, "discount"),
        )
        for changes, field in cases:
            with self.subTest(changes=changes):
                original = input_frame(**changes)
                valid, rejected = normalize_source("retail_csv", original)
                self.assertTrue(valid.empty)
                self.assertEqual(len(rejected), 1)
                self.assertEqual(rejected.columns.tolist(), REJECTED_COLUMNS)
                self.assertEqual(rejected.iloc[0]["error_code"], "invalid_row")
                self.assertIn(field, rejected.iloc[0]["reason"])
                self.assertEqual(
                    rejected.iloc[0]["raw_data"], original.iloc[0]["raw_data"]
                )

    def test_all_errors_of_one_row_are_kept_together(self):
        valid, rejected = normalize_source(
            "retail_csv", input_frame(qty="0", unit_price="-1,00")
        )
        self.assertTrue(valid.empty)
        self.assertEqual(len(rejected), 1)
        self.assertIn("quantity", rejected.iloc[0]["reason"])
        self.assertIn("price", rejected.iloc[0]["reason"])

    def test_missing_and_non_finite_json_values_are_rejected(self):
        for price in (None, float("nan"), float("inf"), True):
            with self.subTest(price=price):
                valid, rejected = normalize_source(
                    "online_json",
                    input_frame("online_json", **{"product.price": price}),
                )
                self.assertTrue(valid.empty)
                self.assertIn("price", rejected.iloc[0]["reason"])

    def test_fraction_of_basis_point_is_rejected(self):
        valid, rejected = normalize_source(
            "online_json", input_frame("online_json", discount_rate=0.00001)
        )
        self.assertTrue(valid.empty)
        self.assertIn("discount", rejected.iloc[0]["reason"])

    def test_large_integers_are_not_rounded_through_float(self):
        valid, rejected = normalize_source(
            "warehouse_sqlite",
            input_frame(
                "warehouse_sqlite", quantity=1,
                price_kopecks=SQLITE_MAX, discount_bps=0,
            ),
        )
        self.assertTrue(rejected.empty)
        self.assertEqual(valid.iloc[0]["price"], SQLITE_MAX)
        self.assertEqual(valid.iloc[0]["total"], SQLITE_MAX)

    def test_integer_and_total_overflow_are_rejected(self):
        cases = (
            ({"quantity": SQLITE_MAX + 1}, "quantity"),
            ({"quantity": SQLITE_MAX, "price_kopecks": 2}, "total"),
        )
        for changes, field in cases:
            with self.subTest(changes=changes):
                valid, rejected = normalize_source(
                    "warehouse_sqlite",
                    input_frame("warehouse_sqlite", **changes),
                )
                self.assertTrue(valid.empty)
                self.assertIn(field, rejected.iloc[0]["reason"])

    def test_normalization_does_not_modify_input(self):
        for source in SOURCE_FILES:
            with self.subTest(source=source):
                frame = input_frame(source)
                before = frame.copy(deep=True)
                normalize_source(source, frame)
                pd.testing.assert_frame_equal(frame, before)

    def test_empty_frames_keep_output_schema(self):
        for source in SOURCE_FILES:
            with self.subTest(source=source):
                frame = input_frame(source).iloc[:0]
                valid, rejected = normalize_source(source, frame)
                self.assertTrue(valid.empty)
                self.assertTrue(rejected.empty)
                self.assertEqual(valid.columns.tolist(), VALID_COLUMNS)
                self.assertEqual(rejected.columns.tolist(), REJECTED_COLUMNS)

    def test_registered_strategy_can_be_selected(self):
        sentinel = (pd.DataFrame({"value": [1]}), pd.DataFrame())
        with patch.dict(TRANSFORMERS, {"custom": lambda frame: sentinel}):
            self.assertIs(normalize_source("custom", pd.DataFrame()), sentinel)
        with self.assertRaisesRegex(ValueError, "Неизвестный источник"):
            normalize_source("unknown", pd.DataFrame())

    def test_missing_metadata_is_a_contract_error(self):
        frame = input_frame().drop(columns="raw_data")
        with self.assertRaisesRegex(ValueError, "Не хватает полей"):
            normalize_source("retail_csv", frame)


class DeduplicationTests(unittest.TestCase):
    def setUp(self):
        self.valid, _ = normalize_source("retail_csv", input_frame())

    def test_exact_duplicates_ignore_raw_representation(self):
        duplicate = self.valid.copy()
        duplicate["row_number"] = 2
        duplicate["raw_data"] = '{"another": "representation"}'
        frame = pd.concat([self.valid, duplicate], ignore_index=True)
        cleaned, conflicts, duplicates = deduplicate_sales(frame)
        self.assertEqual(len(cleaned), 1)
        self.assertTrue(conflicts.empty)
        self.assertEqual(duplicates, 1)
        self.assertEqual(cleaned.iloc[0]["row_number"], 1)

    def test_all_rows_of_conflicting_key_are_rejected(self):
        changed = self.valid.copy()
        changed["product"] = "Другой товар"
        frame = pd.concat([self.valid, self.valid, changed], ignore_index=True)
        cleaned, conflicts, duplicates = deduplicate_sales(frame)
        self.assertTrue(cleaned.empty)
        self.assertEqual(len(conflicts), 3)
        self.assertEqual(duplicates, 0)
        self.assertEqual(conflicts["error_code"].unique().tolist(), [
            "conflicting_key"
        ])

    def test_same_id_from_other_source_is_another_sale(self):
        second, _ = normalize_source("online_json", input_frame("online_json"))
        cleaned, conflicts, duplicates = deduplicate_sales(
            pd.concat([self.valid, second], ignore_index=True)
        )
        self.assertEqual(len(cleaned), 2)
        self.assertTrue(conflicts.empty)
        self.assertEqual(duplicates, 0)

    def test_invalid_row_blocks_valid_row_with_same_key(self):
        _, invalid = normalize_source("retail_csv", input_frame(qty="0"))
        cleaned, conflicts, duplicates = deduplicate_sales(self.valid, invalid)
        self.assertTrue(cleaned.empty)
        self.assertEqual(len(invalid) + len(conflicts), 2)
        self.assertEqual(conflicts.iloc[0]["error_code"], "conflicting_key")
        self.assertEqual(duplicates, 0)
        invalid["source"] = "online_json"
        cleaned, conflicts, duplicates = deduplicate_sales(self.valid, invalid)
        self.assertEqual(len(cleaned), 1)
        self.assertTrue(conflicts.empty)
        self.assertEqual(duplicates, 0)

    def test_empty_frame_is_supported(self):
        cleaned, conflicts, duplicates = deduplicate_sales(self.valid.iloc[:0])
        self.assertTrue(cleaned.empty)
        self.assertTrue(conflicts.empty)
        self.assertEqual(duplicates, 0)


class ExtractTransformIntegrationTests(unittest.TestCase):
    def test_generated_sources_produce_expected_sales_and_rejections(self):
        with tempfile.TemporaryDirectory(prefix="etl_prepare_test_") as folder:
            root = Path(folder)
            generate_data(root)
            valid_parts = []
            rejected_parts = []
            raw_count = 0
            for source, filename in SOURCE_FILES.items():
                path = root / "sources" / filename
                before = hashlib.sha256(path.read_bytes()).hexdigest()
                extracted = create_extractor(source, path).extract()
                valid, rejected = normalize_source(source, extracted)
                raw_count += len(extracted)
                self.assertEqual(len(rejected), 6)
                self.assertEqual(
                    before, hashlib.sha256(path.read_bytes()).hexdigest()
                )
                valid_parts.append(valid)
                rejected_parts.append(rejected)
            cleaned, conflicts, duplicates = deduplicate_sales(
                pd.concat(valid_parts, ignore_index=True),
                pd.concat(rejected_parts, ignore_index=True),
            )
            rejected = pd.concat(
                rejected_parts + [conflicts], ignore_index=True
            )
            self.assertEqual(raw_count, 6090)
            self.assertEqual(len(cleaned), 6000)
            self.assertEqual(duplicates, 60)
            self.assertEqual(
                Counter(rejected["error_code"]),
                {"invalid_row": 18, "conflicting_key": 12},
            )
            self.assertEqual(
                raw_count, len(cleaned) + len(rejected) + duplicates
            )
            self.assertEqual(
                len(cleaned.drop_duplicates(["source", "external_id"])), 6000
            )
            labels = pd.read_csv(
                root / "evaluation" / "labels.csv", dtype={"external_id": str}
            )
            self.assertEqual(
                set(map(tuple, cleaned[["source", "external_id"]].to_numpy())),
                set(map(tuple, labels[["source", "external_id"]].to_numpy())),
            )
            self.assertTrue(
                {"is_anomaly", "anomaly_kind", "split"}.isdisjoint(
                    cleaned.columns
                )
            )
            self.assertTrue(set(BUSINESS_COLUMNS).issubset(cleaned.columns))


if __name__ == "__main__":
    unittest.main()
