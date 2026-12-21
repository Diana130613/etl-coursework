import hashlib
import json
import sqlite3
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from app.config import SOURCE_COLUMNS, SOURCE_FILES
from app.extractors import (
    EXTRACTORS,
    CsvExtractor,
    JsonExtractor,
    SQLiteExtractor,
    create_extractor,
)
from app.transform import SQLITE_MAX, normalize_csv, normalize_json
from scripts.generate_data import generate_data


class ExtractorTests(unittest.TestCase):
    CSV_HEADER = "sale_no;sale_date;item;qty;unit_price;discount"

    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="etl_extract_test_")
        cls.data_dir = Path(cls.temporary.name)
        generate_data(cls.data_dir, records=300)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def _read_csv(self, content):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sales.csv"
            path.write_text(content, encoding="utf-8-sig", newline="")
            return CsvExtractor(path).extract()

    def _read_json(self, content):
        with tempfile.TemporaryDirectory(prefix="etl_exact_json_") as folder:
            path = Path(folder) / "orders.json"
            path.write_text(content, encoding="utf-8-sig")
            return JsonExtractor(path).extract()

    def _read_order(
        self, *, price="1.01", units="1", discount="0",
        order_id='"000001"',
    ):
        return self._read_json(
            f'[{{"order_id":{order_id},'
            '"created_at":"2026-01-15T12:00:00+03:00",'
            f'"product":{{"title":"Товар","price":{price}}},'
            f'"units":{units},"discount_rate":{discount}}}]'
        )

    def test_factory_returns_expected_extractor_and_frame(self):
        expected = (CsvExtractor, JsonExtractor, SQLiteExtractor)
        for (source, filename), extractor_type in zip(
            SOURCE_FILES.items(), expected
        ):
            with self.subTest(source=source):
                extractor = create_extractor(
                    source, self.data_dir / "sources" / filename
                )
                self.assertIsInstance(extractor, extractor_type)
                frame = extractor.extract()
                self.assertIsInstance(frame, pd.DataFrame)
                self.assertEqual(len(frame), 130)
                columns = set(SOURCE_COLUMNS[source].values())
                self.assertTrue(columns.issubset(frame.columns))
                self.assertEqual(
                    frame["row_number"].tolist(), list(range(1, 131))
                )
                self.assertIsInstance(
                    json.loads(frame.iloc[0]["raw_data"]), dict
                )

    def test_unknown_source_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Неизвестный источник"):
            create_extractor("unknown")

    def test_factory_supports_registered_extractor(self):
        class MemoryExtractor:
            def __init__(self, path):
                self.path = path

            def extract(self):
                return pd.DataFrame({"value": [1]})

        with patch.dict(EXTRACTORS, {"memory": MemoryExtractor}):
            extractor = create_extractor("memory", Path("unused"))
            self.assertEqual(extractor.extract()["value"].tolist(), [1])

    def test_csv_preserves_identifiers_and_empty_values(self):
        frame = CsvExtractor(
            self.data_dir / "sources" / "retail_sales.csv"
        ).extract()
        self.assertEqual(frame.iloc[0]["sale_no"], "000001")
        self.assertEqual((frame["sale_no"] == "").sum(), 1)
        self.assertIsInstance(frame.iloc[0]["unit_price"], str)
        self.assertEqual(frame.iloc[0]["raw_data"].count("sale_no"), 1)

    def test_csv_wrong_field_count_does_not_shift_other_sales(self):
        good = '000002;12.02.2026;"Набор; ""А""";2;32,51;15%'
        for bad, count in (
            ("000001;12.02.2026;Ручка;1;20,00;0%;", 7),
            ("000001;12.02.2026;Ручка;1;20,00;0%;лишнее", 7),
            ("000001;12.02.2026;Ручка;1;20,00", 5),
        ):
            for position in (0, 1, 2):
                with self.subTest(bad=bad, position=position):
                    rows = [good, good.replace("000002", "000003")]
                    rows.insert(position, bad)
                    text = "\r\n".join([self.CSV_HEADER, *rows])
                    valid, rejected = normalize_csv(self._read_csv(text))
                    self.assertEqual(valid["external_id"].tolist(),
                                     ["000002", "000003"])
                    self.assertEqual(valid["total"].tolist(), [5527, 5527])
                    self.assertEqual(valid.iloc[0]["product"], 'Набор; "А"')
                    self.assertEqual(len(rejected), 1)
                    row = rejected.iloc[0]
                    self.assertEqual(row["row_number"], position + 1)
                    self.assertEqual(row["external_id"], "000001")
                    self.assertEqual(row["error_code"], "invalid_row")
                    self.assertIn("6", row["reason"])
                    self.assertIn(str(count), row["reason"])
                    self.assertEqual(json.loads(row["raw_data"])["csv"], bad)

    def test_csv_multiline_fields_and_empty_values(self):
        bad = '000002;12.02.2026;"Две\r\nстроки";1;20,00;0%;лишнее'
        frame = self._read_csv(
            f"{self.CSV_HEADER}\r\n"
            '000001;12.02.2026;"Набор;\r\nкарандаши";1;15,00;0%\r\n'
            f"\r\n{bad}\r\n"
            "000003;12.02.2026;Бумага;1;25,00;\r\n"
        )
        valid, rejected = normalize_csv(frame)
        self.assertEqual(valid["external_id"].tolist(), ["000001"])
        self.assertEqual(valid.iloc[0]["product"], "Набор;\r\nкарандаши")
        self.assertEqual(rejected["row_number"].tolist(), [2, 3])
        self.assertEqual(json.loads(rejected.iloc[0]["raw_data"])["csv"], bad)
        self.assertIn("discount", rejected.iloc[1]["reason"])

    def test_csv_all_records_malformed_with_reordered_header(self):
        frame = self._read_csv(
            "sale_date;item;qty;unit_price;discount;sale_no\n"
            "12.02.2026;Бумага;1;25,00;0%;000003;лишнее\n"
            "12.02.2026;Тетрадь;1;15,00;0%\n"
        )
        valid, rejected = normalize_csv(frame)
        self.assertTrue(valid.empty)
        self.assertEqual(rejected["external_id"].tolist(), ["000003", None])
        self.assertEqual(rejected["row_number"].tolist(), [1, 2])

    def test_csv_ambiguous_header_or_unclosed_quote_fails(self):
        header = self.CSV_HEADER
        for content in ("", header + ";qty\n", header + ";\n",
                        header + '\n000001;12.02.2026;"Ручка;1;1,00;0%'):
            with self.subTest(content=content):
                with self.assertRaisesRegex(ValueError, "CSV|retail_csv"):
                    self._read_csv(content)

    def test_json_flattens_product_and_keeps_raw_record(self):
        frame = JsonExtractor(
            self.data_dir / "sources" / "online_orders.json"
        ).extract()
        self.assertEqual(frame.iloc[0]["order_id"], "000001")
        self.assertIn("product.price", frame.columns)
        raw = json.loads(
            frame.iloc[0]["raw_data"], parse_float=Decimal, parse_int=Decimal,
        )
        self.assertIsInstance(raw["product"], dict)
        self.assertEqual(
            raw["product"]["price"], frame.iloc[0]["product.price"]
        )

    def test_json_preserves_large_decimal_price_through_normalization(self):
        frame = self._read_order(price="90071992547409.93")
        valid, rejected = normalize_json(frame)
        self.assertTrue(rejected.empty)
        self.assertEqual(valid.iloc[0]["price"], 9007199254740993)
        self.assertEqual(valid.iloc[0]["total"], 9007199254740993)
        self.assertEqual(valid.iloc[0]["external_id"], "000001")
        raw = json.loads(frame.iloc[0]["raw_data"], parse_float=Decimal)
        self.assertEqual(raw["product"]["price"], Decimal("90071992547409.93"))

    def test_json_fraction_of_kopeck_remains_visible_and_is_rejected(self):
        frame = self._read_order(price="1.01000000000000001")
        valid, rejected = normalize_json(frame)
        self.assertTrue(valid.empty)
        self.assertIn("price", rejected.iloc[0]["reason"])
        self.assertIn('"price":1.01000000000000001',
                      rejected.iloc[0]["raw_data"])
        self.assertEqual(
            frame.iloc[0]["product.price"], Decimal("1.01000000000000001")
        )

    def test_json_large_integer_quantity_is_exact_before_range_check(self):
        for quantity in (9007199254740993, SQLITE_MAX, SQLITE_MAX + 1):
            with self.subTest(quantity=quantity):
                frame = self._read_order(price="0.01", units=str(quantity))
                self.assertEqual(frame.iloc[0]["units"], Decimal(quantity))
                valid, rejected = normalize_json(frame)
                if quantity <= SQLITE_MAX:
                    self.assertTrue(rejected.empty)
                    self.assertEqual(valid.iloc[0]["quantity"], quantity)
                    self.assertEqual(valid.iloc[0]["total"], quantity)
                else:
                    self.assertTrue(valid.empty)
                    self.assertIn("quantity", rejected.iloc[0]["reason"])
                self.assertIn(f'"units":{quantity}',
                              frame.iloc[0]["raw_data"])

    def test_json_discount_precision_is_checked_without_float_rounding(self):
        for discount, expected in (
            ("0.0001", 1), ("0.10", 1000),
            ("0.00010000000000000000001", None),
        ):
            with self.subTest(discount=discount):
                frame = self._read_order(discount=discount)
                self.assertEqual(
                    frame.iloc[0]["discount_rate"], Decimal(discount)
                )
                valid, rejected = normalize_json(frame)
                if expected is None:
                    self.assertTrue(valid.empty)
                    self.assertIn("discount", rejected.iloc[0]["reason"])
                else:
                    self.assertTrue(rejected.empty)
                    self.assertEqual(valid.iloc[0]["discount"], expected)
                self.assertIn(f'"discount_rate":{discount}',
                              frame.iloc[0]["raw_data"])

    def test_json_numeric_identifier_does_not_become_a_valid_string(self):
        frame = self._read_order(order_id="9007199254740993")
        valid, rejected = normalize_json(frame)
        self.assertTrue(valid.empty)
        self.assertIn("external_id", rejected.iloc[0]["reason"])
        raw = json.loads(rejected.iloc[0]["raw_data"])
        self.assertEqual(raw["order_id"], 9007199254740993)
        self.assertIsInstance(raw["order_id"], int)

    def test_json_null_and_non_finite_values_keep_diagnostics(self):
        for field in ("price", "units", "discount"):
            for value in ("null", "NaN", "Infinity", "-Infinity"):
                with self.subTest(field=field, value=value):
                    frame = self._read_order(**{field: value})
                    valid, rejected = normalize_json(frame)
                    self.assertTrue(valid.empty)
                    expected = {"units": "quantity"}.get(field, field)
                    self.assertIn(expected, rejected.iloc[0]["reason"])
                    self.assertIn(value, rejected.iloc[0]["raw_data"])

    def test_json_raw_data_preserves_nested_values_and_record_boundaries(self):
        record = (
            '{"order_id":"000001", "created_at":"2026-01-15T12:00:00Z",'
            '"product":{"title":"Скобки ], { и кавычка \\\"",'
            '"price":1.01000000000000001,"extra":null},'
            '"units":1,"discount_rate":0}'
        )
        frame = self._read_json(f" \n[\n {record},\n{record}\n ] \t")
        self.assertEqual(frame["row_number"].tolist(), [1, 2])
        self.assertEqual(frame["raw_data"].tolist(), [record, record])
        self.assertIsNone(json.loads(frame.iloc[0]["raw_data"])
                          ["product"]["extra"])

    def test_json_unexpected_record_and_product_shapes_fail_explicitly(self):
        for content in (
            "[null]", "[1]", "[[]]", '["text"]',
            '[{"product":null}]', '[{"product":[]}]',
            '[{"product":"text"}]', "[{},]", "[{} {}]", "[] {}",
        ):
            with self.subTest(content=content):
                with self.assertRaises(ValueError):
                    self._read_json(content)

    def test_json_bad_product_in_mixed_batch_keeps_rejected_row(self):
        order = json.loads(self._read_order().iloc[0]["raw_data"])
        for product in (None, [], "text", {"title": "Товар", "price": None}):
            with self.subTest(product=product):
                malformed = {**order, "order_id": "000002", "product": product}
                frame = self._read_json(json.dumps(
                    [order, malformed], ensure_ascii=False,
                ))
                valid, rejected = normalize_json(frame)
                self.assertEqual(len(valid), 1)
                self.assertEqual(len(rejected), 1)
                self.assertEqual(rejected.iloc[0]["external_id"], "000002")
                self.assertIn("price", rejected.iloc[0]["reason"])
                self.assertEqual(
                    json.loads(rejected.iloc[0]["raw_data"])["product"],
                    product,
                )

    def test_reading_does_not_change_source_files(self):
        for source, filename in SOURCE_FILES.items():
            with self.subTest(source=source):
                path = self.data_dir / "sources" / filename
                before = hashlib.sha256(path.read_bytes()).hexdigest()
                create_extractor(source, path).extract()
                after = hashlib.sha256(path.read_bytes()).hexdigest()
                self.assertEqual(before, after)

    def test_missing_sqlite_is_not_created(self):
        path = self.data_dir / "missing.db"
        with self.assertRaises(FileNotFoundError):
            SQLiteExtractor(path).extract()
        self.assertFalse(path.exists())

    def test_missing_columns_fail_instead_of_skipping_rows(self):
        with tempfile.TemporaryDirectory(
            prefix="etl_bad_schema_"
        ) as directory:
            path = Path(directory) / "sales.csv"
            path.write_text("sale_no;qty\n000001;1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "обязательные поля"):
                CsvExtractor(path).extract()

    def test_invalid_json_and_wrong_root_fail(self):
        with tempfile.TemporaryDirectory(prefix="etl_bad_json_") as directory:
            path = Path(directory) / "orders.json"
            for content in ("{}", "null", "[{broken]"):
                with self.subTest(content=content):
                    path.write_text(content, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        JsonExtractor(path).extract()

    def test_empty_sources_keep_schema(self):
        with tempfile.TemporaryDirectory(
            prefix="etl_empty_sources_"
        ) as folder:
            root = Path(folder)
            csv_path = root / "empty.csv"
            columns = SOURCE_COLUMNS["retail_csv"].values()
            csv_path.write_text(";".join(columns) + "\n", encoding="utf-8")
            json_path = root / "empty.json"
            json_path.write_text("[]", encoding="utf-8")
            sqlite_path = root / "empty.db"
            connection = sqlite3.connect(sqlite_path)
            try:
                connection.execute(
                    "CREATE TABLE sales (row_id INTEGER PRIMARY KEY, "
                    "operation_id TEXT, date_epoch INTEGER, "
                    "product_name TEXT, "
                    "quantity INTEGER, price_kopecks INTEGER, "
                    "discount_bps INTEGER)"
                )
            finally:
                connection.close()
            for source, path in zip(
                SOURCE_FILES, (csv_path, json_path, sqlite_path)
            ):
                with self.subTest(source=source):
                    frame = create_extractor(source, path).extract()
                    self.assertEqual(len(frame), 0)
                    self.assertTrue(
                        {"raw_data", "row_number"}.issubset(frame.columns)
                    )


if __name__ == "__main__":
    unittest.main()
