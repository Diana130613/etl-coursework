import hashlib
import json
import sqlite3
import tempfile
import unittest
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
from scripts.generate_data import generate_data


class ExtractorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="etl_extract_test_")
        cls.data_dir = Path(cls.temporary.name)
        generate_data(cls.data_dir, records=300)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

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

    def test_json_flattens_product_and_keeps_raw_record(self):
        frame = JsonExtractor(
            self.data_dir / "sources" / "online_orders.json"
        ).extract()
        self.assertEqual(frame.iloc[0]["order_id"], "000001")
        self.assertIn("product.price", frame.columns)
        raw = json.loads(frame.iloc[0]["raw_data"])
        self.assertIsInstance(raw["product"], dict)
        self.assertEqual(
            raw["product"]["price"], frame.iloc[0]["product.price"]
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
