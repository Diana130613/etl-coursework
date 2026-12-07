import csv
import hashlib
import json
import sqlite3
import tempfile
import unittest
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from app.config import SOURCE_FILES
from scripts.generate_data import generate_data, to_source_row


class GenerateDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="etl_data_test_")
        cls.data_dir = Path(cls.temporary.name)
        cls.summary = generate_data(cls.data_dir)
        with (cls.data_dir / "sources" / "retail_sales.csv").open(
            encoding="utf-8", newline=""
        ) as stream:
            csv_rows = list(csv.DictReader(stream, delimiter=";"))
        json_rows = json.loads(
            (cls.data_dir / "sources" / "online_orders.json").read_text(
                encoding="utf-8"
            )
        )
        sqlite_path = cls.data_dir / "sources" / "warehouse_sales.db"
        connection = sqlite3.connect(
            sqlite_path.as_uri() + "?mode=ro", uri=True
        )
        connection.row_factory = sqlite3.Row
        try:
            sqlite_rows = [
                dict(row)
                for row in connection.execute(
                    "SELECT * FROM sales ORDER BY row_id"
                )
            ]
        finally:
            connection.close()
        cls.sources = {
            "retail_csv": csv_rows,
            "online_json": json_rows,
            "warehouse_sqlite": sqlite_rows,
        }
        cls.id_fields = {
            "retail_csv": "sale_no",
            "online_json": "order_id",
            "warehouse_sqlite": "operation_id",
        }
        cls.manifest = json.loads(
            (cls.data_dir / "evaluation" / "split_manifest.json").read_text(
                encoding="utf-8"
            )
        )
        with (cls.data_dir / "evaluation" / "labels.csv").open(
            encoding="utf-8", newline=""
        ) as stream:
            cls.labels = list(csv.DictReader(stream))

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_default_counts_include_separate_defects(self):
        self.assertEqual(self.summary["unique_records"], 6000)
        self.assertEqual(sum(map(len, self.sources.values())), 6090)
        for source, rows in self.sources.items():
            with self.subTest(source=source):
                self.assertEqual(len(rows), 2030)
                self.assertEqual(
                    self.manifest["source_summary"][source]["unique_sales"],
                    2000,
                )

    def test_formats_follow_source_contract(self):
        sold_at = datetime(2026, 1, 15, 9, 0, tzinfo=timezone.utc)
        sale = {
            "external_id": "000007",
            "sold_at": sold_at,
            "product": "Бумага А4",
            "quantity": 2,
            "price": 125050,
            "discount": 1000,
        }
        csv_row = to_source_row({**sale, "source": "retail_csv"})
        self.assertEqual(csv_row["sale_no"], "000007")
        self.assertEqual(csv_row["sale_date"], "15.01.2026")
        self.assertEqual(csv_row["unit_price"], "1 250,50")
        self.assertEqual(csv_row["discount"], "10%")

        json_row = to_source_row({**sale, "source": "online_json"})
        self.assertEqual(json_row["order_id"], "000007")
        self.assertEqual(json_row["created_at"], "2026-01-15T09:00:00+00:00")
        self.assertEqual(json_row["product"]["price"], 1250.50)
        self.assertEqual(json_row["discount_rate"], 0.10)

        sqlite_row = to_source_row({**sale, "source": "warehouse_sqlite"})
        self.assertEqual(sqlite_row["operation_id"], "000007")
        self.assertEqual(sqlite_row["date_epoch"], int(sold_at.timestamp()))
        self.assertEqual(sqlite_row["price_kopecks"], 125050)
        self.assertEqual(sqlite_row["discount_bps"], 1000)

    def test_labels_and_split_are_absent_from_source_rows(self):
        forbidden = {"is_anomaly", "anomaly_kind", "split"}
        for source, rows in self.sources.items():
            with self.subTest(source=source):
                for row in rows:
                    self.assertTrue(forbidden.isdisjoint(row))
                    if isinstance(row.get("product"), dict):
                        self.assertTrue(forbidden.isdisjoint(row["product"]))

    def test_source_rows_keep_string_identifiers(self):
        for source, rows in self.sources.items():
            with self.subTest(source=source):
                self.assertEqual(rows[0][self.id_fields[source]], "000001")

    def test_exact_duplicates_and_conflicts_are_distinct(self):
        for source, rows in self.sources.items():
            with self.subTest(source=source):
                groups = defaultdict(list)
                for row in rows:
                    payload = {
                        key: value for key, value in row.items()
                        if key != "row_id"
                    }
                    groups[row[self.id_fields[source]]].append(payload)
                duplicates = [
                    group for key, group in groups.items()
                    if key.isdigit() and len(group) > 1
                ]
                self.assertEqual(len(duplicates), 20)
                for group in duplicates:
                    self.assertEqual(len(group), 2)
                    self.assertEqual(group[0], group[1])
                conflicts = [
                    group for key, group in groups.items()
                    if key.startswith("conflict-")
                ]
                self.assertEqual(len(conflicts), 2)
                for group in conflicts:
                    self.assertEqual(len(group), 2)
                    self.assertNotEqual(group[0], group[1])

    def test_six_invalid_rows_are_present_in_each_source(self):
        for source, rows in self.sources.items():
            with self.subTest(source=source):
                invalid = [
                    row for row in rows
                    if row[self.id_fields[source]] == ""
                    or row[self.id_fields[source]].startswith("error-")
                ]
                self.assertEqual(len(invalid), 6)
                self.assertEqual(
                    sum(row[self.id_fields[source]] == "" for row in invalid),
                    1,
                )
        csv_bad_quantity = next(
            row for row in self.sources["retail_csv"]
            if row["sale_no"] == "error-invalid_quantity"
        )
        self.assertEqual(csv_bad_quantity["qty"], "0")
        json_bad_discount = next(
            row for row in self.sources["online_json"]
            if row["order_id"] == "error-invalid_discount"
        )
        self.assertEqual(json_bad_discount["discount_rate"], 2.0)
        sqlite_bad_date = next(
            row for row in self.sources["warehouse_sqlite"]
            if row["operation_id"] == "error-invalid_date"
        )
        self.assertEqual(sqlite_bad_date["date_epoch"], "bad-date")

    def test_labels_cover_only_unique_sales(self):
        label_keys = {
            (row["source"], row["external_id"]) for row in self.labels
        }
        source_keys = {
            (source, row[self.id_fields[source]])
            for source, rows in self.sources.items()
            for row in rows
            if row[self.id_fields[source]].isdigit()
        }
        self.assertEqual(len(self.labels), 6000)
        self.assertEqual(len(label_keys), 6000)
        self.assertEqual(label_keys, source_keys)
        self.assertEqual(
            Counter(row["anomaly_kind"] for row in self.labels),
            {"normal": 5700, "high_quantity": 100,
             "high_price": 100, "high_discount": 100},
        )

    def test_split_is_disjoint_and_stratified(self):
        assignments = self.manifest["records"]
        keys = [(row["source"], row["external_id"]) for row in assignments]
        self.assertEqual(len(keys), 6000)
        self.assertEqual(len(set(keys)), 6000)
        self.assertEqual(
            Counter(row["split"] for row in assignments),
            {"train": 3600, "validation": 1200, "test": 1200},
        )
        anomalies = {
            (row["source"], row["external_id"])
            for row in self.labels if row["is_anomaly"] == "1"
        }
        self.assertEqual(
            Counter(
                row["split"] for row in assignments
                if (row["source"], row["external_id"]) in anomalies
            ),
            {"train": 180, "validation": 60, "test": 60},
        )

    def test_manifest_hashes_match_files(self):
        for source, filename in SOURCE_FILES.items():
            with self.subTest(source=source):
                digest = hashlib.sha256(
                    (self.data_dir / "sources" / filename).read_bytes()
                ).hexdigest()
                self.assertEqual(
                    self.manifest["source_sha256"][source], digest
                )
        digest = hashlib.sha256(
            (self.data_dir / "evaluation" / "labels.csv").read_bytes()
        ).hexdigest()
        self.assertEqual(self.manifest["labels_sha256"], digest)

    def test_regeneration_is_reproducible_and_preserves_storage(self):
        with tempfile.TemporaryDirectory(
            prefix="etl_repeat_test_"
        ) as directory:
            data_dir = Path(directory)
            storage = data_dir / "storage" / "etl_storage.db"
            storage.parent.mkdir()
            storage.write_bytes(b"existing storage must stay unchanged")
            generate_data(data_dir, records=300, seed=42)
            paths = [
                *(
                    data_dir / "sources" / name
                    for name in SOURCE_FILES.values()
                ),
                data_dir / "evaluation" / "labels.csv",
                data_dir / "evaluation" / "split_manifest.json",
            ]
            original = {path: path.read_bytes() for path in paths}
            generate_data(data_dir, records=300, seed=42)
            self.assertEqual(
                original, {path: path.read_bytes() for path in paths}
            )
            self.assertEqual(
                storage.read_bytes(), b"existing storage must stay unchanged"
            )
            generate_data(data_dir, records=300, seed=43)
            self.assertNotEqual(original[paths[0]], paths[0].read_bytes())

    def test_invalid_size_does_not_create_files(self):
        with tempfile.TemporaryDirectory(
            prefix="etl_invalid_test_"
        ) as directory:
            output = Path(directory) / "uncreated"
            with self.assertRaises(ValueError):
                generate_data(output, records=0)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
