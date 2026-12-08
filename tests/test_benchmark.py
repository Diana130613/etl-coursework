"""Проверки приемочных расчетов и границ замера полного ETL."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.benchmark import check_counts, measure_etl, nearest_rank


class BenchmarkTests(unittest.TestCase):
    def test_p95_uses_rank_19_of_20_and_does_not_interpolate(self):
        values = [1.01, *[.01] * 18, .8]
        self.assertEqual(nearest_rank(values), .8)
        self.assertEqual(nearest_rank([.8, .01, 1.01]), 1.01)
        self.assertGreater(nearest_rank([1.01, 1.02, *[.01] * 18]), 1)

    def test_percentile_boundary_and_single_sample(self):
        self.assertEqual(nearest_rank([1.0]), 1.0)
        self.assertEqual(nearest_rank([.1, .2], 1), .2)

    def test_invalid_samples_cannot_produce_a_passing_result(self):
        for values in ([], [float("nan")], [float("inf")], [-.1]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                nearest_rank(values)
        for percentile in (0, 1.01):
            with self.assertRaises(ValueError):
                nearest_rank([.1], percentile)

    def test_full_timer_covers_return_after_final_report(self):
        report = {"status": "success", "read_rows": 6090,
                  "loaded_rows": 6000, "rejected_rows": 30,
                  "duplicate_rows": 60, "total_seconds": .3}
        with TemporaryDirectory() as directory:
            with patch("scripts.benchmark.run_etl", return_value=report), \
                    patch("scripts.benchmark.perf_counter",
                          side_effect=[10, 10.5]):
                result = measure_etl(Path(directory) / "absent.db", {},
                                     6000, 1, "first")
        self.assertEqual(result["elapsed_seconds"], .5)
        self.assertEqual(result["total_seconds"], .3)

    def test_first_load_rejects_an_existing_database(self):
        with TemporaryDirectory() as directory:
            target = Path(directory) / "existing.db"
            target.touch()
            with self.assertRaises(ValueError):
                measure_etl(target, {}, 6000, 1, "first")

    def test_bad_row_balance_is_not_a_valid_timing_sample(self):
        first = {"status": "success", "read_rows": 6090,
                 "loaded_rows": 6000, "rejected_rows": 30,
                 "duplicate_rows": 60}
        check_counts(first, 6000, "first")
        repeat = {**first, "loaded_rows": 0, "duplicate_rows": 6060}
        check_counts(repeat, 6000, "repeat")
        with self.assertRaises(RuntimeError):
            check_counts(first, 6000, "repeat")
        with self.assertRaises(RuntimeError):
            check_counts({**repeat, "status": "failed"}, 6000, "repeat")


if __name__ == "__main__":
    unittest.main()
