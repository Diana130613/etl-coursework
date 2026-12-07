"""Проверки физической схемы на временной SQLite."""

import sqlite3
import unittest

from app.config import PROJECT_ROOT


SCHEMA = (PROJECT_ROOT / 'app' / 'schema.sql').read_text(encoding='utf-8')
START = '2026-12-07T10:00:00.000Z'
FINISH = '2026-12-07T10:00:01.000Z'
MAX_INTEGER = 2 ** 63 - 1


class SchemaTests(unittest.TestCase):
    def setUp(self):
        self.connection = sqlite3.connect(':memory:', isolation_level=None)
        self.addCleanup(self.connection.close)
        self.connection.executescript(SCHEMA)
        self.run_id = self.connection.execute(
            'INSERT INTO etl_runs (started_at) VALUES (?)', (START,),
        ).lastrowid

    def sale(self, **changes):
        values = {
            'source': 'retail_csv', 'external_id': '000001',
            'sale_date': '2026-01-01', 'product': 'Бумага А4',
            'quantity': 1, 'price': 50000, 'discount': 0, 'total': 50000,
            'anomaly_score': 0.4, 'is_anomaly': 0, 'run_id': self.run_id,
        }
        values.update(changes)
        fields = ', '.join(values)
        marks = ', '.join('?' for _ in values)
        return self.connection.execute(
            f'INSERT INTO sales ({fields}) VALUES ({marks})',
            tuple(values.values()),
        )

    def rejected(self, **changes):
        values = {
            'run_id': self.run_id, 'source': 'retail_csv',
            'external_id': None, 'row_number': 1,
            'error_code': 'invalid_row', 'reason': 'Пустой идентификатор',
            'raw_data': '{"sale_no": ""}',
        }
        values.update(changes)
        fields = ', '.join(values)
        marks = ', '.join('?' for _ in values)
        return self.connection.execute(
            f'INSERT INTO rejected_rows ({fields}) VALUES ({marks})',
            tuple(values.values()),
        )

    def test_initialization_is_repeatable_and_foreign_keys_are_enabled(self):
        self.sale()
        self.connection.executescript(SCHEMA)
        self.assertEqual(self.connection.execute(
            'PRAGMA foreign_keys',
        ).fetchone()[0], 1)
        self.assertEqual(self.connection.execute(
            'SELECT COUNT(*) FROM sales',
        ).fetchone()[0], 1)
        self.assertEqual(self.connection.execute(
            'PRAGMA foreign_key_check',
        ).fetchall(), [])

    def test_sale_key_is_unique_only_within_source(self):
        self.sale()
        with self.assertRaises(sqlite3.IntegrityError):
            self.sale()
        self.sale(source='online_json')
        self.assertEqual(self.connection.execute(
            'SELECT external_id FROM sales ORDER BY id',
        ).fetchall(), [('000001',), ('000001',)])

    def test_sale_constraints_reject_invalid_values(self):
        cases = [
            {'source': 'other'}, {'external_id': ' '}, {'product': ''},
            {'quantity': 0}, {'quantity': 1.5}, {'price': -1},
            {'price': 12.5}, {'discount': -1}, {'discount': 10001},
            {'total': -1}, {'total': 1.5}, {'is_anomaly': 2},
            {'is_anomaly': 0.5}, {'anomaly_score': None},
            {'anomaly_score': float('nan')},
            {'anomaly_score': float('inf')},
            {'anomaly_score': -float('inf')}, {'run_id': 999},
        ]
        for changes in cases:
            with self.subTest(changes=changes):
                with self.assertRaises(sqlite3.IntegrityError):
                    self.sale(**changes)

    def test_sale_date_requires_real_calendar_day(self):
        for value in (
            '2026-02-29', '2026-02-30', '2026-04-31', '2026-13-01',
            '2026-00-01', '2026-01-00', '01.01.2026', '2026-1-01',
            '0000-01-01', 'not-a-date', '2026-01-01T00:00:00',
        ):
            with self.subTest(value=value):
                with self.assertRaises(sqlite3.IntegrityError):
                    self.sale(sale_date=value)
        self.sale(sale_date='2024-02-29')

    def test_full_discount_and_integer_limits_remain_exact(self):
        self.sale(
            quantity=MAX_INTEGER, price=MAX_INTEGER,
            discount=10000, total=0,
        )
        self.assertEqual(self.connection.execute(
            'SELECT quantity, price, total, typeof(price) FROM sales',
        ).fetchone(), (MAX_INTEGER, MAX_INTEGER, 0, 'integer'))
        with self.assertRaises(OverflowError):
            self.sale(external_id='overflow', price=MAX_INTEGER + 1)

    def test_rejection_preserves_missing_key_and_repeated_diagnostics(self):
        self.rejected()
        self.rejected()
        self.assertEqual(self.connection.execute(
            'SELECT external_id, row_number FROM rejected_rows',
        ).fetchall(), [(None, 1), (None, 1)])

    def test_rejection_constraints(self):
        for changes in (
            {'source': 'other'}, {'external_id': ' '}, {'row_number': 0},
            {'row_number': 1.5}, {'error_code': 'other'}, {'reason': ''},
            {'raw_data': ''}, {'run_id': 999},
        ):
            with self.subTest(changes=changes):
                with self.assertRaises(sqlite3.IntegrityError):
                    self.rejected(**changes)

    def test_run_state_checks_do_not_allow_null_to_bypass_balance(self):
        statements = (
            "status = 'success'",
            "status = 'success', finished_at = :finish",
            "status = 'success', finished_at = :finish, read_rows = 1, "
            "duplicate_rows = 0",
            "status = 'failed', finished_at = :finish",
            "status = 'failed', finished_at = :finish, error_message = ''",
            "status = 'failed', finished_at = :finish, "
            "error_message = 'Ошибка', loaded_rows = 1",
            'loaded_rows = 1', 'read_rows = -1', 'duplicate_rows = -1',
            'total_seconds = -1', 'total_seconds = :infinity',
            "finished_at = '2026-12-07T09:00:00.000Z'",
        )
        for changes in statements:
            with self.subTest(changes=changes):
                with self.assertRaises(sqlite3.IntegrityError):
                    self.connection.execute(
                        f'UPDATE etl_runs SET {changes} WHERE id = :id',
                        {'id': self.run_id, 'finish': FINISH,
                         'infinity': float('inf')},
                    )
        self.connection.execute(
            "UPDATE etl_runs SET status = 'success', finished_at = ?, "
            'read_rows = 0, duplicate_rows = 0 WHERE id = ?',
            (FINISH, self.run_id),
        )

    def test_run_timestamps_use_canonical_utc(self):
        for value in ('', '2026-02-30T10:00:00.000Z', START[:-1],
                      '2026-12-07T10:00:00+03:00'):
            with self.subTest(value=value):
                with self.assertRaises(sqlite3.IntegrityError):
                    self.connection.execute(
                        'INSERT INTO etl_runs (started_at) VALUES (?)',
                        (value,),
                    )

    def test_referenced_run_cannot_be_deleted(self):
        self.sale()
        self.rejected()
        with self.assertRaises(sqlite3.IntegrityError):
            self.connection.execute('DELETE FROM etl_runs')

    def test_batch_and_success_report_can_commit_together(self):
        self.connection.execute('BEGIN IMMEDIATE')
        self.sale()
        self.rejected()
        self.connection.execute(
            "UPDATE etl_runs SET status = 'success', finished_at = ?, "
            'read_rows = 3, loaded_rows = 1, rejected_rows = 1, '
            'duplicate_rows = 1 WHERE id = ?',
            (FINISH, self.run_id),
        )
        self.connection.commit()
        self.assertEqual(self.connection.execute(
            'SELECT status, read_rows, loaded_rows, rejected_rows, '
            'duplicate_rows FROM etl_runs',
        ).fetchone(), ('success', 3, 1, 1, 1))

    def test_write_failure_rolls_back_both_tables_and_allows_failure_log(self):
        self.connection.execute('BEGIN IMMEDIATE')
        try:
            self.sale()
            self.rejected()
            self.sale()
        except sqlite3.IntegrityError:
            self.connection.rollback()
        else:
            self.fail('Ожидался конфликт уникального ключа')
        for name in ('sales', 'rejected_rows'):
            self.assertEqual(self.connection.execute(
                f'SELECT COUNT(*) FROM {name}',
            ).fetchone()[0], 0)
        self.connection.execute(
            "UPDATE etl_runs SET status = 'failed', finished_at = ?, "
            'error_message = ? WHERE id = ?',
            (FINISH, 'Ошибка записи', self.run_id),
        )
        self.assertEqual(self.connection.execute(
            'SELECT status, loaded_rows, rejected_rows FROM etl_runs',
        ).fetchone(), ('failed', 0, 0))


if __name__ == '__main__':
    unittest.main()
