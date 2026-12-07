-- Выполнять при инициализации, вне транзакции загрузки.
PRAGMA foreign_keys = ON;

BEGIN;

CREATE TABLE IF NOT EXISTS etl_runs (
    id INTEGER PRIMARY KEY,
    started_at TEXT NOT NULL CHECK (
        strftime('%Y-%m-%dT%H:%M:%fZ', started_at, '+0 days')
        IS started_at
    ),
    finished_at TEXT CHECK (
        finished_at IS NULL OR (
            strftime('%Y-%m-%dT%H:%M:%fZ', finished_at, '+0 days')
            IS finished_at
            AND finished_at >= started_at
        )
    ),
    status TEXT NOT NULL DEFAULT 'running'
        CHECK (status IN ('running', 'success', 'failed')),
    read_rows INTEGER CHECK (read_rows >= 0),
    loaded_rows INTEGER NOT NULL DEFAULT 0 CHECK (loaded_rows >= 0),
    rejected_rows INTEGER NOT NULL DEFAULT 0 CHECK (rejected_rows >= 0),
    duplicate_rows INTEGER CHECK (duplicate_rows >= 0),
    model_load_seconds REAL CHECK (
        model_load_seconds BETWEEN 0 AND 1.7976931348623157e308
    ),
    extract_seconds REAL CHECK (
        extract_seconds BETWEEN 0 AND 1.7976931348623157e308
    ),
    transform_seconds REAL CHECK (
        transform_seconds BETWEEN 0 AND 1.7976931348623157e308
    ),
    predict_seconds REAL CHECK (
        predict_seconds BETWEEN 0 AND 1.7976931348623157e308
    ),
    load_seconds REAL CHECK (
        load_seconds BETWEEN 0 AND 1.7976931348623157e308
    ),
    total_seconds REAL CHECK (
        total_seconds BETWEEN 0 AND 1.7976931348623157e308
    ),
    error_message TEXT,
    CHECK (
        (status = 'running' AND finished_at IS NULL
            AND error_message IS NULL
            AND loaded_rows = 0 AND rejected_rows = 0)
        OR
        (status = 'success' AND finished_at IS NOT NULL
            AND error_message IS NULL
            AND read_rows IS NOT NULL AND duplicate_rows IS NOT NULL
            AND read_rows = loaded_rows + rejected_rows + duplicate_rows)
        OR
        (status = 'failed' AND finished_at IS NOT NULL
            AND error_message IS NOT NULL
            AND length(trim(error_message)) > 0
            AND loaded_rows = 0 AND rejected_rows = 0)
    )
) STRICT;

CREATE TABLE IF NOT EXISTS sales (
    id INTEGER PRIMARY KEY,
    source TEXT NOT NULL CHECK (
        source IN ('retail_csv', 'online_json', 'warehouse_sqlite')
    ),
    external_id TEXT NOT NULL CHECK (length(trim(external_id)) > 0),
    sale_date TEXT NOT NULL CHECK (
        length(sale_date) = 10
        AND sale_date GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'
        AND sale_date BETWEEN '0001-01-01' AND '9999-12-31'
        AND date(sale_date, '+0 days') IS sale_date
    ),
    product TEXT NOT NULL CHECK (length(trim(product)) > 0),
    quantity INTEGER NOT NULL CHECK (quantity > 0),
    price INTEGER NOT NULL CHECK (price > 0),
    discount INTEGER NOT NULL CHECK (discount BETWEEN 0 AND 10000),
    total INTEGER NOT NULL CHECK (total >= 0),
    anomaly_score REAL NOT NULL CHECK (
        anomaly_score BETWEEN -1.7976931348623157e308
        AND 1.7976931348623157e308
    ),
    is_anomaly INTEGER NOT NULL CHECK (is_anomaly IN (0, 1)),
    run_id INTEGER NOT NULL REFERENCES etl_runs(id),
    UNIQUE (source, external_id)
) STRICT;

CREATE TABLE IF NOT EXISTS rejected_rows (
    id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES etl_runs(id),
    source TEXT NOT NULL CHECK (
        source IN ('retail_csv', 'online_json', 'warehouse_sqlite')
    ),
    external_id TEXT CHECK (
        external_id IS NULL OR length(trim(external_id)) > 0
    ),
    row_number INTEGER NOT NULL CHECK (row_number > 0),
    error_code TEXT NOT NULL CHECK (
        error_code IN ('invalid_row', 'conflicting_key')
    ),
    reason TEXT NOT NULL CHECK (length(trim(reason)) > 0),
    raw_data TEXT NOT NULL CHECK (length(raw_data) > 0)
) STRICT;

CREATE INDEX IF NOT EXISTS idx_sales_run_id ON sales(run_id);
CREATE INDEX IF NOT EXISTS idx_rejected_rows_run_id
    ON rejected_rows(run_id);

COMMIT;
