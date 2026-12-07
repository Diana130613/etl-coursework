from datetime import timedelta, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
SOURCE_DIR = DATA_DIR / "sources"
STORAGE_PATH = DATA_DIR / "storage" / "etl_storage.db"

SOURCE_FILES = {
    "retail_csv": "retail_sales.csv",
    "online_json": "online_orders.json",
    "warehouse_sqlite": "warehouse_sales.db",
}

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

MOSCOW = timezone(timedelta(hours=3))
DEFAULT_RECORDS = 6000
DEFAULT_SEED = 42
