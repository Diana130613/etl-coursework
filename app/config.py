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

DEFAULT_RECORDS = 6000
DEFAULT_SEED = 42
