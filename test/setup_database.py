"""
setup_database.py — Load the CSV into a DuckDB file.
Run once before starting the server:
    python setup_database.py
"""

import sys
from pathlib import Path
import duckdb
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
CSV_PATH = DATA_DIR / "quick_commerce_orders_gold_20260422.csv"
DB_PATH  = DATA_DIR / "rca_database.db"


def main():
    if not CSV_PATH.exists():
        print(f"ERROR: CSV not found at {CSV_PATH}")
        sys.exit(1)

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading {CSV_PATH} ...")
    df = pd.read_csv(CSV_PATH)
    print(f"  Rows: {len(df)}, Columns: {len(df.columns)}")

    if DB_PATH.exists():
        DB_PATH.unlink()
        print(f"  Removed existing DB at {DB_PATH}")

    conn = duckdb.connect(str(DB_PATH))
    conn.execute("CREATE TABLE orders_gold AS SELECT * FROM df")
    count = conn.execute("SELECT COUNT(*) FROM orders_gold").fetchone()[0]
    conn.close()

    print(f"  Written {count} rows to {DB_PATH}")
    print("Done. You can now start the server.")


if __name__ == "__main__":
    main()
