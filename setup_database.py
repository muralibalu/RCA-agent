import duckdb
import pandas as pd
import os
from pathlib import Path

def setup_database():
    """Load CSV data into DuckDB database"""
    data_dir = Path(__file__).parent / "data"
    db_path = data_dir / "rca_database.db"
    csv_path = data_dir / "quick_commerce_orders_gold_20260422.csv"

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    # Connect to DuckDB (creates database if it doesn't exist)
    conn = duckdb.connect(str(db_path))

    try:
        # Read CSV with proper data types
        df = pd.read_csv(csv_path)

        # Convert data types to match schema
        df['charge_date'] = pd.to_datetime(df['charge_date']).dt.date
        df['hour_start'] = pd.to_datetime(df['hour_start'])
        df['hour_end'] = pd.to_datetime(df['hour_end'])
        df['slot_start'] = pd.to_datetime(df['slot_start'], format='%H:%M:%S').dt.time
        df['slot_end'] = pd.to_datetime(df['slot_end'], format='%H:%M:%S').dt.time

        # Create table from DataFrame
        conn.register('temp_df', df)
        conn.execute("""
            CREATE OR REPLACE TABLE orders_gold AS
            SELECT * FROM temp_df
        """)

        # Create indexes for better query performance
        conn.execute("CREATE INDEX idx_store_date ON orders_gold(store, charge_date)")
        conn.execute("CREATE INDEX idx_city_date ON orders_gold(city, charge_date)")
        conn.execute("CREATE INDEX idx_hour ON orders_gold(hour)")

        print(f"Database setup complete. Loaded {len(df)} rows into orders_gold table.")
        print(f"Database saved to: {db_path}")

        # Verify data
        result = conn.execute("SELECT COUNT(*) as total_rows, COUNT(DISTINCT store) as stores, COUNT(DISTINCT city) as cities FROM orders_gold").fetchone()
        print(f"Verification: {result[0]} rows, {result[1]} stores, {result[2]} cities")

    except Exception as e:
        print(f"Error setting up database: {e}")
        raise
    finally:
        conn.close()

if __name__ == "__main__":
    setup_database()