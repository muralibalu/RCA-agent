"""
mcp_server.py — FastMCP server exposing RCA tools over stdio.
Run standalone: python mcp_server.py
The agent spawns this as a subprocess and talks to it via MCP protocol.
"""

import json
import logging
from logging.handlers import RotatingFileHandler
import duckdb
import pandas as pd
from pathlib import Path
from typing import Optional
from fastmcp import FastMCP
from datetime import datetime

LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
logger = logging.getLogger(__name__)
if not logger.handlers:
    logger.setLevel(logging.DEBUG)
    formatter = logging.Formatter("%(asctime)s %(levelname)s [%(name)s:%(lineno)d] %(funcName)s() %(message)s")
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    file_handler = RotatingFileHandler(LOG_DIR / "debug.log", maxBytes=5_000_000, backupCount=5, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    logger.addHandler(file_handler)

# ---------------------------------------------------------------------------
# Database layer
# ---------------------------------------------------------------------------

DB_PATH = Path(__file__).parent.parent / "data" / "rca_database.db"

def get_conn() -> duckdb.DuckDBPyConnection:
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"Database not found at {DB_PATH}. Run setup_database.py first."
        )
    return duckdb.connect(str(DB_PATH), read_only=True)


def _df_to_json(df: pd.DataFrame) -> str:
    return df.to_json(orient="records", date_format="iso")


# ---------------------------------------------------------------------------
# FastMCP app
# ---------------------------------------------------------------------------

app = FastMCP("rca-database-server")


@app.tool()
def search_stores(query: str, city: Optional[str] = None) -> str:
    """
    Search for stores by partial name or code (case-insensitive).
    Use this FIRST when the user mentions a store name — exact matches
    are not required. Returns matching store codes and their city.

    Args:
        query: Partial store name or code (e.g. "STORE_008", "008", "store 8")
        city:  Optional city to narrow results.

    Returns:
        JSON list of {store, city} objects.
    """
    try:
        logger.info("search_stores query=%r city=%r", query, city)
        conn = get_conn()
        # normalise: strip spaces, upper-case
        norm = query.upper().replace(" ", "_").replace("-", "_")

        sql = """
            SELECT DISTINCT store, city
            FROM orders_gold
            WHERE UPPER(REPLACE(REPLACE(store,' ','_'),'-','_'))
                  LIKE '%' || ? || '%'
        """
        params: list = [norm]

        if city:
            sql += " AND LOWER(city) LIKE LOWER(?)"
            params.append(f"%{city}%")

        sql += " ORDER BY store LIMIT 20"
        rows = conn.execute(sql, params).fetchall()

        if not rows:
            logger.debug("search_stores no rows found with first pass, trying digits fallback")
            # Try numeric suffix match  e.g. "TBC8" → try "8" suffix
            digits = "".join(c for c in query if c.isdigit())
            if digits:
                sql2 = """
                    SELECT DISTINCT store, city
                    FROM orders_gold
                    WHERE REGEXP_MATCHES(store, '.*_0*' || ? || '$')
                """
                p2: list = [digits]
                if city:
                    sql2 += " AND LOWER(city) LIKE LOWER(?)"
                    p2.append(f"%{city}%")
                sql2 += " ORDER BY store LIMIT 20"
                rows = conn.execute(sql2, p2).fetchall()

        result = json.dumps([{"store": r[0], "city": r[1]} for r in rows])
        logger.info("search_stores returning %d results for query=%r city=%r", len(rows), query, city)
        return result
    except Exception as e:
        logger.exception("search_stores failed")
        return json.dumps({"error": str(e)})


@app.tool()
def get_city_day_summary(city: str, date: str) -> str:
    """
    City-level summary for a given date. Returns one row per store with
    weighted breach rate, problem hour count, and avg OR2A.
    Use this to answer "How did <city> do on <date>?".

    Args:
        city: City name (case-insensitive, partial match OK).
        date: Date in YYYY-MM-DD format.

    Returns:
        JSON list of per-store rollup rows, sorted by weighted_breach_rate desc.
    """
    try:
        logger.info("get_city_day_summary city=%r date=%r", city, date)
        conn = get_conn()
        sql = """
            SELECT
                store,
                city,
                SUM(total_orders)                                       AS total_orders,
                SUM(breached_count)                                     AS total_breached,
                ROUND(SUM(breached_count) * 1.0 / NULLIF(SUM(total_orders), 0), 4)
                                                                        AS weighted_breach_rate,
                ROUND(
                    SUM(avg_or2a * total_orders) / NULLIF(SUM(total_orders), 0), 2
                )                                                       AS weighted_avg_or2a,
                COUNT(CASE WHEN is_problem_hour = 1 THEN 1 END)        AS problem_hours,
                COUNT(*)                                                AS total_hours
            FROM orders_gold
            WHERE LOWER(city) LIKE LOWER(?)
              AND charge_date = ?
            GROUP BY store, city
            ORDER BY weighted_breach_rate DESC NULLS LAST
        """
        df = conn.execute(sql, [f"%{city}%", date]).fetchdf()
        logger.info("get_city_day_summary returned %d rows for city=%r date=%r", len(df), city, date)
        logger.info(f"get_city_day_summary top rows: {df.head()}")
        logger.info(f"get_city_day_summary DataFrame type: {type(df)}")
        return _df_to_json(df)
    except Exception as e:
        logger.exception("get_city_day_summary failed")
        return json.dumps({"error": str(e)})


@app.tool()
def get_store_rca(store: str, date: str) -> str:
    """
    Full hour-level RCA data for a store on a date.
    Returns ALL hours sorted by hour, with every column needed to run
    the RCA playbook: breach metrics, pileup, demand projection, supply.
    Use this to answer "Why did <store> underperform?" or for store-day analysis.

    Args:
        store: Exact store code (get from search_stores first if unsure).
        date:  Date in YYYY-MM-DD format.

    Returns:
        JSON list of hour rows with RCA columns.
    """
    try:
        conn = get_conn()
        sql = """
            SELECT
                hour,
                slot_name,
                slot_type,
                total_orders,
                breached_count,
                ROUND(breached_rate, 4)          AS breached_rate,
                is_problem_hour,
                ROUND(avg_or2a, 2)               AS avg_or2a,
                pileup_flag,
                pileup_count,
                order_projection,
                -- demand spike flag (pre-computed for convenience)
                CASE WHEN total_orders > order_projection * 1.10
                     THEN 1 ELSE 0 END           AS demand_spike_flag,
                ROUND(total_orders * 1.0 / NULLIF(order_projection, 0), 3)
                                                 AS demand_ratio,
                -- supply: booking
                orginal_size,
                current_size,
                booked_size,
                ROUND(current_capacity_booked, 4) AS current_capacity_booked,
                CASE WHEN current_capacity_booked < 0.90
                     THEN 1 ELSE 0 END           AS booking_gap_flag,
                -- supply: utilization
                completed_count,
                noshow_count,
                incompleted_count,
                ROUND(man_hour, 4)               AS man_hour,
                CASE WHEN man_hour < 0.85
                     THEN 1 ELSE 0 END           AS utilization_gap_flag,
                -- raw minutes for reference
                rider_hours_per_hour,
                booked_hours_per_hour
            FROM orders_gold
            WHERE store = ?
              AND charge_date = ?
            ORDER BY hour
        """
        df = conn.execute(sql, [store, date]).fetchdf()
        logger.info("get_store_rca returned %d rows for store=%r date=%r", len(df), store, date)
        return _df_to_json(df)
    except Exception as e:
        logger.exception("get_store_rca failed")
        return json.dumps({"error": str(e)})


@app.tool()
def get_store_hours(
    store: str,
    date: str,
    hour_start: int,
    hour_end: int,
) -> str:
    """
    Hour-by-hour breakdown for a specific time window within a store-day.
    Use for drill-downs like "Walk me through the morning hours at <store>".

    Common windows:
        Morning   →  hour_start=6,  hour_end=12
        Afternoon →  hour_start=12, hour_end=17
        Evening   →  hour_start=17, hour_end=22
        Night     →  hour_start=22, hour_end=24  (use 23 as max in data)

    Args:
        store:      Exact store code.
        date:       Date in YYYY-MM-DD format.
        hour_start: Inclusive start hour (0–23).
        hour_end:   Exclusive end hour (0–24).

    Returns:
        Same schema as get_store_rca but filtered to the hour window.
    """
    try:
        logger.info("get_store_hours store=%r date=%r hour_start=%s hour_end=%s", store, date, hour_start, hour_end)
        conn = get_conn()
        sql = """
            SELECT
                hour,
                slot_name,
                slot_type,
                total_orders,
                breached_count,
                ROUND(breached_rate, 4)          AS breached_rate,
                is_problem_hour,
                ROUND(avg_or2a, 2)               AS avg_or2a,
                pileup_flag,
                pileup_count,
                order_projection,
                CASE WHEN total_orders > order_projection * 1.10
                     THEN 1 ELSE 0 END           AS demand_spike_flag,
                ROUND(total_orders * 1.0 / NULLIF(order_projection, 0), 3)
                                                 AS demand_ratio,
                orginal_size,
                current_size,
                booked_size,
                ROUND(current_capacity_booked, 4) AS current_capacity_booked,
                CASE WHEN current_capacity_booked < 0.90
                     THEN 1 ELSE 0 END           AS booking_gap_flag,
                completed_count,
                noshow_count,
                incompleted_count,
                ROUND(man_hour, 4)               AS man_hour,
                CASE WHEN man_hour < 0.85
                     THEN 1 ELSE 0 END           AS utilization_gap_flag,
                rider_hours_per_hour,
                booked_hours_per_hour
            FROM orders_gold
            WHERE store = ?
              AND charge_date = ?
              AND hour >= ?
              AND hour < ?
            ORDER BY hour
        """
        df = conn.execute(sql, [store, date, hour_start, hour_end]).fetchdf()
        logger.info("get_store_hours returned %d rows for store=%r date=%r window=%s-%s", len(df), store, date, hour_start, hour_end)
        return _df_to_json(df)
    except Exception as e:
        logger.exception("get_store_hours failed")
        return json.dumps({"error": str(e)})


@app.tool()
def get_stores_for_city(city: str, date: str) -> str:
    """
    List all store codes operating in a city on a given date,
    with a brief performance snapshot per store.

    Args:
        city: City name (case-insensitive, partial match OK).
        date: Date in YYYY-MM-DD format.

    Returns:
        JSON list of {store, problem_hours, total_hours, weighted_breach_rate}.
    """
    try:
        logger.info("get_stores_for_city city=%r date=%r", city, date)
        conn = get_conn()
        sql = """
            SELECT
                store,
                COUNT(*)                                                AS total_hours,
                COUNT(CASE WHEN is_problem_hour = 1 THEN 1 END)        AS problem_hours,
                ROUND(SUM(breached_count)*1.0/NULLIF(SUM(total_orders),0), 4)
                                                                        AS weighted_breach_rate
            FROM orders_gold
            WHERE LOWER(city) LIKE LOWER(?)
              AND charge_date = ?
            GROUP BY store
            ORDER BY weighted_breach_rate DESC NULLS LAST
        """
        df = conn.execute(sql, [f"%{city}%", date]).fetchdf()
        logger.info("get_stores_for_city returned %d rows for city=%r date=%r", len(df), city, date)
        return _df_to_json(df)
    except Exception as e:
        logger.exception("get_stores_for_city failed")
        return json.dumps({"error": str(e)})

# @app.tool()
# def execute_sql(query: str) -> str:
#     """
#     Execute an arbitrary read-only SQL query against orders_gold.
#     Only SELECT statements are permitted.
#     """
#     try:
#         if not query.strip().upper().startswith("SELECT"):
#             return json.dumps({"error": "Only SELECT queries allowed"})
#         conn = get_conn()
#         df = conn.execute(query).fetchdf()
#         return _df_to_json(df)
#     except Exception as e:
#         return json.dumps({"error": str(e)})

# from datetime import datetime


# @app.tool()
# def get_current_date() -> str:
#     """
#     Returns current system date.
#     """

#     return json.dumps({
#         "current_date": datetime.now().strftime("%Y-%m-%d")
#     })
# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app.run()
