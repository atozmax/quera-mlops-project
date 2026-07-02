from __future__ import annotations

import logging
import os
from datetime import datetime
from pathlib import Path

from airflow.decorators import dag, task

PROJECT_ROOT = Path(__file__).parents[1]
SQL_DIR = PROJECT_ROOT / "sql"

STAGING_SQL_FILES = [
    "00_safe_casting_functions_v0.sql",
    "01_build_staging_tables_v0.sql",
]

FEATURE_SQL_FILES = [
    "02_build_order_target_v0.sql",
    "03_order_time_features_v0.sql",
    "04_customer_features_v0.sql",
    "05_item_features_v0.sql",
    "06_payment_features_v0.sql",
    "07_product_features_v0.sql",
    "08_seller_location_features_v0.sql",
    "09_build_final_features_v0.sql",
]


def _get_engine():
    from dotenv import load_dotenv
    from sqlalchemy import create_engine

    load_dotenv(PROJECT_ROOT / ".env")

    return create_engine(
        f"postgresql+psycopg2://{os.environ['QBC12_DB_USER']}:"
        f"{os.environ['QBC12_DB_PASSWORD']}@{os.environ['QBC12_DB_HOST']}:"
        f"{os.environ['QBC12_DB_PORT']}/{os.environ['QBC12_DB_NAME']}",
        pool_pre_ping=True,
    )


def _run_sql_file(engine, sql_path: Path) -> None:
    sql_content = sql_path.read_text(encoding="utf-8")
    raw_conn = engine.raw_connection()
    try:
        with raw_conn.cursor() as cur:
            cur.execute(sql_content)
        raw_conn.commit()
    except Exception:
        raw_conn.rollback()
        raise
    finally:
        raw_conn.close()


def _run_sql_files(engine, filenames: list[str]) -> None:
    for filename in filenames:
        sql_path = SQL_DIR / filename
        if not sql_path.exists():
            raise FileNotFoundError(f"SQL file not found: {sql_path}")
        logging.info("Executing %s", filename)
        _run_sql_file(engine, sql_path)
        logging.info("Finished %s", filename)


FINAL_FEATURE_SCHEMA = "features"
FINAL_FEATURE_TABLE = "order_late_features_v0"

FORBIDDEN_COLUMNS = [
    "delivery_delay_days",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
    "order_status",
    "order_delivered_carrier_date",
    "review_score",
    "review_comment_title",
    "review_comment_message",
    "review_creation_date",
    "review_answer_timestamp",
]


@dag(
    dag_id="olist_etl",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    tags=["etl", "olist"],
)
def olist_etl():
    @task()
    def load_raw_data():
        """Build staging schema and typed tables from existing raw.* tables."""
        engine = _get_engine()
        _run_sql_files(engine, STAGING_SQL_FILES)
        logging.info("load_raw_data: staging tables built successfully.")

    @task()
    def build_features():
        """Build feature group tables and final ML-ready dataset."""
        engine = _get_engine()
        _run_sql_files(engine, FEATURE_SQL_FILES)
        logging.info(
            "build_features: features.order_late_features_v0 built successfully."
        )

    @task()
    def validate_features():
        """Validate the final feature table: row quality and leakage checks."""
        from sqlalchemy import text

        engine = _get_engine()

        with engine.connect() as conn:
            # --- Row quality check ---
            stats = conn.execute(
                text(f"""
                    SELECT
                        COUNT(*)                                      AS row_count,
                        COUNT(DISTINCT order_id)                      AS unique_order_count,
                        COUNT(*) - COUNT(DISTINCT order_id)           AS duplicate_order_count,
                        COUNT(*) FILTER (WHERE is_late IS NULL)       AS missing_target,
                        COUNT(*) FILTER (WHERE is_late = 1)           AS late_orders,
                        ROUND(
                            COUNT(*) FILTER (WHERE is_late = 1) * 100.0 / NULLIF(COUNT(*), 0),
                            2
                        )                                             AS late_percentage
                    FROM {FINAL_FEATURE_SCHEMA}.{FINAL_FEATURE_TABLE};
                """)
            ).mappings().first()

            logging.info(
                "Final table stats — rows: %d, unique_orders: %d, duplicates: %d, "
                "missing_target: %d, late%%: %s",
                stats["row_count"],
                stats["unique_order_count"],
                stats["duplicate_order_count"],
                stats["missing_target"],
                stats["late_percentage"],
            )

            if stats["duplicate_order_count"] > 0:
                raise ValueError(
                    f"Duplicate orders found in final table: "
                    f"{stats['duplicate_order_count']} duplicates"
                )

            if stats["missing_target"] > 0:
                raise ValueError(
                    f"Missing target (is_late) in final table: "
                    f"{stats['missing_target']} rows"
                )

            # --- Leakage column check ---
            columns_result = conn.execute(
                text(f"""
                    SELECT column_name
                    FROM information_schema.columns
                    WHERE table_schema = '{FINAL_FEATURE_SCHEMA}'
                      AND table_name   = '{FINAL_FEATURE_TABLE}'
                    ORDER BY ordinal_position;
                """)
            ).scalars().all()

            final_columns = list(columns_result)
            logging.info("Final table columns: %s", final_columns)

            found_forbidden = [c for c in FORBIDDEN_COLUMNS if c in final_columns]
            if found_forbidden:
                raise ValueError(
                    f"Leakage-risk columns found in final table: {found_forbidden}"
                )

        logging.info(
            "validate_features: all checks passed for %s.%s",
            FINAL_FEATURE_SCHEMA,
            FINAL_FEATURE_TABLE,
        )

    load_raw_data() >> build_features() >> validate_features()


olist_etl()
