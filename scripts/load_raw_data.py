from pathlib import Path
import os
import re
from datetime import datetime, timezone

import pandas as pd
import psycopg2
from psycopg2 import sql
from dotenv import load_dotenv


load_dotenv()

PROJECT_ROOT = Path.cwd().parent
DATA_DIR = PROJECT_ROOT / "data" / "raw"
RAW_SCHEMA = "raw"

# Skip prebuilt engineered files for the first clean raw layer
SKIP_FILES = {"final.csv"}


def clean_name(name: str) -> str:
    name = name.lower()
    name = re.sub(r"[^a-z0-9]+", "_", name)
    name = name.strip("_")
    return name


def make_unique_columns(columns):
    seen = {}
    clean_columns = []

    for col in columns:
        clean_col = clean_name(col)

        if clean_col not in seen:
            seen[clean_col] = 0
            clean_columns.append(clean_col)
        else:
            seen[clean_col] += 1
            clean_columns.append(f"{clean_col}_{seen[clean_col]}")

    return clean_columns


def get_connection():
    return psycopg2.connect(
        host=os.getenv("POSTGRES_HOST"),
        port=os.getenv("POSTGRES_PORT"),
        dbname=os.getenv("POSTGRES_DB"),
        user=os.getenv("POSTGRES_USER"),
        password=os.getenv("POSTGRES_PASSWORD"),
    )


def read_header(csv_path: Path):
    try:
        df_head = pd.read_csv(csv_path, nrows=0)
    except UnicodeDecodeError:
        df_head = pd.read_csv(csv_path, nrows=0, encoding="latin1")

    return list(df_head.columns)


def create_schema_and_log_table(conn):
    with conn.cursor() as cur:
        cur.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(
            sql.Identifier(RAW_SCHEMA)
        ))

        cur.execute(sql.SQL("""
            CREATE TABLE IF NOT EXISTS {}._load_log (
                id SERIAL PRIMARY KEY,
                table_name TEXT NOT NULL,
                source_file TEXT NOT NULL,
                row_count INTEGER NOT NULL,
                column_count INTEGER NOT NULL,
                loaded_at TIMESTAMPTZ NOT NULL
            )
        """).format(sql.Identifier(RAW_SCHEMA)))

    conn.commit()


def create_raw_table(conn, table_name: str, columns: list[str]):
    with conn.cursor() as cur:
        cur.execute(sql.SQL("DROP TABLE IF EXISTS {}.{}").format(
            sql.Identifier(RAW_SCHEMA),
            sql.Identifier(table_name)
        ))

        column_defs = [
            sql.SQL("{} TEXT").format(sql.Identifier(col))
            for col in columns
        ]

        create_query = sql.SQL("CREATE TABLE {}.{} ({})").format(
            sql.Identifier(RAW_SCHEMA),
            sql.Identifier(table_name),
            sql.SQL(", ").join(column_defs)
        )

        cur.execute(create_query)

    conn.commit()


def copy_csv_to_table(conn, csv_path: Path, table_name: str, columns: list[str]):
    copy_query = sql.SQL("""
        COPY {}.{} ({})
        FROM STDIN
        WITH (
            FORMAT CSV,
            HEADER TRUE,
            DELIMITER ',',
            QUOTE '"',
            ESCAPE '"',
            NULL ''
        )
    """).format(
        sql.Identifier(RAW_SCHEMA),
        sql.Identifier(table_name),
        sql.SQL(", ").join(sql.Identifier(col) for col in columns)
    )

    try:
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            with conn.cursor() as cur:
                cur.copy_expert(copy_query, f)
        conn.commit()

    except UnicodeDecodeError:
        conn.rollback()
        with open(csv_path, "r", encoding="latin1", newline="") as f:
            with conn.cursor() as cur:
                cur.copy_expert(copy_query, f)
        conn.commit()


def get_row_count(conn, table_name: str) -> int:
    with conn.cursor() as cur:
        cur.execute(sql.SQL("SELECT COUNT(*) FROM {}.{}").format(
            sql.Identifier(RAW_SCHEMA),
            sql.Identifier(table_name)
        ))
        return cur.fetchone()[0]


def insert_load_log(conn, table_name: str, source_file: str, row_count: int, column_count: int):
    with conn.cursor() as cur:
        cur.execute(sql.SQL("""
            INSERT INTO {}._load_log
            (table_name, source_file, row_count, column_count, loaded_at)
            VALUES (%s, %s, %s, %s, %s)
        """).format(sql.Identifier(RAW_SCHEMA)), (
            table_name,
            source_file,
            row_count,
            column_count,
            datetime.now(timezone.utc),
        ))

    conn.commit()


def main():
    if DATA_DIR is None:
        raise ValueError("DATA_DIR is missing in .env")

    if not DATA_DIR.exists():
        raise FileNotFoundError(f"DATA_DIR does not exist: {DATA_DIR}")

    csv_files = sorted(DATA_DIR.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in: {DATA_DIR}")

    conn = get_connection()
    create_schema_and_log_table(conn)

    try:
        for csv_path in csv_files:
            if csv_path.name in SKIP_FILES:
                print(f"Skipping {csv_path.name} for now")
                continue

            table_name = clean_name(csv_path.stem)

            print(f"\nLoading {csv_path.name} -> {RAW_SCHEMA}.{table_name}")

            original_columns = read_header(csv_path)
            clean_columns = make_unique_columns(original_columns)

            create_raw_table(conn, table_name, clean_columns)
            copy_csv_to_table(conn, csv_path, table_name, clean_columns)

            row_count = get_row_count(conn, table_name)

            insert_load_log(
                conn=conn,
                table_name=table_name,
                source_file=str(csv_path),
                row_count=row_count,
                column_count=len(clean_columns),
            )

            print(f"Done: {row_count} rows, {len(clean_columns)} columns")

            renamed = [
                (old, new)
                for old, new in zip(original_columns, clean_columns)
                if old != new
            ]

            if renamed:
                print("Renamed columns:")
                for old, new in renamed:
                    print(f"  {old} -> {new}")

    finally:
        conn.close()

    print("\nRaw upload finished successfully.")


if __name__ == "__main__":
    main()