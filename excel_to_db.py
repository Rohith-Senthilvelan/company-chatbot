"""
excel_to_db.py
One-time loader: reads data.xlsx → SQLite company.db (table: sales)
Also generates data_dictionary.json for the LLM engine.

Run: python excel_to_db.py
"""

import sqlite3
import json
import time
import re
import sys
from pathlib import Path

import pandas as pd
import numpy as np

# ── Configuration ─────────────────────────────────────────────────────────────
EXCEL_FILE = "data.xlsx"
DB_FILE    = "company.db"
TABLE_NAME = "sales"
DICT_FILE  = "data_dictionary.json"

MEASURE_COLS = [
    "SALES", "TRANSACTION_MARGIN", "COGS",
    "INVOICE_COUNT", "GROSS_MARGIN", "BILLED_QUANTITY",
    "INVENTORY", "BUDGET",
]

EXPECTED_COLS = [
    "FISCAL_YEAR", "QUARTER", "HALF_YEAR", "MONTH_NAME", "PLANT",
    "PROFIT_CENTER", "CUSTOMER_SEGMENT", "CLUSTER", "COUNTRY", "CITY",
    "COMPANY", "SBU", "BUSINESS_UNIT", "BRAND", "PRODUCT_GROUP",
    "PRODUCT_CATEGORY", "PRODUCT", "MATERIAL_TYPE", "GTM", "SUBGTM",
    "PAYMENT_TYPE", "SALES_PERSON", "REGION_NAME", "GROUP_TYPE",
    "BILLING_TYPE", "SALES_ORDER_TYPE", "COUNTRY_BILLING",
    "SALES", "TRANSACTION_MARGIN", "COGS", "INVOICE_COUNT",
    "GROSS_MARGIN", "BILLED_QUANTITY", "INVENTORY", "BUDGET",
]

INDEX_COLS = [
    "FISCAL_YEAR", "QUARTER", "HALF_YEAR", "MONTH_NAME",
    "COUNTRY", "REGION_NAME", "CITY",
    "PRODUCT", "PRODUCT_GROUP", "PRODUCT_CATEGORY",
    "BRAND", "BUSINESS_UNIT", "SBU", "CUSTOMER_SEGMENT",
    "SALES_PERSON", "MATERIAL_TYPE", "GTM",
]

MAX_DISTINCT = 100  # cap on distinct values stored per dimension in the dictionary


# ── Helpers ───────────────────────────────────────────────────────────────────

def clean_numeric(series: pd.Series) -> pd.Series:
    """Strip currency symbols / commas, coerce to float, fill NaN with 0."""
    if series.dtype == object:
        series = (
            series.astype(str)
                  .str.replace(r"[₹$€£,\s]", "", regex=True)
        )
    return pd.to_numeric(series, errors="coerce").fillna(0.0)


def print_sep(char="─", width=62):
    print(char * width)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    t_start = time.time()
    print()
    print_sep("═")
    print("  Company Chatbot — Excel → SQLite Loader")
    print_sep("═")

    # ── Step 1: Verify file exists ────────────────────────────────────────────
    if not Path(EXCEL_FILE).exists():
        print(f"\n  ERROR: '{EXCEL_FILE}' not found.")
        print("  Make sure you run this script from the project folder")
        print("  and that data.xlsx is present.")
        sys.exit(1)

    file_mb = Path(EXCEL_FILE).stat().st_size / 1_048_576
    print(f"\n[1/6] Reading '{EXCEL_FILE}'  ({file_mb:.1f} MB)")
    print("      This may take 30–90 seconds for large files …")

    t1 = time.time()
    # Read everything as strings first — we'll cast types ourselves
    df = pd.read_excel(EXCEL_FILE, engine="openpyxl", dtype=str)
    print(f"      Done  ({time.time() - t1:.1f}s)")
    print(f"      Shape: {len(df):,} rows × {len(df.columns)} columns")

    # ── Step 2: Clean column names ────────────────────────────────────────────
    print("\n[2/6] Normalising column names …")
    df.columns = [str(c).strip().upper().replace(" ", "_") for c in df.columns]

    missing = [c for c in EXPECTED_COLS if c not in df.columns]
    extra   = [c for c in df.columns  if c not in EXPECTED_COLS]

    if missing:
        print(f"      WARNING — expected but not found: {missing}")
    if extra:
        print(f"      INFO    — extra columns (will be kept): {extra}")

    # Reorder to expected layout; append any extras at the end
    ordered = [c for c in EXPECTED_COLS if c in df.columns]
    ordered += [c for c in df.columns if c not in EXPECTED_COLS]
    df = df[ordered]
    print(f"      Columns finalised: {len(df.columns)}")

    # ── Step 3: Cast measure columns to numeric ───────────────────────────────
    print("\n[3/6] Casting measure columns to numeric …")
    for col in MEASURE_COLS:
        if col in df.columns:
            before_nulls = df[col].isna().sum()
            df[col] = clean_numeric(df[col])
            after_zeros  = (df[col] == 0).sum()
            print(f"      {col:<28} → float64"
                  + (f"  ({before_nulls} blanks → 0)" if before_nulls else ""))

    # ── Step 4: Strip whitespace from text/dimension columns ──────────────────
    print("\n[4/6] Stripping whitespace from dimension columns …")
    dim_cols = [c for c in df.columns if c not in MEASURE_COLS]
    for col in dim_cols:
        df[col] = df[col].astype(str).str.strip()
        # Replace literal "nan" strings (from .astype(str) on NaN) with empty
        df[col] = df[col].replace("nan", "")
    print(f"      Cleaned {len(dim_cols)} dimension columns.")

    # ── Step 5: Write to SQLite ───────────────────────────────────────────────
    print(f"\n[5/6] Writing to '{DB_FILE}' …")
    t2 = time.time()

    with sqlite3.connect(DB_FILE) as conn:
        # Enable WAL mode for faster bulk writes
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA cache_size=-65536")   # 64 MB page cache

        # Drop existing table so a re-run is safe
        conn.execute(f"DROP TABLE IF EXISTS {TABLE_NAME}")
        conn.commit()

        # Write in batches of 5 000 rows
        BATCH = 5_000
        total_written = 0
        for start in range(0, len(df), BATCH):
            chunk = df.iloc[start : start + BATCH]
            chunk.to_sql(
                TABLE_NAME, conn,
                if_exists="append" if start > 0 else "replace",
                index=False,
            )
            total_written += len(chunk)
            pct = total_written / len(df) * 100
            print(f"      Written {total_written:>7,} / {len(df):,} rows  ({pct:.0f}%)",
                  end="\r")

        print(f"\n      All {total_written:,} rows written  ({time.time() - t2:.1f}s)")

        # Create indexes
        print("      Creating indexes …")
        for col in INDEX_COLS:
            if col in df.columns:
                conn.execute(
                    f"CREATE INDEX IF NOT EXISTS idx_{col.lower()} "
                    f"ON {TABLE_NAME} ({col})"
                )
                print(f"        idx_{col.lower()}")
        conn.commit()

    print(f"      '{DB_FILE}' ready.")

    # ── Step 6: Build data_dictionary.json ────────────────────────────────────
    print(f"\n[6/6] Building '{DICT_FILE}' …")

    dictionary = {
        "table":     TABLE_NAME,
        "row_count": len(df),
        "columns":   {},
    }

    for col in df.columns:
        if col in MEASURE_COLS:
            dictionary["columns"][col] = {
                "type":  "measure",
                "dtype": "float64",
                "description": "Numeric measure — use SUM / AVG in SQL",
            }
        else:
            raw_vals = df[col].dropna().unique().tolist()
            vals     = sorted([v for v in raw_vals if v != ""])
            count    = len(vals)

            entry = {
                "type":           "dimension",
                "dtype":          "text",
                "distinct_count": count,
            }
            if count <= MAX_DISTINCT:
                entry["values"] = vals
            else:
                entry["values_sample"] = vals[:MAX_DISTINCT]
                entry["note"] = (
                    f"Truncated: showing {MAX_DISTINCT} of {count} distinct values"
                )

            dictionary["columns"][col] = entry

    with open(DICT_FILE, "w", encoding="utf-8") as f:
        json.dump(dictionary, f, indent=2, ensure_ascii=False)
    print(f"      '{DICT_FILE}' saved.")

    # ── Summary ───────────────────────────────────────────────────────────────
    elapsed = time.time() - t_start
    print()
    print_sep("═")
    print(f"  COMPLETE  ({elapsed:.1f}s total)")
    print(f"  Rows loaded  : {len(df):,}")
    print(f"  Database     : {DB_FILE}  ({Path(DB_FILE).stat().st_size / 1_048_576:.1f} MB)")
    print(f"  Dictionary   : {DICT_FILE}")
    print_sep("═")

    # Sample rows
    sample_cols = [
        c for c in
        ["FISCAL_YEAR", "QUARTER", "COUNTRY", "BRAND", "PRODUCT", "SALES", "GROSS_MARGIN"]
        if c in df.columns
    ]
    print("\nSample — first 5 rows:")
    print_sep()
    print(df[sample_cols].head(5).to_string(index=False))
    print()

    # Quick DB verification
    with sqlite3.connect(DB_FILE) as conn:
        db_count = conn.execute(f"SELECT COUNT(*) FROM {TABLE_NAME}").fetchone()[0]
    print(f"DB verification: {db_count:,} rows confirmed in '{TABLE_NAME}'.")
    print()


if __name__ == "__main__":
    main()
