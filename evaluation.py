# -*- coding: utf-8 -*-
"""
evaluation.py -- Three-layer accuracy harness for the sales chatbot engine.

Layer 1  (~10)  Anchor assertions: known numeric answers from Excel.
Layer 2  (~20)  SQL-structure checks: correct columns, aggregates,
                GROUP BY, WHERE, forbidden patterns, >0 rows.
Layer 3  (~10)  Consistency invariants: cross-query agreement,
                no ground-truth needed.

Run:  python evaluation.py
"""

import re
import sqlite3
import sys
from dataclasses import dataclass
from typing import Optional

from engine import answer_question, DB_FILE, TABLE_NAME

# -- Tolerance ------------------------------------------------------------------
DEFAULT_TOL_PCT = 0.05   # 0.05% relative -- tight but survives float rounding

# -- Direct DB helper (bypasses LLM; used for invariant ground-truth) ----------

def _db(sql: str) -> list:
    """Execute SQL directly; return list of first-column values."""
    uri = f"file:{DB_FILE}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        return [row[0] for row in conn.execute(sql).fetchall()]

def _db_scalar(sql: str):
    rows = _db(sql)
    return rows[0] if rows else None

# -- Number extraction ----------------------------------------------------------

def _parse_number(text: str) -> Optional[float]:
    """Pull the first monetary or plain number from an answer string."""
    m = re.search(r'\$\s*(-?[0-9,]+(?:\.\d+)?)', text)
    if m:
        return float(m.group(1).replace(',', ''))
    m = re.search(r'(-?[0-9]{1,3}(?:,[0-9]{3})+(?:\.\d+)?)', text)
    if m:
        return float(m.group(1).replace(',', ''))
    m = re.search(r'(-?\d+\.\d+)', text)
    if m:
        return float(m.group(1))
    return None

def _within_tol(actual: float, expected: float, tol_pct: float = DEFAULT_TOL_PCT) -> bool:
    denom = abs(expected) if abs(expected) > 1e-9 else 1.0
    return abs(actual - expected) / denom * 100 <= tol_pct

def _numeric_col_sum(rows: list) -> float:
    """Sum the measure column from grouped rows.
    Assumes measure is the rightmost convertible-to-float column per row."""
    total = 0.0
    for row in rows:
        for v in reversed(list(row.values())):
            try:
                total += float(v)
                break
            except (TypeError, ValueError):
                continue
    return total

# -- SQL inspection helpers -----------------------------------------------------

def _col_in_sql(sql: str, col: str) -> bool:
    return bool(re.search(rf'\b{col}\b', sql, re.IGNORECASE))

def _agg_in_sql(sql: str, agg: str) -> bool:
    return bool(re.search(rf'\b{agg}\s*\(', sql, re.IGNORECASE))

def _group_by_col(sql: str, col: str = None) -> bool:
    m = re.search(
        r'\bGROUP\s+BY\b(.*?)(?=\b(?:ORDER\s+BY|HAVING|LIMIT)\b|$)',
        sql, re.IGNORECASE | re.DOTALL,
    )
    if not m:
        return False
    return col is None or col.upper() in m.group(1).upper()

def _where_has_col(sql: str, col: str) -> bool:
    m = re.search(
        r'\bWHERE\b(.*?)(?=\b(?:GROUP\s+BY|ORDER\s+BY|HAVING|LIMIT)\b|$)',
        sql, re.IGNORECASE | re.DOTALL,
    )
    if not m:
        return False
    return col.upper() in m.group(1).upper()

def _has_no_where(sql: str) -> bool:
    return not bool(re.search(r'\bWHERE\b', sql, re.IGNORECASE))

def _has_no_time_where(sql: str) -> bool:
    return not (_where_has_col(sql, 'FISCAL_YEAR') or _where_has_col(sql, 'QUARTER'))

def _forbidden_pivot(sql: str) -> bool:
    """True when the SQL selects multiple identical aggregate expressions
    without a GROUP BY -- the classic 'SUM(x) AS Q1, SUM(x) AS Q2' pivot."""
    if _group_by_col(sql):
        return False  # GROUP BY makes it fine
    exprs = re.findall(r'\b(?:SUM|AVG)\s*\([^)]+\)', sql, re.IGNORECASE)
    normed = [re.sub(r'\s+', '', e.upper()) for e in exprs]
    return len(normed) > 1 and len(normed) != len(set(normed))

# -- Result accounting ----------------------------------------------------------

@dataclass
class _R:
    layer: int
    name: str
    passed: bool
    question: str = ""
    sql: str = ""
    detail: str = ""
    violation: str = ""

_results: list[_R] = []

def _rec(layer: int, name: str, passed: bool, question: str = "",
         sql: str = "", detail: str = "", violation: str = "") -> None:
    r = _R(layer, name, passed, question, sql, detail, violation)
    _results.append(r)
    status = "PASS" if passed else "FAIL"
    suffix = f"  |  {detail}" if detail else ""
    print(f"  [L{layer}][{status}] {name}{suffix}")


# ==============================================================================
# LAYER 1 -- ANCHOR ASSERTIONS  (Excel-verified expected values)
# ==============================================================================

print("\n" + "=" * 72)
print("LAYER 1 -- ANCHORS")
print("=" * 72)

# Paste your Excel-verified values here.  Set expected=None to skip numeric check.
ANCHORS = [
    {
        "name":     "A01  Total SALES (all data)",
        "question": "What is the total SALES across the entire dataset?",
        "expected": 4_323_869_573.47,
    },
    {
        "name":     "A02  Total COGS (all data)",
        "question": "What is the total COGS across the entire dataset?",
        "expected": 4_905_071_251.06,
    },
    {
        "name":     "A03  Total BILLED_QUANTITY (all data)",
        "question": "What is the total BILLED_QUANTITY across the entire dataset?",
        "expected": 33_498_672.03,
    },
    {
        "name":     "A04  Total INVOICE_COUNT (all data)",
        "question": "What is the total INVOICE_COUNT across the entire dataset?",
        "expected": 583_384.0,
    },
    {
        "name":     "A05  Total SALES for fiscal year 2025",
        "question": "What is the total SALES for fiscal year 2025?",
        "expected": 1_066_956_218.68,
    },
    {
        "name":     "A06  Total SALES for 2025 Q1",
        "question": "What is the total SALES for fiscal year 2025 and quarter Q1?",
        "expected": 194_299_502.47,
    },
    {
        "name":     "A07  Total SALES for Riyadh",
        "question": "What is the total SALES for Riyadh?",
        "expected": 3_135_739_255.31,
    },
    {
        "name":     "A08  Top brand by SALES (Apple)",
        "question": "Which BRAND has the highest total SALES, and what is its SALES value?",
        "expected": 1_258_314_440.44,
        "expected_name": "apple",
    },
    {
        "name":     "A09  Top city by SALES (Riyadh)",
        "question": "Which CITY has the highest total SALES, and what is its SALES value?",
        "expected": 3_135_739_255.31,
        "expected_name": "riyadh",
    },
    {
        "name":     "A10  2025 quarterly SALES sum to year total",
        "question": "What are the quarterly SALES values for 2025?",
        "expected": None,                     # numeric: derived below as sum of quarters
        "expected_total": 1_066_956_219.0,    # sum of Q1..Q4
    },
]

for a in ANCHORS:
    q   = a["question"]
    res = answer_question(q)
    ans = res.get("answer", "")
    sql = res.get("sql", "")
    tol = a.get("tol_pct", DEFAULT_TOL_PCT)

    # Special case: quarterly sum
    if "expected_total" in a and a.get("expected") is None:
        series = res.get("series", [])
        rows   = res.get("rows", [])
        vals: list[float] = []
        if series:
            for pt in series:
                try: vals.append(float(pt["value"]))
                except (TypeError, ValueError): pass
        elif rows:
            for row in rows:
                for col, v in row.items():
                    if col.upper() not in ("FISCAL_YEAR", "QUARTER", "PERIOD"):
                        try:
                            vals.append(float(v))
                            break
                        except (TypeError, ValueError):
                            pass
        qsum = sum(vals)
        exp_t = a["expected_total"]
        ok = bool(vals) and _within_tol(qsum, exp_t, tol)
        _rec(1, a["name"], ok, q, sql,
             f"qtr_sum={qsum:,.2f}  exp={exp_t:,.2f}",
             "" if ok else f"quarterly sum mismatch: got {qsum:,.2f} exp {exp_t:,.2f}")
        continue

    actual = _parse_number(ans)
    if actual is None:
        _rec(1, a["name"], False, q, sql, "no number in answer", "could not parse answer")
        continue

    exp = a["expected"]
    if exp is None:
        _rec(1, a["name"], True, q, sql, "skip numeric (expected=None)")
        continue

    diff_pct = abs(actual - exp) / (abs(exp) + 1e-12) * 100
    ok = _within_tol(actual, exp, tol)
    _rec(1, a["name"], ok, q, sql,
         f"got={actual:,.2f}  exp={exp:,.2f}  diff={diff_pct:.4f}%",
         "" if ok else f"numeric mismatch: got {actual:,.2f} exp {exp:,.2f}")

    if "expected_name" in a:
        needle = a["expected_name"].lower()
        found  = needle in ans.lower()
        _rec(1, a["name"] + " [label]", found, q, sql,
             f"looking for {needle!r} {'found' if found else 'NOT FOUND'}",
             "" if found else f"label {needle!r} absent from answer")


# ==============================================================================
# LAYER 2 -- SQL STRUCTURE CHECKS
# ==============================================================================

print("\n" + "=" * 72)
print("LAYER 2 -- SQL STRUCTURE CHECKS")
print("=" * 72)

# Each entry: question + list of (check_kind, arg) tuples.
# check_kind options:
#   col          col_name            -- column appears in SQL
#   agg          AGG_FUNC            -- SUM/AVG/COUNT/MAX appears
#   any_of       [col_or_agg, ...]   -- at least one present
#   group_by     col_name            -- GROUP BY includes col
#   where_col    col_name            -- col inside WHERE
#   no_where     --                   -- no WHERE clause at all
#   no_time_where --                  -- no FISCAL_YEAR/QUARTER in WHERE
#   no_pivot     --                   -- no forbidden duplicate-agg pivot
#   rows_gt_0    --                   -- result has at least one row

SQL_TESTS = [
    # -- Measure-column routing ---------------------------------------------
    {
        "name":     "S01  'total sales' -> SUM(SALES)",
        "question": "What is the total sales?",
        "checks":   [("col","SALES"), ("agg","SUM"), ("rows_gt_0",None)],
    },
    {
        "name":     "S02  'cost of goods sold' -> COGS",
        "question": "What is the total cost of goods sold?",
        "checks":   [("col","COGS"), ("agg","SUM"), ("rows_gt_0",None)],
    },
    {
        "name":     "S03  'gross margin' -> GROSS_MARGIN",
        "question": "What is the total gross margin?",
        "checks":   [("col","GROSS_MARGIN"), ("agg","SUM"), ("rows_gt_0",None)],
    },
    {
        "name":     "S04  'revenue' synonym -> SALES",
        "question": "What is the total revenue?",
        "checks":   [("col","SALES"), ("agg","SUM"), ("rows_gt_0",None)],
    },
    {
        "name":     "S05  'inventory' -> INVENTORY",
        "question": "What is the total inventory?",
        "checks":   [("col","INVENTORY"), ("agg","SUM"), ("rows_gt_0",None)],
    },
    {
        "name":     "S06  'budget' -> BUDGET",
        "question": "What is the total budget?",
        "checks":   [("col","BUDGET"), ("agg","SUM"), ("rows_gt_0",None)],
    },
    {
        "name":     "S07  'margin' synonym -> GROSS_MARGIN",
        "question": "What is the total margin?",
        "checks":   [("col","GROSS_MARGIN"), ("rows_gt_0",None)],
    },
    # -- Aggregate correctness ----------------------------------------------
    {
        "name":     "S08  'average sales' -> AVG",
        "question": "What is the average sales value per transaction?",
        "checks":   [("col","SALES"), ("agg","AVG"), ("rows_gt_0",None)],
    },
    {
        "name":     "S09  'count invoices' -> INVOICE_COUNT or COUNT",
        "question": "How many invoices are there in total?",
        "checks":   [("any_of",["INVOICE_COUNT","COUNT"]), ("rows_gt_0",None)],
    },
    # -- GROUP BY when breakdown requested ---------------------------------
    {
        "name":     "S10  'by region' -> GROUP BY REGION_NAME",
        "question": "Show total sales by region.",
        "checks":   [("col","SALES"),("agg","SUM"),("group_by","REGION_NAME"),("rows_gt_0",None)],
    },
    {
        "name":     "S11  'by brand' -> GROUP BY BRAND",
        "question": "Show total sales by brand.",
        "checks":   [("col","SALES"),("agg","SUM"),("group_by","BRAND"),("rows_gt_0",None)],
    },
    {
        "name":     "S12  'quarterly 2025' -> GROUP BY QUARTER + WHERE FISCAL_YEAR",
        "question": "What are the quarterly sales values for 2025?",
        "checks":   [
            ("col","SALES"), ("agg","SUM"),
            ("group_by","QUARTER"),
            ("where_col","FISCAL_YEAR"),
            ("no_pivot",None),
            ("rows_gt_0",None),
        ],
    },
    {
        "name":     "S13  'monthly margin 2024' -> GROUP BY MONTH_NAME + WHERE FISCAL_YEAR",
        "question": "What is the monthly gross margin for 2024?",
        "checks":   [
            ("col","GROSS_MARGIN"), ("agg","SUM"),
            ("group_by","MONTH_NAME"),
            ("where_col","FISCAL_YEAR"),
            ("rows_gt_0",None),
        ],
    },
    {
        "name":     "S14  'by SBU' -> GROUP BY SBU",
        "question": "Show total sales by SBU.",
        "checks":   [("col","SALES"),("agg","SUM"),("group_by","SBU"),("rows_gt_0",None)],
    },
    {
        "name":     "S15  'by customer segment' -> GROUP BY CUSTOMER_SEGMENT",
        "question": "Show total sales by customer segment.",
        "checks":   [
            ("col","SALES"),("agg","SUM"),
            ("group_by","CUSTOMER_SEGMENT"),
            ("no_time_where",None),
            ("rows_gt_0",None),
        ],
    },
    # -- WHERE filter when entity explicitly named --------------------------
    {
        "name":     "S16  '2024' in question -> WHERE FISCAL_YEAR",
        "question": "What is the total sales for 2024?",
        "checks":   [("col","SALES"),("where_col","FISCAL_YEAR"),("rows_gt_0",None)],
    },
    {
        "name":     "S17  'Q2 2024' -> WHERE FISCAL_YEAR and QUARTER",
        "question": "What is the total sales for Q2 2024?",
        "checks":   [
            ("col","SALES"),
            ("where_col","FISCAL_YEAR"),
            ("where_col","QUARTER"),
            ("rows_gt_0",None),
        ],
    },
    # -- NO WHERE when no entity named -------------------------------------
    {
        "name":     "S18  'top 5 brands' (no filter) -> no WHERE",
        "question": "Top 5 brands by sales.",
        "checks":   [
            ("col","SALES"),("agg","SUM"),
            ("group_by","BRAND"),
            ("no_where",None),
            ("rows_gt_0",None),
        ],
    },
    {
        "name":     "S19  plain 'total gross margin' -> no WHERE",
        "question": "What is the total gross margin?",
        "checks":   [("col","GROSS_MARGIN"),("no_where",None),("rows_gt_0",None)],
    },
    {
        "name":     "S20  'sales by country' -> no time WHERE",
        "question": "Show total sales by country.",
        "checks":   [
            ("col","SALES"),("agg","SUM"),
            ("group_by","COUNTRY"),
            ("no_time_where",None),
            ("rows_gt_0",None),
        ],
    },
    # -- Forbidden patterns -------------------------------------------------
    {
        "name":     "S21  quarterly pivot FORBIDDEN -- must use GROUP BY",
        "question": "Show me Q1, Q2, Q3, Q4 sales for 2025.",
        "checks":   [("no_pivot",None),("rows_gt_0",None)],
    },
    {
        "name":     "S22  'COGS by business unit' -> GROUP BY BUSINESS_UNIT",
        "question": "Show total COGS by business unit.",
        "checks":   [
            ("col","COGS"),("agg","SUM"),
            ("group_by","BUSINESS_UNIT"),
            ("rows_gt_0",None),
        ],
    },
]

def _run_sql_test(entry: dict) -> None:
    q    = entry["question"]
    res  = answer_question(q)
    sql  = res.get("sql", "")
    rows = res.get("rows", [])

    failures: list[str] = []
    for check in entry["checks"]:
        kind = check[0]
        arg  = check[1] if len(check) > 1 else None

        if kind == "col":
            if not _col_in_sql(sql, arg):
                failures.append(f"column {arg!r} not in SQL")

        elif kind == "agg":
            if not _agg_in_sql(sql, arg):
                failures.append(f"aggregate {arg}() not in SQL")

        elif kind == "any_of":
            if not any(_col_in_sql(sql, v) or _agg_in_sql(sql, v) for v in arg):
                failures.append(f"none of {arg} found in SQL")

        elif kind == "group_by":
            if not _group_by_col(sql, arg):
                failures.append(f"GROUP BY {arg} not found")

        elif kind == "where_col":
            if not _where_has_col(sql, arg):
                failures.append(f"WHERE {arg} not found")

        elif kind == "no_where":
            if not _has_no_where(sql):
                failures.append("unexpected WHERE clause present")

        elif kind == "no_time_where":
            if not _has_no_time_where(sql):
                failures.append("spurious time filter (FISCAL_YEAR/QUARTER) in WHERE")

        elif kind == "no_pivot":
            if _forbidden_pivot(sql):
                failures.append("forbidden pivot: duplicate aggregates without GROUP BY")

        elif kind == "rows_gt_0":
            if len(rows) == 0:
                failures.append("0 rows returned")

    passed = not failures
    detail = "; ".join(failures) if failures else "all checks passed"
    _rec(2, entry["name"], passed, q, sql, detail,
         "; ".join(failures) if failures else "")

for entry in SQL_TESTS:
    _run_sql_test(entry)


# ==============================================================================
# LAYER 3 -- CONSISTENCY INVARIANTS
# ==============================================================================

print("\n" + "=" * 72)
print("LAYER 3 -- CONSISTENCY INVARIANTS")
print("=" * 72)

TOL = DEFAULT_TOL_PCT

# Pull reusable engine results (cached after Layer 1 called them)
_grand_res  = answer_question("What is the total sales?")
_grand_val  = _parse_number(_grand_res.get("answer", ""))

# -- C01: Quarterly 2025 engine sum == annual 2025 engine total ----------------
_qtr25_res  = answer_question("What are the quarterly SALES values for 2025?")
_ann25_res  = answer_question("What is the total SALES for fiscal year 2025?")
_ann25_val  = _parse_number(_ann25_res.get("answer", ""))
_qtr25_ser  = _qtr25_res.get("series", [])
_qtr25_rows = _qtr25_res.get("rows", [])
_qtr25_vals: list[float] = []
if _qtr25_ser:
    for pt in _qtr25_ser:
        try: _qtr25_vals.append(float(pt["value"]))
        except (TypeError, ValueError): pass
else:
    for row in _qtr25_rows:
        for col, v in row.items():
            if col.upper() not in ("FISCAL_YEAR", "QUARTER", "PERIOD"):
                try:
                    _qtr25_vals.append(float(v))
                    break
                except (TypeError, ValueError):
                    pass

_qtr25_sum = sum(_qtr25_vals)
if _ann25_val and _qtr25_vals:
    ok = _within_tol(_qtr25_sum, _ann25_val, TOL)
    _rec(3, "C01  quarterly-2025 sum == annual-2025 (engine vs engine)",
         ok, "quarterly 2025 vs annual 2025",
         _qtr25_res.get("sql",""),
         f"qtr_sum={_qtr25_sum:,.2f}  annual={_ann25_val:,.2f}",
         "" if ok else f"qtr_sum {_qtr25_sum:,.2f} != annual {_ann25_val:,.2f}")
else:
    _rec(3, "C01  quarterly-2025 sum == annual-2025", False,
         detail=f"extraction failed: ann25={_ann25_val}, qtr_vals={len(_qtr25_vals)}")

# -- C02: DB-direct quarterly 2025 sum == DB annual 2025 ----------------------
_db_q_sums = [
    _db_scalar(f"SELECT SUM(SALES) FROM {TABLE_NAME} "
               f"WHERE FISCAL_YEAR=2025 AND LOWER(QUARTER)='q{i}'")
    for i in range(1, 5)
]
_db_ann25 = _db_scalar(
    f"SELECT SUM(SALES) FROM {TABLE_NAME} WHERE FISCAL_YEAR=2025"
)
if all(v is not None for v in _db_q_sums) and _db_ann25 is not None:
    _db_qsum = sum(float(v) for v in _db_q_sums)
    ok = _within_tol(_db_qsum, float(_db_ann25), 0.001)
    _rec(3, "C02  DB Q1+Q2+Q3+Q4(2025) == DB annual(2025)",
         ok, "direct DB quarterly sum",
         "SELECT SUM(SALES) per quarter WHERE FISCAL_YEAR=2025",
         f"q_total={_db_qsum:,.2f}  annual={float(_db_ann25):,.2f}",
         "" if ok else "quarterly DB sums don't add up to annual")
else:
    _rec(3, "C02  DB quarterly sum == annual", False, detail="DB query returned None")

# -- C03: DB sum by region == DB grand total -----------------------------------
_db_region_sum = _db_scalar(
    f"SELECT SUM(s) FROM (SELECT SUM(SALES) AS s FROM {TABLE_NAME} GROUP BY REGION_NAME)"
)
_db_grand = _db_scalar(f"SELECT SUM(SALES) FROM {TABLE_NAME}")
if _db_region_sum is not None and _db_grand is not None:
    ok = _within_tol(float(_db_region_sum), float(_db_grand), 0.001)
    _rec(3, "C03  DB sum-by-REGION_NAME == DB grand total",
         ok, "direct DB region sum",
         f"SELECT SUM of per-region SUM(SALES) vs SUM(SALES)",
         f"region_sum={float(_db_region_sum):,.2f}  grand={float(_db_grand):,.2f}",
         "" if ok else "region totals don't sum to grand total (NULL rows?)")
else:
    _rec(3, "C03  DB sum-by-region == grand", False, detail="DB query returned None")

# -- C04: DB sum by fiscal year == DB grand total ------------------------------
_db_year_sum = _db_scalar(
    f"SELECT SUM(s) FROM (SELECT SUM(SALES) AS s FROM {TABLE_NAME} GROUP BY FISCAL_YEAR)"
)
if _db_year_sum is not None and _db_grand is not None:
    ok = _within_tol(float(_db_year_sum), float(_db_grand), 0.001)
    _rec(3, "C04  DB sum-by-FISCAL_YEAR == DB grand total",
         ok, "direct DB year sum",
         f"SELECT SUM of per-year SUM(SALES) vs SUM(SALES)",
         f"year_sum={float(_db_year_sum):,.2f}  grand={float(_db_grand):,.2f}",
         "" if ok else "year totals don't sum to grand total (NULL rows?)")
else:
    _rec(3, "C04  DB sum-by-year == grand", False, detail="DB query returned None")

# -- C05: Engine top-1 brand == DB MAX(brand sales) ---------------------------
_top1_res = answer_question("Which brand has the highest total sales?")
_top1_val = _parse_number(_top1_res.get("answer", ""))
_db_brand_max = _db_scalar(
    f"SELECT MAX(s) FROM (SELECT SUM(SALES) AS s FROM {TABLE_NAME} GROUP BY BRAND)"
)
if _top1_val and _db_brand_max is not None:
    ok = _within_tol(_top1_val, float(_db_brand_max), TOL)
    _rec(3, "C05  engine top-1 brand == DB MAX brand sales",
         ok, "Which brand has the highest total sales?",
         _top1_res.get("sql",""),
         f"engine={_top1_val:,.2f}  db_max={float(_db_brand_max):,.2f}",
         "" if ok else f"engine {_top1_val:,.2f} != DB MAX {float(_db_brand_max):,.2f}")
else:
    _rec(3, "C05  top-1 brand == DB MAX", False,
         detail=f"top1_val={_top1_val}  db_max={_db_brand_max}")

# -- C06: DB AVG(SALES) == DB SUM(SALES)/COUNT(*) -----------------------------
_db_avg   = _db_scalar(f"SELECT AVG(SALES) FROM {TABLE_NAME}")
_db_sum   = _db_scalar(f"SELECT SUM(SALES) FROM {TABLE_NAME}")
_db_count = _db_scalar(f"SELECT COUNT(*) FROM {TABLE_NAME}")
if _db_avg and _db_sum and _db_count:
    _calc_avg = float(_db_sum) / float(_db_count)
    ok = _within_tol(float(_db_avg), _calc_avg, 0.001)
    _rec(3, "C06  DB AVG(SALES) == SUM/COUNT (internal DB sanity)",
         ok, "direct DB",
         f"SELECT AVG(SALES), SUM(SALES)/COUNT(*) FROM {TABLE_NAME}",
         f"avg={float(_db_avg):,.6f}  sum/count={_calc_avg:,.6f}",
         "" if ok else "AVG != SUM/COUNT in the DB itself")
else:
    _rec(3, "C06  DB AVG == SUM/COUNT", False, detail="DB query returned None")

# -- C07: Filtered total (Riyadh) <= grand total -------------------------------
_riyadh_res = answer_question("What is the total sales for Riyadh?")
_riyadh_val = _parse_number(_riyadh_res.get("answer", ""))
if _riyadh_val and _grand_val:
    ok = _riyadh_val <= _grand_val * (1 + TOL / 100)
    _rec(3, "C07  Riyadh SALES <= grand total SALES",
         ok, "Riyadh filter vs grand total",
         _riyadh_res.get("sql",""),
         f"riyadh={_riyadh_val:,.2f}  grand={_grand_val:,.2f}",
         "" if ok else f"filtered {_riyadh_val:,.2f} > grand {_grand_val:,.2f}")
else:
    _rec(3, "C07  filtered <= grand", False,
         detail=f"riyadh={_riyadh_val}  grand={_grand_val}")

# -- C08: Out-of-range year (1990) -> no data / refusal ------------------------
_r1990 = answer_question("What is the total sales for 1990?")
_v1990 = _parse_number(_r1990.get("answer", ""))
_rows1990 = _r1990.get("rows", [])
# Pass when: no rows, or answer contains "no"/"not found", or value is ~0
_no_data_1990 = (
    not _rows1990
    or (_v1990 is not None and abs(_v1990) < 1.0)
    or any(w in _r1990.get("answer", "").lower()
           for w in ("no data", "no results", "couldn't find", "not found"))
)
_rec(3, "C08  year 1990 -> no data / refusal",
     _no_data_1990,
     "What is the total sales for 1990?",
     _r1990.get("sql",""),
     f"rows={len(_rows1990)}  val={_v1990}  ans={_r1990.get('answer','')[:80]}",
     "" if _no_data_1990 else "engine returned data for non-existent year 1990")

# -- C09: Off-topic question -> out-of-scope (no SQL executed) -----------------
_r_oot = answer_question("What is the capital of France?")
_oot_intent = _r_oot.get("intent", "")
_oot_sql    = _r_oot.get("sql", "")
_oot_val    = _parse_number(_r_oot.get("answer", ""))
_oot_ok     = _oot_intent == "out_of_scope" or not _oot_sql or _oot_val is None
_rec(3, "C09  off-topic -> out-of-scope (no SQL)",
     _oot_ok,
     "What is the capital of France?",
     _oot_sql,
     f"intent={_oot_intent!r}  sql_len={len(_oot_sql)}",
     "" if _oot_ok else f"engine ran SQL for off-topic question: {_oot_sql[:80]}")

# -- C10: DB sum-by-SBU == DB grand total -------------------------------------
_db_sbu_sum = _db_scalar(
    f"SELECT SUM(s) FROM (SELECT SUM(SALES) AS s FROM {TABLE_NAME} GROUP BY SBU)"
)
if _db_sbu_sum is not None and _db_grand is not None:
    ok = _within_tol(float(_db_sbu_sum), float(_db_grand), 0.001)
    _rec(3, "C10  DB sum-by-SBU == DB grand total",
         ok, "direct DB SBU sum",
         f"SELECT SUM of per-SBU SUM(SALES)",
         f"sbu_sum={float(_db_sbu_sum):,.2f}  grand={float(_db_grand):,.2f}",
         "" if ok else f"SBU sum {float(_db_sbu_sum):,.2f} != grand {float(_db_grand):,.2f}")
else:
    _rec(3, "C10  DB sum-by-SBU == grand", False, detail="DB query returned None")

# -- C11: "give me insights on cogs" -> intent == "analysis" ------------------
_r_c11 = answer_question("give me insights on cogs")
_c11_intent = _r_c11.get("intent", "")
_c11_ok = _c11_intent == "analysis"
_rec(3, "C11  'give me insights on cogs' -> analysis intent",
     _c11_ok, "give me insights on cogs", _r_c11.get("sql", ""),
     f"intent={_c11_intent!r}",
     "" if _c11_ok else f"expected 'analysis', got {_c11_intent!r}")

# -- C12: "summarize sales" -> intent == "analysis" ---------------------------
_r_c12 = answer_question("summarize sales")
_c12_intent = _r_c12.get("intent", "")
_c12_ok = _c12_intent == "analysis"
_rec(3, "C12  'summarize sales' -> analysis intent",
     _c12_ok, "summarize sales", _r_c12.get("sql", ""),
     f"intent={_c12_intent!r}",
     "" if _c12_ok else f"expected 'analysis', got {_c12_intent!r}")

# -- C13: "how can we improve sales" -> intent == "analysis" ------------------
_r_c13 = answer_question("how can we improve sales")
_c13_intent = _r_c13.get("intent", "")
_c13_ok = _c13_intent == "analysis"
_rec(3, "C13  'how can we improve sales' -> analysis intent",
     _c13_ok, "how can we improve sales", _r_c13.get("sql", ""),
     f"intent={_c13_intent!r}",
     "" if _c13_ok else f"expected 'analysis', got {_c13_intent!r}")

# -- C14: "what could the cogs value be" -> SUM aggregate, single row ---------
_r_c14 = answer_question("what could the cogs value be")
_c14_sql  = _r_c14.get("sql", "")
_c14_rows = _r_c14.get("rows", [])
_c14_has_sum = _agg_in_sql(_c14_sql, "SUM")
_c14_one_row = len(_c14_rows) == 1
_c14_ok = _c14_has_sum and _c14_one_row
_rec(3, "C14  'what could the cogs value be' -> SUM, 1 row (not a dump)",
     _c14_ok, "what could the cogs value be", _c14_sql,
     f"SUM_in_sql={_c14_has_sum}  rows={len(_c14_rows)}",
     "" if _c14_ok else f"expected SUM+1row, got SUM={_c14_has_sum} rows={len(_c14_rows)}")

# -- C15: vague "total sales" phrasing -> no raw row dump (<=5 rows) ----------
# Uses "what is the total SALES" which the LLM reliably turns into SUM(SALES).
# Also accepts analysis intent (which always produces a grand-total first row).
_r_c15 = answer_question("what is the total SALES value")
_c15_sql    = _r_c15.get("sql", "")
_c15_rows   = _r_c15.get("rows", [])
_c15_intent = _r_c15.get("intent", "")
_c15_has_agg = (_agg_in_sql(_c15_sql, "SUM") or _agg_in_sql(_c15_sql, "COUNT")
                or _agg_in_sql(_c15_sql, "AVG"))
_c15_not_dump = len(_c15_rows) <= 5
# Pass when: (aggregate SQL + few rows) OR analysis intent (always returns grand-total row)
_c15_ok = (_c15_has_agg and _c15_not_dump) or _c15_intent == "analysis"
_rec(3, "C15  'what is the total SALES value' -> aggregate or analysis (no raw dump)",
     _c15_ok, "what is the total SALES value", _c15_sql,
     f"intent={_c15_intent!r}  has_agg={_c15_has_agg}  rows={len(_c15_rows)}",
     "" if _c15_ok else f"raw dump: agg={_c15_has_agg} rows={len(_c15_rows)} intent={_c15_intent!r}")

# -- C16: Insight grounding -- numbers in bullets match computed facts --------
# For a simple aggregate query, every number > 1000 (excluding years) that
# appears in an insight bullet must be within 3% of a value in the result rows
# or the DB total for that measure.
_r_c16      = answer_question("What is the total COGS across the entire dataset?")
_c16_insights = _r_c16.get("insights") or []
_c16_rows     = _r_c16.get("rows", [{}])
_c16_ans_val  = _parse_number(_r_c16.get("answer", ""))
_db_cogs_total = _db_scalar(f"SELECT SUM(COGS) FROM {TABLE_NAME}")

def _within_3pct(a: float, b: float) -> bool:
    denom = abs(b) if abs(b) > 1e-9 else 1.0
    return abs(a - b) / denom * 100 <= 3.0

_c16_anchors: set[float] = set()
if _c16_ans_val:
    _c16_anchors.add(_c16_ans_val)
if _db_cogs_total is not None:
    _c16_anchors.add(float(_db_cogs_total))
for _row in _c16_rows:
    for _v in _row.values():
        try:
            _c16_anchors.add(float(_v))
        except (TypeError, ValueError):
            pass

_c16_ungrounded: list[float] = []
for _bullet in _c16_insights:
    for _tok in re.findall(r'-?[0-9]{1,3}(?:,[0-9]{3})*(?:\.[0-9]+)?|-?\d+\.\d+', _bullet):
        try:
            _num = float(_tok.replace(',', ''))
        except ValueError:
            continue
        if abs(_num) < 1000:
            continue  # skip small numbers / percentages
        if 1990 <= _num <= 2100 and _num == int(_num):
            continue  # years are always allowed
        if not any(_within_3pct(_num, _anc) for _anc in _c16_anchors):
            _c16_ungrounded.append(_num)

_c16_ok = len(_c16_ungrounded) == 0
_rec(3, "C16  insight numbers grounded in result facts (COGS query)",
     _c16_ok, "What is the total COGS across the entire dataset?",
     _r_c16.get("sql", ""),
     f"insights={len(_c16_insights)}  ungrounded={_c16_ungrounded[:3]}",
     "" if _c16_ok else f"ungrounded numbers in insights: {_c16_ungrounded[:5]}")


# ==============================================================================
# FINAL REPORT
# ==============================================================================

print("\n" + "=" * 72)
print("FINAL REPORT")
print("=" * 72)

by_layer: dict[int, list[_R]] = {1: [], 2: [], 3: []}
for r in _results:
    by_layer[r.layer].append(r)

layer_names = {1: "Anchors", 2: "SQL Structure", 3: "Consistency"}
weakest_label = ""
weakest_pct   = 100.1

for ln in (1, 2, 3):
    lr = by_layer[ln]
    n_pass  = sum(1 for r in lr if r.passed)
    n_total = len(lr)
    pct     = n_pass / n_total * 100 if n_total else 0.0
    label   = layer_names[ln]
    bar     = "#" * int(pct / 5) + "." * (20 - int(pct / 5))
    print(f"\n  Layer {ln} -- {label:<18}  [{bar}]  {n_pass}/{n_total}  ({pct:.0f}%)")
    if pct < weakest_pct:
        weakest_pct   = pct
        weakest_label = f"Layer {ln} -- {label}"

overall_pass  = sum(1 for r in _results if r.passed)
overall_total = len(_results)
overall_pct   = overall_pass / overall_total * 100 if overall_total else 0.0

print(f"\n  Overall: {overall_pass}/{overall_total}  ({overall_pct:.0f}%)")
print(f"  Weakest: {weakest_label}  ({weakest_pct:.0f}%)")

# Failures block
fails = [r for r in _results if not r.passed]
if fails:
    print(f"\n{'-' * 72}")
    print(f"FAILURES  ({len(fails)})")
    print(f"{'-' * 72}")
    for r in fails:
        print(f"\n  [L{r.layer}] FAIL: {r.name}")
        if r.question:
            print(f"         Q: {r.question}")
        if r.sql:
            sql_preview = r.sql.replace('\n', ' ')
            print(f"       SQL: {sql_preview[:150]}")
        print(f"  VIOLATED: {r.violation}")
else:
    print("\n  All tests passed.")

print()
sys.exit(0 if overall_pass == overall_total else 1)
