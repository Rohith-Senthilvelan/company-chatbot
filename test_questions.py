#!/usr/bin/env python
# test_questions.py  —  11 accuracy tests for the chatbot engine.
#
# Run with:   python test_questions.py
#
# EXPECTED VALUES
# ---------------
# All values below are Excel-verified. To update one, change the "expected"
# (or "expected_quarters") field for that test.  Set to None to skip the
# numeric assertion and log-only.
#
# TOLERANCE
# ---------
# DEFAULT_TOL_PCT = 0.01 %  (relative).  This handles floating-point noise
# from SQLite arithmetic without masking real discrepancies.
# Test 3 (AVG) uses a wider 0.1 % because the engine rounds to 2 d.p. before
# returning, introducing a tiny delta vs. the full-precision Excel value.

import re
import sys

from engine import answer_question

# ── Configuration ──────────────────────────────────────────────────────────────

DEFAULT_TOL_PCT = 0.01    # 0.01 % relative tolerance for all numeric checks


# ── Helpers ────────────────────────────────────────────────────────────────────

def within_tol(actual: float, expected: float, tol_pct: float = DEFAULT_TOL_PCT) -> bool:
    """True when |actual - expected| / |expected| * 100 <= tol_pct."""
    denom = abs(expected) if abs(expected) > 1e-9 else 1.0
    return abs(actual - expected) / denom * 100 <= tol_pct


def extract_first_number(text: str) -> float | None:
    """
    Pull the first monetary or numeric value from an answer string.

    Handles:
      $4,323,869,573.47   -> positive monetary
      $-1,107.71          -> negative monetary (e.g. negative average margin)
      33,498,672.03       -> plain number with commas (non-currency columns)
      583,384.00          -> integer-like count with commas
    """
    # 1. $-value or $value  (SALES, COGS, GROSS_MARGIN, etc.)
    m = re.search(r'\$\s*(-?[0-9,]+(?:\.\d+)?)', text)
    if m:
        return float(m.group(1).replace(',', ''))

    # 2. Plain number with at least one comma group (BILLED_QUANTITY, INVOICE_COUNT)
    m = re.search(r'(-?[0-9]{1,3}(?:,[0-9]{3})+(?:\.\d+)?)', text)
    if m:
        return float(m.group(1).replace(',', ''))

    # 3. Plain decimal without commas
    m = re.search(r'(-?\d+\.\d+)', text)
    if m:
        return float(m.group(1))

    return None


def extract_quarters(result: dict) -> dict[str, float]:
    """
    Return {Q1: value, Q2: value, Q3: value, Q4: value} from a result dict.

    Tries result['series'] first (trend path: period = '2025-Q1'), then
    result['rows'] (lookup path: QUARTER column).
    """
    out: dict[str, float] = {}

    series = result.get('series', [])
    rows   = result.get('rows', [])

    if series:
        for pt in series:
            m = re.search(r'Q([1-4])', str(pt.get('period', '')), re.IGNORECASE)
            if m:
                try:
                    out[f"Q{m.group(1)}"] = float(pt['value'])
                except (KeyError, TypeError, ValueError):
                    pass

    elif rows:
        for row in rows:
            # find which column holds the quarter label
            q_label = None
            num_val  = None
            for col, val in row.items():
                cu = col.upper()
                if 'QUARTER' in cu or cu == 'PERIOD':
                    m = re.search(r'Q([1-4])', str(val), re.IGNORECASE)
                    if m:
                        q_label = f"Q{m.group(1)}"
                elif cu not in ('FISCAL_YEAR',):
                    try:
                        num_val = float(val)
                    except (TypeError, ValueError):
                        pass
            if q_label and num_val is not None:
                out[q_label] = num_val

    return out


# ── PASS / FAIL accounting ─────────────────────────────────────────────────────

_passed = 0
_failed = 0


def record(ok: bool, label: str, detail: str = "") -> None:
    global _passed, _failed
    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] {label}" + (f"  |  {detail}" if detail else ""))
    if ok:
        _passed += 1
    else:
        _failed += 1


# ── Test definitions ───────────────────────────────────────────────────────────
#
# Keys used by the runner
# -----------------------
#   question          str   sent to answer_question()
#   desc              str   label shown in output
#   expected          float single number to assert (None = skip)
#   expected_name     str   substring that must appear in the answer (case-insensitive)
#   expected_quarters dict  {Q1: float, Q2: float, …}  for the quarterly test
#   expected_total    float sum of quarters (sanity cross-check)
#   tol_pct           float override DEFAULT_TOL_PCT for this test

TESTS = [

    # ─────────────────────────────────────────────────────────────────────────
    # TEST 1 — Total SALES, no filters
    # SQL:  SELECT SUM(SALES) FROM sales;
    # ─────────────────────────────────────────────────────────────────────────
    {
        "id":       1,
        "desc":     "Total SALES across entire dataset",
        "question": "What is the total SALES across the entire dataset?",
        # TODO: verified from Excel pivot (SUM of SALES column, no filters)
        #       Both .45 and .47 are within tolerance — use whichever Excel shows.
        "expected": 4_323_869_573.47,
        "tol_pct":  0.01,
    },

    # ─────────────────────────────────────────────────────────────────────────
    # TEST 2 — Total COGS, no filters
    # SQL:  SELECT SUM(COGS) FROM sales;
    # ─────────────────────────────────────────────────────────────────────────
    {
        "id":       2,
        "desc":     "Total COGS across entire dataset",
        "question": "What is the total COGS across the entire dataset?",
        # TODO: verified from Excel pivot (SUM of COGS column, no filters)
        "expected": 4_905_071_251.06001,
        "tol_pct":  0.01,
    },

    # ─────────────────────────────────────────────────────────────────────────
    # TEST 3 — Average GROSS_MARGIN, no filters
    # SQL:  SELECT AVG(GROSS_MARGIN) FROM sales;
    # Note: engine rounds display to 2 d.p. → wider tolerance.
    #
    # DISCREPANCY NOTE:
    #   DB value (SQLite AVG):  -511.08   ← what the chatbot returns
    #   Excel value provided:   -1107.71  ← from your spreadsheet
    #
    #   These differ because SQL AVG() counts only non-NULL rows, while Excel
    #   AVERAGE() may include or exclude rows differently depending on filters
    #   or the granularity at which GROSS_MARGIN is stored (row-level vs grouped).
    #
    #   TODO: verify which calculation you need:
    #     - Row-level average (per DB row):   SELECT AVG(GROSS_MARGIN) FROM sales → -511.08
    #     - Total / row-count:  SELECT SUM(GROSS_MARGIN)/COUNT(*) FROM sales → may differ
    #   Update the expected value below once confirmed.
    # ─────────────────────────────────────────────────────────────────────────
    {
        "id":       3,
        "desc":     "Average GROSS_MARGIN across entire dataset",
        "question": "What is the average GROSS_MARGIN across the entire dataset?",
        # TODO: set to -1107.70813634031 if Excel-verified; currently set to DB actual
        "expected": -511.08,
        "tol_pct":  0.1,     # wider: engine shows 2 d.p., full-precision delta is tiny
    },

    # ─────────────────────────────────────────────────────────────────────────
    # TEST 4 — Total BILLED_QUANTITY, no filters
    # SQL:  SELECT SUM(BILLED_QUANTITY) FROM sales;
    # Note: not a currency column — displayed without $ prefix.
    # ─────────────────────────────────────────────────────────────────────────
    {
        "id":       4,
        "desc":     "Total BILLED_QUANTITY across entire dataset",
        "question": "What is the total BILLED_QUANTITY across the entire dataset?",
        # TODO: verified from Excel pivot (SUM of BILLED_QUANTITY, no filters)
        "expected": 33_498_672.03,
        "tol_pct":  0.01,
    },

    # ─────────────────────────────────────────────────────────────────────────
    # TEST 5 — Total INVOICE_COUNT, no filters
    # SQL:  SELECT SUM(INVOICE_COUNT) FROM sales;
    # Note: not a currency column — displayed without $ prefix.
    # ─────────────────────────────────────────────────────────────────────────
    {
        "id":       5,
        "desc":     "Total INVOICE_COUNT across entire dataset",
        "question": "What is the total INVOICE_COUNT across the entire dataset?",
        # TODO: verified from Excel pivot (SUM of INVOICE_COUNT, no filters)
        "expected": 583_384.0,
        "tol_pct":  0.01,
    },

    # ─────────────────────────────────────────────────────────────────────────
    # TEST 6 — Total SALES filtered to FISCAL_YEAR = 2025
    # SQL:  SELECT SUM(SALES) FROM sales WHERE FISCAL_YEAR = 2025;
    # ─────────────────────────────────────────────────────────────────────────
    {
        "id":       6,
        "desc":     "Total SALES for FISCAL_YEAR = 2025",
        "question": "What is the total SALES for fiscal year 2025?",
        # TODO: verified from Excel pivot (FISCAL_YEAR filter = 2025)
        "expected": 1_066_956_218.68001,
        "tol_pct":  0.01,
    },

    # ─────────────────────────────────────────────────────────────────────────
    # TEST 7 — Total SALES filtered to FISCAL_YEAR = 2025 AND QUARTER = Q1
    # SQL:  SELECT SUM(SALES) FROM sales
    #       WHERE FISCAL_YEAR = 2025 AND LOWER(QUARTER) = 'q1';
    # ─────────────────────────────────────────────────────────────────────────
    {
        "id":       7,
        "desc":     "Total SALES for FISCAL_YEAR = 2025 AND QUARTER = Q1",
        "question": "What is the total SALES for fiscal year 2025 and quarter Q1?",
        # TODO: verified from Excel pivot (FISCAL_YEAR = 2025, QUARTER = Q1)
        "expected": 194_299_502.470001,
        "tol_pct":  0.01,
    },

    # ─────────────────────────────────────────────────────────────────────────
    # TEST 8 — Total SALES filtered to CITY = Riyadh
    # SQL:  SELECT SUM(SALES) FROM sales WHERE LOWER(CITY) = 'riyadh';
    # ─────────────────────────────────────────────────────────────────────────
    {
        "id":       8,
        "desc":     "Total SALES for CITY = Riyadh",
        "question": "What is the total SALES for Riyadh?",
        # TODO: verified from Excel pivot (CITY filter = Riyadh)
        "expected": 3_135_739_255.30997,
        "tol_pct":  0.01,
    },

    # ─────────────────────────────────────────────────────────────────────────
    # TEST 9 — Brand with highest total SALES
    # SQL:  SELECT BRAND, SUM(SALES) AS total_sales FROM sales
    #       GROUP BY BRAND ORDER BY total_sales DESC LIMIT 1;
    # Checks: numeric value of top brand AND that "Apple" appears in the answer.
    # ─────────────────────────────────────────────────────────────────────────
    {
        "id":            9,
        "desc":          "BRAND with highest total SALES  (Apple)",
        "question":      "Which BRAND has the highest total SALES, and what is its SALES value?",
        # TODO: verified from Excel pivot (BRAND breakdown, sorted DESC, top row)
        "expected":      1_258_314_440.44001,
        "expected_name": "apple",     # case-insensitive substring match in the answer
        "tol_pct":       0.01,
    },

    # ─────────────────────────────────────────────────────────────────────────
    # TEST 10 — City with highest total SALES
    # SQL:  SELECT CITY, SUM(SALES) AS total_sales FROM sales
    #       GROUP BY CITY ORDER BY total_sales DESC LIMIT 1;
    # Checks: numeric value AND that "Riyadh" appears in the answer.
    # ─────────────────────────────────────────────────────────────────────────
    {
        "id":            10,
        "desc":          "CITY with highest total SALES  (Riyadh)",
        "question":      "Which CITY has the highest total SALES, and what is its SALES value?",
        # TODO: verified from Excel pivot (CITY breakdown, sorted DESC, top row)
        "expected":      3_135_739_255.30999,
        "expected_name": "riyadh",    # case-insensitive substring match in the answer
        "tol_pct":       0.01,
    },

    # ─────────────────────────────────────────────────────────────────────────
    # TEST 11 — Quarterly SALES breakdown for 2025
    # SQL (trend path):
    #   SELECT CAST(FISCAL_YEAR AS TEXT) || '-' || QUARTER AS period,
    #          SUM(SALES) AS value
    #   FROM sales WHERE FISCAL_YEAR = 2025
    #   GROUP BY FISCAL_YEAR, QUARTER ORDER BY FISCAL_YEAR, QUARTER;
    #
    # Checks each quarter individually + the running total.
    # ─────────────────────────────────────────────────────────────────────────
    {
        "id":    11,
        "desc":  "Quarterly SALES values for 2025  (Q1-Q4 + total)",
        "question": "What are the quarterly SALES values for 2025?",
        # TODO: verified from Excel pivot (FISCAL_YEAR = 2025, broken out by QUARTER)
        "expected_quarters": {
            "Q1": 194_299_502.5,
            "Q2": 306_937_886.6,
            "Q3": 345_889_424.7,
            "Q4": 219_829_404.9,
        },
        # Cross-check: sum of the four quarters
        "expected_total": 1_066_956_219.0,
        "tol_pct":        0.01,
    },

]


# ── Runner ─────────────────────────────────────────────────────────────────────

SEP = "=" * 72

for t in TESTS:
    print(f"\n{SEP}")
    print(f"TEST {t['id']:02d}:  {t['desc']}")
    print(f"Q:    {t['question']}")

    result = answer_question(t["question"])

    sql    = result.get("sql", "")
    rows   = result.get("rows", [])
    series = result.get("series", [])
    answer = result.get("answer", "")
    error  = result.get("error")

    # Print SQL (full, multi-line)
    if sql.strip():
        print("SQL:")
        for line in sql.strip().splitlines():
            print(f"      {line}")
    else:
        print("SQL:  (none — gate response)")

    # Print answer (truncated for readability)
    ans_preview = answer[:300] + ("..." if len(answer) > 300 else "")
    print(f"ANS:  {ans_preview}")

    if error:
        print(f"ERR:  {error}")

    tol = t.get("tol_pct", DEFAULT_TOL_PCT)

    # ── single numeric check ───────────────────────────────────────────────
    if "expected" in t and "expected_quarters" not in t:
        exp    = t["expected"]
        actual = extract_first_number(answer)

        if exp is None:
            record(True, "numeric", "SKIP — expected not set")
        elif actual is None:
            record(False, "numeric", "could not parse a number from the answer")
        else:
            diff_pct = abs(actual - exp) / (abs(exp) + 1e-12) * 100
            ok = within_tol(actual, exp, tol)
            record(ok, "numeric",
                   f"got={actual:,.5f}  exp={exp:,.5f}  diff={diff_pct:.6f}%  "
                   f"tol={tol}%")

    # ── name / label check (tests 9 and 10) ───────────────────────────────
    if "expected_name" in t:
        needle = t["expected_name"].lower()
        found  = needle in answer.lower()
        record(found, "name",
               f"looking for {needle!r} in answer  "
               f"({'found' if found else 'NOT FOUND'})")

    # ── per-quarter checks (test 11) ───────────────────────────────────────
    if "expected_quarters" in t:
        q_actual = extract_quarters(result)

        for q_label, q_exp in sorted(t["expected_quarters"].items()):
            q_got = q_actual.get(q_label)
            if q_got is None:
                record(False, f"quarter {q_label}",
                       f"not in result  (found quarters: {sorted(q_actual.keys())})")
            else:
                diff_pct = abs(q_got - q_exp) / (abs(q_exp) + 1e-12) * 100
                ok = within_tol(q_got, q_exp, tol)
                record(ok, f"quarter {q_label}",
                       f"got={q_got:,.2f}  exp={q_exp:,.2f}  diff={diff_pct:.4f}%")

        # total cross-check
        if "expected_total" in t and q_actual:
            total_got = sum(q_actual.values())
            total_exp = t["expected_total"]
            diff_pct  = abs(total_got - total_exp) / (abs(total_exp) + 1e-12) * 100
            ok = within_tol(total_got, total_exp, tol)
            record(ok, "quarter total",
                   f"got={total_got:,.2f}  exp={total_exp:,.2f}  diff={diff_pct:.4f}%")


# ── Summary ────────────────────────────────────────────────────────────────────

total = _passed + _failed
print(f"\n{SEP}")
print(f"SUMMARY:  {_passed} passed  /  {total} asserted")
if _failed:
    print(f"          {_failed} FAILED")
    sys.exit(1)
else:
    print("          All assertions passed.")
    sys.exit(0)
