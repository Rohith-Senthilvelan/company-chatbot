"""
engine.py
Core brain of the company chatbot.

Public API:
    detect_intent(question)   -> dict  {intent, measure, time_dim}
    answer_question(question) -> dict  {answer, sql, rows, series, intent, error}

Terminal test:
    python engine.py
"""

import json
import logging
import re
import sqlite3
from pathlib import Path

import numpy as np
import ollama

# ── Configuration — edit these to match your environment ──────────────────────
DB_FILE    = "company.db"             # SQLite database created by excel_to_db.py
TABLE_NAME = "sales"                  # main table name inside the database
DICT_FILE  = "data_dictionary.json"   # column-metadata file (same folder)
MODEL      = "llama3"                 # Ollama model tag  (e.g. "llama3", "mistral")
LOG_FILE   = "chatbot.log"            # append-only request log (created automatically)

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    encoding="utf-8",
)
_log = logging.getLogger(__name__)

MEASURE_COLS = {
    "SALES", "TRANSACTION_MARGIN", "COGS", "INVOICE_COUNT",
    "GROSS_MARGIN", "BILLED_QUANTITY", "INVENTORY", "BUDGET",
}

# Columns whose values should be formatted with a $ prefix
_CURRENCY_COLS = {
    "SALES", "TRANSACTION_MARGIN", "COGS", "GROSS_MARGIN", "BUDGET", "INVENTORY",
}

PROMPT_DIM_COLS = [
    "FISCAL_YEAR", "QUARTER", "HALF_YEAR", "MONTH_NAME",
    "COUNTRY", "REGION_NAME", "CLUSTER", "CUSTOMER_SEGMENT",
    "SBU", "BUSINESS_UNIT", "BRAND", "PRODUCT_GROUP", "PRODUCT_CATEGORY",
    "MATERIAL_TYPE", "GTM", "SUBGTM", "PAYMENT_TYPE",
    "GROUP_TYPE", "BILLING_TYPE", "SALES_ORDER_TYPE", "PLANT",
    "CITY",   # included so city names (Riyadh, Jeddah…) map to CITY, not PLANT
]

_DANGEROUS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|PRAGMA|ATTACH|DETACH|TRUNCATE|REPLACE)\b",
    re.IGNORECASE,
)

# ── Intent-detection constants ────────────────────────────────────────────────

# ANY match here forces the forecast path — checked BEFORE trend keywords.
_FORECAST_KWS = frozenset([
    'predict', 'forecast', 'next quarter', 'next month', 'next year',
    'will be', 'expected', 'projection', 'projections', 'future',
    'going forward', 'project', 'anticipate', 'estimate for next', 'onwards',
    'next period', 'next fiscal', 'projected', 'what will', 'predict sales',
])

_TREND_KWS = frozenset([
    'trend', 'over time', 'by quarter', 'by month', 'growth',
    'month by month', 'quarter by quarter', 'year over year', 'yoy',
    'how has', 'how have', 'evolved', 'changed over', 'historically',
    'monthly', 'quarterly', 'each year', 'each month', 'each quarter',
    'per month', 'per quarter', 'by year', 'annually', 'annual trend',
    'progression', 'month-by-month', 'quarter-by-quarter',
])

# Longest-phrase-first map from user words to measure column names
_MEASURE_MAP: dict[str, str] = {
    'gross margin':       'GROSS_MARGIN',
    'transaction margin': 'TRANSACTION_MARGIN',
    'billed quantity':    'BILLED_QUANTITY',
    'invoice count':      'INVOICE_COUNT',
    'cost of goods':      'COGS',
    'cogs':               'COGS',
    'budget':             'BUDGET',
    'inventory':          'INVENTORY',
    'revenue':            'SALES',
    'sales':              'SALES',
    'margin':             'GROSS_MARGIN',
    'quantity':           'BILLED_QUANTITY',
    'invoices':           'INVOICE_COUNT',
    'cost':               'COGS',
}

# Month names in calendar order
_MONTHS = [
    'January', 'February', 'March', 'April', 'May', 'June',
    'July', 'August', 'September', 'October', 'November', 'December',
]

# Deterministic month sort map — used in Python to enforce calendar order
MONTH_ORDER = {m: i + 1 for i, m in enumerate(_MONTHS)}

# SQLite CASE expression for correct month-name ordering in ORDER BY
_MONTH_CASE = (
    "CASE MONTH_NAME "
    "WHEN 'January' THEN 1 WHEN 'February' THEN 2 WHEN 'March' THEN 3 "
    "WHEN 'April' THEN 4 WHEN 'May' THEN 5 WHEN 'June' THEN 6 "
    "WHEN 'July' THEN 7 WHEN 'August' THEN 8 WHEN 'September' THEN 9 "
    "WHEN 'October' THEN 10 WHEN 'November' THEN 11 WHEN 'December' THEN 12 "
    "END"
)

# ── Input-gate classification sets ────────────────────────────────────────────

# Single-word greetings — matched against the first word of the message only,
# so "highest" never accidentally triggers this path.
_GREETING_WORDS = frozenset([
    'hi', 'hello', 'hey', 'bye', 'goodbye', 'thanks', 'yo', 'hiya',
    'howdy', 'greetings', 'cheers', 'ciao', 'namaste',
])

# Multi-word greeting phrases — substring-matched in the lower-cased message.
_GREETING_PHRASES = frozenset([
    'thank you', 'good morning', 'good afternoon', 'good evening',
    'how are you', 'nice to meet', 'good day', 'how do you do',
    'see you later', 'take care', 'have a good',
])

# Phrases indicating the user is asking about the bot itself, not the data.
# Checked AFTER _DATA_KWS so "what can you tell me about our sales" → DATA.
_META_KWS = frozenset([
    'what do you do', 'who are you', 'what can you do', 'what can i ask',
    'what questions can i ask', 'your capabilities', 'how do you work',
    'tell me about yourself', 'what are you', 'how can you help',
    'what is this chatbot', 'what does this do', 'your purpose',
    'what topics', 'what kind of questions', 'how to use',
    'what do you know', 'what can you tell me about you',
])

# Domain-specific keywords that confirm a genuine data question.
# Any single match routes the message straight to the SQL pipeline —
# so "where is dubai" (no match) flows to the LLM fallback → OUT_OF_SCOPE,
# while "total sales" (matches 'sales') goes directly to the SQL pipeline.
_DATA_KWS = frozenset([
    'sales', 'revenue', 'margin', 'gross margin', 'transaction margin',
    'cogs', 'cost of goods', 'inventory', 'budget', 'quantity',
    'billed quantity', 'invoice', 'invoices', 'region', 'country', 'brand',
    'product', 'segment', 'customer', 'sbu', 'business unit', 'salesperson',
    'sales person', 'quarterly', 'monthly', 'annual', 'annually',
    'trend', 'forecast', 'predict', 'projection', 'plant', 'cluster',
    'gtm', 'payment', 'fiscal', 'half year', 'h1', 'h2',
    'category', 'material', 'top 5', 'top 10', 'top brands', 'top products',
    'highest', 'lowest', 'ranking', 'performance', 'kpi',
    'profit', 'loss', 'billing', 'order', 'growth', 'decline',
])

# ── Few-shot examples (lookup prompt) ─────────────────────────────────────────
# Rule: >= half of examples must have NO WHERE clause, to prevent the model
# from learning "always add a year filter". Filters only appear when the
# example question explicitly names a year / country / period.

_FEW_SHOTS = """
-- Q: What is the total sales?
-- No filter of any kind -> NO WHERE clause.
SELECT SUM(SALES) AS total_sales FROM sales;

-- Q: What is the overall gross margin?
-- No filter of any kind -> NO WHERE clause.
SELECT SUM(GROSS_MARGIN) AS total_gross_margin FROM sales;

-- Q: What is the total COGS?
-- No filter of any kind -> NO WHERE clause.
SELECT SUM(COGS) AS total_cogs FROM sales;

-- Q: Top 5 brands by gross margin.
-- No year/country/region mentioned -> NO WHERE clause.
SELECT BRAND, SUM(GROSS_MARGIN) AS total_gross_margin
FROM sales
GROUP BY BRAND
ORDER BY total_gross_margin DESC
LIMIT 5;

-- Q: Top 10 products by sales.
-- No filters mentioned -> NO WHERE clause.
SELECT PRODUCT, SUM(SALES) AS total_sales
FROM sales
GROUP BY PRODUCT
ORDER BY total_sales DESC
LIMIT 10;

-- Q: Average gross margin by business unit.
-- No filters mentioned -> NO WHERE clause.
SELECT BUSINESS_UNIT, ROUND(AVG(GROSS_MARGIN), 2) AS avg_gross_margin
FROM sales
GROUP BY BUSINESS_UNIT
ORDER BY avg_gross_margin DESC;

-- Q: Compare total sales vs budget by region.
-- No filters mentioned -> NO WHERE clause.
SELECT REGION_NAME,
       SUM(SALES)  AS total_sales,
       SUM(BUDGET) AS total_budget,
       SUM(SALES) - SUM(BUDGET) AS variance
FROM sales
GROUP BY REGION_NAME
ORDER BY total_sales DESC;

-- Q: Sales by country.
-- No filters mentioned -> NO WHERE clause.
SELECT COUNTRY, SUM(SALES) AS total_sales
FROM sales
GROUP BY COUNTRY
ORDER BY total_sales DESC;

-- Q: Show monthly sales.
-- MONTH_NAME sorts alphabetically by default -> use CASE for calendar order.
-- No filters mentioned -> NO WHERE clause.
SELECT FISCAL_YEAR, MONTH_NAME, SUM(SALES) AS monthly_sales
FROM sales
GROUP BY FISCAL_YEAR, MONTH_NAME
ORDER BY FISCAL_YEAR,
  CASE MONTH_NAME
    WHEN 'January' THEN 1 WHEN 'February' THEN 2 WHEN 'March' THEN 3
    WHEN 'April' THEN 4 WHEN 'May' THEN 5 WHEN 'June' THEN 6
    WHEN 'July' THEN 7 WHEN 'August' THEN 8 WHEN 'September' THEN 9
    WHEN 'October' THEN 10 WHEN 'November' THEN 11 WHEN 'December' THEN 12
  END;

-- Q: What is the total sales for 2024?
-- User explicitly said "2024" -> add FISCAL_YEAR = 2024. Nothing else.
SELECT SUM(SALES) AS total_sales FROM sales WHERE FISCAL_YEAR = 2024;

-- Q: Show total sales by country for Q1 2024, highest first.
-- User said "Q1" AND "2024" -> filter on both. No other filters.
SELECT COUNTRY, SUM(SALES) AS total_sales
FROM sales
WHERE FISCAL_YEAR = 2024 AND LOWER(QUARTER) = 'q1'
GROUP BY COUNTRY
ORDER BY total_sales DESC;

-- Q: Which brand has the highest gross margin in India?
-- User said "India" -> filter COUNTRY. No year mentioned -> NO year filter.
SELECT BRAND, SUM(GROSS_MARGIN) AS total_gross_margin
FROM sales
WHERE LOWER(COUNTRY) = 'india'
GROUP BY BRAND
ORDER BY total_gross_margin DESC
LIMIT 5;

-- Q: Show sales and COGS by SBU for H2 2024.
-- User said "H2" AND "2024" -> filter on both. No other filters.
SELECT SBU, SUM(SALES) AS total_sales, SUM(COGS) AS total_cogs
FROM sales
WHERE FISCAL_YEAR = 2024 AND LOWER(HALF_YEAR) = 'h2'
GROUP BY SBU
ORDER BY total_sales DESC;

-- Q: What is the total sales for Riyadh?
-- "Riyadh" is a CITY value -> filter on CITY (NOT PLANT).
-- CITY has values: Riyadh, Jeddah, Dammam, Mecca, etc.
-- PLANT has location-specific warehouse names that contain city names but are NOT the CITY column.
SELECT SUM(SALES) AS total_sales
FROM sales
WHERE LOWER(CITY) = 'riyadh';

-- Q: What is the total sales for TSG?
-- "TSG" is an SBU value -> filter on SBU. No year/quarter mentioned -> NO time filter.
SELECT SUM(SALES) AS total_sales
FROM sales
WHERE LOWER(SBU) = 'tsg';

-- Q: Show total sales by customer segment.
-- Customer segments are CLOUD, CORPORATE, OTHERS, RETAIL, SMB -> GROUP BY CUSTOMER_SEGMENT.
-- No filters mentioned -> NO WHERE clause.
SELECT CUSTOMER_SEGMENT, SUM(SALES) AS total_sales
FROM sales
GROUP BY CUSTOMER_SEGMENT
ORDER BY total_sales DESC;

-- Q: What are total sales for Hardware?
-- "Hardware" is a MATERIAL_TYPE value (Hardware / Software / Service).
-- No time or region mentioned -> NO WHERE clause except the one the user stated.
SELECT SUM(SALES) AS total_sales
FROM sales
WHERE LOWER(MATERIAL_TYPE) = 'hardware';

-- Q: Compare total sales and budget by GTM.
-- GTM values: COMMERCIAL IT, CONSUMER IT, TELCO. No filters mentioned -> NO WHERE clause.
SELECT GTM,
       SUM(SALES)  AS total_sales,
       SUM(BUDGET) AS total_budget,
       SUM(SALES) - SUM(BUDGET) AS variance
FROM sales
GROUP BY GTM
ORDER BY total_sales DESC;
"""

# Few-shot examples for time-series queries (trend + forecast prompt)
_TREND_FEW_SHOTS = """
-- Q: Show the quarterly sales trend.
SELECT CAST(FISCAL_YEAR AS TEXT) || '-' || QUARTER AS period,
       SUM(SALES) AS value
FROM sales
GROUP BY FISCAL_YEAR, QUARTER
ORDER BY FISCAL_YEAR, QUARTER;

-- Q: Monthly gross margin trend for India.
-- (User said "India" -> WHERE filter; no year -> no year filter)
SELECT CAST(FISCAL_YEAR AS TEXT) || '-' || MONTH_NAME AS period,
       SUM(GROSS_MARGIN) AS value
FROM sales
WHERE LOWER(COUNTRY) = 'india'
GROUP BY FISCAL_YEAR, MONTH_NAME
ORDER BY FISCAL_YEAR,
  CASE MONTH_NAME
    WHEN 'January' THEN 1 WHEN 'February' THEN 2 WHEN 'March' THEN 3
    WHEN 'April' THEN 4 WHEN 'May' THEN 5 WHEN 'June' THEN 6
    WHEN 'July' THEN 7 WHEN 'August' THEN 8 WHEN 'September' THEN 9
    WHEN 'October' THEN 10 WHEN 'November' THEN 11 WHEN 'December' THEN 12
  END;

-- Q: Show monthly sales trend.
-- No country/year mentioned -> NO WHERE clause.
-- MONTH_NAME must use CASE in ORDER BY (alphabetical order is wrong).
SELECT CAST(FISCAL_YEAR AS TEXT) || '-' || MONTH_NAME AS period,
       SUM(SALES) AS value
FROM sales
GROUP BY FISCAL_YEAR, MONTH_NAME
ORDER BY FISCAL_YEAR,
  CASE MONTH_NAME
    WHEN 'January' THEN 1 WHEN 'February' THEN 2 WHEN 'March' THEN 3
    WHEN 'April' THEN 4 WHEN 'May' THEN 5 WHEN 'June' THEN 6
    WHEN 'July' THEN 7 WHEN 'August' THEN 8 WHEN 'September' THEN 9
    WHEN 'October' THEN 10 WHEN 'November' THEN 11 WHEN 'December' THEN 12
  END;

-- Q: Annual sales by year.
SELECT CAST(FISCAL_YEAR AS TEXT) AS period,
       SUM(SALES) AS value
FROM sales
GROUP BY FISCAL_YEAR
ORDER BY FISCAL_YEAR;

-- Q: Quarterly COGS trend for the Asia region.
-- (User said "Asia" -> WHERE filter)
SELECT CAST(FISCAL_YEAR AS TEXT) || '-' || QUARTER AS period,
       SUM(COGS) AS value
FROM sales
WHERE LOWER(REGION_NAME) = 'asia'
GROUP BY FISCAL_YEAR, QUARTER
ORDER BY FISCAL_YEAR, QUARTER;

-- Q: Show quarterly sales trend for TSG.
-- "TSG" is an SBU value -> WHERE SBU filter. No year mentioned -> no year filter.
-- Returns period + value as required for charting.
SELECT CAST(FISCAL_YEAR AS TEXT) || '-' || QUARTER AS period,
       SUM(SALES) AS value
FROM sales
WHERE LOWER(SBU) = 'tsg'
GROUP BY FISCAL_YEAR, QUARTER
ORDER BY FISCAL_YEAR, QUARTER;
"""


# ── Core helpers ──────────────────────────────────────────────────────────────

def _load_dictionary() -> dict:
    if not Path(DICT_FILE).exists():
        raise FileNotFoundError(
            f"'{DICT_FILE}' not found. Run  python excel_to_db.py  first."
        )
    with open(DICT_FILE, encoding="utf-8") as f:
        return json.load(f)


def _known_values_block(dictionary: dict) -> str:
    """Format the known-distinct-values section used in both system prompts."""
    cols = dictionary.get("columns", {})
    lines = []
    for col in PROMPT_DIM_COLS:
        info = cols.get(col)
        if not info:
            continue
        vals = info.get("values") or info.get("values_sample") or []
        if not vals:
            continue
        preview = vals[:50]
        suffix  = f"  (+{info['distinct_count'] - 50} more)" if info.get("distinct_count", 0) > 50 else ""
        lines.append(f"  {col}: {', '.join(str(v) for v in preview)}{suffix}")
    return "\n".join(lines) if lines else "  (not available)"


def _build_system_prompt(dictionary: dict) -> str:
    """Standard SQL prompt for lookup (non-time-series) questions."""
    kv = _known_values_block(dictionary)
    return f"""You are a SQL expert for a business sales database.
Your ONLY job is to write ONE valid SQLite SELECT query that answers the user's question.

TABLE: sales

DIMENSION COLUMNS (text — use in WHERE / GROUP BY / HAVING):
  FISCAL_YEAR, QUARTER, HALF_YEAR, MONTH_NAME, PLANT, PROFIT_CENTER,
  CUSTOMER_SEGMENT, CLUSTER, COUNTRY, CITY, COMPANY, SBU, BUSINESS_UNIT,
  BRAND, PRODUCT_GROUP, PRODUCT_CATEGORY, PRODUCT, MATERIAL_TYPE, GTM,
  SUBGTM, PAYMENT_TYPE, SALES_PERSON, REGION_NAME, GROUP_TYPE,
  BILLING_TYPE, SALES_ORDER_TYPE, COUNTRY_BILLING

MEASURE COLUMNS (numeric — use SUM / AVG / MIN / MAX):
  SALES, TRANSACTION_MARGIN, COGS, INVOICE_COUNT,
  GROSS_MARGIN, BILLED_QUANTITY, INVENTORY, BUDGET

KNOWN DISTINCT VALUES FOR KEY COLUMNS (use for exact WHERE filters):
{kv}

COLUMN DISAMBIGUATION — map these common user terms to the correct column:
  Customer type  ("corporate", "SMB", "retail", "cloud customers")   → CUSTOMER_SEGMENT
  Product type   ("hardware", "software", "service", "product type") → MATERIAL_TYPE
  Channel / GTM  ("commercial IT", "consumer IT", "telco channel")   → GTM
  Division / SBU ("TSG", "ESG", "MSG", "SSG", "SBU", "division")    → SBU
  Business model ("B2B", "run rate")                                  → GROUP_TYPE
  Brand names    (e.g. "Apple", "Dell", "Microsoft", "HP", "Huawei") → BRAND

  When "telco" appears as a GTM channel → GTM = 'TELCO'
  When "cloud" appears as a customer type → CUSTOMER_SEGMENT = 'CLOUD'
  When "cloud" appears as a platform/hyperscaler → BRAND (e.g. 'AWS', 'ALIBABA', 'GOOGLE CLOUD PLATFORM')

ABSOLUTE RULE — NEVER INVENT FILTERS:
  Only include a WHERE condition when the user's question EXPLICITLY names that value.

  Plain aggregates have NO WHERE clause:
    "total sales"          -> SELECT SUM(SALES) FROM sales;         -- no filter
    "overall gross margin" -> SELECT SUM(GROSS_MARGIN) FROM sales;  -- no filter
    "top brands"           -> GROUP BY BRAND, no WHERE              -- no filter

  Add a filter ONLY when the user names it directly:
    "sales for 2024"   -> WHERE FISCAL_YEAR = 2024
    "sales in India"   -> WHERE LOWER(COUNTRY) = 'india'
    "sales for Q1"     -> WHERE LOWER(QUARTER) = 'q1'

  NEVER add FISCAL_YEAR, COUNTRY, CUSTOMER_SEGMENT, BUSINESS_UNIT, or any
  other column to WHERE unless the user stated that value in their question.
  If unsure whether the user named a filter: omit it. No WHERE is always safe.

STRICT RULES:
1. Output ONLY the SQL statement. No prose, no markdown, no code fences.
2. Text comparisons: always LOWER() both sides:
       WHERE LOWER(COUNTRY) = LOWER('india')
3. FISCAL_YEAR is a number — never quote it:  WHERE FISCAL_YEAR = 2024
4. Use SUM() for SALES, COGS, GROSS_MARGIN, BUDGET, TRANSACTION_MARGIN,
   BILLED_QUANTITY, INVENTORY.
5. For aggregation queries add ORDER BY + LIMIT where sensible.
6. For non-aggregated (row-level) queries always add LIMIT 100.
7. Never use INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, PRAGMA, ATTACH.
8. Column names are CASE-SENSITIVE — use them exactly as listed above.
9. A single trailing semicolon is allowed; multiple statements are not.
10. MONTH_NAME ordering: NEVER use ORDER BY MONTH_NAME — it sorts alphabetically
    (April, August, December ...). Always sort months with a CASE expression:
    ORDER BY CASE MONTH_NAME
      WHEN 'January' THEN 1 WHEN 'February' THEN 2 WHEN 'March' THEN 3
      WHEN 'April' THEN 4 WHEN 'May' THEN 5 WHEN 'June' THEN 6
      WHEN 'July' THEN 7 WHEN 'August' THEN 8 WHEN 'September' THEN 9
      WHEN 'October' THEN 10 WHEN 'November' THEN 11 WHEN 'December' THEN 12
    END

EXAMPLES:
{_FEW_SHOTS}

Now write the SQL for the user's question. SQL only — nothing else."""


def _build_trend_system_prompt(dictionary: dict) -> str:
    """SQL prompt for time-series queries (trend + forecast).
    Requires the output to have exactly two columns: period and value."""
    kv = _known_values_block(dictionary)
    return f"""You are a SQL expert writing time-series aggregation queries for a business database.

TABLE: sales

DIMENSION COLUMNS: FISCAL_YEAR, QUARTER, HALF_YEAR, MONTH_NAME, PLANT, PROFIT_CENTER,
  CUSTOMER_SEGMENT, CLUSTER, COUNTRY, CITY, COMPANY, SBU, BUSINESS_UNIT, BRAND,
  PRODUCT_GROUP, PRODUCT_CATEGORY, PRODUCT, MATERIAL_TYPE, GTM, SUBGTM, PAYMENT_TYPE,
  SALES_PERSON, REGION_NAME, GROUP_TYPE, BILLING_TYPE, SALES_ORDER_TYPE, COUNTRY_BILLING

MEASURE COLUMNS: SALES, TRANSACTION_MARGIN, COGS, INVOICE_COUNT,
  GROSS_MARGIN, BILLED_QUANTITY, INVENTORY, BUDGET

KNOWN DISTINCT VALUES:
{kv}

COLUMN DISAMBIGUATION:
  Customer type  ("corporate", "SMB", "retail")                       → CUSTOMER_SEGMENT
  Product type   ("hardware", "software", "service")                  → MATERIAL_TYPE
  Channel / GTM  ("commercial IT", "consumer IT", "telco channel")    → GTM
  Division / SBU ("TSG", "ESG", "MSG", "SSG")                        → SBU
  Brand names    (e.g. "Apple", "Dell", "Microsoft")                  → BRAND

ABSOLUTE RULE — NEVER INVENT FILTERS:
  Only add a WHERE condition when the user EXPLICITLY names that value.
  "quarterly sales trend" -> NO WHERE clause, all years, all countries.
  "quarterly sales trend for India" -> WHERE LOWER(COUNTRY) = 'india' only.
  Never add FISCAL_YEAR, COUNTRY, or any column the user did not mention.

TIME-SERIES RULES (all mandatory):
1. Output ONLY the SQL. No prose, no markdown, no code fences.
2. The query MUST return exactly two columns aliased as:
     "period"  — text label for the time bucket
     "value"   — the aggregated numeric measure (always SUM)
3. Period column format:
     By QUARTER:     CAST(FISCAL_YEAR AS TEXT) || '-' || QUARTER
     By MONTH_NAME:  CAST(FISCAL_YEAR AS TEXT) || '-' || MONTH_NAME
     By FISCAL_YEAR: CAST(FISCAL_YEAR AS TEXT)
4. Always GROUP BY FISCAL_YEAR, then the sub-period column.
5. ORDER BY FISCAL_YEAR first, then:
     QUARTER    → ORDER BY FISCAL_YEAR, QUARTER  (Q1<Q2<Q3<Q4 sorts correctly)
     MONTH_NAME → ORDER BY FISCAL_YEAR, CASE MONTH_NAME WHEN 'January' THEN 1
                    WHEN 'February' THEN 2 ... WHEN 'December' THEN 12 END
     FISCAL_YEAR → ORDER BY FISCAL_YEAR
6. Text comparisons: always LOWER() both sides.
7. FISCAL_YEAR is a number — never quote it.
8. Never use INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, PRAGMA, ATTACH.
9. Do NOT add LIMIT to time-series queries.

EXAMPLES:
{_TREND_FEW_SHOTS}

Now write the time-series SQL for the user's question. SQL only — nothing else."""


def _extract_sql(text: str) -> str:
    """Pull the SQL out of whatever the model returned."""
    text = text.strip()
    fenced = re.search(r"```(?:sql)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced.group(1).strip()
    select_match = re.search(r"(SELECT\b.+)", text, re.DOTALL | re.IGNORECASE)
    if select_match:
        return select_match.group(1).strip()
    return text


def _is_safe_sql(sql: str) -> bool:
    """Return True only for a single SELECT with no destructive keywords."""
    cleaned = sql.strip()
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()
    if not cleaned.upper().startswith("SELECT"):
        return False
    if _DANGEROUS.search(cleaned):
        return False
    if ";" in cleaned:
        return False
    return True


def _run_query(sql: str) -> list[dict]:
    """Execute SQL against company.db in read-only mode; return rows as dicts."""
    print(f"\n[SQL EXECUTED]\n{sql}\n", flush=True)
    uri = f"file:{DB_FILE}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(row) for row in conn.execute(sql).fetchall()]


def _llm(messages: list[dict], temperature: float = 0.0) -> str:
    """Call Ollama and return the assistant reply text. temperature=0 for determinism."""
    return ollama.chat(
        model=MODEL,
        messages=messages,
        options={"temperature": temperature},
    )["message"]["content"].strip()


# ── Time-filter guard ─────────────────────────────────────────────────────────

def _has_time_reference(question: str) -> bool:
    """Return True if the question explicitly references a year, quarter, or month."""
    if re.search(r'\b20\d{2}\b', question):
        return True
    q_lower = question.lower()
    if any(p in q_lower for p in ('q1', 'q2', 'q3', 'q4', 'quarter',
                                   'last year', 'this year', 'ytd', 'year to date')):
        return True
    return any(m.lower() in q_lower for m in _MONTHS)


def _has_where_time_filter(sql: str) -> bool:
    """Return True if FISCAL_YEAR or QUARTER appears inside the WHERE clause."""
    m = re.search(
        r'\bWHERE\b(.*?)(?=\b(?:GROUP\s+BY|ORDER\s+BY|HAVING|LIMIT)\b|$)',
        sql, re.IGNORECASE | re.DOTALL,
    )
    if not m:
        return False
    return bool(re.search(r'\b(FISCAL_YEAR|QUARTER)\b', m.group(1), re.IGNORECASE))


def _strip_time_where_conditions(sql: str) -> str:
    """Remove FISCAL_YEAR/QUARTER conditions from the WHERE clause.
    Drops WHERE entirely if no conditions remain."""
    m = re.search(
        r'\bWHERE\b(.*?)(?=\b(?:GROUP\s+BY|ORDER\s+BY|HAVING|LIMIT)\b|$)',
        sql, re.IGNORECASE | re.DOTALL,
    )
    if not m:
        return sql

    where_body = m.group(1)
    time_col_re = re.compile(r'\b(FISCAL_YEAR|QUARTER)\b', re.IGNORECASE)
    parts = re.split(r'\bAND\b', where_body, flags=re.IGNORECASE)
    kept = [p.strip() for p in parts if p.strip() and not time_col_re.search(p)]

    new_clause = f'WHERE {" AND ".join(kept)} ' if kept else ''
    stripped = sql[:m.start()] + new_clause + sql[m.end():]
    print(f"[TIME-FILTER GUARD] Stripped hallucinated filter. Result:\n{stripped}", flush=True)
    return stripped


def _safe_execute(question: str, system_prompt: str) -> tuple[str, list[dict], str | None]:
    """
    Generate SQL via LLM, apply time-filter guard, safety-check, execute.
    Self-corrects once on SQLite error.
    """
    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": question},
    ]
    try:
        raw = _llm(msgs)
    except Exception as exc:
        return "", [], f"Ollama unreachable: {exc}"

    sql = _extract_sql(raw)

    # Safety gate — one regeneration attempt if the response isn't a SELECT
    if not _is_safe_sql(sql):
        msgs += [
            {"role": "assistant", "content": raw},
            {"role": "user", "content":
             "Your response was not a valid SELECT query. "
             "Return ONLY a single SQLite SELECT statement, no explanation."},
        ]
        try:
            raw = _llm(msgs)
            sql = _extract_sql(raw)
        except Exception as exc:
            return sql, [], f"Ollama error on safety-retry: {exc}"
        if not _is_safe_sql(sql):
            return sql, [], "Model did not produce a safe SELECT after two attempts."

    # ── Time-filter guard ─────────────────────────────────────────────────────
    # If the user asked no time question but the model hallucinated a FISCAL_YEAR
    # or QUARTER filter, remove it — regenerate once, then strip programmatically.
    if not _has_time_reference(question) and _has_where_time_filter(sql):
        print("[TIME-FILTER GUARD] Hallucinated time filter detected. Regenerating...", flush=True)
        retry_msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": question},
            {"role": "assistant", "content": raw},
            {"role": "user", "content":
             "The user did not mention any year or quarter. "
             "Generate SQL with NO FISCAL_YEAR or QUARTER filter, "
             "aggregating across ALL data."},
        ]
        try:
            raw2 = _llm(retry_msgs)
            sql2 = _extract_sql(raw2)
            if _is_safe_sql(sql2):
                sql = sql2
                raw = raw2
        except Exception:
            pass  # fall through to programmatic strip

        # Programmatic strip if filter persists after regeneration
        if _has_where_time_filter(sql):
            sql = _strip_time_where_conditions(sql)

    # Execute — self-correct once on SQLite error
    try:
        return sql, _run_query(sql), None
    except Exception as db_err:
        fix = [
            {"role": "system",    "content": system_prompt},
            {"role": "user",      "content": question},
            {"role": "assistant", "content": raw},
            {"role": "user",      "content":
             f"That SQL caused this SQLite error:\n{db_err}\n\n"
             "Fix the query and return ONLY the corrected SQL."},
        ]
        try:
            raw2  = _llm(fix)
            sql2  = _extract_sql(raw2)
        except Exception as exc:
            return sql, [], f"Ollama error during self-correction: {exc}"
        if not _is_safe_sql(sql2):
            return sql2, [], "Self-corrected SQL was still unsafe."
        try:
            return sql2, _run_query(sql2), None
        except Exception as exc2:
            return sql2, [], f"SQL failed after self-correction: {exc2}"


# ── Python answer formatters ──────────────────────────────────────────────────

def _fmt_value(col_upper: str, value) -> str:
    """Format a single value: $ prefix for currency columns, comma-grouped floats."""
    try:
        fval = float(value)
    except (TypeError, ValueError):
        return str(value) if value is not None else "NULL"
    if col_upper in _CURRENCY_COLS or any(c in col_upper for c in _CURRENCY_COLS):
        return f"${fval:,.2f}"
    return f"{fval:,.2f}"


def _format_rows_python(rows: list[dict]) -> str:
    """Build the human-readable answer directly from SQL result rows.
    No LLM is involved — numbers come only from the actual data."""
    if not rows:
        return "No results found."

    cols = list(rows[0].keys())

    def _col_label(col: str) -> str:
        lower = col.lower()
        for prefix in ("total_", "sum_", "avg_", "average_", "max_", "min_", "count_"):
            if lower.startswith(prefix):
                col = col[len(prefix):]
                break
        return col.replace("_", " ").title()

    # Single scalar result
    if len(rows) == 1 and len(cols) == 1:
        col = cols[0]
        return f"The total {_col_label(col)} is {_fmt_value(col.upper(), rows[0][col])}."

    # Multi-row or multi-column: numbered list
    lines = []
    for i, row in enumerate(rows[:50], 1):
        parts = []
        for col, val in row.items():
            parts.append(f"{_col_label(col)}: {_fmt_value(col.upper(), val)}")
        lines.append(f"{i:>3}. {' | '.join(parts)}")

    if len(rows) > 50:
        lines.append(f"\n... showing 50 of {len(rows)} total rows.")

    return "\n".join(lines)


def _format_trend_python(series: list[dict]) -> str:
    """Format a time-series list as a clean two-column table."""
    if not series:
        return "No data points found."
    lines = []
    for pt in series:
        try:
            val_str = f"{float(pt['value']):>22,.2f}"
        except (TypeError, ValueError):
            val_str = str(pt['value'])
        lines.append(f"  {pt['period']:<22}  {val_str}")
    return "\n".join(lines)


# ── Series helpers ────────────────────────────────────────────────────────────

def _rows_to_series(rows: list[dict]) -> list[dict]:
    """
    Convert DB rows to [{period, value}] series.
    Expects columns named 'period' and 'value'; falls back to first/last positional.
    """
    series = []
    for row in rows:
        keys   = list(row.keys())
        period = row.get("period") or str(row[keys[0]])
        raw_v  = row.get("value",  row[keys[-1]])
        try:
            value = float(raw_v)
        except (TypeError, ValueError):
            value = 0.0
        series.append({"period": period, "value": round(value, 2)})
    return series


def _sort_series_by_month(series: list[dict]) -> list[dict]:
    """Re-sort a series whose period is 'YYYY-MonthName' into calendar order.
    Quarterly or annual series (no month name) are returned unchanged."""
    if not series:
        return series
    sample_after = series[0]['period'].split('-', 1)[-1] if '-' in series[0]['period'] else ''
    if not sample_after or sample_after.startswith('Q') or sample_after.isdigit():
        return series  # quarterly or annual — no reordering needed

    def _key(pt: dict):
        p = pt['period']
        if '-' in p:
            yr_s, month = p.split('-', 1)
            try:
                return (int(yr_s), MONTH_ORDER.get(month, 99))
            except ValueError:
                pass
        return (0, 99)

    return sorted(series, key=_key)


# ── Intent detection ──────────────────────────────────────────────────────────

def _extract_measure(q_lower: str) -> str:
    """Return the best-matching measure column name from the question text."""
    for phrase in sorted(_MEASURE_MAP, key=len, reverse=True):   # longest match wins
        if phrase in q_lower:
            return _MEASURE_MAP[phrase]
    return "SALES"


def _extract_time_dim(q_lower: str) -> str:
    """Determine whether the question implies monthly, quarterly, or annual grouping."""
    if any(kw in q_lower for kw in ['by month', 'monthly', 'month by month',
                                      'each month', 'per month', 'month-by-month',
                                      'next month']):
        return "MONTH_NAME"
    if any(kw in q_lower for kw in ['by year', 'annual', 'yearly', 'next year',
                                      'each year', 'per year', 'fiscal year']):
        return "FISCAL_YEAR"
    return "QUARTER"   # sensible default for forecast granularity


def _classify_intent_llm(question: str) -> str:
    """Ask llama3 to classify intent when keyword matching is inconclusive."""
    try:
        reply = _llm([
            {
                "role": "system",
                "content": (
                    "Classify the business question as exactly ONE of: "
                    "lookup, trend, forecast.\n"
                    "- lookup:   a specific value, ranking, or snapshot — "
                    "e.g. 'total sales for 2025', 'total sales for Q1 2024', "
                    "'top 5 brands', 'which city has highest sales'\n"
                    "- trend:    how a metric changed across MULTIPLE time periods — "
                    "e.g. 'sales trend', 'monthly growth', 'quarterly breakdown over years'\n"
                    "- forecast: EXPLICITLY asks for a prediction of a FUTURE value — "
                    "e.g. 'forecast next quarter', 'predict next year sales', "
                    "'what will sales be'\n"
                    "KEY RULE: 'total X for [year/quarter]' = lookup, NOT forecast.\n"
                    "Reply with ONE word only."
                ),
            },
            {"role": "user", "content": question},
        ]).lower()
        for word in ("forecast", "trend", "lookup"):
            if word in reply:
                return word
    except Exception:
        pass
    return "lookup"    # safe fallback


def detect_intent(question: str) -> dict:
    """
    Classify the question and extract the implied measure + time dimension.
    Forecast keywords are checked FIRST and always win — the model never touches
    a forecast question.

    Returns:
        {
            "intent":   "lookup" | "trend" | "forecast",
            "measure":  "SALES" | "GROSS_MARGIN" | ...   (best guess),
            "time_dim": "QUARTER" | "MONTH_NAME" | "FISCAL_YEAR",
        }
    """
    q = question.lower()

    # Forecast check is intentionally first — any match forces the forecast path.
    if any(kw in q for kw in _FORECAST_KWS):
        intent = "forecast"
    elif any(kw in q for kw in _TREND_KWS):
        intent = "trend"
    elif (
        # "total / average / how much X for [year | quarter]" = lookup, no LLM needed.
        # This prevents the LLM from misclassifying year-scoped totals as forecast.
        re.search(r'\b(total|sum|average|avg|how much|what is)\b', q)
        and re.search(r'\b(20\d{2}|q[1-4]|h[12]|january|february|march|april|may|june|july|august|september|october|november|december)\b', q)
        and not re.search(r'\b(trend|growth|by month|by quarter|by year|over time|historically)\b', q)
    ):
        intent = "lookup"
    else:
        intent = _classify_intent_llm(question)

    return {
        "intent":   intent,
        "measure":  _extract_measure(q),
        "time_dim": _extract_time_dim(q),
    }


# ── Forecast math ─────────────────────────────────────────────────────────────

def _next_period_labels(last_period: str, n: int = 3) -> list[str]:
    """
    Generate n future period labels by detecting the format of last_period.
      "2024"          → FISCAL_YEAR  → ["2025", "2026", "2027"]
      "2024-Q3"       → QUARTER      → ["2024-Q4", "2025-Q1", ...]
      "2024-October"  → MONTH_NAME   → ["2024-November", ...]
    """
    labels: list[str] = []

    if "-Q" in last_period:                        # QUARTER format
        year_s, q_s = last_period.split("-")
        year, q = int(year_s), int(q_s[1])
        for _ in range(n):
            q += 1
            if q > 4:
                q, year = 1, year + 1
            labels.append(f"{year}-Q{q}")

    elif "-" in last_period:                       # MONTH_NAME format
        year_s, month = last_period.split("-", 1)
        year = int(year_s)
        try:
            m_idx = _MONTHS.index(month)
        except ValueError:
            m_idx = 11   # fallback: December
        for _ in range(n):
            m_idx += 1
            if m_idx >= 12:
                m_idx, year = 0, year + 1
            labels.append(f"{year}-{_MONTHS[m_idx]}")

    else:                                          # FISCAL_YEAR format
        year = int(last_period)
        for i in range(1, n + 1):
            labels.append(str(year + i))

    return labels


def _compute_forecast(series: list[dict], n_ahead: int = 3) -> dict:
    """
    Fit a degree-1 linear regression on the series values and project n_ahead periods.
    Also computes a 3-period moving average as a sanity check.
    """
    values = np.array([r["value"] for r in series], dtype=float)
    x      = np.arange(len(values), dtype=float)

    coeffs           = np.polyfit(x, values, 1)
    slope, intercept = float(coeffs[0]), float(coeffs[1])
    fitted           = np.polyval(coeffs, x)

    ss_res = float(np.sum((values - fitted) ** 2))
    ss_tot = float(np.sum((values - np.mean(values)) ** 2))
    r2     = (1.0 - ss_res / ss_tot) if ss_tot != 0 else 0.0

    future_labels = _next_period_labels(series[-1]["period"], n_ahead)
    projected = [
        {
            "period": label,
            "value":  round(float(np.polyval(coeffs, len(values) + i)), 2),
            "type":   "forecast",
        }
        for i, label in enumerate(future_labels)
    ]

    moving_avg_3 = [
        {"period": series[i]["period"],
         "value":  round(float(np.mean(values[i - 2:i + 1])), 2)}
        for i in range(2, len(series))
    ]

    return {
        "slope":        round(slope, 4),
        "intercept":    round(intercept, 4),
        "r_squared":    round(r2, 4),
        "projected":    projected,
        "moving_avg_3": moving_avg_3,
    }


# ── Answer paths ──────────────────────────────────────────────────────────────

def _user_error_msg(err: str) -> str:
    """Convert a technical error string into a user-friendly message. Never exposes tracebacks."""
    e = err.lower()
    if "unreachable" in e or "connection" in e:
        return (
            "I'm having trouble connecting to the AI engine. "
            "Please make sure Ollama is running (`ollama serve`) and try again."
        )
    if "safe select" in e or "did not produce" in e or "unsafe" in e:
        return (
            "I couldn't generate a valid query for that question. "
            "Try rephrasing — for example, specify a year, country, or metric directly."
        )
    if "sql failed" in e or "sqlite" in e or "self-correction" in e:
        return (
            "There was a problem running the database query. "
            "Try rephrasing your question or adding more specific filters."
        )
    return (
        "I couldn't complete that request. "
        "Try rephrasing — for example, specify a year, country, or metric directly."
    )


def _is_null_result(rows: list[dict]) -> bool:
    """True if rows is empty OR contains a single row with a single NULL value.
    SQLite SUM/AVG on an empty set returns one row: {col: None}."""
    if not rows:
        return True
    if len(rows) == 1 and len(rows[0]) == 1:
        return list(rows[0].values())[0] is None
    return False


def _find_column_for_value(value: str, dictionary: dict) -> str | None:
    """Return the first PROMPT_DIM_COLS column whose known distinct values include 'value'."""
    v = value.strip().lower()
    cols = dictionary.get("columns", {})
    for col in PROMPT_DIM_COLS:
        info = cols.get(col, {})
        vals = info.get("values") or info.get("values_sample") or []
        if any(str(x).strip().lower() == v for x in vals):
            return col
    return None


def _retry_wrong_column(sql: str, dictionary: dict) -> tuple[str, list[dict]]:
    """
    When a WHERE LOWER(COL)='val' filter returned nothing or NULL, search the data
    dictionary to find which column actually contains 'val' and re-run with that column.
    Returns (corrected_sql, corrected_rows); falls back to (sql, []) on failure.
    """
    pattern = re.compile(
        r"LOWER\((\w+)\)\s*=\s*(?:LOWER\s*\(\s*)?'([^']+)'(?:\s*\))?",
        re.IGNORECASE,
    )
    matches = pattern.findall(sql)
    if not matches:
        return sql, []

    corrected = sql
    changed = False
    for col_used, val_used in matches:
        correct_col = _find_column_for_value(val_used, dictionary)
        if correct_col and correct_col.upper() != col_used.upper():
            corrected = re.sub(
                rf"LOWER\({re.escape(col_used)}\)",
                f"LOWER({correct_col})",
                corrected,
                flags=re.IGNORECASE,
            )
            print(
                f"[COLUMN FALLBACK] {col_used} -> {correct_col} for value '{val_used}'",
                flush=True,
            )
            changed = True

    if not changed:
        return sql, []

    try:
        return corrected, _run_query(corrected)
    except Exception:
        return sql, []


def _answer_lookup(question: str, dictionary: dict) -> dict:
    """Standard path: generate SQL, run it, build answer in Python (not via LLM)."""
    sql, rows, err = _safe_execute(question, _build_system_prompt(dictionary))
    result = {"answer": "", "sql": sql, "rows": rows,
              "series": [], "intent": "lookup", "error": err}

    if err:
        result["answer"] = _user_error_msg(err)
        return result

    # Wrong-column fallback: if the filter returned nothing or NULL, search the
    # data dictionary for which column actually contains the filter value and retry.
    if _is_null_result(rows):
        fixed_sql, fixed_rows = _retry_wrong_column(sql, dictionary)
        if fixed_rows and not _is_null_result(fixed_rows):
            sql  = fixed_sql
            rows = fixed_rows
            result["sql"]  = sql
            result["rows"] = rows

    if _is_null_result(rows):
        result["answer"] = (
            "I couldn't find data for that query. "
            "Try adjusting your filters — for example, check the fiscal year, "
            "country, or product name."
        )
        return result

    result["answer"] = _format_rows_python(rows)
    return result


def _answer_trend(question: str, intent_info: dict, dictionary: dict) -> dict:
    """Trend path: time-series SQL, Python month-sort, Python-built answer."""
    sql, rows, err = _safe_execute(question, _build_trend_system_prompt(dictionary))
    result = {"answer": "", "sql": sql, "rows": rows,
              "series": [], "intent": "trend", "error": err}

    if err:
        result["answer"] = _user_error_msg(err)
        return result
    if not rows:
        result["answer"] = (
            "I couldn't find time-series data for that query. "
            "Try specifying a different metric or removing extra filters."
        )
        return result

    series = _rows_to_series(rows)
    # Enforce calendar month order in Python — never trust SQL ORDER BY for months
    series = _sort_series_by_month(series)
    result["series"] = series

    # Numbers come from Python — never from the LLM
    data_text = _format_trend_python(series)

    # LLM writes ONE lead-in sentence only: no numbers, no opinions
    lead_in = "Here is the time-series breakdown:"
    try:
        raw_lead = _llm([
            {
                "role": "system",
                "content": (
                    "Write ONE short sentence to introduce a time-series result. "
                    "Include NO numbers, NO percentages, NO opinions, "
                    "and NO commentary. ONE sentence only."
                ),
            },
            {"role": "user", "content": f'Question: "{question}"'},
        ])
        cleaned = re.sub(r'\b\d[\d,\.]*\b', '', raw_lead).strip()
        # Strip a dangling preposition/article left after number removal
        # e.g. "patterns for 2025." -> "patterns for ." -> "patterns."
        cleaned = re.sub(
            r'\s+\b(?:for|in|of|by|to|at|on|with|from|across|about|during)\b[\s.]*$',
            '.',
            cleaned,
            flags=re.IGNORECASE,
        ).strip()
        if cleaned:
            lead_in = cleaned if cleaned.endswith('.') else cleaned + '.'
    except Exception:
        pass

    result["answer"] = f"{lead_in}\n\n{data_text}"
    return result


def _build_historical_series_sql(measure: str, time_dim: str, where: str = "") -> str:
    """
    Build the historical time-series SQL entirely in Python.
    The LLM is NOT involved — no future-year filter risk.
    """
    where_clause = f"\nWHERE {where}" if where.strip() else ""

    if time_dim == "MONTH_NAME":
        period_expr = "CAST(FISCAL_YEAR AS TEXT) || '-' || MONTH_NAME"
        group_by    = "FISCAL_YEAR, MONTH_NAME"
        order_by    = (
            "FISCAL_YEAR, "
            "CASE MONTH_NAME "
            "WHEN 'January' THEN 1 WHEN 'February' THEN 2 WHEN 'March' THEN 3 "
            "WHEN 'April' THEN 4 WHEN 'May' THEN 5 WHEN 'June' THEN 6 "
            "WHEN 'July' THEN 7 WHEN 'August' THEN 8 WHEN 'September' THEN 9 "
            "WHEN 'October' THEN 10 WHEN 'November' THEN 11 WHEN 'December' THEN 12 "
            "END"
        )
    elif time_dim == "FISCAL_YEAR":
        period_expr = "CAST(FISCAL_YEAR AS TEXT)"
        group_by    = "FISCAL_YEAR"
        order_by    = "FISCAL_YEAR"
    else:  # QUARTER (default)
        period_expr = "CAST(FISCAL_YEAR AS TEXT) || '-' || QUARTER"
        group_by    = "FISCAL_YEAR, QUARTER"
        order_by    = "FISCAL_YEAR, QUARTER"

    return (
        f"SELECT {period_expr} AS period,\n"
        f"       SUM({measure}) AS value\n"
        f"FROM {TABLE_NAME}{where_clause}\n"
        f"GROUP BY {group_by}\n"
        f"ORDER BY {order_by}"
    )


def _extract_dimension_filter(question: str, dictionary: dict) -> str:
    """
    Ask the LLM to identify any explicit non-time dimension filters in the question
    (e.g. 'in India' -> "LOWER(COUNTRY) = 'india'") and return them as a bare
    SQL WHERE condition string (no WHERE keyword).
    Time columns are explicitly excluded so they can never contaminate the historical SQL.
    Returns '' if there are no dimension filters or if the result looks unsafe.
    """
    try:
        raw = _llm([
            {
                "role": "system",
                "content": (
                    "Extract any explicit dimension filters from the user's question.\n"
                    "Return ONLY the SQL condition(s) without the WHERE keyword.\n"
                    "Use LOWER() on both sides for text: LOWER(COUNTRY) = 'india'\n"
                    "If multiple conditions, join with AND.\n"
                    "If no explicit dimension filter: reply with the single word NONE.\n\n"
                    "NEVER include conditions on: FISCAL_YEAR, QUARTER, HALF_YEAR, "
                    "MONTH_NAME, or any year number. Those are forbidden."
                ),
            },
            {"role": "user", "content": question},
        ])
    except Exception:
        return ""

    raw = raw.strip()
    if not raw or raw.upper() == "NONE":
        return ""

    blocked = {"fiscal_year", "quarter", "half_year", "month_name", "half year"}
    if any(col in raw.lower() for col in blocked):
        return ""
    if re.search(r"\b20\d{2}\b", raw):
        return ""
    if _DANGEROUS.search(raw):
        return ""

    return raw


def _answer_forecast(question: str, intent_info: dict, dictionary: dict) -> dict:
    """
    Forecast path. SQL and answer are built entirely in Python — the LLM never
    writes SQL and never writes numbers. Flow:
      1. Extract any explicit non-time dimension filter via LLM (e.g. "in India").
      2. Build historical series SQL in Python (no LLM, no future-year risk).
      3. Run the query.
      4. Fit linear regression (numpy.polyfit degree 1) + project next 3 periods.
      5. Build the answer text in Python.
    """
    measure  = intent_info.get("measure",  "SALES")
    time_dim = intent_info.get("time_dim", "QUARTER")
    result   = {"answer": "", "sql": "", "rows": [],
                "series": [], "intent": "forecast", "error": None}

    dim_filter = _extract_dimension_filter(question, dictionary)
    sql = _build_historical_series_sql(measure, time_dim, dim_filter)
    result["sql"] = sql

    try:
        rows = _run_query(sql)
    except Exception as exc:
        result["error"]  = f"Query failed: {exc}"
        result["answer"] = _user_error_msg(str(exc))
        return result

    result["rows"] = rows

    if not rows:
        result["answer"] = (
            "No historical data found for that combination. "
            "Cannot produce a forecast."
        )
        return result

    if len(rows) < 4:
        result["answer"] = (
            f"Only {len(rows)} historical period(s) found for {measure} "
            f"grouped by {time_dim}. "
            "Need at least 4 periods for a reliable forecast."
        )
        result["series"] = _rows_to_series(rows)
        return result

    series = _rows_to_series(rows)
    fc     = _compute_forecast(series, n_ahead=3)

    result["series"] = (
        [{"period": r["period"], "value": r["value"], "type": "historical"} for r in series]
        + fc["projected"]
    )

    direction = "upward" if fc["slope"] > 0 else "downward"

    hist_lines = [
        f"  {pt['period']:<22}  {pt['value']:>22,.2f}"
        for pt in series
    ]
    proj_lines = [
        f"  {p['period']:<22}  {p['value']:>22,.2f}  "
        f"ESTIMATE (linear trend, not guaranteed)"
        for p in fc["projected"]
    ]

    result["answer"] = (
        f"Historical {measure} by {time_dim} ({len(series)} periods):\n"
        + "\n".join(hist_lines)
        + f"\n\nProjected next period(s) — linear trend "
        + f"({direction}, R²={fc['r_squared']:.2f}):\n"
        + "\n".join(proj_lines)
    )
    return result


# ── Input gate ────────────────────────────────────────────────────────────────

def _canned(answer: str, intent: str) -> dict:
    """Return a standard result dict for non-SQL responses (no series, no SQL)."""
    return {
        "answer": answer,
        "sql":    "",
        "rows":   [],
        "series": [],
        "intent": intent,
        "error":  None,
    }


def _log_and_return(question: str, result: dict) -> dict:
    """Log the question + outcome at INFO (or WARNING on error) and return result unchanged."""
    err = result.get("error")
    log_fn = _log.warning if err else _log.info
    log_fn(
        "Q=%r  intent=%s  sql=%r  rows=%d  err=%s",
        question,
        result.get("intent", "?"),
        (result.get("sql") or "")[:120],
        len(result.get("rows") or []),
        err or "ok",
    )
    return result


def _classify_input_llm(question: str) -> str:
    """
    One-shot LLM call to classify input when keyword checks are inconclusive.
    Returns GREETING | META | DATA | OUT_OF_SCOPE.
    Defaults to OUT_OF_SCOPE (not DATA) because anything that reaches this
    point has already failed all domain-keyword checks.
    """
    try:
        reply = _llm(
            [
                {
                    "role": "system",
                    "content": (
                        "Classify the user message for a company sales-data chatbot.\n"
                        "Reply with EXACTLY ONE word from: GREETING META DATA OUT_OF_SCOPE\n\n"
                        "GREETING     — hi, hello, thanks, bye, small talk\n"
                        "META         — questions about what the bot does or can answer\n"
                        "DATA         — questions about sales, revenue, margin, COGS, inventory, "
                        "budget, quantities, invoices, regions, countries, brands, products, "
                        "segments, time periods, trends, or forecasts\n"
                        "OUT_OF_SCOPE — everything else (geography, weather, people, news, etc.)"
                    ),
                },
                {"role": "user", "content": question},
            ],
            temperature=0.0,
        ).strip().upper()
        for label in ("GREETING", "META", "DATA", "OUT_OF_SCOPE"):
            if label in reply:
                return label
    except Exception:
        pass
    return "OUT_OF_SCOPE"


def _classify_input(question: str) -> str:
    """
    Gate that classifies user input before any SQL logic runs.

    Check order (no LLM until step 4):
      1. GREETING  — first-word or common-phrase checks
      2. DATA      — domain keyword check; any match → SQL pipeline immediately
      3. META      — capability-question phrase check
      4. LLM       — one temperature=0 call for anything still ambiguous

    Checking DATA before META ensures "what can you tell me about our sales"
    reaches the SQL pipeline instead of being treated as a capability question.
    """
    q = question.strip().lower()

    # 1. GREETING — first word (stripped of punctuation) or multi-word phrase
    first_word = q.split()[0].strip('.,!?') if q.split() else ''
    if first_word in _GREETING_WORDS or any(phrase in q for phrase in _GREETING_PHRASES):
        return "GREETING"

    # 2. DATA — any domain keyword routes straight to the SQL pipeline
    if any(kw in q for kw in _DATA_KWS):
        return "DATA"

    # 3. META — capability questions (checked after DATA)
    if any(kw in q for kw in _META_KWS):
        return "META"

    # "help" alone or bare "?" → META without an LLM call
    if q.strip('.,!? ') in ('help', '?', '??', '???'):
        return "META"

    # 4. LLM fallback — one call for anything that didn't match keyword rules
    return _classify_input_llm(question)


# ── Public API ────────────────────────────────────────────────────────────────

def answer_question(question: str) -> dict:
    """
    Main entry point. Input gate → detect_intent → SQL pipeline.

    Returns:
        {
            "answer":  str,
            "sql":     str,          # empty for greeting / meta / out_of_scope
            "rows":    list[dict],
            "series":  list[dict],   # non-empty only for trend / forecast DATA questions
            "intent":  str,          # lookup | trend | forecast | greeting | meta | out_of_scope
            "error":   str | None,
        }
    """
    # ── Input gate: classify before any SQL work or dictionary I/O ─────────────
    input_type = _classify_input(question)
    print(f"\n[INPUT GATE] {input_type!r} << {question!r}", flush=True)

    if input_type == "GREETING":
        return _log_and_return(question, _canned(
            "Hi! I'm your Sales Intelligence assistant. "
            "Ask me about sales, margins, COGS, inventory, "
            "regions, products, trends, or forecasts.",
            intent="greeting",
        ))

    if input_type == "META":
        return _log_and_return(question, _canned(
            "I'm a Sales Intelligence assistant connected to your company sales database.\n\n"
            "**What I can do:**\n"
            "- Look up totals, averages, and rankings — *e.g. top 5 brands by margin*\n"
            "- Break down data by region, country, product, brand, segment, and more\n"
            "- Show trends over time — *e.g. quarterly sales trend*\n"
            "- Forecast future periods — *e.g. forecast next quarter's revenue*\n\n"
            "**Example questions:**\n"
            "- What is the total sales?\n"
            "- Show me the quarterly gross margin trend\n"
            "- Top 5 brands by revenue in India\n"
            "- Forecast next quarter's sales",
            intent="meta",
        ))

    if input_type == "OUT_OF_SCOPE":
        return _log_and_return(question, _canned(
            "I can only answer questions about the company sales data. "
            "Try asking about sales, margins, regions, products, trends, or forecasts.",
            intent="out_of_scope",
        ))

    # ── DATA → SQL pipeline ────────────────────────────────────────────────────
    try:
        dictionary = _load_dictionary()
    except FileNotFoundError as exc:
        return _log_and_return(question, {
            "answer": (
                "The database or data-dictionary file was not found. "
                "Please run  python excel_to_db.py  first."
            ),
            "sql": "", "rows": [], "series": [], "intent": "lookup", "error": str(exc),
        })

    intent_info = detect_intent(question)
    intent      = intent_info["intent"]

    if intent == "forecast":
        return _log_and_return(question, _answer_forecast(question, intent_info, dictionary))
    if intent == "trend":
        return _log_and_return(question, _answer_trend(question, intent_info, dictionary))
    return _log_and_return(question, _answer_lookup(question, dictionary))


# ── Terminal test loop ────────────────────────────────────────────────────────

if __name__ == "__main__":
    SEP = "─" * 64

    print()
    print("═" * 64)
    print("  Company Chatbot — Engine Test  (lookup / trend / forecast)")
    print("  Type a question and press Enter.  Type 'exit' to quit.")
    print("═" * 64)

    while True:
        print()
        try:
            question = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye.")
            break

        if not question:
            continue
        if question.lower() in ("exit", "quit", "q"):
            print("Goodbye.")
            break

        print("Thinking …")
        res = answer_question(question)

        print()
        print(f"[Intent: {res['intent']}]")
        print()
        print("Answer:")
        print(res["answer"])
        print()
        print("SQL used:")
        print(res["sql"])
        print()
        print(f"DB rows: {len(res['rows'])}   Series points: {len(res['series'])}")

        if res["series"]:
            preview = res["series"][:4]
            print(f"Series preview: {preview}")

        if res["error"]:
            print(f"Warning: {res['error']}")

        print(SEP)
