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

# ── Insights layer (optional — degrades gracefully if insights.py is absent) ──
try:
    from insights import generate_insights as _generate_insights, INSIGHTS_ENABLED, INSIGHT_MODEL as _INSIGHT_MODEL
    _INSIGHTS_AVAILABLE = True
except ImportError:
    _generate_insights   = None   # type: ignore[assignment]
    INSIGHTS_ENABLED     = False
    _INSIGHTS_AVAILABLE  = False

# ── Configuration — edit these to match your environment ──────────────────────
DB_FILE    = "company.db"             # SQLite database created by excel_to_db.py
TABLE_NAME = "sales"                  # main table name inside the database
DICT_FILE     = "data_dictionary.json"   # column-metadata file (same folder)
GLOSSARY_FILE = "glossary.json"          # business synonym & derived-metric map
MODEL      = "llama3.2:3b"                 # Ollama model tag  (e.g. "llama3", "mistral")
LOG_FILE   = "chatbot.log"            # append-only request log (created automatically)
_MAX_ROWS  = 500                      # hard row cap — prevents huge result sets hitting the UI

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    encoding="utf-8",
)
_log = logging.getLogger(__name__)

# ── In-process caches (populated once per server process) ─────────────────────
_DICT_CACHE:     dict | None       = None   # data_dictionary.json
_GLOSS_CACHE:    dict | None       = None   # glossary.json
_QUESTION_CACHE: dict[str, dict]   = {}     # question text → answer result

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
    'average selling price': 'BILLED_QUANTITY',  # ASP needs SALES+BILLED_QUANTITY; BILLED_QUANTITY hints intent
    'cost of goods sold':    'COGS',
    'gross margin':          'GROSS_MARGIN',
    'transaction margin':    'TRANSACTION_MARGIN',
    'inventory on hand':     'INVENTORY',
    'billed quantity':       'BILLED_QUANTITY',
    'invoice count':         'INVOICE_COUNT',
    'stock on hand':         'INVENTORY',
    'cost of goods':         'COGS',
    'gross profit':          'GROSS_MARGIN',
    'units sold':            'BILLED_QUANTITY',
    'net revenue':           'SALES',
    'top line':              'SALES',
    'profitability':         'GROSS_MARGIN',
    'turnover':              'SALES',
    'topline':               'SALES',
    'revenue':               'SALES',
    'budget':                'BUDGET',
    'inventory':             'INVENTORY',
    'quantity':              'BILLED_QUANTITY',
    'invoices':              'INVOICE_COUNT',
    'volume':                'BILLED_QUANTITY',
    'target':                'BUDGET',
    'sales':                 'SALES',
    'margin':                'GROSS_MARGIN',
    'profit':                'GROSS_MARGIN',
    'units':                 'BILLED_QUANTITY',
    'stock':                 'INVENTORY',
    'plan':                  'BUDGET',
    'cogs':                  'COGS',
    'cost':                  'COGS',
    'qty':                   'BILLED_QUANTITY',
    'asp':                   'BILLED_QUANTITY',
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
    # business synonym expansions
    'turnover', 'topline', 'top line', 'profitability', 'gross profit',
    'volume', 'units', 'stock', 'target', 'plan',
    'rep', 'agent', 'territory', 'area', 'account manager',
    'asp', 'average selling price', 'avg selling price', 'avg price',
    'budget achievement', 'achievement', 'plan achievement', 'target achievement',
    'margin %', 'gm%', 'gm %', 'gross margin %', 'margin percentage',
    'cogs ratio', 'cost ratio', 'cogs %',
    'average invoice', 'avg invoice', 'invoice average',
    'net revenue', 'net sales', 'qty', 'units sold',
    # financial amount terms — "total value", "overall figure", etc.
    'total value', 'total amount', 'total cost', 'total revenue', 'overall',
    'overview', 'deep dive',
    # analysis / insight request verbs — in a business chatbot these always
    # refer to the data, so they short-circuit to the SQL pipeline immediately.
    'insight', 'insights', 'summarize', 'summarise', 'summarization',
    'summarisation', 'summary', 'analyze', 'analyse', 'analysis',
    'breakdown', 'break down', 'advise', 'advice', 'recommend',
    'recommendation', 'compare', 'explain', 'improve',
])

# ── Conversation-memory constants ─────────────────────────────────────────────

# Single words at the start of a question that signal a follow-up
_FOLLOWUP_START_WORDS = frozenset([
    'and', 'but', 'that', 'those', 'this', 'these',
])

# Phrases at the start of a question that signal a follow-up
_FOLLOWUP_START_PHRASES = frozenset([
    'what about', 'how about', 'same for', 'and what about',
    'and what', 'and for', 'and the',
])

# Measure words — presence of any of these makes a short "by X" question self-contained
_FOLLOWUP_MEASURE_WORDS = frozenset([
    'sales', 'margin', 'revenue', 'cogs', 'inventory',
    'budget', 'quantity', 'profit', 'cost', 'invoices',
    'turnover', 'topline', 'units', 'stock', 'volume',
])

# ── Total-value question detection ────────────────────────────────────────────
# Phrases that indicate the user wants a single scalar total, not a row listing.
_TOTAL_VALUE_PHRASES = frozenset([
    'could be', 'what could', 'how much', 'how many',
    'what is the', 'what are the', 'give me the', 'tell me the',
    'what is', 'what are', 'the value', 'the total',
    'give me', 'tell me', 'show me the total', 'overall value',
])

# Phrases that signal a breakdown/listing — override the total-value detection.
_BREAKDOWN_SIGNALS = frozenset([
    ' by ', ' per ', 'breakdown', 'for each', 'list ', 'top ', 'ranking',
    'each ', 'split by', 'grouped', 'highest', 'lowest', 'show all', 'all rows',
])

# ── Analysis intent triggers ───────────────────────────────────────────────────
# Multi-word patterns that signal the user wants a full mini-analysis, not a single
# lookup/trend query.  Checked BEFORE trend/lookup in detect_intent so they win.
_ANALYSIS_TRIGGER_KWS = frozenset([
    # Summarize / analyze verbs
    'summarize ', 'summarise ',
    'analyze ', 'analyse ',
    'summarization of', 'summarisation of',
    'analysis of', 'full analysis', 'mini analysis',
    # Insight requests
    'give me insights', 'insights about', 'insights on', 'insights of',
    'insights for', 'key insights',
    # Improvement / driver questions
    'how can we improve', 'how do we improve', 'how to improve',
    "what's driving", 'what is driving', 'what drives our',
    'key drivers', 'key driver of',
    # Exploration phrases
    'tell me about our', 'tell me about the',
    'deep dive', 'deep-dive',
    'overview of',
    'explain our ', 'explain the performance',
    'what should we focus', 'where should we focus',
])

# ── Dimension-growth detection ─────────────────────────────────────────────────
# Phrases that flag a "which X is likely to grow / will grow" question.
# The list is checked as substring matches (longest first at call sites).
_GROWTH_INDICATORS = [
    'likely to grow', 'will likely grow', 'going to grow',
    'expected to grow', 'predicted to grow', 'will see growth',
    'grow based', 'growing based', 'will grow', 'is likely to',
    'most likely to', 'will perform best',
]

# Dimension user-terms → SQL column name.  Sorted longest-first at use time.
# Includes common plural forms so "brands", "regions", "categories" are matched.
_GROWTH_DIM_MAP: dict[str, str] = {
    'product categories': 'PRODUCT_CATEGORY',
    'product category':   'PRODUCT_CATEGORY',
    'product groups':     'PRODUCT_GROUP',
    'product group':      'PRODUCT_GROUP',
    'business units':     'BUSINESS_UNIT',
    'business unit':      'BUSINESS_UNIT',
    'customer segments':  'CUSTOMER_SEGMENT',
    'customer segment':   'CUSTOMER_SEGMENT',
    'salesperson':        'SALES_PERSON',
    'sales person':       'SALES_PERSON',
    'brands':             'BRAND',
    'brand':              'BRAND',
    'products':           'PRODUCT_GROUP',
    'product':            'PRODUCT_GROUP',
    'regions':            'REGION_NAME',
    'region':             'REGION_NAME',
    'categories':         'PRODUCT_CATEGORY',
    'category':           'PRODUCT_CATEGORY',
    'countries':          'COUNTRY',
    'country':            'COUNTRY',
    'segments':           'CUSTOMER_SEGMENT',
    'segment':            'CUSTOMER_SEGMENT',
    'clusters':           'CLUSTER',
    'cluster':            'CLUSTER',
    'cities':             'CITY',
    'city':               'CITY',
    'sbu':                'SBU',
    'gtm':                'GTM',
}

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

-- Q: What are the quarterly sales values for 2025?
-- User asked for a per-quarter BREAKDOWN for a specific year.
-- MUST use GROUP BY QUARTER + WHERE FISCAL_YEAR = 2025.
-- FORBIDDEN: SELECT SUM(SALES) AS Q1, SUM(SALES) AS Q2, ... (identical aggregates, no GROUP BY).
-- ALSO FORBIDDEN: UNION ALL with separate WHERE QUARTER='q1' blocks.
SELECT QUARTER, SUM(SALES) AS total_sales
FROM sales
WHERE FISCAL_YEAR = 2025
GROUP BY QUARTER
ORDER BY QUARTER;

-- Q: Show me Q1, Q2, Q3, Q4 sales for 2025.
-- Explicit quarter names in the question -> still use GROUP BY QUARTER, never UNION ALL.
-- FORBIDDEN: ... WHERE QUARTER='q1' UNION ALL ... WHERE QUARTER='q2' UNION ALL ...
SELECT QUARTER, SUM(SALES) AS total_sales
FROM sales
WHERE FISCAL_YEAR = 2025
GROUP BY QUARTER
ORDER BY QUARTER;

-- Q: What is the monthly gross margin for 2024?
-- User asked for a per-month BREAKDOWN for a specific year -> GROUP BY MONTH_NAME.
-- Calendar order via CASE; NEVER ORDER BY MONTH_NAME directly (alphabetical = wrong).
SELECT MONTH_NAME, SUM(GROSS_MARGIN) AS total_gross_margin
FROM sales
WHERE FISCAL_YEAR = 2024
GROUP BY MONTH_NAME
ORDER BY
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

-- Q: What is the total revenue?
-- "revenue" is a synonym for SALES -> use SUM(SALES). No filter -> NO WHERE clause.
SELECT SUM(SALES) AS total_revenue FROM sales;

-- Q: What is the gross margin %?
-- "gross margin %" is a derived metric: SUM(GROSS_MARGIN)/SUM(SALES)*100.
-- Always use NULLIF(SUM(SALES),0) to prevent divide-by-zero.
SELECT ROUND(SUM(GROSS_MARGIN) / NULLIF(SUM(SALES), 0) * 100, 2) AS gross_margin_pct
FROM sales;

-- Q: Show budget achievement % by SBU.
-- "budget achievement %" is a derived metric: SUM(SALES)/SUM(BUDGET)*100.
-- No filter mentioned -> NO WHERE clause.
SELECT SBU,
       ROUND(SUM(SALES) / NULLIF(SUM(BUDGET), 0) * 100, 2) AS budget_achievement_pct
FROM sales
GROUP BY SBU
ORDER BY budget_achievement_pct DESC;

-- Q: What is the average selling price by brand?
-- "average selling price" (ASP) is a derived metric: SUM(SALES)/SUM(BILLED_QUANTITY).
-- No filter mentioned -> NO WHERE clause.
SELECT BRAND,
       ROUND(SUM(SALES) / NULLIF(SUM(BILLED_QUANTITY), 0), 2) AS avg_selling_price
FROM sales
GROUP BY BRAND
ORDER BY avg_selling_price DESC
LIMIT 10;

-- Q: Show profitability by SBU.
-- "profitability" is a synonym for gross margin %. Derived: SUM(GROSS_MARGIN)/SUM(SALES)*100.
SELECT SBU,
       ROUND(SUM(GROSS_MARGIN) / NULLIF(SUM(SALES), 0) * 100, 2) AS gross_margin_pct
FROM sales
GROUP BY SBU
ORDER BY gross_margin_pct DESC;

-- Q: How many units were sold by product category?
-- "units sold" is a synonym for BILLED_QUANTITY. No filter -> NO WHERE clause.
SELECT PRODUCT_CATEGORY, SUM(BILLED_QUANTITY) AS total_units
FROM sales
GROUP BY PRODUCT_CATEGORY
ORDER BY total_units DESC;

-- Q: What is the total turnover for Q2 2024?
-- "turnover" is a synonym for SALES. User said "Q2" AND "2024" -> filter on both.
SELECT SUM(SALES) AS total_turnover
FROM sales
WHERE FISCAL_YEAR = 2024 AND LOWER(QUARTER) = 'q2';

-- Q: What is the average sales value per transaction?
-- "average <measure> per transaction/invoice/row" -> AVG(<measure>). NOT SUM/SUM.
-- ONLY "average selling price" / "ASP" / "per unit" / "per item"
--   -> SUM(SALES)/SUM(BILLED_QUANTITY) (those are different things).
SELECT ROUND(AVG(SALES), 2) AS avg_sales_per_transaction
FROM sales;

-- Q: Show total COGS by business unit.
-- "business unit" -> BUSINESS_UNIT column (NOT SBU — they are TWO DIFFERENT columns).
-- SBU examples: TSG, ESG, MSG, SSG. BUSINESS_UNIT is a separate categorization.
-- No filters mentioned -> NO WHERE clause.
SELECT BUSINESS_UNIT, SUM(COGS) AS total_cogs
FROM sales
GROUP BY BUSINESS_UNIT
ORDER BY total_cogs DESC;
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

-- Q: Show the gross margin % trend by quarter.
-- "gross margin %" is a derived metric: SUM(GROSS_MARGIN)/SUM(SALES)*100.
-- NULLIF prevents divide-by-zero. No filter -> NO WHERE clause.
SELECT CAST(FISCAL_YEAR AS TEXT) || '-' || QUARTER AS period,
       ROUND(SUM(GROSS_MARGIN) / NULLIF(SUM(SALES), 0) * 100, 2) AS value
FROM sales
GROUP BY FISCAL_YEAR, QUARTER
ORDER BY FISCAL_YEAR, QUARTER;

-- Q: Show monthly revenue trend.
-- "revenue" is a synonym for SALES. No filter -> NO WHERE clause.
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
"""


# ── Core helpers ──────────────────────────────────────────────────────────────

def _load_dictionary() -> dict:
    global _DICT_CACHE
    if _DICT_CACHE is not None:
        return _DICT_CACHE
    if not Path(DICT_FILE).exists():
        raise FileNotFoundError(
            f"'{DICT_FILE}' not found. Run  python excel_to_db.py  first."
        )
    with open(DICT_FILE, encoding="utf-8") as f:
        _DICT_CACHE = json.load(f)
    return _DICT_CACHE


def _load_glossary() -> dict:
    global _GLOSS_CACHE
    if _GLOSS_CACHE is not None:
        return _GLOSS_CACHE
    p = Path(GLOSSARY_FILE)
    _GLOSS_CACHE = json.load(open(p, encoding="utf-8")) if p.exists() else {}
    return _GLOSS_CACHE


# Indexes created by excel_to_db.py but not originally included
_EXTRA_INDEX_COLS = [
    "CITY", "MATERIAL_TYPE", "GTM",
    "PRODUCT_CATEGORY", "HALF_YEAR", "PRODUCT_GROUP",
]

def _ensure_indexes() -> None:
    """Add any missing DB indexes. Uses IF NOT EXISTS so it is always safe to call."""
    try:
        with sqlite3.connect(DB_FILE, timeout=5) as conn:
            for col in _EXTRA_INDEX_COLS:
                conn.execute(
                    f"CREATE INDEX IF NOT EXISTS idx_{col.lower()} "
                    f"ON {TABLE_NAME} ({col})"
                )
        _log.info("DB indexes verified.")
    except Exception as exc:
        _log.warning("Index check skipped (DB may not exist yet): %s", exc)


def _build_glossary_block(glossary: dict) -> str:
    """Format glossary.json into two prompt sections: synonyms and derived metrics."""
    if not glossary:
        return ""

    lines: list[str] = []

    synonyms = glossary.get("synonyms", {})
    if synonyms:
        # Invert: column -> list of user terms
        col_to_terms: dict[str, list[str]] = {}
        for term, col in synonyms.items():
            col_to_terms.setdefault(col, []).append(term)
        lines.append("BUSINESS GLOSSARY — user term → exact SQL column:")
        for col, terms in col_to_terms.items():
            lines.append(f"  {' / '.join(terms)}  →  {col}")

    derived = glossary.get("derived_metrics", {})
    if derived:
        lines.append("")
        lines.append(
            "DERIVED METRICS — when the user asks for these, use the exact formula shown.\n"
            "Always wrap the denominator in NULLIF(..., 0) to prevent divide-by-zero:"
        )
        for info in derived.values():
            syns = " / ".join(info.get("synonyms", []))
            lines.append(f"  {info['label']} ({syns})")
            lines.append(f"      → {info['formula']}")

    return "\n".join(lines)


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
    glossary_block = _build_glossary_block(_load_glossary())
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

{glossary_block}

KNOWN DISTINCT VALUES FOR KEY COLUMNS (use for exact WHERE filters):
{kv}

COLUMN DISAMBIGUATION — map these common user terms to the correct column:
  Customer type  ("corporate", "SMB", "retail", "cloud customers")              → CUSTOMER_SEGMENT
  Product type   ("hardware", "software", "service", "product type")            → MATERIAL_TYPE
  Channel / GTM  ("commercial IT", "consumer IT", "telco channel")              → GTM
  Division / SBU ("TSG", "ESG", "MSG", "SSG", "SBU", "strategic business unit", "division") → SBU
  Business unit  ("business unit", "BU")                                        → BUSINESS_UNIT
  Business model ("B2B", "run rate")                                            → GROUP_TYPE
  Brand names    (e.g. "Apple", "Dell", "Microsoft", "HP", "Huawei")           → BRAND

  CRITICAL — SBU and BUSINESS_UNIT are TWO DIFFERENT columns:
    "business unit" / "BU"             → BUSINESS_UNIT  (always, no exceptions)
    "SBU" / "strategic business unit"  → SBU            (always, no exceptions)
  Never use SBU when the user says "business unit"; never use BUSINESS_UNIT when the user says "SBU".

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
11. BREAKDOWN RULE: when the user asks for "quarterly", "monthly", "by region",
    "by brand", "per quarter", "per month" etc., you MUST use GROUP BY that
    dimension and return one row per group.
    ABSOLUTELY FORBIDDEN (both patterns produce wrong or redundant results):
      a) SELECT SUM(x) AS Q1, SUM(x) AS Q2, SUM(x) AS Q3 ... (no GROUP BY — wrong)
      b) SELECT SUM(x) ... WHERE QUARTER='q1' UNION ALL SELECT SUM(x) ... WHERE QUARTER='q2' ...
         (UNION ALL instead of GROUP BY — ALWAYS wrong; use GROUP BY QUARTER instead)
    ALWAYS CORRECT:
      "quarterly sales for 2025"         → WHERE FISCAL_YEAR=2025 GROUP BY QUARTER ORDER BY QUARTER
      "Q1, Q2, Q3, Q4 sales for 2025"   → WHERE FISCAL_YEAR=2025 GROUP BY QUARTER ORDER BY QUARTER
      "monthly margin for 2024"          → WHERE FISCAL_YEAR=2024 GROUP BY MONTH_NAME ORDER BY CASE...
      "total sales for 2025"             → WHERE FISCAL_YEAR=2025 (no GROUP BY needed)
12. GROUP BY MANDATORY: any SELECT that includes a dimension column (MONTH_NAME,
    QUARTER, BRAND, REGION_NAME, BUSINESS_UNIT, SBU, etc.) alongside ANY aggregate
    function (SUM/AVG/COUNT/MIN/MAX) MUST have GROUP BY that dimension column.
    WRONG:  SELECT MONTH_NAME, SUM(GROSS_MARGIN) FROM sales WHERE FISCAL_YEAR=2024 ORDER BY ...
    RIGHT:  SELECT MONTH_NAME, SUM(GROSS_MARGIN) FROM sales WHERE FISCAL_YEAR=2024
            GROUP BY MONTH_NAME ORDER BY ...
13. AVERAGE RULE: "average <measure>" or "average <measure> per transaction/invoice/row"
    → AVG(<measure>).  Example: "average sales per transaction" → AVG(SALES).
    ONLY "average selling price" / "ASP" / "per unit" / "per item"
    → SUM(SALES)/SUM(BILLED_QUANTITY).  These are different formulas — do not mix them.
14. TOTAL VALUE RULE: When the user asks "what could X be", "what is the X value",
    "give me X", "how much is X", "tell me the X" WITHOUT a breakdown dimension,
    ALWAYS return SELECT SUM(X) AS total_x FROM sales — NEVER a raw column dump.
    CORRECT: "what could the COGS value be" → SELECT SUM(COGS) AS total_cogs FROM sales;
    CORRECT: "give me the revenue"          → SELECT SUM(SALES) AS total_revenue FROM sales;
    WRONG:   SELECT COGS FROM sales LIMIT 100;   ← FORBIDDEN for value questions

EXAMPLES:
{_FEW_SHOTS}

Now write the SQL for the user's question. SQL only — nothing else."""


def _build_trend_system_prompt(dictionary: dict) -> str:
    """SQL prompt for time-series queries (trend + forecast).
    Requires the output to have exactly two columns: period and value."""
    kv = _known_values_block(dictionary)
    glossary_block = _build_glossary_block(_load_glossary())
    return f"""You are a SQL expert writing time-series aggregation queries for a business database.

TABLE: sales

DIMENSION COLUMNS: FISCAL_YEAR, QUARTER, HALF_YEAR, MONTH_NAME, PLANT, PROFIT_CENTER,
  CUSTOMER_SEGMENT, CLUSTER, COUNTRY, CITY, COMPANY, SBU, BUSINESS_UNIT, BRAND,
  PRODUCT_GROUP, PRODUCT_CATEGORY, PRODUCT, MATERIAL_TYPE, GTM, SUBGTM, PAYMENT_TYPE,
  SALES_PERSON, REGION_NAME, GROUP_TYPE, BILLING_TYPE, SALES_ORDER_TYPE, COUNTRY_BILLING

MEASURE COLUMNS: SALES, TRANSACTION_MARGIN, COGS, INVOICE_COUNT,
  GROSS_MARGIN, BILLED_QUANTITY, INVENTORY, BUDGET

{glossary_block}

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


def _sql_needs_group_by(sql: str) -> bool:
    """
    True when SELECT contains a known dimension column alongside an aggregate
    function but has no GROUP BY clause — a common model error that produces one
    wrong row instead of one row per group (e.g. SELECT MONTH_NAME, SUM(X) with
    no GROUP BY returns one row summed across everything).
    """
    if re.search(r'\bGROUP\s+BY\b', sql, re.IGNORECASE):
        return False
    if not re.search(r'\b(?:SUM|AVG|COUNT|MIN|MAX)\s*\(', sql, re.IGNORECASE):
        return False
    m = re.search(r'\bSELECT\b(.*?)\bFROM\b', sql, re.IGNORECASE | re.DOTALL)
    if not m:
        return False
    select_clause = m.group(1)
    return any(
        re.search(r'\b' + col + r'\b', select_clause, re.IGNORECASE)
        for col in PROMPT_DIM_COLS
    )


def _run_query(sql: str) -> list[dict]:
    """Execute SQL against company.db in read-only mode; return rows as dicts.
    Hard-capped at _MAX_ROWS to keep memory and UI rendering sane."""
    print(f"\n[SQL EXECUTED]\n{sql}\n", flush=True)
    uri = f"file:{DB_FILE}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(sql).fetchall()
    if len(rows) > _MAX_ROWS:
        print(f"[ROW CAP] {len(rows)} rows → capped to {_MAX_ROWS}", flush=True)
        rows = rows[:_MAX_ROWS]
    return [dict(row) for row in rows]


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
    if re.search(r'\b(?:19|20|21)\d{2}\b', question):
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


def _is_total_value_question(q: str) -> bool:
    """True when the question asks for a single scalar total, not a breakdown or listing."""
    ql = ' ' + q.strip().lower() + ' '
    if any(sig in ql for sig in _BREAKDOWN_SIGNALS):
        return False
    return any(phrase in ql for phrase in _TOTAL_VALUE_PHRASES)


def _sql_is_raw_measure_dump(sql: str) -> bool:
    """
    True when the SQL SELECT clause contains a bare measure column with no aggregate.
    e.g. SELECT COGS FROM sales → True
         SELECT SUM(COGS) FROM sales → False
         SELECT * FROM sales → True
    """
    s = sql.upper()
    m = re.search(r'SELECT\s+(.*?)\s+FROM\b', s, re.DOTALL)
    if not m:
        return False
    select_clause = m.group(1).strip()
    if select_clause == '*':
        return True
    if re.search(r'\b(SUM|AVG|MIN|MAX|COUNT)\s*\(', select_clause):
        return False
    tokens = set(re.split(r'[\s,()]+', select_clause))
    return bool(tokens & MEASURE_COLS)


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

    # ── UNION ALL guard ───────────────────────────────────────────────────────
    # UNION ALL with per-quarter/per-month WHERE clauses is always wrong for a
    # breakdown query — regenerate once and ask for GROUP BY instead.
    if re.search(r'\bUNION\s+ALL\b', sql, re.IGNORECASE):
        print("[UNION ALL GUARD] UNION ALL detected; requesting GROUP BY rewrite...", flush=True)
        union_msgs = [
            {"role": "system",    "content": system_prompt},
            {"role": "user",      "content": question},
            {"role": "assistant", "content": raw},
            {"role": "user",      "content":
             "Do NOT use UNION or UNION ALL. "
             "Use a single SELECT with GROUP BY to produce one row per group. "
             "Return ONLY the corrected SQL."},
        ]
        try:
            raw2 = _llm(union_msgs)
            sql2 = _extract_sql(raw2)
            if _is_safe_sql(sql2) and not re.search(r'\bUNION\b', sql2, re.IGNORECASE):
                sql = sql2
                raw = raw2
        except Exception:
            pass

    # ── GROUP BY guard ────────────────────────────────────────────────────────
    # If the model returned a SELECT with a dimension column + aggregate but no
    # GROUP BY, regenerate once with an explicit correction instruction.
    if _sql_needs_group_by(sql):
        print("[GROUP BY GUARD] Missing GROUP BY detected. Regenerating...", flush=True)
        fix_msgs = [
            {"role": "system",    "content": system_prompt},
            {"role": "user",      "content": question},
            {"role": "assistant", "content": raw},
            {"role": "user",      "content":
             "Your SQL selects a dimension column (e.g. MONTH_NAME, QUARTER, BRAND) "
             "alongside an aggregate function (SUM/AVG) but is missing GROUP BY. "
             "Add GROUP BY <dimension_column> before ORDER BY. "
             "Return ONLY the corrected SQL."},
        ]
        try:
            raw2 = _llm(fix_msgs)
            sql2 = _extract_sql(raw2)
            if _is_safe_sql(sql2) and not _sql_needs_group_by(sql2):
                sql = sql2
                raw = raw2
        except Exception:
            pass  # fall through with original SQL

    # ── Missing-aggregate guard ───────────────────────────────────────────────
    # "what could the COGS value be" → model may emit SELECT COGS FROM sales LIMIT 100
    # instead of SELECT SUM(COGS). Catch bare measure-column selects for value questions.
    if _is_total_value_question(question) and _sql_is_raw_measure_dump(sql):
        print("[AGGREGATE GUARD] Raw column dump for value question. Regenerating...", flush=True)
        agg_msgs = [
            {"role": "system",    "content": system_prompt},
            {"role": "user",      "content": question},
            {"role": "assistant", "content": raw},
            {"role": "user",      "content":
             "The user asked for a single total, not a list of rows. "
             "Return ONLY a SELECT SUM(<measure>) AS total_<measure> FROM sales statement "
             "with no GROUP BY. Example: SELECT SUM(COGS) AS total_cogs FROM sales;"},
        ]
        try:
            raw2 = _llm(agg_msgs)
            sql2 = _extract_sql(raw2)
            if _is_safe_sql(sql2) and not _sql_is_raw_measure_dump(sql2):
                sql = sql2
                raw = raw2
        except Exception:
            pass  # fall through; post-execution guard in _answer_lookup will catch it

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
        """Friendly label from an aliased name or unaliased SQL expression.

        Handles: total_sales → 'Sales', SUM(SALES) → 'Sales',
                 AVG(GROSS_MARGIN) → 'Gross Margin',
                 ROUND(AVG(GROSS_MARGIN), 2) → 'Gross Margin'.
        """
        # Unaliased SQL function: SUM(SALES), AVG(GROSS_MARGIN), ROUND(AVG(...), 2)
        m = re.search(r'\b(?:sum|avg|count|max|min)\s*\(([^()]+)\)', col.lower())
        if m:
            return m.group(1).strip().replace("_", " ").title()
        # Aliased name: strip aggregation prefix
        s = col
        for prefix in ("total_", "sum_", "avg_", "average_", "max_", "min_", "count_"):
            if col.lower().startswith(prefix):
                s = col[len(prefix):]
                break
        return s.replace("_", " ").title()

    def _scalar_sentence(col: str, value) -> str:
        """Correctly-worded scalar sentence: total / average / bare metric name."""
        lower = col.strip().lower()
        val_str = _fmt_value(col.upper(), value)
        label   = _col_label(col)
        # Ratio / percentage / derived metric — no aggregate prefix
        if any(x in lower for x in ('_pct', 'pct', 'percentage', '_ratio', 'ratio', 'achievement')):
            return f"{label} is {val_str}."
        # Average (unaliased expression or aliased)
        if re.search(r'\bavg\s*\(', lower) or lower.startswith(('avg_', 'average_')):
            return f"The average {label} is {val_str}."
        # Default: sum / total
        return f"The total {label} is {val_str}."

    # Single scalar result
    if len(rows) == 1 and len(cols) == 1:
        col = cols[0]
        return _scalar_sentence(col, rows[0][col])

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
                    "lookup, trend, forecast, analysis.\n"
                    "- lookup:   a specific value, ranking, or snapshot — "
                    "e.g. 'total sales for 2025', 'top 5 brands', 'highest city'\n"
                    "- trend:    how a metric changed across MULTIPLE time periods — "
                    "e.g. 'sales trend', 'monthly growth', 'quarterly breakdown over years'\n"
                    "- forecast: EXPLICITLY asks for a prediction of a FUTURE value — "
                    "e.g. 'forecast next quarter', 'predict next year sales'\n"
                    "- analysis: requests to summarize, analyze, give insights, explain "
                    "performance, or suggest improvements — "
                    "e.g. 'summarize sales', 'analyze COGS', 'how can we improve margins', "
                    "'what is driving revenue', 'tell me about our performance'\n"
                    "KEY RULE: 'total X for [year/quarter]' = lookup, NOT forecast.\n"
                    "Reply with ONE word only."
                ),
            },
            {"role": "user", "content": question},
        ]).lower()
        for word in ("forecast", "analysis", "trend", "lookup"):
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

    # Analysis check: summarize / analyze / improve / insights requests.
    # Must come before trend/lookup so "summarize the trend" → analysis, not trend.
    elif any(kw in q for kw in _ANALYSIS_TRIGGER_KWS):
        intent = "analysis"

    # Breakdown-with-year: "quarterly/monthly values for 2025" → LOOKUP (not trend).
    # A per-period breakdown scoped to a specific year is a grouped lookup query.
    # Explicit trend/yoy/growth keywords override this to the trend path.
    elif (
        re.search(r'\b(quarterly|monthly|annually|per quarter|per month|by quarter|by month|by year)\b', q)
        and re.search(r'\b(?:19|20|21)\d{2}\b', q)
        and not re.search(r'\b(trend|over time|year over year|yoy|historically|growth|evolved|changed over)\b', q)
    ):
        intent = "lookup"

    elif any(kw in q for kw in _TREND_KWS):
        intent = "trend"

    elif (
        # "total / average / how much / what is X" = lookup, no year reference required.
        # By this point no trend keyword matched, so the LLM is never needed for these.
        re.search(r'\b(total|sum|average|avg|how much|what is)\b', q)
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


# ── Analysis path helpers ─────────────────────────────────────────────────────

def _ana_extract_numbers(text: str) -> list[float]:
    """Pull all numeric values from a bullet string."""
    result: list[float] = []
    for raw in re.findall(r'[-+]?\$?[\d,]+(?:\.\d+)?%?', text):
        cleaned = raw.replace(',', '').replace('$', '').replace('%', '')
        try:
            result.append(float(cleaned))
        except ValueError:
            pass
    return result


def _ana_number_grounded(num: float, facts: dict) -> bool:
    """True when num matches any fact value within 3% relative tolerance."""
    if abs(num) <= 10 and num == int(num):
        return True  # ordinal / rank / small count
    if 1990 <= num <= 2100 and num == int(num):
        return True  # fiscal year / calendar year labels
    for v in facts.values():
        if isinstance(v, str):
            continue
        try:
            fv = float(v)
            denom = abs(fv) if abs(fv) > 1e-9 else 1.0
            if abs(num - fv) / denom * 100 <= 3.0:
                return True
            for scale in (1e9, 1e6, 1e3):
                if abs(fv) > scale / 20 and abs(num - fv / scale) / max(abs(fv / scale), 1e-9) * 100 <= 3.0:
                    return True
        except (TypeError, ValueError):
            pass
    return False


def _ana_bullet_grounded(bullet: str, facts: dict) -> bool:
    nums = _ana_extract_numbers(bullet)
    return all(_ana_number_grounded(n, facts) for n in nums)


def _build_analysis_insights(facts: dict, n_insights: int, n_obs: int) -> list[str]:
    """
    LLM-phrases a headline + insight bullets + observations grounded in pre-computed facts.
    Returns list where item[0] is the headline, items[1..n_insights] are detail bullets,
    and item[-1] is the cautious observation.  Every number is verified against facts.
    """
    from insights import _ANALYST_SYSTEM_PROMPT  # shared executive-analyst style prompt

    m_label = facts.get("measure", "the metric")
    facts_text = "\n".join(
        f"- {k.replace('_', ' ')}: {v}"
        for k, v in facts.items()
        if v is not None and k != "measure"
    )
    total_lines = 1 + n_insights + n_obs          # headline + insights + observations
    prompt = (
        f"Facts for {m_label}:\n{facts_text}\n\n"
        f"Output exactly {total_lines} lines:\n"
        f"  Line 1          : headline (no '•' prefix) — metric + strongest finding + key number.\n"
        f"  Lines 2–{1 + n_insights}: one '•' insight bullet each — use comparisons, shares, gaps, trends.\n"
        f"  Lines {1 + n_insights + 1}–{total_lines}: one '•' cautious observation each — cite a specific fact, "
        f"use 'may'/'suggests'/'consider', no empty encouragement.\n"
        f"Use ONLY the numbers above. No invented figures."
    )
    raw_bullets: list[str] = []
    try:
        resp = ollama.chat(
            model=_INSIGHT_MODEL,
            messages=[
                {"role": "system", "content": _ANALYST_SYSTEM_PROMPT},
                {"role": "user",   "content": prompt},
            ],
            options={"temperature": 0, "num_predict": 480, "keep_alive": "30m"},
        )
        raw = resp["message"]["content"].strip()
        for line in raw.splitlines():
            line = re.sub(r'^[•\-\*\d]+[\.\)]\s*', '', line.strip()).strip()
            if len(line) > 10:
                raw_bullets.append(line)
    except Exception:
        pass

    # Verify; drop any bullet whose numbers are not all grounded in facts
    return [b for b in raw_bullets if _ana_bullet_grounded(b, facts)][:total_lines]


# ── Analysis answer builder ────────────────────────────────────────────────────

def _answer_analysis(question: str, intent_info: dict, dictionary: dict) -> dict:
    """
    ANALYSIS path: run a battery of 5 read-only SQL queries and synthesize a
    grounded mini-report.  All numbers come from Python/SQL — no LLM invents data.

    Output:
      answer  — one-line summary + markdown fact tables (overall, trend, dimensions)
      series  — fiscal-year series fed to the line chart
      insights — 4-6 grounded bullets + 1 cautious observation
    """
    measure = intent_info.get("measure", "SALES")
    m_label = measure.replace("_", " ").title()
    result  = {
        "answer": "", "sql": "", "rows": [],
        "series": [], "intent": "analysis", "error": None,
        "insights": [],
    }

    def _q(sql: str) -> list[dict]:
        try:
            return _run_query(sql)
        except Exception:
            return []

    # ── 1. Grand total ────────────────────────────────────────────────────────
    grand_sql  = f"SELECT SUM({measure}) AS grand_total FROM {TABLE_NAME}"
    grand_rows = _q(grand_sql)
    grand_total = 0.0
    if grand_rows and grand_rows[0].get("grand_total") is not None:
        try:
            grand_total = float(grand_rows[0]["grand_total"])
        except (TypeError, ValueError):
            pass

    result["sql"]  = grand_sql
    result["rows"] = grand_rows

    if grand_total == 0.0:
        result["answer"] = f"No {m_label} data found in the database."
        return result

    def _pct(v: float) -> str:
        return f"{v / grand_total * 100:.1f}%" if abs(grand_total) > 1e-9 else "—"

    # ── 2. Trend by fiscal year ────────────────────────────────────────────────
    year_rows = _q(
        f"SELECT FISCAL_YEAR, SUM({measure}) AS val "
        f"FROM {TABLE_NAME} GROUP BY FISCAL_YEAR ORDER BY FISCAL_YEAR"
    )
    series: list[dict] = []
    for row in year_rows:
        try:
            series.append({"period": str(row["FISCAL_YEAR"]), "value": float(row["val"])})
        except (TypeError, ValueError):
            pass
    result["series"] = series

    # ── 3. By region ──────────────────────────────────────────────────────────
    region_rows = _q(
        f"SELECT REGION_NAME, SUM({measure}) AS val "
        f"FROM {TABLE_NAME} GROUP BY REGION_NAME ORDER BY val DESC"
    )

    # ── 4. Top 5 brands ───────────────────────────────────────────────────────
    brand_rows = _q(
        f"SELECT BRAND, SUM({measure}) AS val "
        f"FROM {TABLE_NAME} GROUP BY BRAND ORDER BY val DESC LIMIT 5"
    )

    # ── 5. By customer segment ────────────────────────────────────────────────
    seg_rows = _q(
        f"SELECT CUSTOMER_SEGMENT, SUM({measure}) AS val "
        f"FROM {TABLE_NAME} GROUP BY CUSTOMER_SEGMENT ORDER BY val DESC"
    )

    # ── 6. By quarter (seasonality) ───────────────────────────────────────────
    qtr_rows = _q(
        f"SELECT QUARTER, SUM({measure}) AS val "
        f"FROM {TABLE_NAME} GROUP BY QUARTER ORDER BY val DESC"
    )

    # ── Build markdown answer ──────────────────────────────────────────────────
    lines: list[str] = [
        f"**{m_label} Analysis** — Overall total: **{_fmt_value(measure, grand_total)}**",
        "",
    ]

    if year_rows:
        lines.append("**Trend by Fiscal Year**")
        prev_val: float | None = None
        for row in year_rows:
            try:
                yr  = row.get("FISCAL_YEAR", "?")
                val = float(row["val"])
            except (TypeError, ValueError):
                continue
            chg = ""
            if prev_val is not None and abs(prev_val) > 1e-9:
                pct = (val - prev_val) / abs(prev_val) * 100
                arrow = "▲" if pct >= 0 else "▼"
                chg = f"  {arrow} {abs(pct):.1f}%"
            lines.append(f"  {yr}: {_fmt_value(measure, val)}{chg}")
            prev_val = val
        lines.append("")

    if region_rows:
        lines.append("**By Region** (high → low)")
        for row in region_rows:
            try:
                name = str(row.get("REGION_NAME") or "Unknown")
                val  = float(row["val"])
            except (TypeError, ValueError):
                continue
            lines.append(f"  {name}: {_fmt_value(measure, val)}  ({_pct(val)})")
        lines.append("")

    if brand_rows:
        lines.append(f"**Top 5 Brands by {m_label}**")
        for i, row in enumerate(brand_rows, 1):
            try:
                name = str(row.get("BRAND") or "Unknown")
                val  = float(row["val"])
            except (TypeError, ValueError):
                continue
            lines.append(f"  {i}. {name}: {_fmt_value(measure, val)}  ({_pct(val)})")
        lines.append("")

    if seg_rows:
        lines.append("**By Customer Segment**")
        for row in seg_rows:
            try:
                name = str(row.get("CUSTOMER_SEGMENT") or "Unknown")
                val  = float(row["val"])
            except (TypeError, ValueError):
                continue
            lines.append(f"  {name}: {_fmt_value(measure, val)}  ({_pct(val)})")
        lines.append("")

    if qtr_rows:
        lines.append("**By Quarter** (all-time aggregate, high → low)")
        for row in qtr_rows:
            try:
                qtr = str(row.get("QUARTER") or "?")
                val = float(row["val"])
            except (TypeError, ValueError):
                continue
            lines.append(f"  {qtr}: {_fmt_value(measure, val)}  ({_pct(val)})")
        lines.append("")

    result["answer"] = "\n".join(lines)

    # ── Compute grounded facts for LLM phrasing ────────────────────────────────
    facts: dict = {"measure": m_label, "grand_total": round(grand_total, 2)}

    if len(series) >= 2:
        first_val = series[0]["value"]
        last_val  = series[-1]["value"]
        facts["trend_first_year"]  = series[0]["period"]
        facts["trend_first_value"] = round(first_val, 2)
        facts["trend_last_year"]   = series[-1]["period"]
        facts["trend_last_value"]  = round(last_val, 2)
        if abs(first_val) > 1e-9:
            facts["trend_pct_change"] = round((last_val - first_val) / abs(first_val) * 100, 1)
        facts["trend_direction"] = (
            "rising" if last_val > first_val else ("falling" if last_val < first_val else "flat")
        )
        best_pt  = max(series, key=lambda x: x["value"])
        worst_pt = min(series, key=lambda x: x["value"])
        facts["best_year"]        = best_pt["period"]
        facts["best_year_value"]  = round(best_pt["value"], 2)
        facts["worst_year"]       = worst_pt["period"]
        facts["worst_year_value"] = round(worst_pt["value"], 2)

    if region_rows:
        try:
            top_r    = region_rows[0]
            bot_r    = region_rows[-1]
            top_rval = float(top_r["val"])
            bot_rval = float(bot_r["val"])
            facts["top_region"]        = top_r.get("REGION_NAME", "")
            facts["top_region_value"]  = round(top_rval, 2)
            facts["top_region_pct"]    = round(top_rval / grand_total * 100, 1)
            facts["region_count"]      = len(region_rows)
            if len(region_rows) > 1:
                facts["bottom_region"]       = bot_r.get("REGION_NAME", "")
                facts["bottom_region_value"] = round(bot_rval, 2)
                facts["bottom_region_pct"]   = round(bot_rval / grand_total * 100, 1)
        except (TypeError, ValueError):
            pass

    if brand_rows:
        try:
            top_b    = brand_rows[0]
            top_bval = float(top_b["val"])
            facts["top_brand"]        = top_b.get("BRAND", "")
            facts["top_brand_value"]  = round(top_bval, 2)
            facts["top_brand_pct"]    = round(top_bval / grand_total * 100, 1)
            if len(brand_rows) >= 3:
                top3 = sum(float(r["val"]) for r in brand_rows[:3])
                facts["top3_brand_pct"] = round(top3 / grand_total * 100, 1)
            n_brands = _q(f"SELECT COUNT(DISTINCT BRAND) AS n FROM {TABLE_NAME}")
            if n_brands:
                facts["brand_count"] = int(n_brands[0]["n"])
        except (TypeError, ValueError):
            pass

    if seg_rows:
        try:
            top_s    = seg_rows[0]
            top_sval = float(top_s["val"])
            facts["top_segment"]       = top_s.get("CUSTOMER_SEGMENT", "")
            facts["top_segment_value"] = round(top_sval, 2)
            facts["top_segment_pct"]   = round(top_sval / grand_total * 100, 1)
        except (TypeError, ValueError):
            pass

    if qtr_rows:
        try:
            facts["best_quarter"]        = qtr_rows[0].get("QUARTER", "")
            facts["best_quarter_value"]  = round(float(qtr_rows[0]["val"]), 2)
            facts["worst_quarter"]       = qtr_rows[-1].get("QUARTER", "")
            facts["worst_quarter_value"] = round(float(qtr_rows[-1]["val"]), 2)
        except (TypeError, ValueError):
            pass

    result["insights"] = _build_analysis_insights(facts, n_insights=5, n_obs=1)
    return result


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

    # ── Post-execution aggregate fallback ────────────────────────────────────
    # If the LLM still returned a raw row dump (>50 rows) for a "value/total/how much"
    # question, build the SUM query directly in Python — no LLM round-trip needed.
    if (
        _is_total_value_question(question)
        and len(rows) > 50
        and 'GROUP BY' not in sql.upper()
        and _sql_is_raw_measure_dump(sql)
    ):
        print("[AGGREGATE FALLBACK] >50 rows for value question; building SUM query.", flush=True)
        measure_keys = [k.upper() for k in rows[0].keys() if k.upper() in MEASURE_COLS]
        if measure_keys:
            select_parts = [f"SUM({col}) AS total_{col.lower()}" for col in measure_keys]
            agg_sql = f"SELECT {', '.join(select_parts)} FROM sales"
            # Preserve any WHERE clause from the original SQL
            where_match = re.search(r'\bWHERE\b(.*?)(?:\bGROUP\b|\bORDER\b|\bLIMIT\b|$)',
                                    sql, re.IGNORECASE | re.DOTALL)
            if where_match:
                agg_sql += f" WHERE{where_match.group(1).rstrip()}"
            try:
                agg_rows = _run_query(agg_sql)
                if agg_rows and not _is_null_result(agg_rows):
                    sql  = agg_sql
                    rows = agg_rows
                    result["sql"]  = sql
                    result["rows"] = rows
            except Exception:
                pass  # keep original rows; will be formatted as-is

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

    # Lead-in is built entirely from structured data — no LLM, no invented text.
    measure_label  = intent_info.get("measure",  "Value").replace("_", " ").title()
    time_dim_label = intent_info.get("time_dim", "Period").replace("_", " ").title()
    lead_in = f"Here is the {measure_label} trend by {time_dim_label}:"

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
    if re.search(r"\b(?:19|20|21)\d{2}\b", raw):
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


# ── Dimension-growth path ─────────────────────────────────────────────────────

def _detect_growth_dimension_question(q_lower: str) -> str | None:
    """
    Return the SQL column name if the question is a 'which X will/is likely to grow'
    question. Returns None for generic forecasts or non-growth questions.
    """
    if not any(indicator in q_lower for indicator in _GROWTH_INDICATORS):
        return None
    for phrase in sorted(_GROWTH_DIM_MAP, key=len, reverse=True):
        if re.search(r'\b' + re.escape(phrase) + r'\b', q_lower):
            return _GROWTH_DIM_MAP[phrase]
    return None


def _build_dimension_growth_sql(dim_col: str, measure: str) -> str:
    """
    Build SQL that compares first vs last fiscal year per group and ranks by growth %.
    Entirely Python-built — no LLM touches this SQL.
    """
    return (
        f"SELECT\n"
        f"    f.{dim_col},\n"
        f"    f.s                                                        AS base_sales,\n"
        f"    l.s                                                        AS recent_sales,\n"
        f"    ROUND((l.s - f.s) / NULLIF(ABS(f.s), 0) * 100, 2)       AS growth_pct\n"
        f"FROM (\n"
        f"    SELECT {dim_col}, SUM({measure}) AS s\n"
        f"    FROM {TABLE_NAME}\n"
        f"    WHERE FISCAL_YEAR = (SELECT MIN(FISCAL_YEAR) FROM {TABLE_NAME})\n"
        f"    GROUP BY {dim_col}\n"
        f") f\n"
        f"JOIN (\n"
        f"    SELECT {dim_col}, SUM({measure}) AS s\n"
        f"    FROM {TABLE_NAME}\n"
        f"    WHERE FISCAL_YEAR = (SELECT MAX(FISCAL_YEAR) FROM {TABLE_NAME})\n"
        f"    GROUP BY {dim_col}\n"
        f") l ON f.{dim_col} = l.{dim_col}\n"
        f"WHERE f.s <> 0 AND l.s <> 0\n"
        f"ORDER BY growth_pct DESC\n"
        f"LIMIT 10"
    )


def _answer_dimension_growth(
    question: str, dim_col: str, measure: str, dictionary: dict
) -> dict:
    """
    Rank groups in dim_col by first-vs-last fiscal year growth of measure.
    SQL is built entirely in Python.  The LLM writes NO numbers and NO SQL here.
    """
    result = {
        "answer": "", "sql": "", "rows": [],
        "series": [], "intent": "forecast", "error": None,
    }

    # Guard: need at least 2 distinct years for a meaningful growth comparison.
    try:
        yr = _run_query(
            f"SELECT MIN(FISCAL_YEAR) AS fy, MAX(FISCAL_YEAR) AS ly, "
            f"COUNT(DISTINCT FISCAL_YEAR) AS n FROM {TABLE_NAME}"
        )
    except Exception as exc:
        result["error"] = f"Year-range query failed: {exc}"
        result["answer"] = _user_error_msg(str(exc))
        return result

    first_year = yr[0]["fy"] if yr else None
    last_year  = yr[0]["ly"] if yr else None
    n_years    = yr[0]["n"]  if yr else 0

    if n_years < 2:
        result["answer"] = (
            f"Only {n_years} fiscal year{'s' if n_years != 1 else ''} of data found. "
            "Need at least 2 years to compute historical growth by dimension."
        )
        return result

    sql = _build_dimension_growth_sql(dim_col, measure)
    result["sql"] = sql

    try:
        rows = _run_query(sql)
    except Exception as exc:
        result["error"] = f"Growth query failed: {exc}"
        result["answer"] = _user_error_msg(str(exc))
        return result

    result["rows"] = rows

    dim_label     = dim_col.replace("_", " ").title()
    measure_label = measure.replace("_", " ").title()

    if not rows:
        result["answer"] = (
            f"No {dim_label} groups had data in both {first_year} and {last_year}. "
            "Insufficient history to rank by growth."
        )
        return result

    # Build answer directly from data — no LLM, no invented text.
    lines = [
        f"Ranked {dim_label} by {measure_label} growth ({first_year} → {last_year}).",
        "Based on historical data only — not a guarantee of future performance.",
        "",
    ]
    for i, row in enumerate(rows, 1):
        dim_val    = row.get(dim_col, "?")
        base       = row.get("base_sales")
        recent     = row.get("recent_sales")
        pct        = row.get("growth_pct")
        base_str   = _fmt_value(measure, base)   if base   is not None else "N/A"
        recent_str = _fmt_value(measure, recent) if recent is not None else "N/A"
        pct_str    = f"{float(pct):+.2f}%"       if pct    is not None else "N/A"
        lines.append(
            f"{i:>3}. {str(dim_val):<30}  growth: {pct_str:>10}  "
            f"({first_year}: {base_str}  →  {last_year}: {recent_str})"
        )

    result["answer"] = "\n".join(lines)
    return result


# ── Pareto / contribution path ────────────────────────────────────────────────

_PARETO_CONTRIBUTION_KWS = [
    'contribute', 'contributes', 'contributing',
    'account for', 'accounts for', 'accounting for',
    'responsible for', 'pareto', '80/20', '80-20',
]


def _detect_pareto_question(q_lower: str) -> tuple[str | None, float]:
    """
    Return (dim_col, threshold_pct) if the question asks which groups
    contribute to N% of a measure (Pareto / 80-20 analysis).
    Requires a contribution keyword AND a percentage OR explicit pareto/80-20 trigger.
    Returns (None, 0.0) otherwise.
    """
    pct_m          = re.search(r'(\d+)\s*%', q_lower)
    pareto_trigger = any(kw in q_lower for kw in ('pareto', '80/20', '80-20'))

    if not pct_m and not pareto_trigger:
        return None, 0.0
    if not any(kw in q_lower for kw in _PARETO_CONTRIBUTION_KWS):
        return None, 0.0

    for phrase in sorted(_GROWTH_DIM_MAP, key=len, reverse=True):
        if re.search(r'\b' + re.escape(phrase) + r'\b', q_lower):
            threshold = float(pct_m.group(1)) if pct_m else 80.0
            return _GROWTH_DIM_MAP[phrase], threshold

    return None, 0.0


def _answer_pareto(
    question: str, dim_col: str, threshold: float, measure: str, dictionary: dict
) -> dict:
    """
    Compute which dim_col groups cumulatively account for threshold% of measure.
    Sorted descending; cumulative % computed in Python — LLM is not involved.
    """
    alias = f"total_{measure.lower()}"
    sql = (
        f"SELECT {dim_col}, SUM({measure}) AS {alias}\n"
        f"FROM {TABLE_NAME}\n"
        f"GROUP BY {dim_col}\n"
        f"ORDER BY {alias} DESC"
    )
    result = {
        "answer": "", "sql": sql, "rows": [],
        "series": [], "intent": "lookup", "error": None,
    }

    try:
        rows = _run_query(sql)
    except Exception as exc:
        result["error"] = f"Pareto query failed: {exc}"
        result["answer"] = _user_error_msg(str(exc))
        return result

    if not rows:
        result["answer"] = "No data found for that query."
        return result

    grand_total = sum(float(row.get(alias) or 0) for row in rows)
    if abs(grand_total) < 1e-9:
        result["answer"] = "Total is zero — cannot compute contribution percentages."
        return result

    # Walk sorted rows, accumulating until we hit the threshold
    cumulative    = 0.0
    pareto_rows: list[dict] = []
    reached       = False
    for row in rows:
        val        = float(row.get(alias) or 0)
        cumulative += val
        share_pct  = val        / grand_total * 100
        cum_pct    = cumulative / grand_total * 100
        pareto_rows.append({
            dim_col:          row[dim_col],
            alias:            val,
            "share_pct":      round(share_pct, 2),
            "cumulative_pct": round(cum_pct,   2),
        })
        if cum_pct >= threshold:
            reached = True
            break

    result["rows"] = pareto_rows

    dim_label     = dim_col.replace("_", " ").title()
    measure_label = measure.replace("_", " ").title()
    header = (
        f"{len(pareto_rows)} {dim_label}(s) account for {threshold:.0f}%"
        f" of total {measure_label}."
        if reached else
        f"All {len(pareto_rows)} {dim_label}(s) shown — cumulative {measure_label}"
        f" does not reach {threshold:.0f}%."
    )
    lines = [
        header,
        f"Grand total {measure_label}: {_fmt_value(measure, grand_total)}",
        "",
    ]
    for i, row in enumerate(pareto_rows, 1):
        dim_val  = row.get(dim_col, "?")
        val      = row[alias]
        share    = row["share_pct"]
        cum      = row["cumulative_pct"]
        val_str  = _fmt_value(measure, val)
        lines.append(
            f"{i:>3}. {str(dim_val):<30}  {val_str:>20}"
            f"  share: {share:>6.2f}%  cumulative: {cum:>6.2f}%"
        )

    result["answer"] = "\n".join(lines)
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
                        "GREETING     — social openers and closers ONLY: 'hi', 'hello', 'thanks',\n"
                        "               'bye', 'good morning', 'how are you'. Short social phrases.\n"
                        "META         — questions about the chatbot's capabilities:\n"
                        "               'what can you do?', 'what questions can I ask?'\n"
                        "DATA         — ANY question that references company sales data, OR asks\n"
                        "               to summarize, analyze, give insights, explain, compare,\n"
                        "               break down, advise on, or improve something about the data.\n"
                        "               Metrics: sales, revenue, margin, COGS, inventory, budget,\n"
                        "               quantities, invoices, products, brands, regions, trends.\n"
                        "               If the user requests insights, a summary, or analysis in\n"
                        "               the context of business data — even partially — it is DATA.\n"
                        "OUT_OF_SCOPE — questions about the real world with NO connection to\n"
                        "               company sales data: weather, geography, history, science,\n"
                        "               news, sports, math, general trivia.\n\n"
                        "CRITICAL examples:\n"
                        "'What is total value also give me 4 insights' → DATA\n"
                        "'Give me insights or summarization of COGS'   → DATA\n"
                        "'Summarize the sales performance'              → DATA\n"
                        "'What is the capital of France?'              → OUT_OF_SCOPE\n"
                        "'Who is the president?'                       → OUT_OF_SCOPE\n"
                        "Reply with ONE word only."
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


# ── Conversation memory helpers ───────────────────────────────────────────────

def _is_followup(question: str) -> bool:
    """Return True if the question is a follow-up that requires prior context to answer."""
    q = question.strip().lower().rstrip('?.,!')
    words = q.split()
    if not words:
        return False

    # Starts with a conjunction or demonstrative ("and sales for...", "those brands")
    if words[0] in _FOLLOWUP_START_WORDS:
        return True

    # Starts with an explicit follow-up phrase ("what about 2024", "same for India")
    for phrase in _FOLLOWUP_START_PHRASES:
        if q.startswith(phrase):
            return True

    # Pure dimension pivot without a measure word: "by region", "per brand"
    if q.startswith(('by ', 'per ')):
        if not any(m in q for m in _FOLLOWUP_MEASURE_WORDS):
            return True

    # "break it down by..." signals a grouping follow-up
    if 'break it down' in q or 'break down by' in q:
        return True

    return False


def _rewrite_followup(question: str, context: list[dict]) -> str:
    """
    Expand a follow-up question into a self-contained question using the most
    recent context turn {question, sql}.  Returns the rewritten question, or
    the original if the LLM call fails or returns something unusable.
    """
    if not context:
        return question

    last = context[-1]
    prev_q   = last.get("question", "")
    prev_sql = last.get("sql", "")
    if not prev_q:
        return question

    ctx_lines = [f'Previous question: "{prev_q}"']
    if prev_sql:
        ctx_lines.append(f"Previous SQL: {prev_sql}")
    ctx_block = "\n".join(ctx_lines)

    try:
        rewritten = _llm([
            {
                "role": "system",
                "content": (
                    "You are a question rewriter for a business data chatbot.\n"
                    "Rewrite the follow-up into a complete, self-contained question.\n\n"
                    "Rules:\n"
                    "1. Keep the same measure (sales, margin, COGS, etc.) unless the "
                    "follow-up explicitly changes it.\n"
                    "2. If the follow-up specifies a different year/quarter/month, use "
                    "ONLY that new time period — never merge old and new time filters.\n"
                    "3. If the follow-up asks 'by X' or 'break it down by X', add that "
                    "grouping dimension to the rewritten question.\n"
                    "4. Keep other dimension filters (country, brand, SBU, etc.) from "
                    "the original UNLESS the follow-up explicitly changes them.\n"
                    "5. Return ONLY the rewritten question — no explanation, no quotes.\n\n"
                    "Examples:\n"
                    "  Prev: 'total sales for 2025'  |  Follow-up: 'what about 2024'\n"
                    "  Output: What is the total sales for 2024?\n\n"
                    "  Prev: 'total sales for 2024'  |  Follow-up: 'break it down by region'\n"
                    "  Output: Show total sales for 2024 broken down by region\n\n"
                    "  Prev: 'top 5 brands by margin in India'  |  Follow-up: 'same for Saudi Arabia'\n"
                    "  Output: Top 5 brands by margin in Saudi Arabia\n\n"
                    f"{ctx_block}"
                ),
            },
            {"role": "user", "content": f'Follow-up: "{question}"'},
        ])
        rewritten = rewritten.strip().strip('"\'')
        if rewritten and len(rewritten) > 5:
            print(f"[FOLLOWUP REWRITE] '{question}' -> '{rewritten}'", flush=True)
            return rewritten
    except Exception:
        pass

    return question


# ── Public API ────────────────────────────────────────────────────────────────

def warmup() -> None:
    """
    Call once at server startup (e.g. via st.cache_resource) to:
      1. Create any missing DB indexes.
      2. Load data_dictionary.json and glossary.json into memory.
      3. Send a 1-token ping to Ollama so the model weights are in RAM
         before the first real user question arrives.
    """
    _ensure_indexes()
    try:
        _load_dictionary()
        _log.info("Data dictionary cached at startup.")
    except FileNotFoundError:
        pass  # DB not built yet; don't crash the app
    _load_glossary()
    try:
        ollama.chat(
            model=MODEL,
            messages=[{"role": "user", "content": "hi"}],
            options={"temperature": 0.0, "num_predict": 1},
        )
        _log.info("Ollama warmup complete (model: %s).", MODEL)
        print(f"[STARTUP] Ollama model '{MODEL}' warm.", flush=True)
    except Exception as exc:
        _log.warning("Ollama warmup failed (non-fatal): %s", exc)
        print(f"[STARTUP] Ollama warmup skipped: {exc}", flush=True)


def _answer_question_core(question: str) -> dict:
    """Input gate → detect_intent → SQL pipeline. Called by answer_question after cache check."""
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

    q_lower = question.lower()

    # Pareto / contribution override: "which brands contribute to 80% of sales"
    # → cumulative-% ranking computed in Python, never via LLM SQL generation.
    pareto_dim, pareto_threshold = _detect_pareto_question(q_lower)
    if pareto_dim:
        return _log_and_return(
            question,
            _answer_pareto(question, pareto_dim, pareto_threshold, intent_info["measure"], dictionary),
        )

    # Dimension-growth override: "which brand is likely to grow based on sales"
    # → per-group historical growth ranking, NOT a generic overall forecast.
    # Checked before regular dispatch so it intercepts both forecast and trend intents.
    growth_dim = _detect_growth_dimension_question(q_lower)
    if growth_dim:
        return _log_and_return(
            question,
            _answer_dimension_growth(question, growth_dim, intent_info["measure"], dictionary),
        )

    if intent == "analysis":
        return _log_and_return(question, _answer_analysis(question, intent_info, dictionary))
    if intent == "forecast":
        return _log_and_return(question, _answer_forecast(question, intent_info, dictionary))
    if intent == "trend":
        return _log_and_return(question, _answer_trend(question, intent_info, dictionary))
    return _log_and_return(question, _answer_lookup(question, dictionary))


def answer_question(question: str, context: list[dict] | None = None) -> dict:
    """
    Public entry point.  Returns:
        {
            "answer":             str,
            "sql":                str,
            "rows":               list[dict],
            "series":             list[dict],
            "intent":             str,
            "error":              str | None,
            "rewritten_question": str  (only present when a follow-up was rewritten),
        }

    Optional `context` is a list of recent turns [{question, sql}] (up to 3).
    When the new question is a clear follow-up, it is first rewritten into a
    self-contained question using the most recent turn before entering the
    pipeline.  Self-contained questions ignore context entirely.

    Results for identical effective questions are served from an in-process cache
    (populated for the lifetime of the Streamlit server process).
    """
    effective_question = question
    rewritten = False

    if context and _is_followup(question):
        candidate = _rewrite_followup(question, context)
        if candidate != question:
            effective_question = candidate
            rewritten = True

    cache_key = effective_question.strip().lower()
    cached = _QUESTION_CACHE.get(cache_key)
    if cached is not None:
        _log.info("CACHE HIT  Q=%r", question)
        return cached

    result = _answer_question_core(effective_question)
    if rewritten:
        result["rewritten_question"] = effective_question

    # ── Insights (additive — never modifies answer/sql/rows) ──────────────────
    if (
        _INSIGHTS_AVAILABLE
        and INSIGHTS_ENABLED
        and not result.get("error")
        and result.get("intent") not in {"greeting", "meta", "out_of_scope", "forecast", "analysis"}
        and (result.get("rows") or result.get("series"))
    ):
        try:
            result["insights"] = _generate_insights(
                effective_question,
                result.get("sql", ""),
                result.get("rows", []),
                result.get("intent", "lookup"),
                {},                          # dictionary not needed by insights layer
                series=result.get("series", []),
            )
        except Exception as _ins_exc:
            _log.warning("Insights generation failed (non-fatal): %s", _ins_exc)
            result.setdefault("insights", [])

    # Only cache successful, non-error results so transient failures can be retried.
    if not result.get("error"):
        _QUESTION_CACHE[cache_key] = result
    return result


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

        insights = res.get("insights", [])
        if insights:
            print("Key Insights:")
            print(f"  {insights[0]}")          # headline — no bullet prefix
            for insight in insights[1:]:
                print(f"  • {insight}")
            print()

        if res["error"]:
            print(f"Warning: {res['error']}")

        print(SEP)
