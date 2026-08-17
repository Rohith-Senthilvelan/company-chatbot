# Demo Script — Sales Intelligence Chatbot

**Duration:** ~10 minutes  
**Setup:** Ollama running, `streamlit run app.py` open in browser at http://localhost:8501  
**Tip:** Use the sidebar **Clear chat** button between sections if you want a clean slate.

---

## Before You Start

Make sure two terminals are open:
- Terminal 1: `ollama serve` (running, green)
- Terminal 2: `streamlit run app.py` (running)

Browser open at **http://localhost:8501**. Ask a warm-up question first (not in the demo) to load the model into memory so the live demo doesn't have a 30-second pause.

---

## The 8 Demo Questions

---

### Question 1 — Grand Total (no filters)

**Type:**
> What is the total sales?

**What it showcases:** The simplest possible query. No filters, no grouping — one number from the entire dataset. Emphasise that this is the same figure you'd get from a `SUM` in Excel on the full data, but it took one sentence instead of opening a pivot table.

**Expected answer type:** Single sentence — *"The total Sales is $X,XXX,XXX,XXX.XX."*

**Talking point:** *"The number comes from SQLite — the AI only wrote the query. It cannot hallucinate a figure."*

---

### Question 2 — Filtered Total

**Type:**
> What is the total sales for 2025?

**What it showcases:** Adding a year filter. The system detects "2025" and adds `WHERE FISCAL_YEAR = 2025` automatically. Click **Show details** to prove it.

**Expected answer type:** Single sentence with the 2025 total. The SQL shown in details contains `WHERE FISCAL_YEAR = 2025` and nothing else.

**Talking point:** *"It correctly limits to 2025 only — it never invents extra filters like country or quarter that you didn't ask for."*

---

### Question 3 — Breakdown by Quarter

**Type:**
> What are the quarterly sales values for 2025?

**What it showcases:** A grouped breakdown. The system uses `GROUP BY QUARTER` — not a pivot or UNION — and returns one row per quarter. Mention this is the guardrail that prevents the "fake pivot" pattern.

**Expected answer type:** Four rows, one per quarter (Q1–Q4), each with its sales value. The four values add up to the 2025 total from Question 2.

**Talking point:** *"Q1 + Q2 + Q3 + Q4 equals the annual total we just saw — internal consistency is verified by the test suite."*

---

### Question 4 — Top-N Ranking

**Type:**
> Top 5 brands by gross margin

**What it showcases:** Ranking with ORDER BY + LIMIT. No filter mentioned, so the result covers all years and all regions. Click **Show details** — there is no WHERE clause.

**Expected answer type:** Numbered list of 5 brands with their gross margin values, highest first.

**Talking point:** *"No year filter was invented. The 'no hallucinated filters' guardrail is confirmed by 22 SQL-structure tests in our test suite."*

---

### Question 5 — Derived Metric

**Type:**
> Show gross margin % by SBU

**What it showcases:** A computed metric — `SUM(GROSS_MARGIN) / SUM(SALES) * 100` — that is not a raw column in the database. The formula is defined in `glossary.json` and injected into the prompt. NULLIF prevents divide-by-zero.

**Expected answer type:** Table with SBU names and a percentage value for each (e.g., `gross_margin_pct: 12.34`).

**Talking point:** *"Derived metrics like margin %, budget achievement %, and average selling price are pre-defined in a glossary so the AI always uses the correct business formula."*

---

### Question 6 — Trend with Chart

**Type:**
> Show the quarterly sales trend

**What it showcases:** The time-series path. The system returns a `period` + `value` series and Streamlit renders it as a line chart automatically. No year filter is applied — the trend covers all available fiscal years.

**Expected answer type:** A line chart appears above a table. The table shows one row per year-quarter (e.g., `2023-Q1`, `2023-Q2`, …, `2025-Q4`).

**Talking point:** *"The chart is generated from real data points — not an AI description of a chart. The LLM only wrote one introductory sentence; all numbers and the chart come from the database."*

---

### Question 7 — Follow-Up (Conversation Memory)

**Type (immediately after Question 6, without clearing chat):**
> What about monthly?

**What it showcases:** The new conversation memory feature. The chatbot detects this is a follow-up to the previous sales trend question, rewrites it internally to *"Show the monthly sales trend"*, and returns the monthly breakdown — still no year filter, same measure.

**Expected answer type:** A line chart and table now broken out by month-year (e.g., `2023-January`, `2023-February` …).

**Talking point:** *"It understood 'what about monthly?' meant the same metric and no filter, just a different time granularity — like ChatGPT follow-ups but backed by real data, not generated text."*

---

### Question 8 — Forecast

**Type:**
> Forecast next quarter's revenue

**What it showcases:** The forecasting engine. Historical data is fetched, a linear regression is fit in Python (not by the LLM), and the next three quarters are projected. The R² value is shown so users know how reliable the trend line is.

**Expected answer type:** Historical values per quarter followed by *"Projected next period(s) — linear trend (upward/downward, R²=X.XX) — ESTIMATE (not guaranteed)"*.

**Talking point:** *"The forecast is a straight-line projection from real data using standard linear regression. It is clearly labelled as an estimate — the chatbot never presents a forecast as a fact."*

---

### Bonus — Out-of-Scope Guardrail

**Type:**
> What is the capital of France?

**What it showcases:** The input gate. The system classifies this as OUT_OF_SCOPE before any SQL runs and returns a polite refusal. No database query is made.

**Expected answer type:** *"I can only answer questions about the company sales data. Try asking about sales, margins, regions, products, trends, or forecasts."*

**Talking point:** *"The guardrail catches general-knowledge questions, greetings, and off-topic queries before they touch the database. This is one of 10 consistency invariants verified by the evaluation harness."*

---

## Post-Demo Talking Points

| Concern | Answer |
|---------|--------|
| Is the data sent to the internet? | No. Model and database are fully local. |
| How accurate is it? | 17/17 unit test assertions pass against Excel-verified values. |
| Can it be wrong? | SQL errors are caught and self-corrected. Hallucinated filters are stripped automatically. If uncertain, click Show details to verify the SQL. |
| How is it updated when Excel changes? | Run `python excel_to_db.py` and restart the app. |
| Can we add more metrics or synonyms? | Yes — edit `glossary.json` to add derived metrics or business-term mappings. No code change required. |
