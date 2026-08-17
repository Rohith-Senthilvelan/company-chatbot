# Sales Intelligence Chatbot — Project Summary

**Prepared for:** Management  
**Purpose:** Overview of the AI chatbot built to query the Redington Saudi Arabia sales database in plain English.

---

## The Problem

Sales data sits in a large Excel file that takes minutes to filter and pivot. Getting even a simple answer — "what were Q1 2025 sales in Riyadh?" — requires opening Excel, building a pivot table, and applying the right filters. Non-technical staff cannot do this at all without help. The process is slow, error-prone, and creates a bottleneck on the team members who know Excel well.

---

## The Solution

A local AI chatbot that lets anyone ask questions in plain English and receive an instant, accurate answer pulled directly from the live database.

**Example questions it answers today:**
- *"What is the total sales for 2025?"*
- *"Top 5 brands by gross margin"*
- *"Show quarterly sales trend"*
- *"Forecast next quarter's revenue"*
- *"What about 2024?"* ← follow-up question, no re-typing needed

---

## Why the Numbers Are Accurate

This is the critical design principle: **the AI never invents numbers.**

The system uses a two-step architecture:

1. **The LLM (AI language model) translates language into SQL.** It reads the question and writes a database query. It does not see the data and cannot guess or fabricate figures.
2. **SQLite executes the SQL against real data.** All arithmetic — sums, averages, percentages — is done by the database engine. The numbers that appear in the answer come directly from the rows in the database, not from the AI.

This means the chatbot has the same mathematical accuracy as running the equivalent Excel pivot — the source data is identical. Hallucination of financial figures is structurally impossible.

Additional guardrails reinforce this:
- **Time-filter guard:** if the model adds a year filter the user did not ask for, the system detects and removes it automatically.
- **Input gate:** greetings, capability questions, and off-topic questions (geography, news, general knowledge) are caught before any SQL runs and answered with a polite refusal.
- **Self-correction:** if the generated SQL causes a database error, the system retries once with a correction prompt before surfacing a user-friendly message.

---

## Privacy and Data Security

Everything runs **100% on-premises**:

| Concern | Answer |
|---------|--------|
| Does it call OpenAI or any cloud API? | No. The AI model runs locally via Ollama. |
| Does company data leave the building? | No. The database never touches the internet. |
| Is there a subscription or usage fee? | No. All components are open-source and free. |
| Who can see the questions asked? | Only the server running the app; queries are logged locally to `chatbot.log`. |

---

## Technology Stack

| Layer | Tool |
|-------|------|
| AI Language Model | Llama 3.2 (3B) via Ollama — runs locally, no internet |
| Database | SQLite — lightweight, file-based, no server required |
| Web Interface | Streamlit — runs in any browser |
| Data Processing | Python (pandas, numpy) via Anaconda |
| Development Environment | Visual Studio Code |

---

## Quality Evidence

The engine is covered by two automated test suites run before every deployment:

| Suite | What it checks | Result |
|-------|---------------|--------|
| `test_questions.py` | 17 numeric assertions verified against Excel pivot values, including totals, filtered totals, top-ranked brand and city, and a full quarterly breakdown | **17 / 17 pass** |
| `evaluation.py` | Three-layer harness: (1) 10 anchor assertions vs. Excel, (2) 22 SQL-structure checks (correct columns, GROUP BY, WHERE, no forbidden patterns), (3) 10 internal-consistency invariants (quarterly sums equal annual totals, region sums equal grand total, off-topic questions return no SQL) | **All layers passing** |

---

## Capabilities

| Capability | Example question |
|-----------|-----------------|
| Grand total | *"What is the total COGS?"* |
| Filtered total | *"Total sales for 2025 in Riyadh"* |
| Breakdown / GROUP BY | *"Sales by region, highest first"* |
| Top-N ranking | *"Top 10 brands by gross margin"* |
| Derived metrics | *"Gross margin % by SBU"*, *"Budget achievement % by region"* |
| Time-series trend + chart | *"Show quarterly sales trend"* |
| Linear-regression forecast | *"Forecast next quarter's revenue"* |
| Follow-up questions | *"What about 2024?"* after a 2025 question |
| Honest refusals | Off-topic questions and no-data scenarios get a clear, friendly message — no invented answers |

---

## What It Cannot Do

- Answer questions about topics unrelated to the sales database (geography, news, general knowledge).
- Access real-time or live data pushed after the last `excel_to_db.py` import.
- Replace Excel for ad-hoc pivot analysis involving columns not in the database schema.
