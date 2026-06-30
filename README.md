# Sales Intelligence Chatbot

An AI-powered chatbot that lets you query the **Redington Saudi Arabia** sales database in plain English — no SQL knowledge required. Ask questions like *"Show quarterly sales trend"* or *"Forecast next quarter's revenue"* and get instant answers backed by live data.

Everything runs **100% locally**: no cloud APIs, no subscriptions, no data leaving your machine.

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.11 (Anaconda) |
| LLM | Ollama + Llama 3 (local, free) |
| Database | SQLite (embedded, no server) |
| UI | Streamlit |
| Data | pandas · numpy · openpyxl |

---

## First-Time Setup

Run these steps **once** when setting up on a new machine.

### 1 — Activate your Conda environment

```bash
conda activate chatbot
```

If the environment does not exist yet:

```bash
conda create -n chatbot python=3.11 -y
conda activate chatbot
pip install -r requirements.txt
```

### 2 — Pull the Llama 3 model (one-time download, ~4 GB)

```bash
ollama pull llama3
```

### 3 — Start Ollama (keep this terminal open)

```bash
ollama serve
```

Ollama must be running whenever you use the chatbot.

### 4 — Load your Excel data into SQLite (one-time only)

```bash
python excel_to_db.py
```

This reads the Excel file and creates `company.db`. **Re-run only if the Excel data changes.**

### 5 — Launch the chatbot

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## Daily Use

Each session, you only need **two commands** (in two separate terminals):

```bash
# Terminal 1 — keep open
ollama serve

# Terminal 2
conda activate chatbot
streamlit run app.py
```

---

## Demo Questions

Try these to see the chatbot at its best:

| # | Question | What it shows |
|---|----------|---------------|
| 1 | *"What is the total SALES and COGS for fiscal year 2025?"* | Filtered aggregate with two metrics |
| 2 | *"Show me the top 5 brands by gross margin"* | Ranked group-by result |
| 3 | *"Which city has the highest total sales, and what is the value?"* | City-level lookup with ranking |
| 4 | *"Show the quarterly sales trend"* | Time-series line chart across all years |
| 5 | *"Forecast next quarter's revenue"* | Linear-trend projection with R² confidence |

---

## Troubleshooting

### "I'm having trouble connecting to the AI engine"
Ollama is not running. Open a new terminal and run:
```bash
ollama serve
```
Leave that terminal open while you use the chatbot.

### "Model not found" or model errors
The Llama 3 model hasn't been downloaded yet:
```bash
ollama pull llama3
```

### `excel_to_db.py` fails / "file not found"
- Check that your `.xlsx` file is in the expected location and that the path configured inside `excel_to_db.py` matches.
- Fix the path and re-run: `python excel_to_db.py`

### Slow first response (30–60 seconds)
Normal — Ollama loads the model into memory on the first call. All subsequent responses in the same session are faster.

### Wrong or unexpected numbers
- Click **Show details** in the chat to see the exact SQL query that was executed.
- Try rephrasing with explicit column names: *"total SALES for FISCAL_YEAR 2025 in CITY Riyadh"* is more reliable than *"last year's sales in that city"*.
- Run `python test_questions.py` to verify the engine is returning correct values.

### Answers about geography, news, or non-sales topics
The chatbot is intentionally limited to company sales data. Non-data questions receive an out-of-scope reply.

---

## Files

| File | Purpose |
|------|---------|
| `app.py` | Streamlit chat UI |
| `engine.py` | SQL generation, intent detection, forecasting engine |
| `excel_to_db.py` | One-time Excel → SQLite loader |
| `company.db` | SQLite database (auto-created by `excel_to_db.py`) |
| `data_dictionary.json` | Column metadata used in LLM prompts |
| `chatbot.log` | Append-only request log (question · SQL · outcome) |
| `test_questions.py` | 11-question automated accuracy test suite |
| `requirements.txt` | Python package list |
