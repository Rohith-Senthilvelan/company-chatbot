# Sales Intelligence Chatbot

An AI-powered chatbot that lets you query the **Redington Saudi Arabia** sales database in plain English — no SQL knowledge required. Ask questions like *"Show quarterly sales trend"* or *"Forecast next quarter's revenue"* and get instant answers backed by live data.

Everything runs **100% locally**: no cloud APIs, no subscriptions, no data leaving your machine.

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.11 (Anaconda) |
| AI Model | Ollama + Llama 3.2 3B (local, free, ~2 GB) |
| Database | SQLite (embedded, no server) |
| UI | Streamlit |
| Data processing | pandas · numpy · openpyxl |
| Editor | VS Code |

---

## First-Time Setup

Run these steps **once** when setting up on a new machine. After this, daily use is just two commands.

### Step 1 — Install Anaconda

Download and install [Anaconda](https://www.anaconda.com/download) for Windows if it is not already installed.

### Step 2 — Create the Python environment

Open **Anaconda Prompt** (search for it in the Start menu):

```bash
conda create -n chatbot python=3.11 -y
conda activate chatbot
```

Then navigate to the project folder and install dependencies:

```bash
cd "C:\Users\99500202\OneDrive - REDINGTON\Desktop\company-chatbot"
pip install -r requirements.txt
```

### Step 3 — Install Ollama

Download and install [Ollama](https://ollama.com/download/windows) for Windows.

After installation, open a **new terminal** (PowerShell or Anaconda Prompt) and pull the model:

```bash
ollama pull llama3.2:3b
```

This downloads ~2 GB once. You do not need to repeat it.

### Step 4 — Verify Ollama works

In the same terminal, start Ollama:

```bash
ollama serve
```

You should see `Listening on 127.0.0.1:11434`. Leave this terminal open.

### Step 5 — Load the Excel data into the database

In a **second terminal** (Anaconda Prompt with the `chatbot` environment active):

```bash
conda activate chatbot
cd "C:\Users\99500202\OneDrive - REDINGTON\Desktop\company-chatbot"
python excel_to_db.py
```

This reads the `.xlsx` file and creates `company.db`. **Only re-run this step when the Excel source data changes.**

### Step 6 — Launch the chatbot

In the same second terminal:

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser. The chatbot is ready.

---

## Daily Use

Each session you need **two terminals**:

**Terminal 1 — start Ollama (keep open)**
```bash
ollama serve
```

**Terminal 2 — activate environment and launch the app**
```bash
conda activate chatbot
cd "C:\Users\99500202\OneDrive - REDINGTON\Desktop\company-chatbot"
streamlit run app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.

To stop: press `Ctrl+C` in Terminal 2, then close Terminal 1.

---

## Updating the Data

When the source Excel file is updated, refresh the database:

1. Make sure the `.xlsx` file is in the expected location (check the path configured at the top of `excel_to_db.py`).
2. With the `chatbot` environment active, run:

```bash
python excel_to_db.py
```

3. Restart the Streamlit app (`Ctrl+C` then `streamlit run app.py`).

---

## Running the Test Suites

Two test suites verify the engine's accuracy. Run both after any code change or data refresh.

```bash
# Unit tests — 17 numeric assertions vs. Excel-verified values
python test_questions.py

# Three-layer evaluation — anchors, SQL structure, consistency invariants
python evaluation.py
```

Both must exit with `All tests passed` / `0 failures` before deploying.

---

## Files

| File | Purpose |
|------|---------|
| `app.py` | Streamlit chat UI |
| `engine.py` | SQL generation, intent detection, guardrails, forecasting |
| `excel_to_db.py` | One-time Excel → SQLite loader |
| `company.db` | SQLite database (auto-created by `excel_to_db.py`) |
| `data_dictionary.json` | Column metadata used in LLM prompts |
| `glossary.json` | Business synonym and derived-metric map |
| `chatbot.log` | Append-only request log (question · SQL · outcome) |
| `test_questions.py` | 17-assertion numeric accuracy test suite |
| `evaluation.py` | Three-layer evaluation harness (~42 checks) |
| `requirements.txt` | Python package list |
| `PROJECT_SUMMARY.md` | One-page executive summary |
| `USER_GUIDE.md` | Non-technical user guide with examples |
| `DEMO_SCRIPT.md` | Ordered demo questions with expected outcomes |

---

## Troubleshooting

### "I'm having trouble connecting to the AI engine"

Ollama is not running. Open a terminal and run:
```bash
ollama serve
```
Leave that terminal open. Do not close it while using the chatbot.

### "Model not found" or model errors

The model has not been downloaded yet, or the wrong model name is configured:
```bash
ollama pull llama3.2:3b
```
Confirm that `MODEL = "llama3.2:3b"` in `engine.py` matches the model you pulled.

### `excel_to_db.py` fails or "file not found"

- Check that the `.xlsx` source file exists at the path configured in `excel_to_db.py`.
- Update the path variable at the top of that file and re-run.

### Slow first response (up to 60 seconds)

Normal on the first question of a session. Ollama loads the 2 GB model into RAM. All subsequent questions in the same session are faster. The warmup call in `app.py` mitigates this by pinging the model on startup.

### Wrong or unexpected numbers

1. Click **Show details** under the answer to inspect the exact SQL query.
2. Check whether an unwanted filter was added (e.g., a year you did not ask for). If so, rephrase the question to be more explicit.
3. Run `python test_questions.py` to confirm the engine baseline is still correct.
4. If the SQL looks wrong, check `chatbot.log` for recent request details.

### "No data found" for a valid question

- The filter value may be spelled differently from the database. Check `data_dictionary.json` for the exact distinct values used in the relevant column.
- Try using the exact casing from the dictionary (e.g., `Riyadh` not `RIYADH`).

### Streamlit port already in use

Another Streamlit instance is running. Either close it or run on a different port:
```bash
streamlit run app.py --server.port 8502
```

### Out-of-scope answers for data questions

If a valid data question is being refused, the input gate may be missing a keyword. Check `_DATA_KWS` in `engine.py` and add the missing term.

### General performance degradation

- The question cache (`_QUESTION_CACHE`) is in-process and resets on every Streamlit restart — that is expected.
- Ensure `company.db` is not open in DB Browser or another tool while the chatbot is running (SQLite allows concurrent reads but not writes).
