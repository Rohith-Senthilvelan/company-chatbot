"""
insights.py — Business insight layer for the company chatbot.

After a data question is answered, compute grounded facts in Python and
phrase them as concise bullet points using the local LLM.  The LLM only
phrases pre-computed facts — it NEVER invents numbers.

Public API:
    generate_insights(question, sql, rows, intent, dictionary, series=None)
        -> list[str]   (empty on failure or when disabled)

Config flag:
    INSIGHTS_ENABLED = True   # set to False to skip insights everywhere
"""

import re
import sqlite3

import ollama

# ── Config ────────────────────────────────────────────────────────────────────
INSIGHTS_ENABLED = True
MODEL        = "llama3.2:3b"   # SQL generation model (fast, many calls)
INSIGHT_MODEL = "llama3.1:8b"  # Phrasing-only model (stronger writing, single call per answer)
                                # If 8b is too slow: set INSIGHT_MODEL = "llama3.2:3b"
DB_FILE    = "company.db"
TABLE_NAME = "sales"

_CURRENCY_COLS = {"SALES", "TRANSACTION_MARGIN", "COGS", "GROSS_MARGIN", "BUDGET", "INVENTORY"}

# Intents that should never generate insights (analysis generates its own in engine.py)
_NO_INSIGHTS_INTENTS = {"greeting", "meta", "out_of_scope", "forecast", "analysis"}


# ── DB helpers ────────────────────────────────────────────────────────────────

def _scalar(sql: str) -> float | None:
    """Run a read-only query; return the first column of the first row as float."""
    try:
        uri = f"file:{DB_FILE}?mode=ro"
        with sqlite3.connect(uri, uri=True) as conn:
            rows = conn.execute(sql).fetchall()
        return float(rows[0][0]) if rows and rows[0][0] is not None else None
    except Exception:
        return None


# ── Shape detection ───────────────────────────────────────────────────────────

def _detect_shape(intent: str, sql: str, rows: list[dict], series: list[dict]) -> str:
    """
    Classify the result into one of:
      SINGLE_VALUE  — 1 row, 1 column
      RANKING_TOPN  — multiple rows with LIMIT in SQL
      GROUP_BREAKDOWN — multiple rows, all groups shown (no LIMIT)
      TIME_SERIES   — trend/forecast series data
      UNKNOWN       — cannot determine
    """
    if intent in ("trend", "forecast") and series:
        return "TIME_SERIES"

    if not rows:
        return "UNKNOWN"

    if len(rows) == 1 and len(rows[0]) == 1:
        return "SINGLE_VALUE"

    if len(rows) > 1 and re.search(r'\bLIMIT\b', sql, re.IGNORECASE):
        return "RANKING_TOPN"

    if len(rows) > 1:
        return "GROUP_BREAKDOWN"

    # Single row, multi-column (e.g. a row with BRAND + total)
    return "SINGLE_VALUE"


# ── Extraction helpers ────────────────────────────────────────────────────────

def _measure_from_sql(sql: str) -> str:
    """Return the first SUM-ed column name, or 'SALES' as fallback."""
    m = re.search(r'\bSUM\s*\(\s*(\w+)\s*\)', sql, re.IGNORECASE)
    return m.group(1).upper() if m else "SALES"


def _dim_col(rows: list[dict]) -> str | None:
    """Return the first column whose value is a string (dimension column)."""
    if not rows:
        return None
    for col, val in rows[0].items():
        if isinstance(val, str):
            return col
    return None


def _num_col(rows: list[dict]) -> str | None:
    """Return the rightmost column whose value can be cast to float."""
    if not rows:
        return None
    for col in reversed(list(rows[0].keys())):
        try:
            float(rows[0][col])
            return col
        except (TypeError, ValueError):
            pass
    return None


def _limit_from_sql(sql: str) -> int | None:
    """Extract the LIMIT N value from SQL, or None."""
    m = re.search(r'\bLIMIT\s+(\d+)', sql, re.IGNORECASE)
    return int(m.group(1)) if m else None


# ── Fact computers — one per shape ────────────────────────────────────────────

def _facts_single_value(rows: list[dict], sql: str) -> dict:
    """Grand-total share + per-year average comparison for a scalar result."""
    col  = list(rows[0].keys())[0]
    val  = rows[0][col]
    try:
        val_f = float(val)
    except (TypeError, ValueError):
        return {}

    measure = _measure_from_sql(sql)
    facts: dict = {"value": round(val_f, 2), "measure": measure}

    grand = _scalar(f"SELECT SUM({measure}) FROM {TABLE_NAME}")
    if grand and abs(grand) > 1e-6:
        facts["grand_total"] = round(grand, 2)
        facts["share_of_total_pct"] = round(val_f / grand * 100, 1)

    yr_avg = _scalar(
        f"SELECT AVG(yr) FROM "
        f"(SELECT SUM({measure}) AS yr FROM {TABLE_NAME} GROUP BY FISCAL_YEAR)"
    )
    if yr_avg is not None:
        facts["per_year_average"] = round(yr_avg, 2)
        if abs(yr_avg) > 1e-6:
            facts["vs_avg_pct"] = round((val_f - yr_avg) / abs(yr_avg) * 100, 1)

    return facts


def _facts_ranking_topn(rows: list[dict], sql: str) -> dict:
    """
    Share of full total, top-3 combined share, #1 vs #2 gap and multiple,
    total distinct groups in the dimension.
    """
    measure = _measure_from_sql(sql)
    dcol    = _dim_col(rows)
    ncol    = _num_col(rows)
    if not dcol or not ncol:
        return {}

    pairs: list[tuple[str, float]] = []
    for row in rows:
        try:
            pairs.append((str(row[dcol]), float(row[ncol])))
        except (TypeError, ValueError):
            pass
    if not pairs:
        return {}

    # Sort descending just in case they're not already
    pairs.sort(key=lambda x: x[1], reverse=True)

    facts: dict = {
        "measure": measure,
        "rank1_name":  pairs[0][0],
        "rank1_value": round(pairs[0][1], 2),
    }

    limit = _limit_from_sql(sql)
    if limit:
        facts["top_n_count"] = limit

    if len(pairs) >= 2:
        facts["rank2_name"]              = pairs[1][0]
        facts["rank2_value"]             = round(pairs[1][1], 2)
        facts["rank1_vs_rank2_gap"]      = round(pairs[0][1] - pairs[1][1], 2)
        if abs(pairs[1][1]) > 1e-6:
            facts["rank1_vs_rank2_multiple"] = round(pairs[0][1] / pairs[1][1], 2)

    if len(pairs) >= 3:
        top3_sum = sum(v for _, v in pairs[:3])
        facts["top3_combined"] = round(top3_sum, 2)
        facts["top3_count"]    = 3

    full = _scalar(f"SELECT SUM({measure}) FROM {TABLE_NAME}")
    if full and abs(full) > 1e-6:
        facts["full_total"]               = round(full, 2)
        facts["rank1_share_of_total_pct"] = round(pairs[0][1] / full * 100, 1)
        if "top3_combined" in facts:
            facts["top3_share_of_total_pct"] = round(top3_sum / full * 100, 1)

    n_groups = _scalar(f"SELECT COUNT(DISTINCT {dcol}) FROM {TABLE_NAME}")
    if n_groups is not None:
        facts["total_groups"] = int(n_groups)

    return facts


def _facts_group_breakdown(rows: list[dict], sql: str) -> dict:
    """Highest vs lowest group, ratio, top share, group count."""
    measure = _measure_from_sql(sql)
    dcol    = _dim_col(rows)
    ncol    = _num_col(rows)
    if not dcol or not ncol:
        return {}

    pairs: list[tuple[str, float]] = []
    for row in rows:
        try:
            pairs.append((str(row[dcol]), float(row[ncol])))
        except (TypeError, ValueError):
            pass
    if not pairs:
        return {}

    pairs.sort(key=lambda x: x[1], reverse=True)
    total = sum(v for _, v in pairs)

    facts: dict = {
        "measure": measure,
        "num_groups":         len(pairs),
        "highest_group_name": pairs[0][0],
        "highest_group_value": round(pairs[0][1], 2),
        "lowest_group_name":  pairs[-1][0],
        "lowest_group_value": round(pairs[-1][1], 2),
    }

    if abs(pairs[-1][1]) > 1e-6:
        facts["highest_to_lowest_ratio"] = round(pairs[0][1] / pairs[-1][1], 2)

    if abs(total) > 1e-6:
        facts["grand_total"]        = round(total, 2)
        facts["top_group_share_pct"] = round(pairs[0][1] / total * 100, 1)

    return facts


def _facts_time_series(series: list[dict]) -> dict:
    """% change first→last, peak, trough, biggest jump, direction."""
    pts = []
    for pt in series:
        try:
            pts.append((str(pt.get("period", "")), float(pt["value"])))
        except (TypeError, ValueError):
            pass
    if len(pts) < 2:
        return {}

    periods = [p for p, _ in pts]
    values  = [v for _, v in pts]

    facts: dict = {
        "first_period": periods[0],
        "first_value":  round(values[0], 2),
        "last_period":  periods[-1],
        "last_value":   round(values[-1], 2),
    }

    if abs(values[0]) > 1e-6:
        facts["pct_change_first_to_last"] = round(
            (values[-1] - values[0]) / abs(values[0]) * 100, 1
        )

    max_v, min_v = max(values), min(values)
    facts["peak_period"]  = periods[values.index(max_v)]
    facts["peak_value"]   = round(max_v, 2)
    facts["trough_period"] = periods[values.index(min_v)]
    facts["trough_value"]  = round(min_v, 2)

    # Biggest period-over-period change (signed)
    max_jump, max_jump_period = 0.0, ""
    for i in range(1, len(values)):
        jump = values[i] - values[i - 1]
        if abs(jump) > abs(max_jump):
            max_jump        = jump
            max_jump_period = periods[i]

    facts["biggest_jump_period"] = max_jump_period
    facts["biggest_jump_value"]  = round(max_jump, 2)
    facts["num_periods"]         = len(values)

    if values[-1] > values[0]:
        facts["direction"] = "rising"
    elif values[-1] < values[0]:
        facts["direction"] = "falling"
    else:
        facts["direction"] = "flat"

    return facts


# ── Anti-hallucination guard ──────────────────────────────────────────────────

def _extract_numbers(text: str) -> list[float]:
    """Pull all numeric values from a bullet string."""
    raw = re.findall(r'[-+]?\$?[\d,]+(?:\.\d+)?%?', text)
    result: list[float] = []
    for r in raw:
        cleaned = r.replace(',', '').replace('$', '').replace('%', '')
        try:
            result.append(float(cleaned))
        except ValueError:
            pass
    return result


def _close(a: float, b: float, pct: float = 3.0) -> bool:
    """True when a and b are within pct% relative tolerance."""
    denom = abs(b) if abs(b) > 1e-9 else 1.0
    return abs(a - b) / denom * 100 <= pct


def _number_grounded(num: float, facts: dict) -> bool:
    """
    True when num matches any fact value within 3% relative tolerance.
    Also checks scale-shifted versions (B, M, K) to allow expressions like
    '$4.3 billion' when the fact is 4323869573.
    Small ordinal integers (<= 10) and calendar years (1990-2100) are always allowed.
    """
    if 1990 <= num <= 2100 and num == int(num):
        return True  # fiscal year / calendar year labels
    if abs(num) <= 10 and num == int(num):
        return True  # ordinal / rank / small count — always OK

    for v in facts.values():
        if isinstance(v, str):
            continue
        try:
            fv = float(v)
            if _close(num, fv):
                return True
            # Scale variants: billion, million, thousand
            for scale in (1e9, 1e6, 1e3):
                if abs(fv) > scale / 20:
                    if _close(num, fv / scale):
                        return True
        except (TypeError, ValueError):
            pass
    return False


def _bullet_is_grounded(bullet: str, facts: dict) -> bool:
    """True when every number in bullet is grounded in the computed facts."""
    nums = _extract_numbers(bullet)
    return all(_number_grounded(n, facts) for n in nums)


# ── Formatting helper ─────────────────────────────────────────────────────────

def _fmt(val: float, measure: str = "SALES") -> str:
    if measure.upper() in _CURRENCY_COLS:
        return f"${val:,.2f}"
    return f"{val:,.2f}"


# ── Python template fallbacks (used when a bullet fails the number check) ─────

def _templates_single(facts: dict) -> list[str]:
    m   = facts.get("measure", "SALES")
    val = facts.get("value")
    bullets: list[str] = []

    share = facts.get("share_of_total_pct")
    grand = facts.get("grand_total")
    if val is not None and share is not None and grand is not None:
        bullets.append(
            f"This figure represents {share:.1f}% of the company-wide "
            f"{m.replace('_',' ').title()} total of {_fmt(grand, m)}."
        )

    yr_avg = facts.get("per_year_average")
    vs_avg = facts.get("vs_avg_pct")
    if val is not None and yr_avg is not None and vs_avg is not None:
        cmp = "above" if vs_avg > 0 else "below"
        bullets.append(
            f"Compared to the per-year average of {_fmt(yr_avg, m)}, "
            f"this is {abs(vs_avg):.1f}% {cmp} the annual norm."
        )
    return bullets


def _templates_ranking(facts: dict) -> list[str]:
    m     = facts.get("measure", "SALES")
    r1    = facts.get("rank1_name", "")
    r1v   = facts.get("rank1_value")
    share = facts.get("rank1_share_of_total_pct")
    top3s = facts.get("top3_share_of_total_pct")
    gap   = facts.get("rank1_vs_rank2_gap")
    mult  = facts.get("rank1_vs_rank2_multiple")
    r2    = facts.get("rank2_name", "")
    n_grp = facts.get("total_groups")
    bullets: list[str] = []

    if r1 and r1v is not None and share is not None:
        bullets.append(
            f"{r1} leads with {_fmt(r1v, m)}, representing {share:.1f}% "
            f"of total company {m.replace('_',' ').title()}."
        )
    if top3s is not None:
        bullets.append(
            f"The top 3 combined account for {top3s:.1f}% of "
            f"total {m.replace('_',' ').title()}."
        )
    if gap is not None and mult is not None and r2:
        bullets.append(
            f"{r1} outperforms {r2} by {_fmt(gap, m)} ({mult:.1f}x multiple)."
        )
    if n_grp is not None:
        herfindahl_note = " — significant concentration risk." if share and share > 30 else "."
        bullets.append(
            f"There are {n_grp} distinct groups in this dimension; "
            f"the top contributor holds {share:.1f}% of the total{herfindahl_note}"
            if share else
            f"There are {n_grp} distinct groups in this dimension."
        )
    return bullets


def _templates_group(facts: dict) -> list[str]:
    m     = facts.get("measure", "SALES")
    h     = facts.get("highest_group_name", "")
    hv    = facts.get("highest_group_value")
    lo    = facts.get("lowest_group_name", "")
    lov   = facts.get("lowest_group_value")
    ratio = facts.get("highest_to_lowest_ratio")
    share = facts.get("top_group_share_pct")
    n     = facts.get("num_groups")
    bullets: list[str] = []

    if h and hv is not None:
        bullets.append(
            f"{h} leads with {_fmt(hv, m)}"
            + (f" across {n} groups." if n else ".")
        )
    if lo and lov is not None:
        bullets.append(f"{lo} has the lowest value at {_fmt(lov, m)}.")
    if ratio is not None:
        bullets.append(
            f"The top group outperforms the bottom by {ratio:.1f}x."
        )
    if share is not None:
        note = " — highly concentrated." if share > 40 else "."
        bullets.append(
            f"{h} accounts for {share:.1f}% of the total{note}"
        )
    return bullets


def _templates_trend(facts: dict) -> list[str]:
    direction  = facts.get("direction", "")
    pct        = facts.get("pct_change_first_to_last")
    first_p    = facts.get("first_period", "")
    last_p     = facts.get("last_period", "")
    peak_p     = facts.get("peak_period", "")
    peak_v     = facts.get("peak_value")
    trough_p   = facts.get("trough_period", "")
    trough_v   = facts.get("trough_value")
    jump_p     = facts.get("biggest_jump_period", "")
    jump_v     = facts.get("biggest_jump_value")
    m          = "SALES"
    bullets: list[str] = []

    if direction and pct is not None:
        bullets.append(
            f"The series is {direction} overall, with a "
            f"{abs(pct):.1f}% change from {first_p} to {last_p}."
        )
    if peak_p and peak_v is not None:
        bullets.append(
            f"Peak was in {peak_p} at {_fmt(peak_v, m)}."
        )
    if trough_p and trough_v is not None:
        bullets.append(
            f"Trough was in {trough_p} at {_fmt(trough_v, m)}."
        )
    if jump_p and jump_v is not None:
        word = "increase" if jump_v > 0 else "decrease"
        bullets.append(
            f"The largest single-period {word} occurred at {jump_p} "
            f"({_fmt(abs(jump_v), m)})."
        )
    return bullets


def _pick_template(shape: str, facts: dict) -> list[str]:
    if shape == "SINGLE_VALUE":
        return _templates_single(facts)
    if shape == "RANKING_TOPN":
        return _templates_ranking(facts)
    if shape == "GROUP_BREAKDOWN":
        return _templates_group(facts)
    if shape == "TIME_SERIES":
        return _templates_trend(facts)
    return []


# ── LLM phrasing ─────────────────────────────────────────────────────────────

_ANALYST_SYSTEM_PROMPT = """\
You are an executive business analyst writing insight summaries for a company intelligence tool.

STRICT RULES — apply without exception:
1. Use ONLY numbers explicitly listed in the provided facts. Never invent, derive, or recompute figures.
2. FIRST LINE: a headline — one sentence capturing the single strongest finding. No "•" prefix. Format: "<Metric> — <key finding + key number>."
3. REMAINING LINES: one bullet each, starting with exactly "•". One sentence per bullet.
4. Use comparative language: "leads", "vs", "outpaces", "gap of", "×", "ahead of", "the lowest".
5. Include share percentages, absolute gaps, growth rates — only those present in the given facts.
6. FINAL BULLET: a cautious, grounded observation. Must cite a specific fact. Use "may", "suggests", or "consider". No generic encouragement.
7. No filler words: "notably", "importantly", "key takeaway", "significant". No adjectives without a backing number.

STYLE EXAMPLES (illustrative numbers only — never copy these into your output):

[Ranking]
Gross Margin — Dell leads at $312M (24.3%), with the top 3 holding 61.2% across 47 brands.
• Dell captures $312M — 24.3% of total Gross Margin — outpacing HP ($198M) by $114M, a 1.6× lead.
• The top 3 brands together account for 61.2% of Gross Margin across 47 competing brands.
• Dell's 24.3% single-brand share is the primary concentration risk; a pricing disruption to Dell alone would materially affect total margin.

[Trend]
Revenue — rising 18.4% overall (2021→2024); peak year was 2023 at $3.75B.
• Revenue grew from $3.10B (2021) to $3.67B (2024), an 18.4% gain across the period.
• The highest single year was 2023 at $3.75B; the steepest single-period gain was $320M in 2022.
• 2024's figure ($3.67B) falls below the 2023 peak ($3.75B); if this trajectory continues, the upward trend should not be assumed to hold.

[Single value]
Sales — $4.23B represents 43.1% of the company total, 29.5% above the annual average.
• Total Sales of $4.23B account for 43.1% of the company-wide total of $9.82B.
• The per-year average is $3.27B; this result is 29.5% above that baseline.
• At 43.1% of total, any decline in this segment would disproportionately impact the company result.\
"""


def _phrase_with_llm(facts: dict, n: int) -> list[str]:
    """
    One LLM call: pass only the pre-computed facts and request a headline + n bullets.
    Returns a list where item[0] is the headline and items[1..] are detail bullets.
    Total items returned: up to n+1 (headline + n bullets).
    """
    facts_text = "\n".join(
        f"- {k.replace('_', ' ')}: {v}"
        for k, v in facts.items()
        if v is not None and k != "measure"
    )
    measure = facts.get("measure", "the metric")
    prompt = (
        f"Facts for {measure}:\n{facts_text}\n\n"
        f"Output exactly {n + 1} lines:\n"
        f"  Line 1 : headline (no '•' prefix)\n"
        f"  Lines 2–{n + 1}: one '•' bullet each\n"
        f"  Last bullet: cautious grounded observation citing a specific fact.\n"
        f"Use ONLY the numbers above. No invented figures."
    )
    try:
        resp = ollama.chat(
            model=INSIGHT_MODEL,
            messages=[
                {"role": "system", "content": _ANALYST_SYSTEM_PROMPT},
                {"role": "user",   "content": prompt},
            ],
            options={"temperature": 0, "num_predict": 380, "keep_alive": "30m"},
        )
        raw = resp["message"]["content"].strip()
        bullets: list[str] = []
        for line in raw.splitlines():
            line = re.sub(r'^[•\-\*\d]+[\.\)]\s*', '', line.strip()).strip()
            if len(line) > 10:
                bullets.append(line)
        return bullets[: n + 1]
    except Exception:
        return []


# ── Main entry point ──────────────────────────────────────────────────────────

def generate_insights(
    question: str,
    sql: str,
    rows: list[dict],
    intent: str,
    dictionary: dict,
    series: list[dict] | None = None,
) -> list[str]:
    """
    Generate grounded business insight bullets from query results.

    Facts are computed entirely in Python / SQL; the LLM only phrases them.
    Every number in an LLM bullet is verified against computed facts — any
    bullet containing an invented number is replaced by a Python template.

    Returns an empty list when disabled, on error, or for non-data responses.
    """
    if not INSIGHTS_ENABLED:
        return []
    if intent in _NO_INSIGHTS_INTENTS:
        return []

    series = series or []

    shape = _detect_shape(intent, sql, rows, series)
    if shape == "UNKNOWN":
        return []

    # Compute grounded facts
    if shape == "SINGLE_VALUE":
        facts   = _facts_single_value(rows, sql)
        n_want  = 2
    elif shape == "RANKING_TOPN":
        facts   = _facts_ranking_topn(rows, sql)
        n_want  = 4
    elif shape == "GROUP_BREAKDOWN":
        facts   = _facts_group_breakdown(rows, sql)
        n_want  = 4
    elif shape == "TIME_SERIES":
        facts   = _facts_time_series(series)
        n_want  = 4
    else:
        return []

    if not facts:
        return []

    templates = _pick_template(shape, facts)
    n_want    = min(n_want, max(len(templates), 1))

    # One LLM call to phrase the facts
    llm_bullets = _phrase_with_llm(facts, n_want)

    # Verify each LLM bullet; fall back to template if a number is ungrounded
    final: list[str] = []
    for i, bullet in enumerate(llm_bullets):
        if _bullet_is_grounded(bullet, facts):
            final.append(bullet)
        elif i < len(templates):
            final.append(templates[i])
        # else discard — template ran out too

    # If LLM produced nothing (Ollama unreachable, etc.), use templates
    if not final:
        final = templates[:n_want]

    return final[:n_want]
