# app.py  —  Company Sales Chatbot
# Run with:  streamlit run app.py

import pandas as pd
import streamlit as st

from engine import answer_question, warmup

# ── Model warm-up ─────────────────────────────────────────────────────────────
# st.cache_resource runs once per Streamlit server process (not once per session).
# This primes the Ollama model and loads both JSON files into memory before any
# user sends a message, so the very first question isn't slow.
@st.cache_resource
def _warm_model():
    warmup()

_warm_model()

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sales Intelligence Chatbot",
    page_icon="📊",
    layout="centered",
)

# Hide the default Streamlit footer for a cleaner look
st.markdown("<style>footer {visibility: hidden;}</style>", unsafe_allow_html=True)

# ── Example questions shown in the sidebar ─────────────────────────────────────
EXAMPLE_QUESTIONS = [
    "What is the total sales?",
    "Show the quarterly sales trend",
    "Top 5 brands by gross margin",
    "Sales by country, highest first",
    "Forecast next quarter's revenue",
]

# ── Initialise session state on first load ─────────────────────────────────────
# Each message is {role: "user"|"assistant", content: str, result: dict|None}
if "messages" not in st.session_state:
    st.session_state.messages = []
# conversation_turns holds the last 3 successful data turns: [{question, sql}]
if "conversation_turns" not in st.session_state:
    st.session_state.conversation_turns = []


# ── Helper: line chart ─────────────────────────────────────────────────────────
def _chart(series: list[dict]) -> None:
    """
    Draw a line chart from the engine's series list.
    Forecast results include a 'type' column ('historical' or 'forecast');
    we split those into two named series so the legend is informative.
    """
    if not series:
        return

    df = pd.DataFrame(series)

    if "type" in df.columns:
        # Pivot so historical and forecast become separate columns in the chart
        pivot = df.pivot_table(
            index="period", columns="type", values="value", aggfunc="first"
        )
        pivot.columns = [c.capitalize() for c in pivot.columns]
    else:
        pivot = df.set_index("period")[["value"]].rename(columns={"value": "Value"})

    st.line_chart(pivot, use_container_width=True)


# ── Helper: collapsible details panel ─────────────────────────────────────────
def _details(result: dict) -> None:
    """Show the SQL query and raw result table inside a collapsed expander."""
    with st.expander("Show details"):
        sql = result.get("sql", "")
        if sql:
            st.markdown("**SQL query**")
            st.code(sql, language="sql")

        rows = result.get("rows", [])
        if rows:
            st.markdown("**Raw result**")
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
        elif not sql:
            st.markdown("_No details available._")


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### About")
    st.markdown(
        "Ask any question about company sales data in plain English. "
        "Questions are translated to SQL, run against the live database, "
        "and answered in clear language."
    )

    st.divider()

    st.markdown("**Example questions**")
    for q in EXAMPLE_QUESTIONS:
        # Clicking a button stores the question so the main loop picks it up
        if st.button(q, use_container_width=True, key=f"eg_{q}"):
            st.session_state.pending = q
            st.rerun()

    st.divider()

    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.conversation_turns = []
        st.rerun()


# ── Page header ────────────────────────────────────────────────────────────────
st.title("Sales Intelligence")
st.caption(
    "Ask about sales, margins, COGS, inventory, trends, or forecasts — "
    "answered in plain English from live data."
)
st.divider()


# ── Helper: insights panel ────────────────────────────────────────────────────
def _insights(result: dict) -> None:
    """Render key-insight bullets if the engine produced any."""
    bullets = result.get("insights") or []
    if not bullets:
        return
    st.markdown("---")
    st.markdown("**Key Insights**")
    # First item is the headline summary — rendered bold without a bullet prefix.
    st.markdown(f"**{bullets[0]}**")
    for b in bullets[1:]:
        st.markdown(f"• {b}")


# ── Replay conversation history ────────────────────────────────────────────────
# Every message is rendered fresh on each rerun so the page feels like a real chat.
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        # Re-render chart, insights, and details for past assistant messages
        if msg["role"] == "assistant" and msg.get("result"):
            _chart(msg["result"].get("series", []))
            _insights(msg["result"])
            _details(msg["result"])


# ── Input: typed text or sidebar example click ─────────────────────────────────
# st.chat_input always renders the fixed input bar at the bottom of the page.
# Sidebar example buttons set st.session_state.pending on one rerun; we consume
# it on the next rerun so both input paths feed the same processing block.
user_input = st.chat_input("Ask a question about sales, margins, or trends…")
if not user_input:
    user_input = st.session_state.pop("pending", None)


# ── Process a new question ─────────────────────────────────────────────────────
if user_input:

    # Append and display the user bubble immediately
    st.session_state.messages.append(
        {"role": "user", "content": user_input, "result": None}
    )
    with st.chat_message("user"):
        st.markdown(user_input)

    # Build context from the last 3 successful data turns for follow-up detection
    context = st.session_state.conversation_turns[-3:]

    # Call the engine and show the response
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            try:
                result = answer_question(user_input, context=context)
            except Exception as exc:
                # Catch any unexpected crash so the UI never breaks
                result = {
                    "answer": (
                        f"Something went wrong and I could not complete your request. "
                        f"Details: {exc}"
                    ),
                    "sql": "",
                    "rows": [],
                    "series": [],
                    "intent": "lookup",
                    "error": str(exc),
                }

        # Fall back to a friendly message if the engine returned an empty answer
        answer = result.get("answer") or (
            "Sorry, I could not produce an answer for that question. "
            "Please try rephrasing."
        )

        st.markdown(answer)
        _chart(result.get("series", []))
        _insights(result)
        _details(result)

    # Update conversation turns (only for successful SQL answers)
    if not result.get("error") and result.get("sql"):
        effective_q = result.get("rewritten_question", user_input)
        st.session_state.conversation_turns.append({
            "question": effective_q,
            "sql": result["sql"],
        })
        st.session_state.conversation_turns = st.session_state.conversation_turns[-3:]

    # Persist the full result so the chart + details survive page reruns
    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "result": result}
    )
