"""dPhone Assistant - hybrid chat app for company employees.

Routes each question between:
  - Genie Agent (dPhone Sales Analytics Genie) for sales/metrics questions,
    with the generated SQL, referenced tables, results table and charts.
  - RAG agent serving endpoint (dphone_endpoint_advanced) for product docs,
    wikis and PDF knowledge, grounded in retrieved documentation.
  - Both, for questions that need data and documents together.

Every answer can be rated (thumbs up/down + comment); feedback is stored in
workspace.genai_course.dphone_chat_app_feedback for quality tracking.
Every question is also logged to workspace.genai_course.dphone_chat_app_requests
(input, output, route, token usage, duration) for app-level monitoring.
"""

import os
import re
import time
import uuid

import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from databricks.sdk.core import Config

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

GENIE_SPACE_ID = os.environ.get("GENIE_SPACE_ID", "01f20342b0b414e588aae423e308459a")
RAG_ENDPOINT = os.environ.get("RAG_ENDPOINT", "dphone_endpoint_advanced")
ROUTER_ENDPOINT = os.environ.get("ROUTER_ENDPOINT", "databricks-gpt-oss-20b")
FEEDBACK_TABLE = os.environ.get("FEEDBACK_TABLE", "workspace.genai_course.dphone_chat_app_feedback")
REQUESTS_TABLE = os.environ.get("REQUESTS_TABLE", "workspace.genai_course.dphone_chat_app_requests")
WAREHOUSE_ID = os.environ.get("DATABRICKS_WAREHOUSE_ID", "09e1956a774371c6")

st.set_page_config(page_title="dPhone Assistant", page_icon="📱", layout="wide")


@st.cache_resource
def get_http_session():
    """A requests session that authenticates as the app's service principal."""
    cfg = Config()  # picks up Databricks Apps OAuth credentials automatically
    s = requests.Session()
    s.hooks["response"] = []

    def refresh_auth(resp, *args, **kwargs):
        # Re-authenticate on 401 in case the token rotated.
        if resp.status_code == 401:
            auth = cfg.authenticate()
            headers = auth if isinstance(auth, dict) else {"Authorization": auth}
            resp.request.headers.update(headers)
            return s.send(resp.request)
        return resp

    auth = cfg.authenticate()
    headers = auth if isinstance(auth, dict) else {"Authorization": auth}
    s.headers.update(headers)
    s.hooks["response"].append(refresh_auth)
    s.cfg_host = cfg.host.rstrip("/")
    return s


HTTP = get_http_session()


def rest(method, path, body=None, timeout=180):
    """Call a Databricks REST API endpoint. Returns parsed JSON or None."""
    url = f"{HTTP.cfg_host}{path}"
    r = HTTP.request(method, url, json=body, timeout=timeout)
    if r.status_code >= 400:
        raise RuntimeError(f"{method} {path} -> HTTP {r.status_code}: {r.text[:300]}")
    return r.json() if r.text else None


# --------------------------------------------------------------------------- #
# Helpers: extract text from any serving-endpoint response shape
# --------------------------------------------------------------------------- #


def extract_text(resp):
    """Handle OpenAI chat format, Responses format, and pyfunc predictions."""
    if resp is None:
        return None
    if isinstance(resp, str):
        return resp
    if isinstance(resp, dict):
        choices = resp.get("choices")
        if choices:
            try:
                return choices[0]["message"]["content"]
            except (KeyError, IndexError, TypeError):
                pass
        pred = resp.get("predictions")
        if isinstance(pred, str):
            return pred
        if isinstance(pred, list) and pred:
            item = pred[0]
            if isinstance(item, str):
                return item
            if isinstance(item, dict):
                for key in ("content", "text", "output"):
                    if item.get(key):
                        return str(item[key])
        if isinstance(pred, dict):
            for key in ("content", "text", "output"):
                if pred.get(key):
                    return str(pred[key])
        if isinstance(resp.get("output"), list):  # Responses API
            parts = []
            for out in resp["output"]:
                if isinstance(out, dict) and out.get("type") == "message":
                    for chunk in out.get("content", []):
                        if isinstance(chunk, dict) and chunk.get("type") == "output_text":
                            parts.append(chunk.get("text", ""))
            if parts:
                return "".join(parts)
    return str(resp)


# --------------------------------------------------------------------------- #
# Smart router: LLM decides GENIE vs RAG vs BOTH, with a keyword fallback
# --------------------------------------------------------------------------- #

ROUTER_SYSTEM_PROMPT = (
    "You route employee questions for the dPhone assistant. Choose exactly one label:\n"
    "- GENIE: questions about business data: sales, revenue, totals, averages, quantities, "
    "discounts, store regions, models sold, metrics, comparisons, trends, rankings "
"(e.g. 'total sales by region last quarter', 'top selling models').\n"
    "- RAG: questions about product documentation, policies, warranty terms, specifications, "
    "troubleshooting, FAQs (e.g. 'what is the warranty policy', 'how do I reset my phone').\n"
    "- BOTH: questions that need data/metrics AND document/policy knowledge "
    "(e.g. 'why did sales drop, given our refund policy').\n"
    "Reply with exactly one word: GENIE, RAG, or BOTH."
)

DATA_WORDS = ("sales", "revenue", "total", "average", "how many", "how much", "top",
              "best selling", "region", "quantity", "quantity sold", "price", "month",
              "quarter", "trend", "discount", "by model", "by region", "by store",
              "units", "compare", "rank", "growth")
DOC_WORDS = ("policy", "warranty", "how do i", "how to", "spec", "manual", "troubleshoot",
             "reset", "document", "faq", "guide", "instructions", "support", "return",
             "refund policy", "features of", "dimensions")


def route_question(question: str) -> str:
    """Return 'genie', 'rag' or 'both'."""
    try:
        payload = {
            "messages": [
                {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ],
            # gpt-oss-20b is a reasoning model: it emits its chain-of-thought in
            # 'reasoning_content' before the answer. A tiny budget means the
            # reasoning alone exhausts max_tokens and 'content' comes back empty.
            # ~50 tokens of reasoning + the one-word label observed in testing.
            "max_tokens": 512,
            "temperature": 0,
        }
        resp = rest("POST", f"/serving-endpoints/{ROUTER_ENDPOINT}/invocations",
                    payload, timeout=60)
        label = (extract_text(resp) or "").upper()
        if "BOTH" in label:
            return "both"
        if "GENIE" in label:
            return "genie"
        if "RAG" in label:
            return "rag"
    except Exception:
        pass
    q = question.lower()
    wants_data = any(w in q for w in DATA_WORDS)
    wants_docs = any(w in q for w in DOC_WORDS)
    if wants_data and wants_docs:
        return "both"
    if wants_data:
        return "genie"
    if wants_docs:
        return "rag"
    return "both"


# --------------------------------------------------------------------------- #
# RAG serving endpoint (documents, wikis, PDFs)
# --------------------------------------------------------------------------- #


def ask_rag(question: str):
    """Ask the RAG agent; return (answer, input_tokens, output_tokens).

    Token counts come from the Responses API 'usage' block (None when absent)
    and feed app-level request logging.
    """
    # This agent endpoint speaks the Responses API: the required field is
    # 'input' (an array of messages), not the chat-completions 'messages'.
    payload = {"input": [{"role": "user", "content": question}]}
    # 600s: the endpoint scales to zero, so a cold start + tool calls can
    # exceed 300s on the first request after an idle period.
    resp = rest("POST", f"/serving-endpoints/{RAG_ENDPOINT}/invocations",
                payload, timeout=600)
    usage = (resp or {}).get("usage") or {}
    return extract_text(resp), usage.get("input_tokens"), usage.get("output_tokens")


# --------------------------------------------------------------------------- #
# Genie Agent (structured sales data, grounded SQL)
# --------------------------------------------------------------------------- #


def genie_ask(question: str, conversation_id=None):
    """Ask Genie; keeps conversation context across turns.

    Returns (conversation_id, message) where message contains the answer,
    the SQL it used and the tables it referenced.
    """
    if conversation_id:
        resp = rest(
            "POST",
            f"/api/2.0/genie/spaces/{GENIE_SPACE_ID}/conversations/{conversation_id}/messages",
            {"content": question},
        )
        message_id = resp.get("message_id")
    else:
        resp = rest(
            "POST",
            f"/api/2.0/genie/spaces/{GENIE_SPACE_ID}/start-conversation",
            {"content": question},
        )
        conversation_id = resp.get("conversation_id")
        message_id = resp.get("message_id")

    path = (f"/api/2.0/genie/spaces/{GENIE_SPACE_ID}/conversations/"
            f"{conversation_id}/messages/{message_id}")
    deadline = time.time() + 180
    message = {}
    terminal_since = None
    while time.time() < deadline:
        message = rest("GET", path)
        status = message.get("status")
        if status in ("SUCCEEDED", "COMPLETED", "FAILED", "CANCELLED", "EXPIRED"):
            # Attachments can lag slightly behind the terminal status; give
            # them a short grace period before giving up.
            if terminal_since is None:
                terminal_since = time.time()
            if message.get("attachments") or time.time() - terminal_since >= 6:
                break
        time.sleep(2)
    return conversation_id, message


def genie_parse(message: dict):
    """Extract answer, SQL, referenced tables and suggested questions from a Genie message."""
    answer, sql, suggested = None, None, []
    tables = []
    for att in message.get("attachments") or []:
        # Genie attachments do NOT carry a "type" field; the kind is
        # identified by the payload key: "query", "text", "suggested_questions",
        # "viz" (verified against live Genie API responses).
        att_type = (att.get("type") or "").lower()
        if not att_type:
            if "query" in att:
                att_type = "query"
            elif "text" in att:
                att_type = "text"
            elif "suggested_questions" in att:
                att_type = "suggested_questions"
        if att_type == "text":
            obj = att.get("text") or {}
            answer = obj.get("content") or answer
        elif att_type == "query":
            obj = att.get("query") or {}
            sql = obj.get("query") or sql
            for thought in obj.get("thoughts") or []:
                content = thought.get("content") or ""
                if thought.get("thought_type") == "THOUGHT_TYPE_DATA_SOURCING":
                    for token in content.replace("`", "").replace("-", " ").split():
                        if token.count(".") == 2 and token.replace(".", "").isalnum():
                            tables.append(token)
        elif att_type == "suggested_questions":
            suggested = (att.get("suggested_questions") or {}).get("questions") or []
    if sql and not tables:
        for match in re.finditer(r"`([^`]+)`\.`([^`]+)`\.`([^`]+)`", sql):
            tables.append(".".join(match.groups()))
    tables = list(dict.fromkeys(tables))
    if not answer:
        answer = "Genie could not produce an answer for this question."
    return answer, sql, tables, suggested


# --------------------------------------------------------------------------- #
# SQL execution (for Genie result charts / feedback inserts)
# --------------------------------------------------------------------------- #


def run_sql(sql: str):
    """Run SQL on the app warehouse; return (DataFrame, error_message)."""
    try:
        resp = rest("POST", "/api/2.0/sql/statements",
                    {"warehouse_id": WAREHOUSE_ID, "statement": sql, "wait_timeout": "50s"},
                    timeout=90)
        state = (resp.get("status") or {}).get("state")
        if state != "SUCCEEDED":
            err = ((resp.get("status") or {}).get("error") or {}).get("message") or state
            return None, f"SQL execution state: {err}"
        manifest = resp.get("manifest") or {}
        cols = [c["name"] for c in ((manifest.get("schema") or {}).get("columns") or [])]
        rows = (resp.get("result") or {}).get("data_array") or []
        return pd.DataFrame([list(r) for r in rows], columns=cols or None), None
    except Exception as exc:  # noqa: BLE001
        return None, f"SQL execution failed: {exc}"


def save_feedback(question, answer_source, rating, comment, answer_snippet) -> bool:
    """Append one feedback row to the UC Delta feedback table.

    Values are passed as named statement parameters instead of embedded in
    the SQL text: the Statement Execution API collapses doubled single
    quotes ('' -> removed), which would corrupt any apostrophe in a
    question or comment. Parameters are also inherently injection-safe.
    """
    feedback_id = int(time.time() * 1000)
    snippet = (answer_snippet or "")[:500]
    comment = (comment or "").strip()[:1000]
    try:
        resp = rest("POST", "/api/2.0/sql/statements", {
            "warehouse_id": WAREHOUSE_ID,
            "statement": (
                f"INSERT INTO {FEEDBACK_TABLE} "
                f"(feedback_id, created_at, question, answer_source, rating, "
                f"comment, answer_snippet) "
                f"VALUES (:feedback_id, current_timestamp(), :question, "
                f":answer_source, :rating, NULLIF(:comment, ''), :answer_snippet)"
            ),
            "wait_timeout": "50s",
            "parameters": [
                {"name": "feedback_id", "value": str(feedback_id), "type": "LONG"},
                {"name": "question", "value": question, "type": "STRING"},
                {"name": "answer_source", "value": answer_source, "type": "STRING"},
                {"name": "rating", "value": rating, "type": "STRING"},
                {"name": "comment", "value": comment, "type": "STRING"},
                {"name": "answer_snippet", "value": snippet, "type": "STRING"},
            ],
        }, timeout=90)
        state = ((resp or {}).get("status") or {}).get("state")
        if state != "SUCCEEDED":
            st.toast(f"Could not save feedback: state {state}", icon="⚠️")
            return False
    except Exception as exc:  # noqa: BLE001
        st.toast(f"Could not save feedback: {exc}", icon="⚠️")
        return False
    return True


def log_request(route, question, answer, token_count_input, token_count_output,
                execution_duration_ms) -> bool:
    """Append one request row to the app-level requests table.

    Mirrors the engine-level inference logging so Genie/routed answers are
    monitored like serving-endpoint answers: the 4.2a ETL adds toxicity and
    the 4.2b monitor/alerts watch the processed table. Silent on failure —
    telemetry must never break the chat. Values are passed as named statement
    parameters (same rationale as save_feedback: quote-safe, injection-safe).
    """
    request_id = int(time.time() * 1000)
    tok_in_sql = ":token_count_input" if token_count_input is not None else "NULL"
    tok_out_sql = ":token_count_output" if token_count_output is not None else "NULL"
    parameters = [
        {"name": "request_id", "value": str(request_id), "type": "LONG"},
        {"name": "route", "value": route, "type": "STRING"},
        {"name": "input", "value": (question or "")[:2000], "type": "STRING"},
        {"name": "output", "value": (answer or "")[:4000], "type": "STRING"},
        {"name": "execution_duration_ms", "value": str(int(execution_duration_ms)), "type": "LONG"},
    ]
    if token_count_input is not None:
        parameters.append({"name": "token_count_input",
                           "value": str(int(token_count_input)), "type": "LONG"})
    if token_count_output is not None:
        parameters.append({"name": "token_count_output",
                           "value": str(int(token_count_output)), "type": "LONG"})
    try:
        resp = rest("POST", "/api/2.0/sql/statements", {
            "warehouse_id": WAREHOUSE_ID,
            "statement": (
                f"INSERT INTO {REQUESTS_TABLE} "
                f"(request_id, request_time, route, input, output, "
                f"token_count_input, token_count_output, execution_duration_ms) "
                f"VALUES (:request_id, current_timestamp(), :route, :input, "
                f":output, {tok_in_sql}, {tok_out_sql}, :execution_duration_ms)"
            ),
            "wait_timeout": "50s",
            "parameters": parameters,
        }, timeout=90)
        return ((resp or {}).get("status") or {}).get("state") == "SUCCEEDED"
    except Exception:  # noqa: BLE001
        return False


# --------------------------------------------------------------------------- #
# Chart rendering
# --------------------------------------------------------------------------- #


def coerce_df(df: pd.DataFrame) -> pd.DataFrame:
    """Statement API returns strings; convert numeric/date columns for plotting."""
    out = df.copy()
    for col in out.columns:
        try:
            converted = pd.to_numeric(out[col].str.replace(",", "", regex=False), errors="coerce")
            if converted.notna().sum() >= max(1, int(out[col].notna().sum() * 0.5)):
                out[col] = converted
                continue
        except AttributeError:
            pass
        except Exception:
            pass
        try:
            dates = pd.to_datetime(out[col], errors="coerce")
            if dates.notna().sum() >= max(1, int(out[col].notna().sum() * 0.5)):
                out[col] = dates
        except Exception:
            pass
    return out


def pick_axes(df: pd.DataFrame):
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    categorical = [c for c in df.columns if c not in numeric]
    x = categorical[0] if categorical else (df.columns[0] if len(df.columns) else None)
    return x, numeric


def render_chart(df: pd.DataFrame, key: str):
    if df is None or df.empty:
        return
    df = coerce_df(df)
    x, numeric = pick_axes(df)
    if x is None or not numeric:
        st.dataframe(df, use_container_width=True)
        return
    y = numeric[0]
    kind = st.selectbox(
        "Visualize as", ["Table", "Bar", "Line", "Area", "Pie"], key=f"chart-{key}")
    if kind == "Table":
        st.dataframe(df, use_container_width=True)
        return
    try:
        if kind == "Bar":
            fig = px.bar(df, x=x, y=y)
        elif kind == "Line":
            fig = px.line(df, x=x, y=y)
        elif kind == "Area":
            fig = px.area(df, x=x, y=y)
        else:
            if len(numeric) > 1:
                fig = px.pie(df, names=x, values=numeric[1])
            else:
                fig = px.pie(df, names=x, values=y)
        fig.update_layout(margin=dict(l=10, r=10, t=30, b=10), height=380)
        st.plotly_chart(fig, use_container_width=True)
    except Exception as exc:  # noqa: BLE001
        st.warning(f"Chart could not be rendered ({exc}); showing table instead.")
        st.dataframe(df, use_container_width=True)


# --------------------------------------------------------------------------- #
# Chat UI
# --------------------------------------------------------------------------- #

SOURCE_LABEL = {"genie": "📊 Genie (sales data)", "rag": "📚 RAG (documents)",
                "both": "📊 Genie + 📚 RAG"}

if "messages" not in st.session_state:
    st.session_state.messages = []
if "genie_conversation_id" not in st.session_state:
    st.session_state.genie_conversation_id = None

st.title("📱 dPhone Assistant")
st.caption(
    "Ask about dPhone product docs, policies and wikis, or sales metrics and analytics "
    "— I'll route your question to the right engine and show the sources I used."
)

# Route override: let the user force an engine instead of the LLM router.
ROUTE_OPTIONS = {"Auto": None, "📊 Sales data": "genie", "📚 Docs": "rag", "📊+📚 Both": "both"}
st.pills("Route:", list(ROUTE_OPTIONS), default="Auto", key="route-override",
         help="Auto lets the smart router decide; the others force a single engine.")

# Export the whole conversation so far as a Markdown transcript.
if st.session_state.messages:
    transcript = "\n\n---\n\n".join(
        f"**{'You' if m['role'] == 'user' else 'dPhone Assistant'}**\n\n{m['content']}"
        for m in st.session_state.messages
    )
    st.download_button(
        "⬇️ Export chat transcript",
        data=transcript.encode("utf-8"),
        file_name=f"dphone-chat-{time.strftime('%Y%m%d-%H%M%S')}.md",
        mime="text/markdown",
        key="dl-transcript",
    )


def render_message(msg):
    with st.chat_message(msg["role"], avatar="🤖" if msg["role"] == "assistant" else None):
        st.markdown(msg["content"])
        if msg.get("source"):
            st.caption(f"Answered by: {SOURCE_LABEL.get(msg['source'], msg['source'])}")
        if msg.get("tables"):
            st.markdown("**Data sources:** " + ", ".join(f"`{t}`" for t in msg["tables"]))
        if msg.get("sql"):
            with st.expander("SQL query used (Genie)"):
                st.code(msg["sql"], language="sql")
        if msg.get("df") is not None:
            with st.expander("Results & visualization", expanded=True):
                render_chart(msg["df"], key=msg["id"])
                st.download_button(
                    "⬇️ Download results (CSV)",
                    data=msg["df"].to_csv(index=False).encode("utf-8"),
                    file_name=f"dphone-results-{msg['id'][:8]}.csv",
                    mime="text/csv",
                    key=f"dl-{msg['id']}",
                    use_container_width=True,
                )


def answer_question(prompt: str):
    """Route the question, get answers, append and rerun to render cleanly."""
    st.session_state.messages.append(
        {"role": "user", "content": prompt, "id": str(uuid.uuid4())})
    with st.chat_message("user"):
        st.markdown(prompt)

    started = time.time()
    override = ROUTE_OPTIONS.get(st.session_state.get("route-override") or "Auto")
    if override:
        source = override
    else:
        with st.status("🧠 Choosing the best engine for your question…"):
            source = route_question(prompt)
    sections = []
    sql, tables, df, suggested = None, [], None, []
    rag_tokens_in, rag_tokens_out = None, None

    if source in ("genie", "both"):
        try:
            with st.status("📊 Asking Genie about the sales data…"):
                st.session_state.genie_conversation_id, msg = genie_ask(
                    prompt, st.session_state.genie_conversation_id)
                g_answer, sql, tables, suggested = genie_parse(msg)
                sections.append("### 📊 Data (Genie)\n\n" + (g_answer or ""))
        except Exception as exc:  # noqa: BLE001
            sections.append(f"### 📊 Data (Genie)\n\n⚠️ Genie could not be reached: `{exc}`")

    if source in ("rag", "both"):
        try:
            with st.status("📚 Searching product documents, wikis and PDFs…"):
                rag_answer, rag_tokens_in, rag_tokens_out = ask_rag(prompt)
                sections.append("### 📚 Documentation (RAG agent)\n\n"
                                + (rag_answer or "_No answer returned._"))
        except Exception as exc:  # noqa: BLE001
            sections.append(f"### 📚 Documentation (RAG agent)\n\n⚠️ The document agent "
                            f"could not be reached: `{exc}`")

    # Execute Genie SQL for the results table / charts
    if sql:
        try:
            with st.status("📈 Running the SQL for results & chart…"):
                df, df_err = run_sql(sql)
                if df_err:
                    df = None
        except Exception:  # noqa: BLE001
            df = None

    answer = "\n\n".join(sections)
    log_request(route=source, question=prompt, answer=answer,
                token_count_input=rag_tokens_in, token_count_output=rag_tokens_out,
                execution_duration_ms=int((time.time() - started) * 1000))
    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "id": str(uuid.uuid4()),
         "source": source, "sql": sql, "tables": tables, "df": df,
         "suggested": suggested, "question": prompt, "feedback_saved": False})
    st.rerun()


for m in st.session_state.messages:
    render_message(m)

# Follow-up suggestions and feedback under the latest assistant answer
if st.session_state.messages and st.session_state.messages[-1]["role"] == "assistant":
    last = st.session_state.messages[-1]
    with st.chat_message("assistant", avatar="🤖"):
        if last.get("suggested"):
            st.markdown("**Try asking:**")
            for i, s in enumerate(last["suggested"][:3]):
                if st.button(s, key=f"sg-{last['id']}-{i}", use_container_width=True):
                    answer_question(s)
                    st.stop()
        if last.get("feedback_saved"):
            st.caption("Feedback recorded for this answer. ✅")
        else:
            st.markdown("**Was this answer helpful?**")
            fb = st.feedback("thumbs", key=f"fb-{last['id']}")
            comment = st.text_input(
                "Optional: tell us what was good or what went wrong",
                key=f"fc-{last['id']}", placeholder="Optional comment")
            if fb is not None:
                rating = "up" if fb == 1 else "down"
                if save_feedback(last["question"], last["source"], rating,
                                 comment, last["content"]):
                    last["feedback_saved"] = True
                    st.success("Thanks! Your feedback was recorded. 💚")
                    st.rerun()


prompt = st.chat_input("Ask about dPhone docs, policies, or sales metrics…")
if prompt:
    answer_question(prompt)
