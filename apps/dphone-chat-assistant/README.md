# dPhone Assistant

Internal employee chat app on **Databricks Apps** (Streamlit). One chat answers both kinds of questions about dPhone:

* **Sales & business data** → answered by a **Genie Agent** with the generated SQL, referenced tables, results table and charts.
* **Product docs / wikis / PDFs** → answered by the existing **RAG serving endpoint** (`dphone_endpoint_advanced`), grounded in retrieved documentation.
* **Both** → the app runs both engines and shows the answers side by side.

Every answer can be rated (👍/👎 + comment); feedback is stored in a Unity Catalog Delta table for quality tracking.

App URL: `https://dphone-chat-assistant-7474659435236853.aws.databricksapps.com`

---

## Architecture

```
                    ┌────────────────────────────────┐
                    │           EMPLOYEE             │
                    │      (browser, app URL)        │
                    └───────────────┬────────────────┘
                                    │  any question
                                    ▼
        ┌───────────────────────────────────────────────────┐
        │   ① STREAMLIT APP  ·  dphone-chat-assistant        │
        │      chat UI · SQL/charts · feedback · history     │
        └────────────────────┬──────────────────────────────┘
                             │
                             │ ② SMART ROUTER  (every question)
                             │   gpt-oss-20b · max_tokens 512
                             │   keyword fallback on error
                             ▼
                  ┌──────────┴──────────┐
                  │  classify question  │
                  └──────────┬──────────┘
        ┌───────────────────┼───────────────────┐
        │                   │                   │
   "sales, totals,     "docs, policy,     "sales AND docs"
    regions, trends"     specs, how-to"
        │                   │                   │
        ▼                   ▼                   ▼ (BOTH = both paths,
┌──────────────────────┐ ┌──────────────────────────────┐  combined)
│  ③ GENIE AGENT       │ │ ④ RAG SERVING ENDPOINT       │
│ dPhone Sales         │ │  dphone_endpoint_advanced    │
│ Analytics Genie      │ │  (Responses API: "input")    │
│ space 01f2…459a      │ │  scale-to-zero · 600s timeout│
└─────────┬────────────┘ └─────────┬─────────────────────┘
          │                        │ agent tool call
          ▼                        ▼
┌──────────────────────┐ ┌──────────────────────────────┐
│ workspace.genai_     │ │ ⑤ VECTOR SEARCH              │
│ course.dphone_       │ │  vs_endpoint · dphone_vs_    │
│ sales_data (Delta)   │ │  index ▸ docs/wikis/PDFs     │
└─────────┬────────────┘ └─────────┬─────────────────────┘
          │ answer + SQL + tables used │ retrieved chunks →
          │ + suggested follow-ups     │ agent writes grounded
          ▼                            │ answer
┌──────────────────────────────────────┐
│ ⑦ SQL WAREHOUSE (09e1956a…)          │
│   app re-runs Genie SQL via the      │
│   Statement Execution API → results │
└─────────┬────────────────────────────┘
          ▼
┌──────────────────────────────────────┐
│ ⑧ RESULTS TABLE + PLOTLY CHART        │
│   Table / Bar / Line / Area / Pie     │
└─────────┬─────────────────────────────┘
          ▼
┌────────────────────────────────────────────────────┐
│ ⑨ GROUNDED ANSWER IN CHAT                           │
│   text + "Answered by" + data sources + SQL expander│
│   + results/chart + follow-up suggestion buttons   │
└─────────┬────────────────────────────────────────────┘
          │ 👍 / 👎 + optional comment
          ▼
┌────────────────────────────────────────────────────┐
│ ⑩ FEEDBACK TABLE                                    │
│   workspace.genai_course.dphone_chat_app_feedback   │
│   parameterized INSERT (:params → injection-proof) │
└────────────────────────────────────────────────────┘
```

## End-to-end flows by request type

| Question type | Example | Route | Services involved |
|---|---|---|---|
| Data / metrics | "Total sales by region last quarter?" | GENIE | Router → Genie space → `dphone_sales_data` → SQL warehouse |
| Docs / policy | "What are the available dPhone models?" | RAG | Router → serving endpoint → vector search index → docs |
| Combined | "Why did sales drop given our refund policy?" | BOTH | Both paths, answers shown as two sections |

The router is an LLM call (`databricks-gpt-oss-20b`, one-word label GENIE/RAG/BOTH, ~0.5s). If it fails, a keyword heuristic decides; if that matches nothing, the app queries both engines.

## Components & identifiers

| Component | Name / ID | Notes |
|---|---|---|
| Databricks App | `dphone-chat-assistant` | Streamlit, source in this folder |
| Router LLM endpoint | `databricks-gpt-oss-20b` | reasoning model — needs `max_tokens ≥ 512` (see Gotchas) |
| Genie Agent | "dPhone Sales Analytics Genie", space `01f20342b0b414e588aae423e308459a` | over `workspace.genai_course.dphone_sales_data` |
| RAG serving endpoint | `dphone_endpoint_advanced` | MLflow agent `workspace.genai_course.dphone_advanced_agent`, task `agent/v1/responses` |
| Vector Search | endpoint `vs_endpoint`, index `workspace.genai_course.dphone_vs_index` | docs / wikis / PDFs knowledge; must be ONLINE |
| SQL warehouse | `09e1956a774371c6` (Serverless Starter Warehouse) | runs Genie SQL + feedback inserts |
| Feedback table | `workspace.genai_course.dphone_chat_app_feedback` | feedback_id (epoch ms), question, answer_source, rating, comment, answer_snippet |
| App service principal | `app-g38674 dphone-chat-assistant` (id `83d8c369-f113-49ce-a554-acb531159e0c`) | permissions come from app resources |

## Repository structure

```
dphone-chat-assistant/
├── README.md          # this file
├── app.py             # the whole app (Streamlit UI + backend logic)
├── app.yaml           # app command + environment variables
└── requirements.txt   # streamlit, databricks-sdk, pandas, plotly, requests
```

`app.py` layout: configuration → authenticated `requests` session (runs as the app service principal) → `route_question` (LLM router) → `ask_rag` / `genie_ask` + `genie_parse` → `run_sql` (Statement Execution API) → `save_feedback` (parameterized INSERT) → chart rendering → Streamlit chat UI with feedback widgets.

## Configuration (app.yaml)

| Env var | Value |
|---|---|
| `GENIE_SPACE_ID` | `01f20342b0b414e588aae423e308459a` |
| `RAG_ENDPOINT` | `dphone_endpoint_advanced` |
| `ROUTER_ENDPOINT` | `databricks-gpt-oss-20b` |
| `FEEDBACK_TABLE` | `workspace.genai_course.dphone_chat_app_feedback` |
| `DATABRICKS_WAREHOUSE_ID` | `09e1956a774371c6` |

App resources (attached in app settings, *not* in this folder): `serving_endpoint` ×2 (CAN_QUERY), `genie_space` (CAN_RUN), `sql_warehouse` (CAN_USE), and `uc_securable` for the sales table (SELECT) and feedback table (MODIFY). Attaching resources automatically grants the app's service principal everything it needs, including `USE CATALOG` / `USE SCHEMA`.

## Operations runbook

* **Cold starts**: the RAG endpoint scales to zero. The first docs question after an idle period can take ~2–5 minutes (app timeout is 600s); subsequent answers are ~3s.
* **Vector search endpoint**: `vs_endpoint` must be ONLINE for any docs answer. If it was stopped, the RAG agent fails with `AI Search endpoint vs_endpoint is stopped` — start it from Catalog → Vector Search endpoints (takes a few minutes) or the API. It does **not** auto-start on request.
* **Warehouse**: Serverless Starter Warehouse auto-resumes on first query.
* **Rate limits**: workspace QPS on `databricks-gpt-oss-20b` (pay-per-token) is low; a burst of simultaneous users may see 429s on routing. The app falls back to keyword routing, so answers still work.
* **Data**: `dphone_sales_data` currently holds 1,000 generated sample rows (Jul–Dec 2026, ~$1.6M total, 5 regions). Replace with production sales data when available — Genie needs no code change.

## Feedback data

Every rating appends one row to `workspace.genai_course.dphone_chat_app_feedback`:

| Column | Content |
|---|---|
| `feedback_id` | epoch milliseconds |
| `created_at` | timestamp of the rating |
| `question` | the question asked |
| `answer_source` | `genie` / `rag` / `both` |
| `rating` | `up` / `down` |
| `comment` | optional free text (NULL when empty) |
| `answer_snippet` | first 500 chars of the answer |

Query it for quality analytics, e.g. thumbs-down rate per source, common complaint themes.

## Engineering gotchas (verified live — read before touching the integrations)

1. **Router model is a reasoning model**: `gpt-oss-20b` emits its chain-of-thought in `reasoning_content` before `content`. With a small `max_tokens` the reasoning exhausts the budget and `content` comes back **empty** (routing silently falls back to keywords). Keep `max_tokens ≥ 512`.
2. **RAG endpoint speaks the Responses API**: the invocation body must be `{"input": [{"role": "user", "content": q}]}` — **not** chat-completions `messages` (fails schema enforcement with HTTP 400).
3. **Serving invocations path** (from app code): `POST /serving-endpoints/{name}/invocations` — **no** `/api/2.0` prefix (404 otherwise).
4. **Genie attachments have no `type` field**: each attachment's kind is identified only by its payload key — `query` (SQL + thoughts), `text` (answer), `suggested_questions`, `viz`. Parse by key presence, not by `att["type"]`.
5. **Genie message status is `COMPLETED`**, not `SUCCEEDED`; attachments can lag the terminal status by a couple of polls — wait a short grace period for them.
6. **Statement Execution API collapses doubled single quotes**: `SELECT 'It''s'` returns `Its`. Never embed escaped strings in statement text — use named `parameters` (`{name, value, type}` with LONG/STRING) as `save_feedback` does.
7. **Vector Search API state shape changes**: while an endpoint is STARTING the state is under `state`; once ONLINE it moves to `endpoint_status.state`. Handle both when polling.
8. **Genie `query_result` on the message has no rows** (only `statement_id` + `row_count`) — the app re-runs the SQL itself on the warehouse.

## Deploying

```bash
databricks apps deploy dphone-chat-assistant \
  --source-code-path /Workspace/Users/akaipbay@gmail.com/dphone-chat-assistant
```

Or use the Apps UI → dphone-chat-assistant → Deploy. Deploys are SNAPSHOT mode; file edits do **not** reach the running app until you redeploy.
