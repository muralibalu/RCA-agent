"""
rca_agent.py — LangGraph agent that uses the MCP server for all data access.

Design:
  - MCP server (mcp_server.py) runs as a subprocess; agent talks to it via stdio.
  - LLM handles: intent parsing, chitchat responses, sql narration.
  - RCAEngine handles: deterministic playbook checks (thresholds, flags, formatting).

Graph routing (from parse_intent via decide_action):
  stop_flow=true           → handle_chitchat    → END
  needs_clarification=true → ask_clarification  → END
  granularity=city-day     ┐
  granularity=store-day    ├→ query_data → run_rca_analysis → format_response → END
  granularity=store-hours  ┘
  granularity=dynamic      → sql_agent          → END
  fallback                 → ask_clarification  → END
"""

import asyncio
from datetime import datetime
import json
import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict

from dotenv import load_dotenv
load_dotenv()

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import END, StateGraph

from rca_engine import RCAEngine

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger(__name__)
if not logger.handlers:
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter(
        "%(asctime)s %(levelname)s [%(name)s:%(lineno)d] %(funcName)s() %(message)s"
    )
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    fh = RotatingFileHandler(
        LOG_DIR / "debug.log", maxBytes=5_000_000, backupCount=5, encoding="utf-8"
    )
    fh.setFormatter(fmt)
    logger.addHandler(sh)
    logger.addHandler(fh)


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

class RCAState(TypedDict):
    # Full conversation history — passed back by caller each turn for multi-turn
    messages:      List[BaseMessage]

    # Sticky context — survives across turns until overridden
    city:          Optional[str]
    store:         Optional[str]
    date:          Optional[str]
    hour_start:    Optional[int]
    hour_end:      Optional[int]

    # Within-turn working data
    user_query:    str
    parsed_intent: Optional[Dict[str, Any]]
    mcp_data:      Optional[Any]        # raw return from MCP tool
    rca_results:   Optional[List[Any]]  # list of HourRCA objects
    response:      str                  # final text for this turn


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class RCAAgent:

    def __init__(self, google_api_key: Optional[str] = None):
        self.api_key = google_api_key or os.getenv("GOOGLE_API_KEY")
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash",
            temperature=0.1,
            google_api_key=self.api_key,
        )
        self.mcp_server_path = str(Path(__file__).parent / "mcp_server.py")
        self.db_path = str(Path(__file__).parent.parent / "data" / "rca_database.db")
        logger.debug(
            "RCAAgent initialized model=gemini-2.0-flash mcp=%s key_set=%s",
            self.mcp_server_path, bool(self.api_key),
        )

    # ------------------------------------------------------------------
    # MCP config
    # ------------------------------------------------------------------

    def _mcp_config(self) -> Dict:
        return {
            "rca": {
                "command": "python",
                "args": [self.mcp_server_path],
                "transport": "stdio",
            },
            # Open-source motherduck MCP server — handles all dynamic SQL execution
            # This is the "real" open-source MCP server the brief asked for.
            "duckdb": {
                "command": "uvx",
                "args": [
                    "mcp-server-motherduck",
                    "--db-path", self.db_path,
                    # read-only: no writes needed, also avoids holding file lock
                ],
                "transport": "stdio",
            },
        }

    # ------------------------------------------------------------------
    # Node factory — all nodes are closures over `tools` and `llm`
    # ------------------------------------------------------------------

    def _make_nodes(self, tools: list) -> Dict:

        tool_map = {t.name: t for t in tools}
        # date_tool = tool_map["get_current_date"]
        llm      = self.llm

        # ----------------------------------------------------------------
        # Helpers
        # ----------------------------------------------------------------

        async def _tool(name: str, **kwargs) -> Any:
            """Invoke an MCP tool by name. Always awaited."""
            logger.debug("MCP tool=%s args=%s", name, kwargs)
            t = tool_map.get(name)
            if t is None:
                logger.error("Tool %r not found", name)
                return json.dumps({"error": f"Tool {name!r} not found"})
            result = await t.ainvoke(kwargs)
            logger.debug("Tool %s returned type=%s", name, type(result).__name__)
            return result

        def _parse_json(raw: Any) -> Any:
            """
            Normalise MCP tool output to a plain Python object.
            Some adapters return [{"type":"text","text":"..."}] instead of a plain string.
            """
            if isinstance(raw, list):
                # content-block list from MCP adapter
                block = raw[0] if raw else {}
                text  = block.get("text", "")
                try:
                    return json.loads(text) if isinstance(text, str) else text
                except Exception:
                    return None

            if isinstance(raw, str):
                try:
                    return json.loads(raw)
                except Exception:
                    return None

            return raw  # already a dict/list

        def _strip_llm_json(content: str) -> str:
            """Strip markdown fences that LLMs add despite being told not to."""
            content = content.strip()
            if content.startswith("```"):
                content = content.strip("`").lstrip("json").strip()
            return content

        # ----------------------------------------------------------------
        # Node 1: parse_intent
        # ----------------------------------------------------------------

        def parse_intent(state: RCAState) -> RCAState:
            history_text = "\n".join(
                f"{'User' if isinstance(m, HumanMessage) else 'Assistant'}: {m.content}"
                for m in state["messages"][:-1]   # exclude current turn
            )

            ctx_parts = []
            if state.get("city"):  ctx_parts.append(f"city={state['city']}")
            if state.get("store"): ctx_parts.append(f"store={state['store']}")
            if state.get("date"):  ctx_parts.append(f"date={state['date']}")
            ctx = ", ".join(ctx_parts) or "none"

            today=  datetime.now().strftime("%Y-%m-%d")
            prompt = f"""
You are an intent parser for a quick-commerce delivery RCA (Root Cause Analysis) analytics system.

Return a single valid JSON object. Nothing else. No explanation. No markdown.

=== STEP 1: IS THIS A GREETING OR IRRELEVANT QUERY? ===

Set stop_flow=true for ANY of these:
- Greetings: hi, hello, hey, howdy, good morning/evening, what's up
- Acknowledgements: thanks, ok, got it, great, nice, cool, bye
- Off-topic: jokes, weather, sports, coding, anything unrelated to delivery ops

If stop_flow=true → return immediately with all other fields as null/false.

=== STEP 2: CLASSIFY ANALYTICS QUERY ===

Only reach here if stop_flow=false.

STICKY CONTEXT: {ctx}

CONVERSATION HISTORY:
{history_text or "(first turn)"}

USER QUERY:
{state['user_query']}

STORE IDS:
- Valid store ids look like: STORE_001, STORE_008
- If user says "store 8" or "tbc8",
  set store to the RAW user text exactly as written
- Never invent a STORE_XXX id

STORE REFERENCE RULES:
- Do NOT treat vague references like:
  "that store", "this store", "the store",
  "that outlet", "this outlet"
  as valid store names
- These are placeholders/pronouns, not real identifiers
- ONLY set "store" when:
  - the query contains an explicit store id
  - a clear alias like "store 8", "tbc8"
  - or the store can be inferred from sticky context/history
- If vague references are used without prior context:
  - set store=null
  - set granularity="store-day"
  - set needs_clarification=true

CITIES:
Bangalore, Hyderabad, Chennai, Mumbai, Pune,
Delhi, Noida, Gurgaon, Faridabad


DATE RULES:
- Today's date is: {today}
- Resolve relative dates like:
  today, yesterday, last week, last 2 days
  using this date.
  
RANULARITY — ROUTING DECISION, NOT JUST SEMANTIC LABEL:
Granularity controls which backend pipeline runs. There are 3 fixed deterministic
pipelines and 1 dynamic fallback. Choose carefully.

"city-day" — USE ONLY FOR:
  - Overall city performance summary for a day
  - "How did Bangalore do?", "Show Hyderabad performance"
  - ONE city, ONE day, high-level summary
  Backend: calls get_city_day_summary() → fixed per-store metrics table
  DO NOT USE FOR: rankings, comparisons, cross-city, custom metrics, top/bottom stores

"store-day" — USE ONLY FOR:
  - RCA / root cause analysis of ONE store for a day
  - "Why did STORE_008 underperform?", "What happened at STORE_011?"
  - ONE store, ONE day, root cause style
  Backend: calls get_store_rca() → runs RCAEngine → fixed RCA report
  DO NOT USE FOR: rankings, comparisons, multi-store, custom aggregations

"store-hours" — USE ONLY FOR:
  - Drilldown into ONE store during a specific time window
  - "Walk me through STORE_008 morning hours", "Evening at STORE_011"
  - ONE store, ONE time window
  Backend: calls get_store_hours() → fixed hourly RCA rows
  DO NOT USE FOR: anything spanning multiple stores or full-day analysis

"dynamic-analytics" — USE FOR EVERYTHING ELSE:
  - Rankings, comparisons, trends, aggregates, filtering, sorting
  - Cross-store or cross-city analysis
  - Custom metrics or anything not cleanly matching the 3 above
  - "Top 10 stores by breach rate", "Compare Bangalore vs Hyderabad"
  - "Which stores had pileup?", "Stores with poor utilization"
  Backend: SQL generation agent — fully flexible
  WHEN IN DOUBT → choose dynamic-analytics over forcing into a fixed pipeline

"unknown" — USE ONLY WHEN:
  - The intent is genuinely too ambiguous to route anywhere
  - Clarification is needed before any pipeline can run

ROUTING PHILOSOPHY:
  If the query cleanly matches a fixed pipeline → use it
  If there is ANY doubt, custom metric, or ranking involved → dynamic-analytics
  Never force a query into a fixed pipeline just because it mentions a store or city

HOUR WINDOWS:
- morning   → 6–12
- afternoon → 12–17
- evening   → 17–22
- night     → 22–24

CLARIFICATION RULES:
- Set needs_clarification=true ONLY when:
  - the intent requires a specific store/city
  - AND it cannot be inferred from query or sticky context

- Set needs_clarification=false for:
  - dynamic-analytics queries
  (no specific entity required)

=== OUTPUT ===

{{
  "city":                 string or null,
  "store":                string or null,
  "date":                 "YYYY-MM-DD" or null,
  "hour_start":           integer or null,
  "hour_end":             integer or null,
  "granularity":          "city-day" | "store-day" | "store-hours" | "dynamic-analytics" | "unknown",
  "needs_clarification":  true | false,
  "clarification_reason": string or null,
  "stop_flow":            true | false
}}
"""
            logger.info("parse_intent query=%r ctx=%s", state["user_query"], ctx)
            # intent_llm = llm.bind_tools([date_tool])
            resp = llm.invoke([HumanMessage(content=prompt)])

            try:
                parsed = json.loads(_strip_llm_json(resp.content))
            except Exception:
                logger.exception("Failed to parse intent JSON — using safe fallback")
                parsed = {
                    "granularity": "unknown",
                    "stop_flow": False,
                    "needs_clarification": True,
                    "clarification_reason": "I couldn't understand your query. Could you rephrase it?",
                }

            logger.debug("Parsed intent: %s", parsed)
            new = dict(state)
            new["parsed_intent"] = parsed

            # Trust the LLM completely — it sees the full conversation history
            # and decides what's relevant. Take its output as-is, no merging.
            new["city"]       = parsed.get("city")
            new["store"]      = parsed.get("store")
            new["date"]       = parsed.get("date")
            new["hour_start"] = parsed.get("hour_start")
            new["hour_end"]   = parsed.get("hour_end")

            # Apply date default
            if not new.get("date"):
                new["date"] = "2026-04-22"

            return new

        # ----------------------------------------------------------------
        # Router: decide_action  (pure function — no LLM, no side effects)
        # ----------------------------------------------------------------

        def decide_action(state: RCAState) -> str:
            intent      = state.get("parsed_intent") or {}
            granularity = intent.get("granularity", "unknown")
            has_entity  = bool(state.get("store") or state.get("city"))

            # 1. Greeting / irrelevant / off-topic
            if intent.get("stop_flow"):
                logger.info("route → handle_chitchat")
                return "handle_chitchat"

            # 2. Needs clarification (deterministic query, entity missing)
            if intent.get("needs_clarification"):
                logger.info("route → ask_clarification (%s)", intent.get("clarification_reason"))
                return "ask_clarification"

            # 3. Dynamic / open-ended analytics
            if granularity == "dynamic-analytics":
                logger.info("route → sql_agent")
                return "sql_agent"

            # 4. Known deterministic workflows
            if granularity in ("city-day", "store-day", "store-hours"):
                if has_entity:
                    logger.info("route → query_data (granularity=%s)", granularity)
                    return "query_data"
                else:
                    logger.info("route → ask_clarification (no entity for %s)", granularity)
                    return "ask_clarification"

            # 5. Unknown — try sql_agent if we have any context, else clarify
            if has_entity:
                logger.info("route → sql_agent (unknown granularity but has entity)")
                return "sql_agent"

            logger.info("route → ask_clarification (unknown, no entity)")
            return "ask_clarification"

        # ----------------------------------------------------------------
        # Node 2: handle_chitchat  — LLM responds naturally, no DB access
        # ----------------------------------------------------------------

        def handle_chitchat(state: RCAState) -> RCAState:
            """
            Returns a hardcoded generic message for greetings and irrelevant queries.
            No LLM call, no DB access.
            """
            msg = (
                "I'm a quick-commerce delivery RCA assistant. "
                "I can help you analyse store or city performance, OR2A SLA breaches, "
                "demand spikes, pileups, and rider capacity issues.\n\n"
                "Try asking: *\"How did STORE_008 do on 2026-04-22?\"* "
                "or *\"Why did Bangalore underperform?\"*"
            )
            new = dict(state)
            new["response"] = msg
            new["messages"] = list(state["messages"]) + [AIMessage(content=msg)]
            logger.info("handle_chitchat: returned generic message")
            return new

        # ----------------------------------------------------------------
        # Node 3: query_data  — resolves alias then calls correct MCP tool
        # ----------------------------------------------------------------

        async def query_data(state: RCAState) -> RCAState:
            intent      = state.get("parsed_intent") or {}
            granularity = intent.get("granularity", "store-day")
            store       = state.get("store")
            city        = state.get("city")
            date        = state.get("date", "2026-04-22")
            new         = dict(state)

            # Resolve store alias when it's not already in STORE_XXX format
            if store and not store.upper().startswith("STORE_"):
                raw     = await _tool("search_stores", query=store, city=city)  # ← await fixed
                matches = _parse_json(raw)
                logger.debug("search_stores for %r → %s", store, matches)

                if matches and isinstance(matches, list) and len(matches) > 0:
                    resolved     = matches[0]["store"]
                    new["store"] = resolved
                    store        = resolved
                    logger.info("Resolved alias → %s", resolved)
                else:
                    new["response"] = (
                        f"I couldn't find a store matching **{store}**"
                        + (f" in {city}" if city else "")
                        + ". Stores are named STORE_001 … STORE_233. "
                        + "Try 'store 8' or 'STORE_008'."
                    )
                    logger.warning("Alias unresolved: %r", store)
                    return new

            # Choose MCP tool based on granularity
            if granularity == "city-day" and city and not store:
                logger.info("MCP get_city_day_summary city=%s date=%s", city, date)
                raw = await _tool("get_city_day_summary", city=city, date=date)

            elif granularity == "store-hours" and store:
                h_start = state.get("hour_start") or intent.get("hour_start") or 6
                h_end   = state.get("hour_end")   or intent.get("hour_end")   or 12
                logger.info("MCP get_store_hours store=%s %s–%s", store, h_start, h_end)
                raw = await _tool(
                    "get_store_hours", store=store, date=date,
                    hour_start=h_start, hour_end=h_end,
                )

            elif store:
                logger.info("MCP get_store_rca store=%s date=%s", store, date)
                raw = await _tool("get_store_rca", store=store, date=date)

            elif city:
                logger.info("MCP get_city_day_summary fallback city=%s date=%s", city, date)
                raw = await _tool("get_city_day_summary", city=city, date=date)

            else:
                new["response"] = "Please specify a store or city."
                return new

            new["mcp_data"] = raw
            return new

        # ----------------------------------------------------------------
        # Node 4: run_rca_analysis  — deterministic RCAEngine, no LLM
        # ----------------------------------------------------------------

        async def run_rca_analysis(state: RCAState) -> RCAState:
            raw         = state.get("mcp_data")
            new         = dict(state)
            intent      = state.get("parsed_intent") or {}
            granularity = intent.get("granularity", "store-day")

            if not raw:
                logger.warning("run_rca_analysis: no raw data")
                new["response"] = "No data was returned from the database."
                return new

            data = _parse_json(raw)
            logger.debug(
                "run_rca_analysis parsed type=%s len=%s",
                type(data).__name__,
                len(data) if isinstance(data, (list, str)) else "n/a",
            )

            if data is None:
                new["response"] = "Could not parse data from the database."
                return new
            if isinstance(data, dict) and "error" in data:
                logger.error("DB error: %s", data["error"])
                new["response"] = f"Database error: {data['error']}"
                return new
            if not data:
                new["response"] = "No matching records found for your query."
                return new

            # City-day: just pass data through — no per-hour RCA needed
            if granularity == "city-day" or (state.get("city") and not state.get("store")):
                new["rca_results"] = None   # format_response checks this to pick city path
                return new

            # Store-level: run deterministic playbook checks
            try:
                results = RCAEngine.analyze_store_day(data)
                logger.info("RCAEngine produced %d hour results", len(results))
                new["rca_results"] = results
            except Exception:
                logger.exception("RCAEngine failed")
                new["response"] = "RCA analysis failed unexpectedly. Please try again."

            return new

        # ----------------------------------------------------------------
        # Node 5: format_response  — deterministic formatters, no LLM
        # ----------------------------------------------------------------

        def format_response(state: RCAState) -> RCAState:
            new         = dict(state)
            intent      = state.get("parsed_intent") or {}
            granularity = intent.get("granularity", "store-day")
            store       = state.get("store")
            city        = state.get("city")
            date        = state.get("date", "2026-04-22")
            rca_results = state.get("rca_results")
            mcp_data    = state.get("mcp_data")

            # Pass through if an upstream node already set an error
            if state.get("response"):
                logger.debug("format_response: passing through existing response")
                return new

            logger.info(
                "format_response granularity=%s store=%s city=%s", granularity, store, city
            )

            # City-day path
            if rca_results is None and mcp_data:
                rows   = _parse_json(mcp_data) or []
                report = RCAEngine.format_city_day_report(rows, city or "City", date)
                new["response"] = report
                new["messages"] = list(state["messages"]) + [AIMessage(content=report)]
                return new

            # No results at all
            if not rca_results:
                new["response"] = f"No data found for **{store}** on {date}."
                return new

            # Store-hours: show ALL hours in the window (not just problem hours)
            if granularity == "store-hours":
                h_start = state.get("hour_start") or 6
                h_end   = state.get("hour_end")   or 12
                report  = RCAEngine.format_store_day_report(
                    rca_results, store or "", date, only_problem_hours=False
                )
                report = f"### Hours {h_start}–{h_end}\n\n" + report

            # Store-day: show only problem hours
            else:
                report = RCAEngine.format_store_day_report(
                    rca_results, store or "", date, only_problem_hours=True
                )

            new["response"] = report
            new["messages"] = list(state["messages"]) + [AIMessage(content=report)]
            logger.info("format_response built report len=%d", len(report))
            return new

        # ----------------------------------------------------------------
        # Node 6: sql_agent  — LLM writes SQL, MCP executes, LLM narrates
        # ----------------------------------------------------------------

        async def sql_agent(state: RCAState) -> RCAState:

            schema = """
        Table: orders_gold
        Business: quick_commerce

        Columns:
        • charge_date (date): Order date — primary date filter
        • store (varchar): Store/facility code
        • city (varchar): Order city
        • hour (float): Hour of day
        • hour_start (timestamp): Hour window start
        • hour_end (timestamp): Hour window end
        • total_orders (bigint): Total orders in store-hour
        • breached_count (bigint): Orders where OR2A exceeded SLA
        • breached_rate (numeric): breached_count / total_orders
        • is_problem_hour (int): 1 if breached_rate > threshold
        • pileup_count (bigint): Unassigned orders carried from previous hour
        • pileup_flag (int): 1 if pileup exists
        • avg_or2a (float): Average OR2A for the store-hour
        • o2a (float): Average O2A for the store-hour
        • completed_order_count (bigint): Delivered orders
        • cancelled_order_count (bigint): Cancelled orders
        • rto_order_count (bigint): RTO orders
        • order_projection (float): Forecasted order volume for the hour
        • slot_name (varchar): Slot name
        • slot_start (time): Slot start time
        • slot_end (time): Slot end time
        • slot_type (varchar): Slot type
        • orginal_size (int): Initial rider capacity
        • current_size (int): Final rider capacity
        • booked_size (bigint): Riders who booked
        • completed_count (bigint): Riders who showed up
        • incompleted_count (bigint): Riders who didn't complete
        • noshow_count (bigint): Riders who didn't show up
        • cancelled_count (bigint): Riders whose slot was cancelled
        • orginal_capacity_booked (numeric)
        • current_capacity_booked (numeric)
        • rider_hours_per_hour (bigint, minutes)
        • booked_hours_per_hour (bigint, minutes)
        • man_hour (numeric)

        Notes:
        - rider_hours_per_hour and booked_hours_per_hour are stored in MINUTES
        - divide by 60 for hour calculations
        - Only date available: 2026-04-22

        Weighted formulas:
        - Weighted OR2A:
        SUM(avg_or2a * total_orders) / SUM(total_orders)

        - Weighted breach rate:
        SUM(breached_count) / SUM(total_orders)
        """

            MAX_RETRIES = 1

            previous_attempts = []

            generated_sql = None
            data = None

            new = dict(state)

            for attempt in range(1, MAX_RETRIES + 1):

                failure_context = ""

                if previous_attempts:

                    failed_attempts_text = "\n\n".join(
                        [
                            f"""
        Attempt {idx + 1}

        Failed SQL:
        {item['sql']}

        Database Error:
        {item['error']}
        """
                            for idx, item in enumerate(previous_attempts)
                        ]
                    )

                    failure_context = f"""
        PREVIOUS FAILED ATTEMPTS:

        {failed_attempts_text}

        Rewrite the SQL correctly.
        Do NOT repeat the same mistakes.
        """

                sql_system = f"""
        You are a DuckDB SQL expert for a quick-commerce delivery analytics system.
        You are a DuckDB SQL expert.

        Write a single SQL query to answer the user's CURRENT question.
Use the conversation history to refine, extend, or re-sort previous queries.

        USER QUESTION:
        "{state['user_query']}"

        SCHEMA:
        {schema}

        STICKY CONTEXT:
        store={state.get('store')}
        city={state.get('city')}
        date={state.get('date')}

        RULES:
        - Return ONLY raw SQL
        - No markdown
        - No explanations
        - Always filter:
            charge_date = '2026-04-22'
        unless another date is explicitly mentioned
        - Use weighted formulas where applicable
        - Limit results to 50 rows maximum
        - Use valid DuckDB syntax

        {failure_context}
        """
                
                sql_messages = [SystemMessage(content=sql_system)] + list(state["messages"])
                sql_resp      = llm.invoke(sql_messages)

                generated_sql = (
                    sql_resp.content.strip()
                    .strip("```sql")
                    .strip("```")
                    .strip()
                )
                logger.info(f"chat history for SQL generation:\n{sql_messages}")
                logger.info(
                    "sql_agent attempt=%s generated_sql=%s",
                    attempt,
                    generated_sql,
                )

                try:

                    raw = await _tool("execute_query", sql=generated_sql)
                    data = _parse_json(raw)

                    # SUCCESS
                    if (
                        data
                        and not (
                            isinstance(data, dict)
                            and "error" in data
                        )
                    ):
                        logger.info(
                            "sql_agent success attempt=%s",
                            attempt,
                        )
                        break

                    err = (
                        data.get("error")
                        if isinstance(data, dict)
                        else "No results returned"
                    )

                    logger.warning(
                        "sql_agent failed attempt=%s error=%s",
                        attempt,
                        err,
                    )

                    previous_attempts.append(
                        {
                            "sql": generated_sql,
                            "error": err,
                        }
                    )

                except Exception as e:

                    logger.exception(
                        "sql_agent exception attempt=%s",
                        attempt,
                    )

                    previous_attempts.append(
                        {
                            "sql": generated_sql,
                            "error": str(e),
                        }
                    )

            # ALL RETRIES FAILED
            if (
                not data
                or (
                    isinstance(data, dict)
                    and "error" in data
                )
            ):

                failure_report = "\n\n".join(
                    [
                        f"""
        Attempt {idx + 1}

        SQL:
        {item['sql']}

        Error:
        {item['error']}
        """
                        for idx, item in enumerate(previous_attempts)
                    ]
                )

                msg = f"""
        I couldn't generate a valid SQL query after {MAX_RETRIES} attempts.

        ### Failed Attempts

        {failure_report}
        """

                logger.error(
                    "sql_agent exhausted retries"
                )

                new["response"] = msg

                new["messages"] = list(state["messages"]) + [
                    AIMessage(content=msg)
                ]

                return new
            # Normalise — data can be a list of rows or a dict
            rows = data if isinstance(data, list) else [data]
            # NARRATION
            narrate_prompt = f"""
        You are a delivery operations analyst.

        The user asked:
        "{state['user_query']}"

        SQL executed:
        {generated_sql}

        Query result JSON:
        {json.dumps(rows[:50], indent=2)}

        Write a clear concise markdown response.

        Rules:
        - Lead with key finding
        - Use markdown table if multiple rows
        - Keep it factual
        - Do not hallucinate values
        - Do not mention SQL unless user asks
        """

            narration = llm.invoke(
                [HumanMessage(content=narrate_prompt)]
            )

            msg = narration.content.strip()

            new["response"] = msg

            new["messages"] = list(state["messages"]) + [
                AIMessage(content=msg)
            ]

            logger.info(
                "sql_agent narration len=%d",
                len(msg),
            )

            return new
        # ----------------------------------------------------------------
        # Node 7: ask_clarification
        # ----------------------------------------------------------------

        def ask_clarification(state: RCAState) -> RCAState:
            intent = state.get("parsed_intent") or {}
            reason = intent.get("clarification_reason")

            # Use the LLM-provided reason if available, else generic prompt
            if reason:
                opening = reason
            else:
                opening = "I need a bit more information to help you."

            msg = (
                f"{opening}\n\n"
                "Could you tell me:\n"
                "- Which **store** (e.g. STORE_008) or **city** (e.g. Bangalore)?\n"
                "- Which **date**? (default is 2026-04-22)\n\n"
                "*Example: \"How did STORE_003 do on 2026-04-22?\"*"
            )

            new = dict(state)
            new["response"] = msg
            new["messages"] = list(state["messages"]) + [AIMessage(content=msg)]
            logger.info("ask_clarification reason=%r", reason)
            return new

        return {
            "parse_intent":     parse_intent,
            "decide_action":    decide_action,
            "handle_chitchat":  handle_chitchat,
            "query_data":       query_data,
            "run_rca_analysis": run_rca_analysis,
            "format_response":  format_response,
            "sql_agent":        sql_agent,
            "ask_clarification": ask_clarification,
        }

    # ------------------------------------------------------------------
    # Graph builder
    # ------------------------------------------------------------------

    def _build_graph(self, tools: list) -> Any:
        nodes = self._make_nodes(tools)

        wf = StateGraph(RCAState)
        wf.add_node("parse_intent",     nodes["parse_intent"])
        wf.add_node("handle_chitchat",  nodes["handle_chitchat"])
        wf.add_node("query_data",       nodes["query_data"])
        wf.add_node("run_rca_analysis", nodes["run_rca_analysis"])
        wf.add_node("format_response",  nodes["format_response"])
        wf.add_node("sql_agent",        nodes["sql_agent"])
        wf.add_node("ask_clarification", nodes["ask_clarification"])

        wf.set_entry_point("parse_intent")

        wf.add_conditional_edges(
            "parse_intent",
            nodes["decide_action"],
            {
                "handle_chitchat":   "handle_chitchat",
                "ask_clarification": "ask_clarification",
                "query_data":        "query_data",
                "sql_agent":         "sql_agent",
            },
        )

        wf.add_edge("handle_chitchat",   END)
        wf.add_edge("ask_clarification", END)
        wf.add_edge("query_data",        "run_rca_analysis")
        wf.add_edge("run_rca_analysis",  "format_response")
        wf.add_edge("format_response",   END)
        wf.add_edge("sql_agent",         END)

        return wf.compile()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def chat_async(
        self,
        user_query: str,
        history:  Optional[List[BaseMessage]] = None,
        context:  Optional[Dict[str, Any]]    = None,
    ) -> tuple[str, List[BaseMessage], Dict[str, Any]]:
        """
        Single-turn entry. Returns (response, updated_history, updated_context).
        Caller stores history + context and passes them back next turn.
        """
        ctx     = context or {}
        history = list(history or [])
        history.append(HumanMessage(content=user_query))

        state: RCAState = {
            "messages":     history,
            "city":         ctx.get("city"),
            "store":        ctx.get("store"),
            "date":         ctx.get("date"),
            "hour_start":   ctx.get("hour_start"),
            "hour_end":     ctx.get("hour_end"),
            "user_query":   user_query,
            "parsed_intent": None,
            "mcp_data":     None,
            "rca_results":  None,
            "response":     "",
        }

        logger.info("chat_async query=%r ctx=%s", user_query, ctx)

        client = MultiServerMCPClient(self._mcp_config())

        tools = await client.get_tools()
        logger.info(f"all available tools-{tools}")

        graph = self._build_graph(tools)

        result = await graph.ainvoke(state)

        response        = result["response"]
        updated_history = result["messages"]
        updated_ctx     = {
            "city":       result.get("city"),
            "store":      result.get("store"),
            "date":       result.get("date"),
            "hour_start": result.get("hour_start"),
            "hour_end":   result.get("hour_end"),
        }

        logger.info("chat_async done len=%d ctx=%s", len(response), updated_ctx)
        return response, updated_history, updated_ctx

    def chat(
        self,
        user_query: str,
        history:  Optional[List[BaseMessage]] = None,
        context:  Optional[Dict[str, Any]]    = None,
    ) -> tuple[str, List[BaseMessage], Dict[str, Any]]:
        """Sync wrapper — safe to call from non-async code."""
        return asyncio.run(self.chat_async(user_query, history, context))
