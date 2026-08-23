# AI Engineering Take-Home — Delivery Operations RCA Agent

## Background

Loadshare runs delivery operations for Amazon's quick-commerce business across multiple cities. When an order is ready at a dark store, a rider needs to be assigned and dispatched within tight SLAs. The primary SLA metric is **OR2A (Order Ready to Assignment)** — the minutes between an order becoming ready and a rider being assigned to it.

When OR2A breaches SLA at a store-hour, an analyst runs a root-cause analysis (RCA) to figure out why: did demand spike past the forecast, did orders pile up from a bad previous hour, or did the rider supply fall short on booking or utilization? Today this RCA is run manually using SQL plus a written playbook. We want an agent that can do it conversationally and on demand.

## What you're building

One underlying agent surfaced two ways:

1. **A multi-turn chat agent** that ops users can question in natural language — at city, store, or hour granularity. Should support at least 5-turn conversations within a session, including drill-downs, follow-ups, and context switches. Session persistence is not required — refresh can start a new session.

2. **A minimal chat frontend** wired to the agent. No styling expected — the point is to demonstrate the multi-turn behavior live during the walkthrough.

## What we expect to see you demonstrate

- **LangGraph** as the orchestration layer for the agent.
- **MCP integration** — at least one open-source MCP server consumed by your agent. Which server, and where in your design, is your choice.
- **Tool design and implementation** — your judgment about what's a tool, what lives in prompts, what lives in deterministic code.
- **A working multi-turn frontend** that exercises the agent during the walkthrough.

We don't prescribe which MCP server you use, where you draw the deterministic-vs-LLM line, or how you structure the graph. Make those choices and be ready to defend them.

## Tech stack

Your call. Pick the LLM, framework, language, and libraries that let you ship inside the time budget. Backend in Python (FastAPI) or Node (Express/Next) is fine — anything else, check with us first. Frontend can be anything — vanilla HTML/JS, React, Next, Streamlit — as long as it demonstrates multi-turn cleanly.

**We will not penalize you for the LLM's reasoning quality.** We're grading the build, not the model output.

## What's provided

In the project folder:

- `data/amazon_orders_gold_20260422.csv` — pre-aggregated store × hour table for one day. This is the table you'll be querying for RCA.
- `docs/amazon_orders_gold.md` — schema for the gold table.
- `docs/order_ready_to_assignment.md` — OR2A metric definition.
- `docs/amazon_rca_logic.md` — the RCA playbook. **Read this carefully** — it's the source of truth for diagnostic logic, thresholds, and output format.

You decide how to load the CSV into a database (SQLite, Postgres, DuckDB — your call) and how your agent accesses the reference docs.

## Sample questions to self-test

Your agent should handle these sensibly. We'll exercise a similar set during the walkthrough, plus 2-3 questions we haven't shared.

1. "How did Bangalore do on 2026-04-22?"
2. "Why did TBC8 underperform that day?"
3. "Walk me through the morning hours at TBC8."
4. "What about TBF1?"
5. "How did TBC9 do?"

## Deliverables

- **A repo** — GitHub link or zip. README must include setup instructions clear enough for us to run your code during the walkthrough.
- **A short note in the README** on what AI tools you used (Claude Code, Codex, Cursor, etc.) and roughly how — what you generated, what you wrote yourself, what you discarded.
- **Come prepared to walk us through your design choices and tradeoffs** on the call.

## Logistics

- **Deadline:** Monday, 27 April 2026, 4:00 PM IST.
- **Walkthrough:** ~45-60 minutes after submission. We'll review your code, watch you run the agent live against the sample questions plus a few held-back ones, and discuss your tradeoffs.
- **Out of scope:** Recommendations engine, session persistence, fancy UI, auth, deployment infrastructure.

If something blocks you, reach out before burning hours on it.

---

*Good luck. We're more interested in your judgment than in completeness.*
