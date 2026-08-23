# Delivery Operations RCA Agent

AI-powered conversational RCA (Root Cause Analysis) agent for quick-commerce delivery operations.

Built as part of the AI Engineering take-home assignment.

---

# Features

- Multi-turn conversational analytics
- City-level RCA
- Store-level RCA
- Hour-level drilldowns
- Dynamic SQL analytics
- LangGraph orchestration
- Hybrid MCP architecture
- Deterministic RCA engine
- Conversational frontend

---

# Tech Stack

## Backend
- Python
- FastAPI
- LangGraph
- DuckDB
- Gemini 2.0 Flash

## Agent / AI
- LangGraph
- MCP (Model Context Protocol)

## Frontend
-  Minimal Chat UI using html,css

---

# Architecture Overview

The system uses a hybrid architecture combining deterministic RCA workflows with dynamic SQL analytics.

---

# Core Components

## 1. LangGraph Agent

Responsible for:
- intent parsing
- routing
- conversation orchestration
- multi-turn context handling
- tool selection

---

## 2. Custom RCA MCP Server

Handles deterministic RCA workflows aligned with the RCA playbook.

### Exposed Tools

- `get_store_rca`
- `get_city_day_summary`
- `get_store_hours`
- `search_stores`

### Why?

The RCA playbook contains strict business rules and thresholds that should not rely on LLM-generated SQL.

This server ensures:
- deterministic outputs
- reproducible RCA behavior
- lower hallucination risk
- optimized retrieval for known workflows

---

## 3. Open-source DuckDB MCP Server

Uses the open-source DuckDB MCP server for exploratory analytics and dynamic SQL execution.

Example:
- rankings
- comparisons
- trend analysis
- aggregate analytics
- open-ended questions

### Why?

Pre-building tools for every possible analytical question is not scalable.

The SQL agent uses:
- LLM-generated SQL
- DuckDB MCP execution tools
- LLM narration layer

This enables flexible analytical querying while keeping RCA logic deterministic.

---

## 4. RCA Engine

Deterministic implementation of the RCA playbook.

Handles:
- breach analysis
- pileup analysis
- rider capacity analysis
- utilization checks
- report formatting

The RCA engine does not depend on the LLM.

---

# Graph Flow

```text
parse_intent
    ├── handle_chitchat
    ├── ask_clarification
    ├── deterministic_rca_flow
    │       ├── query_data
    │       ├── run_rca_analysis
    │       └── format_response
    └── sql_agent

# AI Tools Used

I used GitHub Copilot during development primarily for:

* prompt refinement
* boilerplate generation
* frontend code generation
* small utility functions
* debugging assistance
* mathematical implementations inside the RCA engine

The core system architecture and implementation were built manually, including:

* LangGraph workflow design
* graph nodes and routing logic
* MCP integration architecture
* deterministic RCA flow
* multi-turn conversation handling
* tool orchestration decisions

I also iterated on and modified generated suggestions wherever needed to better align with the RCA playbook and overall system design.
