"""
app.py — FastAPI backend exposing the RCA agent as a REST API.

Sessions are held in memory (dict keyed by session_id).
Refresh = new session_id = fresh context. No DB persistence needed.
"""

import logging
from logging.handlers import RotatingFileHandler
import os
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
file_handler = RotatingFileHandler(LOG_DIR / "debug.log", maxBytes=5_000_000, backupCount=5, encoding="utf-8")
formatter = logging.Formatter("%(asctime)s %(levelname)s [%(name)s:%(lineno)d] %(funcName)s() %(message)s")
file_handler.setFormatter(formatter)
console_handler = logging.StreamHandler()
console_handler.setFormatter(formatter)
logging.basicConfig(level=logging.INFO, handlers=[console_handler, file_handler])
logger = logging.getLogger(__name__)

from rca_agent import RCAAgent

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Quick Commerce RCA Agent",
    description="Conversational RCA agent for delivery operations",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files (UI)
static_dir = Path(__file__).resolve().parent
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# ---------------------------------------------------------------------------
# In-memory session store
# { session_id: { "history": [...], "context": {...} } }
# ---------------------------------------------------------------------------

sessions: Dict[str, Dict[str, Any]] = {}

# ---------------------------------------------------------------------------
# Singleton agent (LLM client initialised once)
# ---------------------------------------------------------------------------

_agent: Optional[RCAAgent] = None


def get_agent() -> RCAAgent:
    global _agent
    if _agent is None:
        key = os.getenv("GOOGLE_API_KEY")
        if not key:
            logger.error("GOOGLE_API_KEY not set")
            raise HTTPException(500, "GOOGLE_API_KEY not set")
        _agent = RCAAgent(google_api_key=key)
        logger.info("RCAAgent singleton created")
    return _agent


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    query: str
    session_id: Optional[str] = None   # if None, a new session is created


class ChatResponse(BaseModel):
    response: str
    session_id: str
    context: Dict[str, Any]


class SessionResponse(BaseModel):
    session_id: str
    message: str


class HealthResponse(BaseModel):
    status: str
    message: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _serialise_messages(messages: List[BaseMessage]) -> List[Dict]:
    out = []
    for m in messages:
        out.append({
            "role": "user" if isinstance(m, HumanMessage) else "assistant",
            "content": m.content,
        })
    return out


def _deserialise_messages(raw: List[Dict]) -> List[BaseMessage]:
    out = []
    for m in raw:
        if m["role"] == "user":
            out.append(HumanMessage(content=m["content"]))
        else:
            out.append(AIMessage(content=m["content"]))
    return out


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse)
async def health_check():
    db_path = Path(__file__).parent.parent / "data" / "rca_database.db"
    if db_path.exists():
        return HealthResponse(status="healthy", message="Database file found.")
    return HealthResponse(
        status="degraded",
        message=f"Database not found at {db_path}. Run setup_database.py.",
    )
    


@app.post("/session", response_model=SessionResponse)
async def create_session():
    """Create a new conversation session. Returns session_id."""
    sid = str(uuid.uuid4())
    sessions[sid] = {"history": [], "context": {}}
    logger.info(f"New session: {sid}")
    return SessionResponse(session_id=sid, message="Session created.")


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Main chat endpoint.
    Pass session_id to continue a conversation.
    Omit session_id (or pass null) to auto-create a new session.
    """
    # Resolve session
    sid = request.session_id
    if not sid or sid not in sessions:
        sid = str(uuid.uuid4())
        sessions[sid] = {"history": [], "context": {}}
        logger.info("Auto-created session: %s", sid)

    session = sessions[sid]
    history = _deserialise_messages(session["history"])
    context = session["context"]

    logger.info("[%s] Query: %r", sid, request.query)
    logger.debug("[%s] History length=%d context=%s", sid, len(history), context)

    try:
        agent = get_agent()
        response, updated_history, updated_ctx = await agent.chat_async(
            user_query=request.query,
            history=history,
            context=context,
        )
    except Exception as e:
        logger.error("[%s] Agent error: %s", sid, e, exc_info=True)
        raise HTTPException(500, f"Agent error: {e}")

    # Persist updated session
    sessions[sid]["history"] = _serialise_messages(updated_history)
    sessions[sid]["context"] = updated_ctx

    logger.info(f"[{sid}] Response length: {len(response)} chars")
    logger.info(f"final response: {response}")
    return ChatResponse(
        response=response,
        session_id=sid,
        context=updated_ctx,
    )


@app.delete("/session/{session_id}", response_model=SessionResponse)
async def delete_session(session_id: str):
    """Clear a session (reset conversation)."""
    if session_id in sessions:
        del sessions[session_id]
        logger.info("Session cleared: %s", session_id)
        return SessionResponse(session_id=session_id, message="Session cleared.")
    logger.warning("Session not found for delete: %s", session_id)
    raise HTTPException(404, "Session not found.")


@app.get("/session/{session_id}/history")
async def get_history(session_id: str):
    """Return the full conversation history for a session."""
    if session_id not in sessions:
        logger.warning("Session not found for history request: %s", session_id)
        raise HTTPException(404, "Session not found.")
    logger.debug("Returning history for session %s (entries=%d)", session_id, len(sessions[session_id]["history"]))
    return {
        "session_id": session_id,
        "history": sessions[session_id]["history"],
        "context": sessions[session_id]["context"],
    }


@app.get("/")
async def root():
    """Serve the main UI."""
    index_path = Path(__file__).resolve().parent / "index.html"
    return FileResponse(index_path, media_type="text/html")


# ---------------------------------------------------------------------------
# Dev runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
