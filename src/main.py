from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.config import settings
from src.gm.agent import DEFAULT_SYSTEM_PROMPT, CompositeToolHandler, GMAgent
from src.gm.tools import InMemoryToolHandler
from src.rag.retriever import Retriever, RulesToolHandler

app = FastAPI(title="AgenticDungeon API", version="0.3.0")

# The agent is built lazily on the first /api/v1/action call: the RAG models
# (Qwen3 embedder + reranker, CPU) and the vLLM client are expensive to create,
# and /health must stay dependency-free. Scene state is in-memory here; the
# backend team owns the persistent (Postgres) implementation behind this seam.
_agent: GMAgent | None = None


def _build_agent() -> GMAgent:
    import httpx
    import openai

    # Finite read timeout so a dropped/aborted vLLM connection fails fast (502)
    # instead of the client blocking forever on a dead socket. 180s comfortably
    # covers the longest single tool round (long reasoning + generation); connect
    # is short because vLLM is local. Retries ride on fresh connections.
    client = openai.OpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        timeout=httpx.Timeout(180.0, connect=5.0),
        max_retries=2,
    )
    handler = CompositeToolHandler(
        state=InMemoryToolHandler(),
        rules=RulesToolHandler(Retriever()),
    )
    return GMAgent(
        client=client,
        model=settings.llm_model,
        handler=handler,
        system_prompt=DEFAULT_SYSTEM_PROMPT,
        temperature=settings.temperature,
        max_tokens=settings.max_tokens,
    )


def _get_agent() -> GMAgent:
    global _agent
    if _agent is None:
        _agent = _build_agent()
    return _agent


@app.get("/health")
def health_check():
    return {"status": "ok", "service": "agentic-dungeon-backend"}


class ActionRequest(BaseModel):
    """One player turn. ``history`` is the prior conversation, client-managed so
    the API stays stateless; persistent session storage is the backend seam."""

    prompt: str
    history: list[dict[str, str]] = []


@app.post("/api/v1/action")
def game_action(req: ActionRequest):
    """Run one player action through the GM agent; return the DM's narrative."""
    agent = _get_agent()
    try:
        narrative = agent.act(req.prompt, history=req.history)
    except Exception as e:  # noqa: BLE001  # API boundary: any agent/upstream failure -> 502, not a crash
        raise HTTPException(status_code=502, detail=f"GM agent failed: {type(e).__name__}: {e}")
    return {"narrative": narrative}
