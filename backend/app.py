"""FastAPI service for the player-facing backend (separate from the core API).

Run from the repository root::

    python -m uvicorn backend.app:app --host 0.0.0.0 --port 8001

It reuses the core agent through :func:`backend.service.build_core_agent` and
adds sessions, prompt profiles and plugins. Errors from the agent/upstream are
returned as 502, never as a crashed request.
"""
from __future__ import annotations

from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Response, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend import __version__
from backend.config import env_settings
from backend.plugins import default_plugin_manager
from backend.prompts import PromptRegistry
from backend.service import AgentFailed, GameBackend, SessionNotFound
from backend.storage import SQLiteSessionStore

app = FastAPI(title="Agentic Dungeon Player Backend", version=__version__)
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(env_settings.cors_origins),
    allow_methods=["*"],
    allow_headers=["*"],
)

_service: GameBackend | None = None


def get_service() -> GameBackend:
    """Built lazily so importing the app never touches the DB or RAG models."""
    global _service
    if _service is None:
        _service = GameBackend(
            store=SQLiteSessionStore(env_settings.db_path),
            prompts=PromptRegistry(env_settings.prompts_dir),
            plugins=default_plugin_manager(env_settings.style_suffix),
        )
    return _service


class CreateSessionRequest(BaseModel):
    prompt_profile: str = "default"


class ActionRequest(BaseModel):
    prompt: str = Field(min_length=1)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "agentic-dungeon-player-backend", "version": __version__}


@app.post("/api/v1/sessions", status_code=status.HTTP_201_CREATED)
def create_session(req: CreateSessionRequest, svc: GameBackend = Depends(get_service)) -> dict[str, str]:
    try:
        session = svc.create_session(req.prompt_profile)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return session.as_dict()


@app.get("/api/v1/sessions")
def list_sessions(svc: GameBackend = Depends(get_service)) -> list[dict[str, str]]:
    return [session.as_dict() for session in svc.list_sessions()]


@app.get("/api/v1/sessions/{session_id}")
def get_session(session_id: str, svc: GameBackend = Depends(get_service)) -> dict[str, Any]:
    view = svc.session_view(session_id)
    if view is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"unknown session: {session_id!r}")
    return view


@app.delete("/api/v1/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_session(session_id: str, svc: GameBackend = Depends(get_service)) -> Response:
    if svc.get_session(session_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"unknown session: {session_id!r}")
    svc.delete_session(session_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.post("/api/v1/sessions/{session_id}/actions")
def game_action(
    session_id: str, req: ActionRequest, svc: GameBackend = Depends(get_service)
) -> dict[str, Any]:
    """One player turn; history and scene state come from the session."""
    try:
        return svc.act(session_id, req.prompt).as_dict()
    except SessionNotFound as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except AgentFailed as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc


@app.get("/api/v1/prompts")
def list_prompts(svc: GameBackend = Depends(get_service)) -> list[dict[str, Any]]:
    return [p.as_dict() for p in svc.prompts.list()]


@app.get("/api/v1/prompts/{name}")
def get_prompt(name: str, svc: GameBackend = Depends(get_service)) -> dict[str, Any]:
    try:
        profile = svc.prompts.get(name)
        resolved = svc.prompts.resolve(name)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc
    return profile.as_dict(resolved=resolved)


@app.get("/api/v1/plugins")
def list_plugins(svc: GameBackend = Depends(get_service)) -> list[dict[str, Any]]:
    return svc.plugins.list_info()


@app.post("/api/v1/plugins/{name}/toggle")
def toggle_plugin(
    name: str, enabled: bool = Query(default=True), svc: GameBackend = Depends(get_service)
) -> dict[str, Any]:
    if not svc.plugins.enable(name, enabled):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"unknown plugin: {name!r}")
    return {"name": name, "enabled": enabled}
