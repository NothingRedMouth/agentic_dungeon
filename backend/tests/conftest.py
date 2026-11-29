"""Deterministic fixtures: no LLM, GPU, Qdrant or network required."""
from __future__ import annotations

import uuid
from collections.abc import Callable
from typing import Any

import pytest

from backend.plugins import PluginManager, default_plugin_manager
from backend.prompts import PromptRegistry
from backend.service import GameBackend
from backend.storage import SQLiteSessionStore

DEFAULT_NARRATIVE = "A goblin steps out of the shadows."
SPAWN_GOBLIN = {
    "name": "spawn_entity",
    "args": {"name": "goblin", "kind": "monster", "hp": 7, "ac": 15},
}


class FakeAgent:
    """Minimal stand-in for the core GM agent; exercises the handler we pass."""

    def __init__(
        self,
        handler: Any,
        system_prompt: str,
        tool_calls: list[dict[str, Any]],
        narrative: str,
        error: str | None,
    ) -> None:
        self.handler = handler
        self.system_prompt = system_prompt
        self.tool_calls = tool_calls
        self.narrative = narrative
        self.error = error

    def act(self, user_turn: str, history: list[dict[str, Any]] | None = None) -> str:
        if self.error:
            raise RuntimeError(self.error)
        for call in self.tool_calls:
            self.handler.handle(call["name"], call["args"])
        return self.narrative


class RecordingFactory:
    """Captures the prompt/handler the service builds for each turn."""

    def __init__(
        self,
        tool_calls: list[dict[str, Any]] | None = None,
        narrative: str = DEFAULT_NARRATIVE,
    ) -> None:
        self.tool_calls = list(tool_calls or [])
        self.narrative = narrative
        self.error: str | None = None
        self.agents: list[FakeAgent] = []

    def __call__(self, system_prompt: str, handler: Any) -> FakeAgent:
        agent = FakeAgent(handler, system_prompt, self.tool_calls, self.narrative, self.error)
        self.agents.append(agent)
        return agent


@pytest.fixture
def make_backend(tmp_path: Any) -> Callable[..., tuple[GameBackend, RecordingFactory]]:
    def build(
        *,
        tool_calls: list[dict[str, Any]] | None = None,
        narrative: str = DEFAULT_NARRATIVE,
        plugins: PluginManager | None = None,
        core_default: str = "CORE PROMPT",
    ) -> tuple[GameBackend, RecordingFactory]:
        factory = RecordingFactory(tool_calls, narrative)
        store = SQLiteSessionStore(str(tmp_path / f"{uuid.uuid4().hex}.sqlite3"))
        backend = GameBackend(
            store=store,
            prompts=PromptRegistry(core_default=core_default),
            plugins=plugins if plugins is not None else PluginManager(),
            agent_factory=factory,
        )
        return backend, factory

    return build


@pytest.fixture
def api(tmp_path: Any) -> Any:
    """TestClient wired to a backend with no live model stack."""
    from fastapi.testclient import TestClient

    from backend.app import app, get_service

    factory = RecordingFactory([SPAWN_GOBLIN], "The goblin raises a knife.")
    backend = GameBackend(
        store=SQLiteSessionStore(str(tmp_path / "api.sqlite3")),
        prompts=PromptRegistry(core_default="CORE PROMPT"),
        plugins=default_plugin_manager(),
        agent_factory=factory,
    )
    app.dependency_overrides[get_service] = lambda: backend
    with TestClient(app) as client:
        yield client, backend, factory
    app.dependency_overrides.clear()
