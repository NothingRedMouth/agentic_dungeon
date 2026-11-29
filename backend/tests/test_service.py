from __future__ import annotations

import pytest

from backend.plugins import PluginManager
from backend.prompts import PromptRegistry
from backend.service import AgentFailed, GameBackend, SessionNotFound
from backend.storage import SQLiteSessionStore
from backend.tests.conftest import DEFAULT_NARRATIVE, SPAWN_GOBLIN


def test_turn_persists_history_scene_and_tool_events(make_backend):
    backend, factory = make_backend(tool_calls=[SPAWN_GOBLIN])
    session = backend.create_session("strict_rules")

    result = backend.act(session.id, "A goblin jumps me.")

    assert result.session_id == session.id
    assert result.narrative == DEFAULT_NARRATIVE
    assert [call["name"] for call in result.tool_calls] == ["spawn_entity"]
    assert result.tool_calls[0]["result"]["id"] == "e1"

    view = backend.session_view(session.id)
    assert [m["role"] for m in view["history"]] == ["user", "assistant"]
    assert view["history"][0]["content"] == "A goblin jumps me."
    assert view["entities"]["e1"]["hp"] == 7
    assert view["events"][0]["kind"] == "tool_call"

    prompt = factory.agents[0].system_prompt
    assert prompt.startswith("CORE PROMPT")
    assert "Rules discipline" in prompt


def test_scene_state_and_history_survive_between_turns(make_backend):
    backend, factory = make_backend(tool_calls=[SPAWN_GOBLIN])
    session = backend.create_session()

    backend.act(session.id, "A goblin appears.")
    factory.tool_calls = [{"name": "update_entity", "args": {"id": "e1", "hp_delta": -3}}]
    backend.act(session.id, "I hit it with my sword.")

    view = backend.session_view(session.id)
    assert len(view["history"]) == 4
    assert view["entities"]["e1"]["hp"] == 4
    assert [event["name"] for event in view["events"]] == ["spawn_entity", "update_entity"]


def test_unknown_profile_and_session(make_backend):
    backend, _ = make_backend()
    with pytest.raises(KeyError, match="unknown prompt profile"):
        backend.create_session("does_not_exist")
    with pytest.raises(SessionNotFound):
        backend.act("missing", "hello")


def test_agent_failure_is_wrapped(tmp_path):
    def boom(prompt: str, handler: object) -> object:
        raise RuntimeError("upstream down")

    backend = GameBackend(
        store=SQLiteSessionStore(str(tmp_path / "boom.sqlite3")),
        prompts=PromptRegistry(core_default="CORE"),
        plugins=PluginManager(),
        agent_factory=boom,  # type: ignore[arg-type]
    )
    session = backend.create_session()
    with pytest.raises(AgentFailed, match="upstream down"):
        backend.act(session.id, "hello")


def test_roll_dice_does_not_rewrite_scene_state(make_backend):
    backend, factory = make_backend(tool_calls=[SPAWN_GOBLIN])
    session = backend.create_session()
    backend.act(session.id, "A goblin appears.")

    factory.tool_calls = [{"name": "roll_dice", "args": {"sides": 20}}]
    result = backend.act(session.id, "I attack.")
    assert result.tool_calls[0]["name"] == "roll_dice"
    assert backend.session_view(session.id)["entities"]["e1"]["hp"] == 7
