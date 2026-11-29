"""Orchestration above the ML core: session + prompt + plugins + one GM turn.

The core agent is intentionally not imported at module load time: it pulls in
the RAG models (torch / sentence-transformers / qdrant). Here the agent is
created per turn so a session can switch prompt profiles without rebuilding a
global agent, and so tests can inject a fake factory with no GPU/network.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from backend.plugins import ActionContext, PluginManager
from backend.prompts import PromptRegistry
from backend.storage import SessionRecord, SessionStore
from src.gm.tools import InMemoryToolHandler, RecordingToolHandler, ToolHandler

if TYPE_CHECKING:
    from src.gm.agent import GMAgent

logger = logging.getLogger(__name__)


class SessionNotFound(KeyError):
    """No such session id."""


class AgentFailed(RuntimeError):
    """The core agent or an upstream service failed during a turn."""


AgentFactory = Callable[[str, ToolHandler], "GMAgent"]


@dataclass
class ActionResult:
    session_id: str
    narrative: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "narrative": self.narrative,
            "tool_calls": self.tool_calls,
            "metadata": self.metadata,
        }


class SessionToolHandler:
    """Bind the core's in-memory scene semantics to one stored session.

    Reuses :class:`InMemoryToolHandler` for validation and tool behaviour;
    only persistence is added. ``roll_dice`` changes no state, so it is not
    written back.
    """

    def __init__(self, store: SessionStore, session_id: str) -> None:
        self.store = store
        self.session_id = session_id

    def handle(self, name: str, args: dict[str, Any]) -> Any:
        handler = InMemoryToolHandler(self.store.load_entities(self.session_id))
        result = handler.handle(name, args)
        if name != "roll_dice":
            self.store.save_entities(self.session_id, handler.entities)
        return result


class PluginAwareToolHandler:
    """Let plugins observe every tool call the model makes."""

    def __init__(self, inner: ToolHandler, plugins: PluginManager, ctx: ActionContext) -> None:
        self.inner = inner
        self.plugins = plugins
        self.ctx = ctx

    def handle(self, name: str, args: dict[str, Any]) -> Any:
        result = self.inner.handle(name, args)
        self.plugins.on_tool_call(self.ctx, name, args, result)
        return result


# Cached expensive core objects: the RAG handler loads both Qwen3 models and the
# BM25 index; the OpenAI client is safe to reuse across turns.
_rules_handler: ToolHandler | None = None
_openai_client: Any | None = None


def _get_rules_handler() -> ToolHandler:
    global _rules_handler
    if _rules_handler is None:
        from src.rag.retriever import Retriever, RulesToolHandler

        _rules_handler = RulesToolHandler(Retriever())
    return _rules_handler


def _get_openai_client() -> Any:
    global _openai_client
    if _openai_client is None:
        import openai

        from src.config import settings as core_settings

        _openai_client = openai.OpenAI(base_url=core_settings.llm_base_url, api_key=core_settings.llm_api_key)
    return _openai_client


def build_core_agent(system_prompt: str, handler: ToolHandler) -> GMAgent:
    """Default factory: wire this turn's prompt/handler into the real core GM."""
    from src.config import settings as core_settings
    from src.gm.agent import CompositeToolHandler, GMAgent

    return GMAgent(
        client=_get_openai_client(),
        model=core_settings.llm_model,
        handler=CompositeToolHandler(state=handler, rules=_get_rules_handler()),
        system_prompt=system_prompt,
        temperature=core_settings.temperature,
        max_tokens=core_settings.max_tokens,
    )


class GameBackend:
    """The API-facing service. Knows nothing about HTTP or model serving."""

    def __init__(
        self,
        store: SessionStore,
        prompts: PromptRegistry,
        plugins: PluginManager,
        *,
        agent_factory: AgentFactory = build_core_agent,
    ) -> None:
        self.store = store
        self.prompts = prompts
        self.plugins = plugins
        self._agent_factory = agent_factory

    def create_session(self, prompt_profile: str = "default") -> SessionRecord:
        # Fail fast on a typo instead of breaking the first turn.
        self.prompts.get(prompt_profile)
        return self.store.create_session(prompt_profile)

    def get_session(self, session_id: str) -> SessionRecord | None:
        return self.store.get_session(session_id)

    def list_sessions(self) -> list[SessionRecord]:
        return self.store.list_sessions()

    def delete_session(self, session_id: str) -> None:
        self.store.delete_session(session_id)

    def session_view(self, session_id: str) -> dict[str, Any] | None:
        session = self.store.get_session(session_id)
        if session is None:
            return None
        return {
            "session": session.as_dict(),
            "history": self.store.get_messages(session_id),
            "entities": self.store.load_entities(session_id),
            "events": self.store.get_events(session_id),
        }

    def act(self, session_id: str, user_turn: str) -> ActionResult:
        """Run one player turn and persist its history, scene and tool events."""
        session = self.store.get_session(session_id)
        if session is None:
            raise SessionNotFound(f"unknown session: {session_id!r}")

        try:
            system_prompt = self.prompts.resolve(session.prompt_profile)
        except (KeyError, ValueError) as exc:
            raise AgentFailed(f"prompt profile {session.prompt_profile!r} is invalid: {exc}") from exc

        history = self.store.get_messages(session_id)
        ctx = ActionContext(
            session_id=session_id,
            user_turn=user_turn,
            profile_name=session.prompt_profile,
            system_prompt=system_prompt,
            history=history,
        )
        self.plugins.before_action(ctx)

        state_handler = SessionToolHandler(self.store, session_id)
        plugin_handler = PluginAwareToolHandler(state_handler, self.plugins, ctx)
        recorder = RecordingToolHandler(plugin_handler)

        try:
            agent = self._agent_factory(ctx.system_prompt, recorder)
            narrative = agent.act(ctx.user_turn, history=history)
        except Exception as exc:  # API boundary: upstream failures -> 502
            raise AgentFailed(f"{type(exc).__name__}: {exc}") from exc

        narrative = self.plugins.after_action(ctx, narrative)
        self.store.append_messages(
            session_id,
            [
                {"role": "user", "content": ctx.user_turn},
                {"role": "assistant", "content": narrative},
            ],
        )

        tool_calls = [{"name": n, "args": a, "result": r} for n, a, r in recorder.calls]
        self.store.append_events(session_id, [{"kind": "tool_call", **tc} for tc in tool_calls])
        logger.info("session %s turn completed: %d tool call(s)", session_id, len(tool_calls))

        return ActionResult(
            session_id=session_id,
            narrative=narrative,
            tool_calls=tool_calls,
            metadata=ctx.metadata,
        )
