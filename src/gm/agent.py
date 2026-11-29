"""The GM agent: the vLLM-backed LLM loop with function-calling tool dispatch.

This is the ML-core orchestration. It owns the DM persona, the combined tool set
(game-state tools from :mod:`src.gm.tools` + the RAG ``search_rules`` tool from
:mod:`src.rag.retriever`), and the :class:`ToolHandler` that executes calls.

The loop is the standard OpenAI function-calling dance::

    send messages + tools -> model
        if the model requests tool calls:
            run each through the handler, append the results, send again
        else:
            the model's plain message is the narrative; stop.

It depends only on an OpenAI-compatible chat client and the ``ToolHandler``
protocol, so it is fully testable with a stub client + the in-memory handler
(see ``tests/test_gm_agent.py``) without a live vLLM or GPU.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from src.gm.tools import ToolHandler, tool_specs
from src.rag.retriever import search_rules_spec

DEFAULT_SYSTEM_PROMPT = """\
You are the Dungeon Master running a Dungeons & Dragons 5th Edition campaign,
entirely in text. You narrate the world, play the NPCs and monsters, enforce the
rules, and keep the game state consistent.

How you run the game:
- Narrate vividly but concisely. Present the situation and consequences, then
  always wait for the player's next choice. Never decide actions for the player.
- Whenever a rule, spell, item, ability, or creature matters, FIRST call the
  search_rules tool to check the SRD. Never invent or guess at the rules.
- Use roll_dice for every ability check, attack roll, saving throw, and damage
  roll. Roll the die yourself and report the total and the outcome. Never ask the
  player to roll, and never ask for their attack bonus, ability modifier, or the
  target DC: if a bonus is not given, roll with a sensible modifier (or 0) and
  resolve the result yourself.
- Keep HP, AC, and conditions accurate: use spawn_entity / update_entity /
  get_entity / list_entities as the scene changes.
- Reply in the same language the player writes in.
"""


def gm_tool_specs() -> list[dict[str, Any]]:
    """Every tool the DM may call: game-state tools + the SRD ``search_rules``."""
    return tool_specs() + [search_rules_spec()]


class CompositeToolHandler:
    """Route each tool call to the handler that owns it.

    ``search_rules`` -> the RAG handler; everything else -> the game-state
    handler. Both are plain :class:`ToolHandler`s, so the agent never needs to
    know which backend (in-memory vs Postgres) is behind the state tools.
    """

    def __init__(self, *, state: ToolHandler, rules: ToolHandler, rules_name: str = "search_rules") -> None:
        self.state = state
        self.rules = rules
        self.rules_name = rules_name

    def handle(self, name: str, args: dict[str, Any]) -> Any:
        target = self.rules if name == self.rules_name else self.state
        return target.handle(name, args)


@dataclass
class GMAgent:
    """The DM's brain: prompt + tools + handler, driving one turn to a reply."""

    client: Any  # an OpenAI-compatible client (or a stub with .chat.completions.create)
    model: str
    handler: ToolHandler
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    tools: list[dict[str, Any]] = field(default_factory=gm_tool_specs)
    max_tool_rounds: int = 8
    temperature: float = 0.7
    max_tokens: int | None = 1024
    max_empty_retries: int = 3

    def _create(self, messages: list[dict[str, Any]]):
        """One chat completion with the agent's tools; return the assistant message."""
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=self.tools,
            tool_choice="auto",
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return resp.choices[0].message

    def act(self, user_turn: str, history: list[dict[str, Any]] | None = None) -> str:
        """Run one player turn to completion; return the DM's narrative reply.

        ``history`` is the prior conversation (assistant + tool messages) when
        the caller wants multi-turn memory; by default each turn is stateless.
        """
        messages: list[dict[str, Any]] = [{"role": "system", "content": self.system_prompt}]
        if history:
            messages += history
        messages.append({"role": "user", "content": user_turn})

        for _ in range(self.max_tool_rounds + 1):
            msg = self._create(messages)
            # A content-less final turn is an intermittent Qwen3 flake: nudge the
            # model to actually narrate (bounded) before accepting an empty reply.
            nudges = 0
            while not msg.tool_calls and not (msg.content or "").strip() and nudges < self.max_empty_retries:
                messages.append(_assistant_message(msg))
                messages.append({"role": "user", "content": "Please write your narrative reply now."})
                msg = self._create(messages)
                nudges += 1
            if not msg.tool_calls:
                return msg.content or ""
            messages.append(_assistant_message(msg))
            for tc in msg.tool_calls:
                name = tc.function.name
                args = _parse_args(tc.function.arguments)
                try:
                    result = self.handler.handle(name, args)
                except Exception as e:  # report the error to the model; don't crash the turn  # noqa: BLE001
                    result = {"error": f"{type(e).__name__}: {e}"}
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(result, ensure_ascii=False, default=str),
                    }
                )
        raise RuntimeError(f"exceeded {self.max_tool_rounds} tool rounds without a narrative reply")


def _parse_args(raw: str | None) -> dict[str, Any]:
    """Parse a tool-call ``arguments`` JSON string (tolerating an empty body)."""
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"_raw": raw}


def _assistant_message(msg: Any) -> dict[str, Any]:
    """Serialize an assistant message (with tool_calls) back into the history."""
    out: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
    if msg.tool_calls:
        out["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
            }
            for tc in msg.tool_calls
        ]
    return out
