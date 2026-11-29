"""Unit tests for the GM agent loop.

Uses a scripted mock OpenAI client, so the function-calling orchestration is
verified deterministically with no live vLLM, GPU, or index build. The RAG
``search_rules`` leg is stubbed (``RulesStub``); the real retriever is covered
separately. This tests the *loop*: dispatch, tool feedback, history, and the
round cap.
"""
import json
from types import SimpleNamespace

import pydantic
import pytest

from src.gm.agent import CompositeToolHandler, GMAgent, gm_tool_specs
from src.gm.tools import InMemoryToolHandler, RecordingToolHandler, SpawnEntityArgs


class RulesStub:
    """Stand-in for the RAG ``search_rules`` handler (keeps these tests fast)."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def handle(self, name: str, args: dict) -> str:
        assert name == "search_rules"
        self.calls.append((name, args))
        return f"[SRD passage about {args.get('query', '?')}]"


class MockOpenAI:
    """Stub OpenAI client: returns scripted messages, records each request."""

    def __init__(self, script) -> None:
        self._script = list(script)
        self._n = 0
        self.requests: list[list[dict]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.requests.append(kwargs["messages"])
        msg = self._script[self._n]
        self._n += 1
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def _tc(tid: str, name: str, args: dict) -> SimpleNamespace:
    return SimpleNamespace(
        id=tid,
        type="function",
        function=SimpleNamespace(name=name, arguments=json.dumps(args)),
    )


def _msg(content: str | None = None, tool_calls=None) -> SimpleNamespace:
    return SimpleNamespace(content=content, tool_calls=tool_calls)


def _agent(client, handler=None, **kw) -> GMAgent:
    handler = handler or CompositeToolHandler(state=InMemoryToolHandler(), rules=RulesStub())
    return GMAgent(client=client, model="test-model", handler=handler, tools=gm_tool_specs(), **kw)


def test_direct_reply_with_no_tools():
    client = MockOpenAI([_msg(content="You peer into the gloom.")])
    reply = _agent(client).act("Look around.")
    assert reply == "You peer into the gloom."
    assert client._n == 1
    first = client.requests[0]
    assert first[0]["role"] == "system"
    assert first[-1] == {"role": "user", "content": "Look around."}


def test_tool_calls_dispatch_and_feed_back():
    client = MockOpenAI(
        [
            _msg(
                tool_calls=[
                    _tc("t1", "roll_dice", {"sides": 20, "count": 1, "reason": "attack"}),
                    _tc("t2", "search_rules", {"query": "how does grappling work"}),
                ]
            ),
            _msg(content="You hit the goblin for 6."),
        ]
    )
    handler = CompositeToolHandler(state=InMemoryToolHandler(), rules=RulesStub())
    reply = _agent(client, handler).act("I attack the goblin.")

    assert reply == "You hit the goblin for 6."
    assert client._n == 2
    # The follow-up request carries both tool results, keyed by tool_call_id.
    second = client.requests[1]
    tool_msgs = [m for m in second if m.get("role") == "tool"]
    assert {m["tool_call_id"] for m in tool_msgs} == {"t1", "t2"}
    assert any("total" in json.loads(m["content"]) for m in tool_msgs)  # roll_dice ran
    assert any("SRD passage about how does grappling work" in m["content"] for m in tool_msgs)
    # The assistant message with its tool_calls was preserved for the next call.
    assert any(m.get("role") == "assistant" and m.get("tool_calls") for m in second)


def test_search_rules_routes_to_rules_handler():
    client = MockOpenAI(
        [
            _msg(tool_calls=[_tc("s1", "search_rules", {"query": "spell attacks"})]),
            _msg(content="Per the SRD, spell attacks use your spell attack modifier."),
        ]
    )
    rules = RulesStub()
    handler = CompositeToolHandler(state=InMemoryToolHandler(), rules=rules)
    _agent(client, handler).act("Do I add my spell attack modifier?")
    assert rules.calls == [("search_rules", {"query": "spell attacks"})]


def test_history_is_prepended():
    client = MockOpenAI([_msg(content="ok")])
    history = [{"role": "assistant", "content": "earlier"}, {"role": "user", "content": "earlier reply"}]
    _agent(client).act("new turn", history=history)
    first = client.requests[0]
    assert [m["content"] for m in first if m["role"] != "system"] == [
        "earlier",
        "earlier reply",
        "new turn",
    ]


def test_raises_when_no_final_reply():
    client = MockOpenAI([_msg(tool_calls=[_tc("x", "roll_dice", {"sides": 20})]) for _ in range(10)])
    with pytest.raises(RuntimeError, match="tool rounds"):
        _agent(client, max_tool_rounds=3).act("go")


def test_empty_final_is_retried_until_content():
    # First final turn is empty (Qwen3 flake); the nudged retry returns content.
    client = MockOpenAI([_msg(content=""), _msg(content="The goblins circle you.")])
    reply = _agent(client).act("Attack!")
    assert reply == "The goblins circle you."
    assert client._n == 2
    assert client.requests[1][-1] == {"role": "user", "content": "Please write your narrative reply now."}


def test_empty_final_retries_multiple_times():
    client = MockOpenAI([_msg(content=""), _msg(content=None), _msg(content="Done.")])
    reply = _agent(client).act("Roll.")
    assert reply == "Done."
    assert client._n == 3


def test_empty_final_exhausts_retries():
    # Model keeps returning empty; after max_empty_retries it gives up and returns "".
    client = MockOpenAI([_msg(content="") for _ in range(4)])
    reply = _agent(client, max_empty_retries=3).act("go")
    assert reply == ""
    assert client._n == 4


def test_nudged_retry_can_return_tool_calls():
    # First final is empty; the nudged retry comes back with a tool call, which the
    # loop must execute (not swallow into the retry path).
    client = MockOpenAI(
        [
            _msg(content=""),
            _msg(tool_calls=[_tc("t1", "roll_dice", {"sides": 6})]),
            _msg(content="Rolled."),
        ]
    )
    reply = _agent(client).act("go")
    assert reply == "Rolled."
    assert client._n == 3


def test_recording_tool_handler_logs_dispatch():
    inner = InMemoryToolHandler(
        {"e1": {"id": "e1", "name": "Goblin", "kind": "monster", "hp": 7, "max_hp": 7, "ac": 15}}
    )
    rec = RecordingToolHandler(CompositeToolHandler(state=inner, rules=RulesStub()))
    client = MockOpenAI(
        [
            _msg(
                tool_calls=[
                    _tc("t1", "roll_dice", {"sides": 20}),
                    _tc("t2", "update_entity", {"id": "e1", "hp_delta": -5}),
                ]
            ),
            _msg(content="The goblin reels back."),
        ]
    )
    GMAgent(client=client, model="m", handler=rec, tools=gm_tool_specs()).act("Attack the goblin.")
    # every dispatched call is recorded, in order
    assert [n for n, _a, _r in rec.calls] == ["roll_dice", "update_entity"]
    # parsed args are captured
    assert rec.calls[1][1] == {"id": "e1", "hp_delta": -5}
    # pass-through: the inner handler applied the damage for real
    assert inner.entities["e1"]["hp"] == 2


def test_spawn_entity_accepts_valid_kind():
    assert SpawnEntityArgs(name="Goblin", kind="monster", hp=7).kind == "monster"


def test_spawn_entity_rejects_unknown_kind():
    # kind is a closed enum; a free-form creature name is a malformed arg.
    with pytest.raises(pydantic.ValidationError):
        SpawnEntityArgs(name="Goblin", kind="wolf", hp=7)
