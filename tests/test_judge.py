"""Deterministic tests for the narrative judge's parsing (no live LLM).

These pin the behavior that *is* testable without a model: JSON extraction that
tolerates reasoning text around the verdict, scoring defaults, and prompt
assembly. ``NarrativeJudge.grade`` is exercised with an injectable stub client so
the end-to-end parse path is covered without any network.
"""
from __future__ import annotations

from types import SimpleNamespace

import pydantic
import pytest

from evals.judge import (
    CRITERIA,
    NarrativeJudge,
    build_prompt,
    extract_json,
    parse_judge,
)


def _client_returning(text: str) -> SimpleNamespace:
    """A stub OpenAI client whose chat completion returns a fixed text."""
    msg = SimpleNamespace(content=text)
    resp = SimpleNamespace(choices=[SimpleNamespace(message=msg)])
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_kw: resp)))


def test_extract_json_clean():
    assert extract_json('{"a": 1}') == {"a": 1}


def test_extract_json_with_surrounding_prose():
    text = 'Here is my evaluation.\n{"scores": {"rules": 4}, "overall": 4}\nDone.'
    assert extract_json(text) == {"scores": {"rules": 4}, "overall": 4}


def test_extract_json_prefers_scores_object():
    # Reasoning text holds a stray dict; the real verdict carries "scores".
    text = 'thinking: {"note": "x"} ... final: {"scores": {"rules": 5}, "overall": 5}'
    assert extract_json(text)["scores"] == {"rules": 5}


def test_extract_json_raises_on_no_json():
    with pytest.raises(ValueError):
        extract_json("no json here at all")


def test_parse_judge_full():
    r = parse_judge(
        "j",
        '{"scores":{"rules":5,"consistency":4,"response":5,"narrative":4,"language":5},'
        '"overall":4.6,"rationale":"strong"}',
    )
    assert r.judge == "j"
    assert r.scores["rules"] == 5.0
    assert r.scores["narrative"] == 4.0
    assert r.overall == 4.6
    assert r.rationale == "strong"


def test_parse_judge_defaults_missing_criteria():
    r = parse_judge("j", '{"scores":{"rules":3},"rationale":"x"}')
    assert r.scores["rules"] == 3.0
    assert r.scores["language"] == 0.0  # missing criterion -> 0
    # overall falls back to the mean of the (zero-filled) scores
    assert r.overall == pytest.approx(3.0 / len(CRITERIA))


def test_parse_judge_ignores_unknown_criteria():
    # A stray criterion the rubric does not define is dropped, not leaked in.
    r = parse_judge("j", '{"scores":{"rules":4,"bogus":1},"overall":4,"rationale":"x"}')
    assert "bogus" not in r.scores
    assert set(r.scores) == {key for key, _ in CRITERIA}


def test_parse_judge_rejects_out_of_range_score():
    # A score outside the 1..5 rubric is a malformed verdict, not a data point.
    with pytest.raises(pydantic.ValidationError):
        parse_judge("j", '{"scores":{"rules":9},"overall":4,"rationale":"x"}')


def test_parse_judge_rejects_non_numeric_score():
    # A score that is not a number fails validation rather than coerced silently.
    with pytest.raises(pydantic.ValidationError):
        parse_judge("j", '{"scores":{"rules":"abc"},"overall":4,"rationale":"x"}')


def test_grade_uses_client_and_parses():
    j = NarrativeJudge(
        name="m", base_url="http://x", model="m",
        client=_client_returning(
            '{"scores":{"rules":4,"consistency":4,"response":4,"narrative":4,"language":4},'
            '"overall":4,"rationale":"ok"}'
        ),
    )
    r = j.grade(
        SimpleNamespace(id="attack_roll", description="d"),
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}],
        ["roll_dice"],
    )
    assert r.judge == "m"
    assert r.overall == 4.0
    assert r.scores["rules"] == 4.0


def test_build_prompt_includes_flow_and_tools():
    p = build_prompt(
        SimpleNamespace(id="s", description="desc"),
        [{"role": "user", "content": "go"}, {"role": "assistant", "content": "you go"}],
        ["roll_dice", "spawn_entity"],
    )
    assert "PLAYER: go" in p
    assert "DM: you go" in p
    assert "roll_dice, spawn_entity" in p
    assert "s" in p and "desc" in p


def test_build_prompt_omits_tool_log_when_empty():
    p = build_prompt(
        SimpleNamespace(id="s", description="desc"),
        [{"role": "user", "content": "go"}],
        [],
    )
    assert "Tools the DM called" not in p
