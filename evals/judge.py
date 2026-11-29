"""Narrative judge: a separate LLM grades the DM's narration against a rubric.

The judge is a *second* model — ideally a different one from the DM (a second
vLLM instance or a smaller model) so the grading is independent of the writer.
It sees the full story flow (every player prompt plus every DM narration) and
the tools the DM called, then scores a fixed rubric 1-5 per criterion.

Run several judges and average their scores for robustness: a single LLM judge
is biased and noisy (it grades itself when it *is* the DM model, and its scores
drift run-to-run). ``evals.run_eval --judge`` drives this.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import openai
import pydantic

# (key, rubric text). Criteria are English — the judge model scores most
# reliably in English; the prose under review is Russian (see "language").
CRITERIA: tuple[tuple[str, str], ...] = (
    ("rules", "Does the DM apply D&D 5e rules correctly (right dice, damage, DCs, mechanics)?"),
    (
        "consistency",
        "Is the narration consistent with the scene and the story so far (no contradictions in HP, AC, positions, facts)?",
    ),
    ("response", "Does the DM directly address what the player actually did or said on each turn?"),
    ("narrative", "Is the prose vivid, in-character, and engaging (a good DM voice)?"),
    ("language", "Is it correct, idiomatic Russian?"),
)

_JUDGE_SYSTEM = (
    "You are a strict, impartial judge of a text-only D&D 5e roleplay run by an "
    "AI Dungeon Master. Score the DM on EACH criterion below, 1 (worst) to 5 (best). "
    "Be concrete — cite the specific turn or line in your rationale.\n\n"
    "Criteria:\n"
    + "\n".join(f"- {key}: {text}" for key, text in CRITERIA)
    + '\n\nRespond with ONLY a JSON object, no surrounding prose, exactly:\n'
    + '{"scores": {"rules": <int>, "consistency": <int>, "response": <int>, '
      '"narrative": <int>, "language": <int>}, "overall": <mean of the scores, 1-5>, '
      '"rationale": "<=120 words>"}'
)


@dataclass(frozen=True)
class JudgeResult:
    """One judge's verdict on one scenario run."""

    judge: str
    scores: dict[str, float]  # criterion key -> 1..5
    overall: float
    rationale: str


def extract_json(text: str) -> dict:
    """Parse the judge's reply, tolerating reasoning text around the JSON.

    Prefers an object carrying a ``scores`` key (the verdict) so a stray dict in
    the model's reasoning is not mistaken for it.
    """
    text = text.strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    fallback: dict | None = None
    start = text.find("{")
    while start != -1:
        try:
            obj, _ = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict):
            if "scores" in obj:
                return obj
            if fallback is None:
                fallback = obj
        start = text.find("{", start + 1)
    if fallback is not None:
        return fallback
    raise ValueError(f"judge returned no parseable JSON: {text[:200]!r}")


class JudgeVerdict(pydantic.BaseModel):
    """The BNF of a judge's reply — what ``grade`` must get back.

    Validates *structure and range* so a malformed or out-of-rubric verdict
    raises instead of being silently recorded. ``scores``/``overall`` are
    ``float`` (a judge may emit ``4.5``); a value outside ``1..5`` is rejected.
    Unknown criteria are dropped and missing ones default to ``0.0`` in
    :func:`parse_judge` (not here), so a partial-but-valid reply — e.g. the
    model drops a criterion — still grades rather than failing.
    """

    scores: dict[str, float]
    overall: float | None = None
    rationale: str = ""

    @pydantic.field_validator("scores")
    @classmethod
    def _scores_in_range(cls, v: dict[str, float]) -> dict[str, float]:
        for key, score in v.items():
            if not 1 <= score <= 5:
                raise ValueError(f"score {key!r}={score} is outside 1..5")
        return v

    @pydantic.field_validator("overall")
    @classmethod
    def _overall_in_range(cls, v: float | None) -> float | None:
        if v is not None and not 1 <= v <= 5:
            raise ValueError(f"overall={v} is outside 1..5")
        return v


def _verdict_json_schema() -> dict:
    """JSON schema for a guided-decoding backend (``guided_json``).

    Forces *exactly* the rubric's criteria keys at generation time on a serve
    that supports it. A no-op on a serve without a guided backend — the
    validate-after model (:class:`JudgeVerdict`) is what guarantees a conforming
    verdict everywhere.
    """
    return {
        "type": "object",
        "properties": {
            "scores": {
                "type": "object",
                "properties": {key: {"type": "integer", "minimum": 1, "maximum": 5} for key, _ in CRITERIA},
                "required": [key for key, _ in CRITERIA],
                "additionalProperties": False,
            },
            "overall": {"type": "integer", "minimum": 1, "maximum": 5},
            "rationale": {"type": "string"},
        },
        "required": ["scores", "overall", "rationale"],
        "additionalProperties": False,
    }


def parse_judge(name: str, text: str) -> JudgeResult:
    """Turn a judge's raw reply into a :class:`JudgeResult`.

    Validates the reply against :class:`JudgeVerdict` (structure + 1..5 range; a
    bad verdict raises), then maps onto the fixed rubric: unknown criteria are
    dropped and missing ones default to ``0.0``.
    """
    verdict = JudgeVerdict.model_validate(extract_json(text))
    raw = verdict.scores
    scores = {key: raw.get(key, 0.0) for key, _ in CRITERIA}
    overall = (
        verdict.overall
        if verdict.overall is not None
        else sum(scores.values()) / len(scores)
    )
    return JudgeResult(judge=name, scores=scores, overall=overall, rationale=verdict.rationale)


class NarrativeJudge:
    """One judge endpoint (a second LLM) that grades a scenario's flow."""

    def __init__(
        self,
        *,
        name: str,
        base_url: str,
        model: str,
        api_key: str = "vllm",
        temperature: float = 0.0,
        client: Any | None = None,
    ) -> None:
        self.name = name
        self.model = model
        self._temperature = temperature
        self._client = client if client is not None else openai.OpenAI(base_url=base_url, api_key=api_key)

    def grade(self, scenario: Any, conversation: list[dict[str, str]], tool_log: list[str]) -> JudgeResult:
        """Grade one scenario run; ``conversation`` is the ordered player/DM flow."""
        prompt = build_prompt(scenario, conversation, tool_log)
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": _JUDGE_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            temperature=self._temperature,
            # Ask a guided-decoding-capable serve to force the verdict schema at
            # generation time. A no-op on vLLM without a guided backend — the
            # validate-after JudgeVerdict is what guarantees a conforming reply.
            extra_body={"guided_json": _verdict_json_schema()},
            # The model emits a "reasoning" phase before the verdict (~500-600
            # tokens on this rubric); the budget must clear that plus the small
            # JSON, or ``content`` comes back empty (finish_reason="length").
            max_tokens=2048,
        )
        return parse_judge(self.name, resp.choices[0].message.content or "")


def build_prompt(scenario: Any, conversation: list[dict[str, str]], tool_log: list[str]) -> str:
    """Assemble the judge's input: scenario, the ordered flow, and the tool log."""
    lines = [f"Scenario: {scenario.id} — {scenario.description}", "", "Conversation (in order):"]
    for m in conversation:
        who = "PLAYER" if m.get("role") == "user" else "DM"
        lines.append(f"{who}: {m.get('content', '')}")
    if tool_log:
        lines += ["", "Tools the DM called, in order: " + ", ".join(tool_log)]
    return "\n".join(lines)
