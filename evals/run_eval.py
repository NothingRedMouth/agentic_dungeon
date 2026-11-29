#!/usr/bin/env python
"""Run the GM eval suite against the live stack (vLLM + Qdrant).

Builds the *exact* agent the API uses — the real OpenAI-compatible client, the
real RAG ``Retriever`` (embedder + reranker), and the real tool set — but wraps
the tool handler in a :class:`RecordingToolHandler` so it can observe which tools
the DM actually calls. It then drives each (possibly multi-turn) scenario and
scores the **tool-choice** pass rate: the deterministic, regression-tracking
number (it measures whether the DM picks the right action, which is the part that
regresses when the model, system prompt, or tool descriptions change).

Optionally the *narrative* quality is graded by one or more separate LLM judges
(``evals.judge``): each judge scores a fixed rubric (rules, consistency,
response, narrative, language) 1-5 over the full story flow, and the per-criterion
averages are reported. A single judge is noisy and biased — point ``--judge-model``
at one or more second models (ideally different from the DM) and average.

This is a **measurement harness**, not a unit test: it hits the live models, so
it is non-deterministic and costs real LLM + RAG calls. Run it on demand to track
regression; stochastic runs rarely hit 1.0 tool-choice, so compare the rate
across runs (and lower ``--min-pass-rate`` for a noisy gate).

Usage (from the repo root, with vLLM on :9999 and Qdrant on :6333 running):
    .venv/bin/python -m evals.run_eval
    .venv/bin/python -m evals.run_eval --repeat 3          # stabler number
    .venv/bin/python -m evals.run_eval --only encounter,attack_roll
    .venv/bin/python -m evals.run_eval --verbose           # print the flow

Narrative judging:
    .venv/bin/python -m evals.run_eval --judge            # grade with the DM model
    .venv/bin/python -m evals.run_eval \\
        --judge-model 'dm@@http://localhost:9999/v1@@nvidia/Qwen3.8-27B-NVFP4'
    # repeat --judge-model for several judges; per-criterion scores are averaged

Exit code 0 iff the tool-choice pass rate meets ``--min-pass-rate`` (default 1.0).
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from dataclasses import dataclass

from src.config import settings
from src.gm.agent import DEFAULT_SYSTEM_PROMPT, CompositeToolHandler, GMAgent
from src.gm.tools import InMemoryToolHandler, RecordingToolHandler
from src.rag.retriever import Retriever, RulesToolHandler

from evals.judge import CRITERIA, NarrativeJudge
from evals.scenarios import SCENARIOS, Scenario, Turn


@dataclass
class ScenarioRun:
    """One run of a (possibly multi-turn) scenario."""

    ok: bool
    problems: list[str]
    conversation: list[dict[str, str]]  # ordered user/assistant messages
    tool_log: list[str]  # every tool name, in call order
    dt: float


def _score_turn(turn: Turn, calls: list[str]) -> list[str]:
    """Problems for one turn: an expected tool never called, or an under-count."""
    problems: list[str] = []
    for tool in sorted(turn.expect_tools):
        if tool not in calls:
            problems.append(f"expected {tool!r}, never called")
    for tool, n in turn.min_calls_of.items():
        if calls.count(tool) < n:
            problems.append(f"expected {n}+ {tool!r} calls, got {calls.count(tool)}")
    return problems


def _run_scenario(client, rules, model: str, scenario: Scenario) -> ScenarioRun:
    """Drive every turn with a fresh scene + recording handler; one run."""
    state = InMemoryToolHandler({e["id"]: e for e in scenario.seed_entities})
    rec = RecordingToolHandler(CompositeToolHandler(state=state, rules=rules))
    agent = GMAgent(client=client, model=model, handler=rec, system_prompt=DEFAULT_SYSTEM_PROMPT)
    t0 = time.perf_counter()
    conversation: list[dict[str, str]] = []
    problems: list[str] = []
    for idx, turn in enumerate(scenario.turns, start=1):
        before = len(rec.calls)
        # Thread the running scene so later turns see earlier context.
        narrative = agent.act(turn.prompt, history=conversation)
        conversation.append({"role": "user", "content": turn.prompt})
        conversation.append({"role": "assistant", "content": narrative})
        turn_calls = [name for name, _a, _r in rec.calls[before:]]
        for p in _score_turn(turn, turn_calls):
            problems.append(f"turn {idx}: {p}")
    dt = time.perf_counter() - t0
    return ScenarioRun(
        ok=not problems,
        problems=problems,
        conversation=conversation,
        tool_log=[name for name, _a, _r in rec.calls],
        dt=dt,
    )


def _judge_from_spec(spec: str) -> tuple[str, str, str]:
    """Parse ``name@@base_url@@model`` (``@`` is not a shell metachar, so it
    works unquoted)."""
    parts = [p.strip() for p in spec.split("@@")]
    if len(parts) != 3 or not all(parts):
        raise SystemExit(f"error: bad --judge-model spec {spec!r}; want name@@base_url@@model")
    return parts


def _judges_from_args(args) -> list[NarrativeJudge]:
    """Build the judge clients from the CLI args (empty list when judging is off)."""
    if not (args.judge or args.judge_model):
        return []
    import openai

    judges: list[NarrativeJudge] = []
    for spec in args.judge_model:
        name, base, model = _judge_from_spec(spec)
        client = openai.OpenAI(base_url=base, api_key=settings.llm_api_key)
        judges.append(NarrativeJudge(name=name, base_url=base, model=model, client=client))
    if args.judge and not judges:
        # No explicit judge given: grade with the DM model itself (self-grade bias).
        client = openai.OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key)
        judges.append(
            NarrativeJudge(
                name=settings.llm_model, base_url=settings.llm_base_url,
                model=settings.llm_model, client=client,
            )
        )
    return judges


def _print_judge_summary(
    judges: list[NarrativeJudge],
    scenarios: list[Scenario],
    last_run: dict[str, ScenarioRun],
    verbose: bool,
) -> None:
    """Grade one representative run per scenario (the last) with every judge and
    print the per-criterion averages. One judge per scenario is a cheap, on-demand
    cost; repeat is intentionally NOT multiplied into the judge's workload."""
    print("\n=== Narrative judge ===")
    keys = [k for k, _ in CRITERIA]
    print("  " + f"{'judge':24}" + "".join(f"{k:>11}" for k in keys) + f"{'overall':>9}")
    for j in judges:
        acc = {k: 0.0 for k in keys}
        overall = 0.0
        n = 0
        for sc in scenarios:
            run = last_run.get(sc.id)
            if run is None or not run.conversation:
                continue
            try:
                res = j.grade(sc, run.conversation, run.tool_log)
            except Exception as e:  # noqa: BLE001 — report, keep judging
                print(f"      [{j.name}] {sc.id} judge failed: {type(e).__name__}: {e}")
                continue
            for k in keys:
                acc[k] += res.scores.get(k, 0.0)
            overall += res.overall
            n += 1
            if verbose:
                print(f"      [{j.name} {sc.id}] overall={res.overall:.1f} — {res.rationale}")
        if n:
            means = {k: acc[k] / n for k in keys}
            print(
                "  "
                + f"{j.name:24}"
                + "".join(f"{means[k]:11.1f}" for k in keys)
                + f"{overall / n:9.1f}"
            )
        else:
            print("  " + f"{j.name:24} (no runs graded)")


def main() -> int:
    ap = argparse.ArgumentParser(description="GM eval harness (live stack)")
    ap.add_argument("--repeat", type=int, default=1, help="runs per scenario (default 1)")
    ap.add_argument("--only", default="", help="comma-separated scenario ids to run")
    ap.add_argument("--verbose", action="store_true", help="print the DM flow per scenario")
    ap.add_argument("--min-pass-rate", type=float, default=1.0, help="exit 0 iff pass rate >= this")
    ap.add_argument(
        "--judge", action="store_true",
        help="grade the flow with a narrative judge (defaults to the DM model)",
    )
    ap.add_argument(
        "--judge-model", dest="judge_model", action="append", default=[],
        help="judge endpoint name@@base_url@@model (repeatable; scores are averaged)",
    )
    args = ap.parse_args()

    scenarios = SCENARIOS
    if args.only:
        ids = {s.strip() for s in args.only.split(",") if s.strip()}
        scenarios = [s for s in SCENARIOS if s.id in ids]
        if not scenarios:
            print(f"error: no scenarios match --only={args.only!r}", file=sys.stderr)
            return 2

    judges = _judges_from_args(args)

    import openai

    client = openai.OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key)
    print(
        f"GM eval: model={settings.llm_model} llm={settings.llm_base_url} "
        f"qdrant={settings.qdrant_url}"
    )
    print(f"scenarios={len(scenarios)}  repeat={args.repeat}  judges={[j.name for j in judges] or 'none'}")

    # Build the RAG handler (embedder + reranker) once and reuse it: those models
    # are expensive to load. Scene state is rebuilt per scenario so it does not
    # leak between scenarios.
    rules = RulesToolHandler(Retriever())

    wall = time.perf_counter()
    per: Counter[str] = Counter()
    last_run: dict[str, ScenarioRun] = {}
    for sc in scenarios:
        for _ in range(args.repeat):
            try:
                run = _run_scenario(client, rules, settings.llm_model, sc)
            except Exception as e:  # noqa: BLE001 — report the failure, keep the suite going
                run = ScenarioRun(
                    ok=False,
                    problems=[f"agent failed: {type(e).__name__}: {e}"],
                    conversation=[],
                    tool_log=[],
                    dt=0.0,
                )
            per[sc.id] += 1 if run.ok else 0
            last_run[sc.id] = run  # keep the last run for judging
            print(f"  [{sc.id}] {'PASS' if run.ok else 'FAIL'} ({run.dt:.1f}s) called={run.tool_log}")
            for p in run.problems:
                print(f"      - {p}")
            if args.verbose and run.conversation:
                for m in run.conversation:
                    who = "P" if m["role"] == "user" else "D"
                    print(f"      {who}: {m['content'][:240]}")
    elapsed = time.perf_counter() - wall

    print("\n=== GM eval summary ===")
    for sc in scenarios:
        print(f"  {sc.id:16} {per[sc.id]}/{args.repeat}")
    total = len(scenarios) * args.repeat
    passed = sum(per.values())
    rate = passed / total if total else 0.0
    print(f"\n  aggregate: {passed}/{total} ({rate:.0%}) in {elapsed:.1f}s")
    print(f"  verdict: {'PASS' if rate >= args.min_pass_rate else 'FAIL'} (min-pass-rate={args.min_pass_rate})")

    if judges:
        _print_judge_summary(judges, scenarios, last_run, args.verbose)

    return 0 if rate >= args.min_pass_rate else 1


if __name__ == "__main__":
    raise SystemExit(main())
