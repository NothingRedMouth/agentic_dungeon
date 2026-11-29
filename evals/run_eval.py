#!/usr/bin/env python
"""Run the GM eval suite against the live stack (vLLM + Qdrant).

Builds the *exact* agent the API uses — the real OpenAI-compatible client, the
real RAG ``Retriever`` (embedder + reranker), and the real tool set — but wraps
the tool handler in a :class:`RecordingToolHandler` so it can observe which tools
the DM actually calls. It then drives each scenario and scores the pass rate.

This is a **measurement harness**, not a unit test: it hits the live models, so
it is non-deterministic and costs real LLM + RAG calls. Use it on demand to track
regression (a change to the model, system prompt, or tool descriptions) — the
aggregate pass rate is the number to compare across runs.

Usage (from the repo root, with vLLM on :9999 and Qdrant on :6333 running):
    .venv/bin/python -m evals.run_eval
    .venv/bin/python -m evals.run_eval --repeat 3          # stabler number
    .venv/bin/python -m evals.run_eval --only rule_lookup,attack_roll
    .venv/bin/python -m evals.run_eval --verbose           # print narratives

Exit code 0 iff the aggregate pass rate meets ``--min-pass-rate`` (default 1.0).
"""
from __future__ import annotations

import argparse
import time
from collections import Counter

from src.config import settings
from src.gm.agent import DEFAULT_SYSTEM_PROMPT, CompositeToolHandler, GMAgent
from src.gm.tools import InMemoryToolHandler, RecordingToolHandler
from src.rag.retriever import Retriever, RulesToolHandler

from evals.scenarios import SCENARIOS, Scenario


def _score(scenario: Scenario, rec: RecordingToolHandler) -> tuple[bool, list[str]]:
    """Pass iff every expected tool was called and each min-count is met."""
    called = [name for name, _args, _res in rec.calls]
    problems: list[str] = []
    for tool in sorted(scenario.expect_tools):
        if tool not in called:
            problems.append(f"expected {tool!r}, never called")
    for tool, n in scenario.min_calls_of.items():
        if called.count(tool) < n:
            problems.append(f"expected {n}+ {tool!r} calls, got {called.count(tool)}")
    return (not problems, problems)


def _run_scenario(client, rules, model: str, scenario: Scenario):
    """Run one scenario with a fresh scene + recording handler; return the result."""
    state = InMemoryToolHandler({e["id"]: e for e in scenario.seed_entities})
    rec = RecordingToolHandler(CompositeToolHandler(state=state, rules=rules))
    agent = GMAgent(client=client, model=model, handler=rec, system_prompt=DEFAULT_SYSTEM_PROMPT)
    t0 = time.perf_counter()
    narrative = agent.act(scenario.prompt)
    dt = time.perf_counter() - t0
    ok, problems = _score(scenario, rec)
    called = [name for name, _a, _r in rec.calls]
    return ok, problems, called, dt, narrative


def main() -> int:
    ap = argparse.ArgumentParser(description="GM eval harness (live stack)")
    ap.add_argument("--repeat", type=int, default=1, help="runs per scenario (default 1)")
    ap.add_argument("--only", default="", help="comma-separated scenario ids to run")
    ap.add_argument("--verbose", action="store_true", help="print the DM narrative per scenario")
    ap.add_argument("--min-pass-rate", type=float, default=1.0, help="exit 0 iff pass rate >= this")
    args = ap.parse_args()

    scenarios = SCENARIOS
    if args.only:
        ids = {s.strip() for s in args.only.split(",") if s.strip()}
        scenarios = [s for s in SCENARIOS if s.id in ids]
        if not scenarios:
            print(f"error: no scenarios match --only={args.only!r}", file=__import__("sys").stderr)
            return 2

    import openai

    client = openai.OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key)
    print(
        f"GM eval: model={settings.llm_model} llm={settings.llm_base_url} "
        f"qdrant={settings.qdrant_url}"
    )
    print(f"scenarios={len(scenarios)}  repeat={args.repeat}")

    # Build the RAG handler (embedder + reranker) once and reuse it: those models
    # are expensive to load. Scene state is rebuilt per scenario so it does not
    # leak between scenarios.
    rules = RulesToolHandler(Retriever())

    wall = time.perf_counter()
    per: Counter[str] = Counter()
    for sc in scenarios:
        for _ in range(args.repeat):
            try:
                ok, problems, called, dt, narrative = _run_scenario(
                    client, rules, settings.llm_model, sc
                )
            except Exception as e:  # noqa: BLE001 — report the failure, keep the suite going
                ok = False
                problems = [f"agent failed: {type(e).__name__}: {e}"]
                called, dt, narrative = [], 0.0, ""
            per[sc.id] += 1 if ok else 0
            print(f"  [{sc.id}] {'PASS' if ok else 'FAIL'} ({dt:.1f}s) called={called}")
            for p in problems:
                print(f"      - {p}")
            if args.verbose and narrative:
                print(f"      {narrative[:200]}")
    elapsed = time.perf_counter() - wall

    print("\n=== GM eval summary ===")
    for sc in scenarios:
        print(f"  {sc.id:16} {per[sc.id]}/{args.repeat}")
    total = len(scenarios) * args.repeat
    passed = sum(per.values())
    rate = passed / total if total else 0.0
    print(f"\n  aggregate: {passed}/{total} ({rate:.0%}) in {elapsed:.1f}s")
    print(f"  verdict: {'PASS' if rate >= args.min_pass_rate else 'FAIL'} (min-pass-rate={args.min_pass_rate})")
    return 0 if rate >= args.min_pass_rate else 1


if __name__ == "__main__":
    raise SystemExit(main())
