"""Evaluation harness for the GM agent.

This is *measurement*, not testing: it drives the live agent (real LLM + RAG)
against a fixed scenario suite and reports a pass rate to track regression.
Run with ``python -m evals.run_eval``. See ``evals/scenarios.py`` for the suite
and ``evals/run_eval.py`` for the harness.
"""
