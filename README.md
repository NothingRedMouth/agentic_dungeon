# Agentic Dungeon

[English](README.md) | [Русский](README.ru.md)

An AI Game Master for D&D 5e — and beyond. An LLM DM grounded in the System
Reference Document via RAG, which calls tools itself: it checks the rules, rolls
dice, and keeps the scene's entities (HP/AC/conditions) accurate. The core ML
stack — model serving + RAG + the GM agent + API — lives here; the frontend and
persistent session storage plug in at the seams below.

## Architecture

```mermaid
flowchart LR
    P["Player action (JSON)"] --> API["FastAPI :8000"]
    API --> GM["GM agent — tool loop"]
    GM -- "search_rules" --> RAG["RAG retriever"]
    GM -- "dice / entities" --> STATE["Scene state<br/>in-memory → Postgres"]
    GM -- "chat/completions" --> VLLM["vLLM<br/>Qwen3.8-27B-NVFP4 :9999"]
    RAG -- "dense + BM25 → RRF" --> QD["Qdrant :6333<br/>~2k SRD passages"]
    RAG -- "top-15 → rerank → top-8" --> QD
```

A player action drives the GM agent's tool loop. It grounds the narrative in the
SRD with `search_rules` and keeps the scene honest with the game-state tools
(`roll_dice`, `spawn_entity`, `update_entity`, `get_entity`, `list_entities`).
Retrieval is hybrid — Qwen3 dense embeddings + BM25, fused by RRF, the top 15
reranked by a Qwen3 reranker (CPU) down to 8 passages.

### Components

| Service  | Port | What it is |
|----------|------|------------|
| vLLM     | 9999 | `nvidia/Qwen3.8-27B-NVFP4`, OpenAI-compatible; MTP speculative decode, FP8 KV, prefix caching |
| Qdrant   | 6333 | Hybrid vector store, collection `dnd_rules` (~2k SRD v5.1 passages) |
| FastAPI  | 8000 | The GM API: `/health`, `/api/v1/action` |
| Postgres | 5432 | *Backend lane* — persistent scene / session state |

## Running the stack

**vLLM** (separate, GPU — not in compose):

```bash
/home/ilya_dev/vllm/.venv/bin/vllm serve nvidia/Qwen3.8-27B-NVFP4 \
  --host 0.0.0.0 --port 9999 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2}' \
  --kv-cache-dtype fp8 --enable-prefix-caching --gpu-memory-utilization 0.95
```

**API + Qdrant + Postgres** — currently run from this repo's venv:

```bash
.venv/bin/python -m uvicorn src.main:app --host 0.0.0.0 --port 8000
```

`docker-compose.yml` defines the same three services (plus volumes) for the
CI/CD lane. ⚠️ It does **not** set `LLM_BASE_URL` / `LLM_MODEL`, so a composed
API cannot reach a separate vLLM host yet — wire those two env vars before
compose is a drop-in run path.

**RAG index** — built once from the SRD corpus:

```
data/srd/OGL-SRD5/D&D 5E SRD v5.1 Compilation.md  →  src.rag.indexer  →  Qdrant
```

## API

`POST /api/v1/action` — one player turn. The conversation is **stateless**: the
client owns `history` (append each turn and send it back), so session
persistence is a clean backend seam.

```bash
curl -X POST http://localhost:8000/api/v1/action \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "I search the room.", "history": []}'
```

Request:

```json
{ "prompt": "str", "history": [{ "role": "user|assistant", "content": "str" }] }
```

Response:

```json
{ "narrative": "str" }
```

Any agent/upstream failure returns `502` with a `detail` — never a crash.

## Latency (measured, RTX 5090)

| Stage                          | Time |
|--------------------------------|------|
| vLLM generation                | ~126 tok/s |
| `search_rules` (RAG, CPU rerank) | ~5.5s / call |
| End-to-end turn, no RAG        | ~2.5s |
| End-to-end turn, with RAG      | ~5.5–9s |

The RAG path is the latency floor: the CPU cross-encoder rerank dominates. The
levers that cut it from ~24s to ~5.5s are `FUSED_TOP_K=15` (rerank only the top
RRF candidates) and `RERANK_MAX_CHARS=900` (score a bounded prefix, return the
full text) — see `src/rag/models.py`. A GPU reranker is the next step.

## Evals & regression testing

Two layers, kept separate on purpose:

**Deterministic** (CI, ~3s, no LLM/GPU/index). `tests/` drives the agent loop,
tool dispatch, history, and the `RecordingToolHandler` observability seam with a
mocked OpenAI client and an in-memory scene:

```bash
.venv/bin/python -m pytest
```

**Behavioral — tool choice** (on-demand, live stack). `evals/run_eval.py` builds
the *exact* agent the API uses — real vLLM client, real RAG retriever, real
tools — wraps the tool handler in a `RecordingToolHandler`, and scores a fixed
D&D 5e scenario suite on **tool choice**: which tools a correct DM must call.
Two scenarios are **multi-turn** (`encounter`, `social_bluff`): the harness
replays the recorded history so the DM keeps scene memory across turns, and a
per-turn expected tool set is scored. That is the measurable signal; it moves
when the model, system prompt, or tool descriptions change.

```bash
.venv/bin/python -m evals.run_eval              # one pass per scenario
.venv/bin/python -m evals.run_eval --repeat 3   # stabler number
.venv/bin/python -m evals.run_eval --only rule_lookup,attack_roll
.venv/bin/python -m evals.run_eval --verbose    # print the DM narration
```

| Scenario        | A correct GM must call                              |
|-----------------|-----------------------------------------------------|
| `attack_roll`   | `roll_dice`                                         |
| `rule_lookup`   | `search_rules`                                      |
| `spawn_monster` | `spawn_entity`                                      |
| `apply_damage`  | `update_entity` (seeded goblin)                     |
| `ability_check` | `roll_dice`                                         |
| `scene_survey`  | `list_entities` (seeded scene)                      |
| `multi_attack`  | `roll_dice` ×2 (seeded orc)                         |
| `encounter`     | turn 1 `spawn_entity`+`search_rules`, turn 2 `roll_dice` |
| `social_bluff`  | turn 1 `roll_dice`, turn 2 `search_rules`           |

**Behavioral — narrative judge** (on-demand). Because tool choice alone can't
grade *prose*, a second model grades each scenario's player↔DM flow on five
rubrics — rules accuracy, consistency, player-response, narrative quality,
language quality (1–5, plus an overall). By default the judge is the *same*
endpoint the DM runs on; point it at a different, ideally stronger, model with
`--judge-model` (`@@` separates base URL from model name). The DM's *own*
`search_rules` calls are listed in the judge prompt as grounding evidence:

```bash
.venv/bin/python -m evals.run_eval --judge
.venv/bin/python -m evals.run_eval --judge --judge-model http://localhost:9998/v1@@other/Model
```

`evals/judge.py` parses the verdict into a `JudgeResult` and prints a per-judge
mean table over the criteria. `tests/test_judge.py` pins the JSON parsing
deterministically (no live LLM).

**Baseline** (`nvidia/Qwen3.8-27B-NVFP4`, `--repeat 3`): **20/27 (74%).**
`rule_lookup`, `spawn_monster`, `scene_survey` pass 3/3; `attack_roll`,
`ability_check`, `multi_attack`, `encounter`, `social_bluff` pass 2/3;
`apply_damage` is the outlier at 1/3 — the DM often narrates a hit without
calling `update_entity`. The LLM is the variable, so the run is non-deterministic:
treat the aggregate pass rate (preferably `--repeat 3`) as the number to compare
after a change. Exit code is 0 iff the pass rate meets `--min-pass-rate`
(default 1.0), so it drops into CI once the stack is up.

## Project layout

```
src/
  config.py      env-driven settings (ports, models, retrieval knobs)
  main.py        FastAPI app + /api/v1/action
  gm/
    agent.py     GMAgent — the tool loop over the LLM
    tools.py     game-state tools + InMemoryToolHandler (scene state)
  rag/
    models.py    embedder, reranker, RRF, hybrid scoring
    indexer.py   build the Qdrant index from the SRD
    retriever.py Retriever + the search_rules tool spec
evals/
  scenarios.py   the fixed D&D 5e scenario suite (multi-turn tool-choice assertions)
  judge.py       the narrative judge — a second LLM grades the player↔DM flow
  run_eval.py    the live-stack regression harness (tool choice + optional judge)
tests/
  test_judge.py  deterministic JSON-parse tests for the narrative judge
data/srd/        the OGL SRD corpus
```

## Team seams

- **Player backend (`backend/`).** Persistent sessions, history and scene state in
  SQLite (Postgres seam), versioned prompt profiles and plugins on top of
  `GMAgent`; a separate FastAPI service on `:8001`. See `backend/README.md`.
- **Statelessness → persistence.** `history` is client-managed; persistent
  sessions + scene state move to Postgres behind `InMemoryToolHandler`.
- **CI/CD.** Compose + Dockerfile + GitHub Actions. Add `LLM_BASE_URL` /
  `LLM_MODEL` to the backend service so it reaches vLLM. The backend image runs
  RAG on CPU — install CPU torch in the Dockerfile for a leaner build (see the
  `requirements.txt` note).
- **Frontend.** Talks to `:8000`; owns the conversation loop (building
  `history`).
- **Core ML.** vLLM model choice + RAG retrieval/rerank — this repo.
