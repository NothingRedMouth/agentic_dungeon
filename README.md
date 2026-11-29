# Agentic Dungeon

[English](README.md) | [Русский](README.ru.md)

An AI Game Master for D&D 5e — and beyond. An LLM DM grounded in the System
Reference Document via RAG, which calls tools itself: it checks the rules, rolls
dice, and keeps the scene's entities (HP/AC/conditions) accurate.

The whole product lives in this one repository, split into four team lanes:
**core ML** (model serving, RAG retrieval, the GM agent), **backend** (the
FastAPI API, service hosting, the persistence seam), **frontend** (the
player-facing React + Electron client), and **CI/CD** (quality gates and the
image pipeline). Each lane is laid out in [Team lanes](#team-lanes); the core-ML
stack is covered in depth in the sections between the two.

## Architecture

```mermaid
flowchart TD
    subgraph FE["Frontend · React + Electron"]
        UI["Player UI"]
        DMS["DungeonMasterService<br/>one interface, two impls"]
        MOCK["MockDM<br/>canned replies + client d20"]
        HTTP["HttpDM<br/>Vite → :8001, session-based"]
    end

    subgraph BE["Player backend · FastAPI :8001"]
        SES["POST /api/v1/sessions<br/>POST /sessions/{id}/actions"]
        HLT["GET /health"]
        CONF["config.py · .env"]
    end

    subgraph CORE["Core ML · GM agent"]
        L["tool loop<br/>bounded ≤ 8 rounds"]
        TOOLS["search_rules · roll_dice<br/>spawn / update / get / list_entity"]
    end

    subgraph RAG["Hybrid RAG · src/rag"]
        R["Retriever"]
        BM["BM25<br/>top-30 · length-norm"]
        DE["Qwen3-Embedding-0.6B<br/>top-30"]
        FF["RRF<br/>top-15"]
        RR["Qwen3-Reranker-0.6B · CPU<br/>top-8"]
    end

    subgraph ST["Stores & serving"]
        VM["vLLM :9999<br/>Qwen3.8-27B-NVFP4<br/>MTP · FP8 KV · prefix cache"]
        QD["Qdrant :6333<br/>dnd_rules · ~2k SRD passages"]
        SQ["SQLite<br/>session + scene state"]
    end

    UI --> DMS
    DMS -->|"VITE_USE_API=true"| HTTP
    DMS -->|"offline"| MOCK
    HTTP -- "{ prompt }" --> SES
    HLT -. "dependency-free" .-> CONF
    SES --> L
    L --> TOOLS
    TOOLS -- "search_rules" --> R
    TOOLS -- "dice / entities" --> SQ
    L <-->|"chat/completions · tools + results"| VM
    R --> BM
    R --> DE
    BM --> FF
    DE --> FF
    FF --> RR
    RR -- "top-8 passages" --> L
    SES -- "history + scene" --> SQ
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
| Player backend (FastAPI) | 8001 | The session API the UI uses: `/health`, `/api/v1/sessions`, `/sessions/{id}/actions`; SQLite session + scene state |
| Core ML API (FastAPI) | 8000 | Stateless `/api/v1/action` — direct agent access, used by the evals and `tests/` |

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

**Player backend** (the API the UI talks to) — from this repo's venv:

```bash
.venv/bin/python -m uvicorn backend.app:app --host 0.0.0.0 --port 8001
```

**Core ML API** (stateless, optional — direct agent access / evals):

```bash
.venv/bin/python -m uvicorn src.main:app --host 0.0.0.0 --port 8000
```

`docker-compose.yml` runs the player backend + Qdrant (named volumes,
healthchecks) for the CI/CD lane. It reads `.env` (copy from `.env.example`);
with `host.docker.internal` mapped, `LLM_BASE_URL=http://host.docker.internal:9999/v1`
reaches a vLLM you run on the host GPU.

**RAG index** — built once from the SRD corpus:

```
data/srd/OGL-SRD5/D&D 5E SRD v5.1 Compilation.md  →  src.rag.indexer  →  Qdrant
```

## API

The player backend (`:8001`) is **session-based**: it owns the conversation
history and the scene state in SQLite, so a turn is a single `{ prompt }` and the
client never ships history. (The stateless core ML API on `:8000` takes
`{ prompt, history[] }` instead — see [Core ML](#core-ml).)

Session flow:

```bash
# 1. open a session
curl -X POST http://localhost:8001/api/v1/sessions \
  -H 'Content-Type: application/json' -d '{"prompt_profile": "default"}'
#    -> {"session_id": "..."}

# 2. one player turn
curl -X POST http://localhost:8001/api/v1/sessions/{session_id}/actions \
  -H 'Content-Type: application/json' -d '{"prompt": "I search the room."}'
#    -> {"narrative": "str", ...}
```

Request: `{"prompt": "str"}`. Response: `{"narrative": "str", …}`. Also:
`GET /api/v1/sessions`, `GET /api/v1/sessions/{id}` (history + scene),
`DELETE /api/v1/sessions/{id}`, and `GET /api/v1/prompts` / `/api/v1/plugins`.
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
  config.py        env-driven settings (ports, models, retrieval knobs)
  main.py          stateless core ML API (POST /api/v1/action)
  gm/
    agent.py       GMAgent — the tool loop over the LLM
    tools.py       game-state tools + InMemoryToolHandler (scene state)
  rag/
    models.py      embedder, reranker, RRF, hybrid scoring
    chunker.py     SRD passage chunking
    indexer.py     build the Qdrant index from the SRD
    retriever.py   Retriever + the search_rules tool spec
backend/
  app.py           the player backend FastAPI app (:8001, session API)
  service.py       GameBackend — session + turn orchestration
  storage.py       SQLiteSessionStore — session + scene persistence
  prompts.py       prompt profiles
  plugins.py       plugin registry
  tests/           backend unit tests
evals/
  scenarios.py     the fixed D&D 5e scenario suite (multi-turn tool-choice assertions)
  judge.py         the narrative judge — a second LLM grades the player↔DM flow
  run_eval.py      the live-stack regression harness (tool choice + optional judge)
tests/
  test_main.py     API tests — /health + /api/v1/action with a mocked GM agent
  test_gm_agent.py GM agent loop — tool dispatch, history, max-rounds, recording
  test_judge.py    deterministic JSON-parse tests for the narrative judge
frontend/          React + Electron client (see frontend/README.md)
  src/             main.tsx, domain.ts, store.ts, services/ (GM service), ui/
  electron/        main.cjs + preload.cjs — the desktop shell
.github/
  workflows/
    ci_cd.yml      lint + tests + Docker→GHCR image + staging simulation
infra/
  qdrant/          local Qdrant storage (the dnd_rules collection)
data/srd/          the OGL SRD corpus
.env.example       environment template
```

## Team lanes

The repository is one product owned by four lanes. Each has a clear surface and
a clean seam to the next.

| Lane     | Owns                                                                | Lives in                                                         |
|----------|---------------------------------------------------------------------|------------------------------------------------------------------|
| Core ML  | vLLM serving, RAG retrieval/rerank, the GM agent tool loop, the stateless core API | `src/gm/`, `src/rag/`, `src/main.py`, `evals/` |
| Backend  | the player-facing session API, service hosting, SQLite persistence  | `backend/`, `docker-compose.yml`, `Dockerfile`, `requirements.txt` |
| Frontend | the player-facing React + Electron client                            | `frontend/`                                                     |
| CI/CD    | quality gates, Docker→GHCR image pipeline, deploy simulation         | `.github/workflows/ci_cd.yml`                                   |

### Core ML

The brain. vLLM serves `nvidia/Qwen3.8-27B-NVFP4` (OpenAI-compatible, `:9999`);
RAG grounds it — Qdrant collection `dnd_rules` (~2k SRD passages), hybrid
retrieval (Qwen3 dense + BM25, fused by RRF), the top 15 reranked to 8 by a Qwen3
cross-encoder on CPU; the `GMAgent` tool loop runs the six game tools
(`search_rules`, `roll_dice`, `spawn_entity`, `update_entity`, `get_entity`,
`list_entities`). This lane owns the model choice and the retrieval/rerank knobs
(`src/config.py`). Its `src/main.py` is the stateless core API
(`POST /api/v1/action`) — direct/eval access to the same agent, distinct from the
player-facing session API in the backend lane. Deep dives: [Running the stack](#running-the-stack),
[Latency](#latency--measured-rtx-5090),
[Evals & regression testing](#evals--regression-testing).

### Backend

The player-facing API and its hosting. `backend/app.py` is the FastAPI app
(`Agentic Dungeon Player Backend`, `:8001`) — the session API the UI uses, see
[API](#api). A turn is `POST /api/v1/sessions/{id}/actions` with a single
`{ prompt }`; the **backend owns** the conversation history and the scene state
(HP/AC/conditions), persisted to SQLite via `SQLiteSessionStore`, so clients never
ship history. The GM agent is built lazily on the first request (the RAG models
and vLLM client are expensive, and `/health` must stay dependency-free), with a
finite vLLM timeout so a dropped upstream returns `502`, not a crash. Hosting is
in `docker-compose.yml` (player backend + Qdrant, named volumes, healthchecks),
`Dockerfile` (python:3.11-slim → `uvicorn backend.app:app :8001`),
`requirements.txt`, and `.env.example`; the image runs RAG on CPU (the
`requirements.txt` note on CPU torch). The stateless core ML API (`src/main.py`,
`:8000`) is the Core ML lane's direct/eval interface to the same agent.

### Frontend

The player-facing client — chat with the GM, the party roster, and a 3D d20.
React 19 + TypeScript, Vite 6, Zustand (persist), Three.js + Cannon-es (the
physics die), Framer Motion, React Markdown; it runs in a browser or as an
Electron 33 desktop app (electron-builder: Linux AppImage/DEB, Windows NSIS,
macOS DMG). It talks to the player backend through the `DungeonMasterService` seam:
`VITE_USE_API=true` selects the live `HttpDungeonMasterService`, which lazily
opens a session, posts each turn's `{ prompt }` to
`/api/v1/sessions/{id}/actions` (Vite-proxied to `:8001`), persists the
`session_id` across reloads, and resets it on "new game"; without that flag the
offline `MockDungeonMasterService` runs the UI with no backend at all. From `frontend/`: `npm install`,
`npm run dev` (browser), `npm run electron:dev` / `electron:build` (desktop),
`npm run build`, `npm run lint`. Full details in `frontend/README.md`
(+ `README.ru.md`).

### CI/CD

`.github/workflows/ci_cd.yml`, triggered on push to `main` and
`feature/rag-gm-agent` and on PR to `main`. Three jobs, in order:
1. **`lint-and-test`** — `ruff check src backend tests` + `python -m pytest`,
   Python 3.11 on `ubuntu-latest`.
2. **`build-image`** — builds the `Dockerfile` → `ghcr.io/<repo>`; tags (branch,
   PR, SHA, and `latest` on the default branch); pushes on push, builds-only on
   PR.
3. **`deploy-simulation`** — `main`-only staging simulation (currently an echo
   placeholder, not a real deploy).

The deterministic test layer is what keeps it green without a GPU or live LLM —
see [Evals & regression testing](#evals--regression-testing).
