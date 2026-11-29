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
        HTTP["HttpDM<br/>Vite → :8000, line-by-line pacing"]
    end

    subgraph BE["Backend · FastAPI :8000"]
        ACT["POST /api/v1/action<br/>{ prompt, history }"]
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
        MEM["InMemoryToolHandler<br/>scene state (dict)"]
        PG["Postgres :5432<br/>persistence seam (backend)"]
    end

    UI --> DMS
    DMS -->|"VITE_USE_API=true"| HTTP
    DMS -->|"offline"| MOCK
    HTTP -- "JSON" --> ACT
    HLT -. "dependency-free" .-> CONF
    ACT --> L
    L --> TOOLS
    TOOLS -- "search_rules" --> R
    TOOLS -- "dice / entities" --> MEM
    L <-->|"chat/completions · tools + results"| VM
    R --> BM
    R --> DE
    BM --> FF
    DE --> FF
    FF --> RR
    RR -- "top-8 passages" --> L
    MEM -. "swap in, no loop change" .-> PG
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
  config.py        env-driven settings (ports, models, retrieval knobs)
  main.py          FastAPI app + /api/v1/action
  gm/
    agent.py       GMAgent — the tool loop over the LLM
    tools.py       game-state tools + InMemoryToolHandler (scene state)
  rag/
    models.py      embedder, reranker, RRF, hybrid scoring
    chunker.py     SRD passage chunking
    indexer.py     build the Qdrant index from the SRD
    retriever.py   Retriever + the search_rules tool spec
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
| Core ML  | vLLM serving, RAG retrieval/rerank, the GM agent tool loop          | `src/gm/`, `src/rag/`, `evals/`                                 |
| Backend  | the FastAPI API, service hosting, the stateless→persistent seam     | `src/main.py`, `docker-compose.yml`, `Dockerfile`, `requirements.txt` |
| Frontend | the player-facing React + Electron client                            | `frontend/`                                                     |
| CI/CD    | quality gates, Docker→GHCR image pipeline, deploy simulation         | `.github/workflows/ci_cd.yml`                                   |

### Core ML

The brain. vLLM serves `nvidia/Qwen3.8-27B-NVFP4` (OpenAI-compatible, `:9999`);
RAG grounds it — Qdrant collection `dnd_rules` (~2k SRD passages), hybrid
retrieval (Qwen3 dense + BM25, fused by RRF), the top 15 reranked to 8 by a Qwen3
cross-encoder on CPU; the `GMAgent` tool loop runs the six game tools
(`search_rules`, `roll_dice`, `spawn_entity`, `update_entity`, `get_entity`,
`list_entities`). This lane owns the model choice and the retrieval/rerank knobs
(`src/config.py`). Deep dives: [Running the stack](#running-the-stack),
[Latency](#latency--measured-rtx-5090),
[Evals & regression testing](#evals--regression-testing).

### Backend

The API and its hosting. `src/main.py` is a FastAPI app (`AgenticDungeon API`,
v0.3.0) exposing `GET /health` and `POST /api/v1/action` — see [API](#api). The
conversation is **stateless** (the client owns `history`); the agent is built
lazily on the first action call (the RAG models and vLLM client are expensive to
create, and `/health` must stay dependency-free), with a finite vLLM timeout
(180s read / 5s connect, 2 retries) so a dropped upstream returns `502`, not a
crash. Scene state lives in `InMemoryToolHandler`; **persistent session + scene
state → Postgres is the open seam** this lane owns. Hosting scaffolding is in
`docker-compose.yml` (backend + `postgres:16-alpine` + `qdrant`, with healthchecks
and named volumes), `Dockerfile` (python:3.11-slim → `uvicorn src.main:app :8000`),
`requirements.txt`, and `.env.example`. Compose does not yet set `LLM_BASE_URL` /
`LLM_MODEL`, so it is scaffolding until those point at a real vLLM host, and the
backend image runs RAG on CPU (see the `requirements.txt` note on CPU torch).

### Frontend

The player-facing client — chat with the GM, the party roster, and a 3D d20.
React 19 + TypeScript, Vite 6, Zustand (persist), Three.js + Cannon-es (the
physics die), Framer Motion, React Markdown; it runs in a browser or as an
Electron 33 desktop app (electron-builder: Linux AppImage/DEB, Windows NSIS,
macOS DMG). It talks to the backend through the `DungeonMasterService` seam:
`VITE_USE_API=true` selects the live `HttpDungeonMasterService`, which posts each
turn to `/api/v1/action` (Vite-proxied to `:8000`) and paces the returned
narrative line-by-line; without that flag the offline `MockDungeonMasterService`
runs the UI with no backend at all. From `frontend/`: `npm install`,
`npm run dev` (browser), `npm run electron:dev` / `electron:build` (desktop),
`npm run build`, `npm run lint`. Full details in `frontend/README.md`
(+ `README.ru.md`).

### CI/CD

`.github/workflows/ci_cd.yml`, triggered on push to `main` and
`feature/rag-gm-agent` and on PR to `main`. Three jobs, in order:
1. **`lint-and-test`** — `ruff check src tests` + `python -m pytest`, Python 3.11
   on `ubuntu-latest`.
2. **`build-image`** — builds the `Dockerfile` → `ghcr.io/<repo>`; tags (branch,
   PR, SHA, and `latest` on the default branch); pushes on push, builds-only on
   PR.
3. **`deploy-simulation`** — `main`-only staging simulation (currently an echo
   placeholder, not a real deploy).

The deterministic test layer is what keeps it green without a GPU or live LLM —
see [Evals & regression testing](#evals--regression-testing).
