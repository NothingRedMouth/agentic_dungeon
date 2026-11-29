# Agentic Dungeon

[English](README.md) | [Русский](README.ru.md)

ИИ-мастер (GM) для D&D 5e — и не только. LLM-DM, «заземлённый» в System
Reference Document через RAG, который сам вызывает инструменты: сверяется с
правилами, бросает кубики и держит в точности сущности сцены (HP/AC/статусы).

Весь продукт живёт в этом одном репозитории и разбит на четыре направления:
**ядро ML** (serving модели, ретривал RAG, GM-агент), **backend** (FastAPI-API,
хостинг сервисов, шов персистентности), **фронтенд** (React + Electron клиент
для игрока) и **CI/CD** (контроль качества и конвейер образов). Каждое
направление описано в [Командные направления](#командные-направления); ядро
ML-стека разобрано по существу в разделах между ними.

## Архитектура

```mermaid
flowchart TD
    subgraph FE["Фронтенд · React + Electron"]
        UI["UI игрока"]
        DMS["DungeonMasterService<br/>один интерфейс, две реализации"]
        MOCK["MockDM<br/>готовые ответы + d20 на клиенте"]
        HTTP["HttpDM<br/>Vite → :8000, построчно"]
    end

    subgraph BE["Backend · FastAPI :8000"]
        ACT["POST /api/v1/action<br/>{ prompt, history }"]
        HLT["GET /health"]
        CONF["config.py · .env"]
    end

    subgraph CORE["Ядро ML · GM-агент"]
        L["tool loop<br/>лимит ≤ 8 раундов"]
        TOOLS["search_rules · roll_dice<br/>spawn / update / get / list_entity"]
    end

    subgraph RAG["Гибридный RAG · src/rag"]
        R["Retriever"]
        BM["BM25<br/>top-30 · нормализация длины"]
        DE["Qwen3-Embedding-0.6B<br/>top-30"]
        FF["RRF<br/>top-15"]
        RR["Qwen3-Reranker-0.6B · CPU<br/>top-8"]
    end

    subgraph ST["Хранилища и serving"]
        VM["vLLM :9999<br/>Qwen3.8-27B-NVFP4<br/>MTP · FP8 KV · prefix cache"]
        QD["Qdrant :6333<br/>dnd_rules · ~2k отрывков SRD"]
        MEM["InMemoryToolHandler<br/>состояние сцены (dict)"]
        PG["Postgres :5432<br/>шов персистентности (backend)"]
    end

    UI --> DMS
    DMS -->|"VITE_USE_API=true"| HTTP
    DMS -->|"офлайн"| MOCK
    HTTP -- "JSON" --> ACT
    HLT -. "без зависимостей" .-> CONF
    ACT --> L
    L --> TOOLS
    TOOLS -- "search_rules" --> R
    TOOLS -- "кубики / сущности" --> MEM
    L <-->|"chat/completions · инструменты + результаты"| VM
    R --> BM
    R --> DE
    BM --> FF
    DE --> FF
    FF --> RR
    RR -- "top-8 отрывков" --> L
    MEM -. "подстановка, без смены цикла" .-> PG
```

Действие игрока запускает tool loop GM-агента. Он заземляет нарратив в SRD через
`search_rules` и держит сцену честной инструментами game-state
(`roll_dice`, `spawn_entity`, `update_entity`, `get_entity`, `list_entities`).
Ретривал гибридный — dense-эмбеддинги Qwen3 + BM25, слияние через RRF, топ-15
перерейнжится Qwen3-рейнкером (CPU) до 8 пассивов.

### Компоненты

| Сервис   | Порт | Что это |
|----------|------|---------|
| vLLM     | 9999 | `nvidia/Qwen3.8-27B-NVFP4`, OpenAI-совместимый; MTP speculative decode, FP8 KV, prefix caching |
| Qdrant   | 6333 | Гибридное векторное хранилище, коллекция `dnd_rules` (~2k пассивов SRD v5.1) |
| FastAPI  | 8000 | GM API: `/health`, `/api/v1/action` |
| Postgres | 5432 | *Backend lane* — персистентное состояние сцены / сессий |

## Запуск стека

**vLLM** (отдельно, GPU — не в compose):

```bash
/home/ilya_dev/vllm/.venv/bin/vllm serve nvidia/Qwen3.8-27B-NVFP4 \
  --host 0.0.0.0 --port 9999 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2}' \
  --kv-cache-dtype fp8 --enable-prefix-caching --gpu-memory-utilization 0.95
```

**API + Qdrant + Postgres** — сейчас запускаются из venv этого репозитория:

```bash
.venv/bin/python -m uvicorn src.main:app --host 0.0.0.0 --port 8000
```

`docker-compose.yml` определяет те же три сервиса (плюс volumes) для CI/CD lane.
⚠️ Он **не** задаёт `LLM_BASE_URL` / `LLM_MODEL`, поэтому собранный compose-API
пока не может достать отдельный vLLM-хост — подключите эти две переменные,
прежде чем compose станет drop-in путём запуска.

**RAG-индекс** — строится один раз из корпуса SRD:

```
data/srd/OGL-SRD5/D&D 5E SRD v5.1 Compilation.md  →  src.rag.indexer  →  Qdrant
```

## API

`POST /api/v1/action` — один ход игрока. Разговор **бессостоятельный**
(stateless): клиент владеет `history` (добавляет каждый ход и отправляет обратно),
поэтому персистентность сессий — чистый backend-шов.

```bash
curl -X POST http://localhost:8000/api/v1/action \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "I search the room.", "history": []}'
```

Запрос:

```json
{ "prompt": "str", "history": [{ "role": "user|assistant", "content": "str" }] }
```

Ответ:

```json
{ "narrative": "str" }
```

Любая ошибка агента/апстрима возвращает `502` с `detail` — а не краш.

## Латентность (замерено, RTX 5090)

| Стадия                             | Время |
|------------------------------------|-------|
| Генерация vLLM                     | ~126 tok/s |
| `search_rules` (RAG, CPU rerank)   | ~5.5s / вызов |
| Ход целиком, без RAG               | ~2.5s |
| Ход целиком, с RAG                 | ~5.5–9s |

RAG-путь — это пол латентности: доминирует CPU-рейнк кросс-энкодером. Рычаги,
срезавшие её с ~24s до ~5.5s — `FUSED_TOP_K=15` (перерейнить только топовые
RRF-кандидаты) и `RERANK_MAX_CHARS=900` (скоринг ограниченного префикса,
возврат полного текста) — см. `src/rag/models.py`. GPU-рейнкер — следующий шаг.

## Эвалы и регрессионное тестирование

Два слоя, намеренно разделённые:

**Детерминированный** (CI, ~3s, без LLM/GPU/индекса). `tests/` гоняет loop
агента, диспатч инструментов, history и шов наблюдаемости
`RecordingToolHandler` с мокнутым OpenAI-клиентом и in-memory сценой:

```bash
.venv/bin/python -m pytest
```

**Поведенческий — выбор инструментов** (по требованию, живой стек).
`evals/run_eval.py` собирает *точно такого* агента, что использует API —
реальный vLLM-клиент, реальный RAG-ретривер, реальные инструменты — заворачивает
tool handler в `RecordingToolHandler` и оценивает фиксированный набор сценариев
D&D 5e по **выбору инструментов**: какие инструменты обязан вызвать
корректный DM. Два сценария **многоходовые** (`encounter`, `social_bluff`):
харнесс проигрывает записанную history, чтобы у DM была память сцены между
ходами, и сверяет ожидаемый набор инструментов по каждому ходу. Это
измеримый сигнал; он меняется, когда меняется модель, системный промпт или
описания инструментов.

```bash
.venv/bin/python -m evals.run_eval              # один прогон на сценарий
.venv/bin/python -m evals.run_eval --repeat 3   # стабильнее число
.venv/bin/python -m evals.run_eval --only rule_lookup,attack_roll
.venv/bin/python -m evals.run_eval --verbose    # печатает нарратив DM
```

| Сценарий        | Корректный GM обязан вызвать                          |
|-----------------|-------------------------------------------------------|
| `attack_roll`   | `roll_dice`                                           |
| `rule_lookup`   | `search_rules`                                        |
| `spawn_monster` | `spawn_entity`                                        |
| `apply_damage`  | `update_entity` (seeded goblin)                       |
| `ability_check` | `roll_dice`                                           |
| `scene_survey`  | `list_entities` (seeded scene)                        |
| `multi_attack`  | `roll_dice` ×2 (seeded orc)                           |
| `encounter`     | ход 1 `spawn_entity`+`search_rules`, ход 2 `roll_dice` |
| `social_bluff`  | ход 1 `roll_dice`, ход 2 `search_rules`               |

**Поведенческий — нарративный судья** (по требованию). Так как выбор
инструментов не может оценить *прозу*, вторая модель оценивает поток
игрок↔DM каждого сценария по пяти рубрикам — точность правил, консистентность,
отклик на игрока, качество нарратива, качество языка (1–5, плюс общий балл).
По умолчанию судья — *тот же* эндпоинт, на котором работает DM; укажите другую,
желательно более сильную, модель флагом `--judge-model` (`@@` разделяет base URL
и имя модели). Собственные вызовы `search_rules` DM перечисляются в промпте
судьи как заземляющие доказательства:

```bash
.venv/bin/python -m evals.run_eval --judge
.venv/bin/python -m evals.run_eval --judge --judge-model http://localhost:9998/v1@@other/Model
```

`evals/judge.py` парсит вердикт в `JudgeResult` и печатает среднюю таблицу по
критериям для каждого судьи. `tests/test_judge.py` детерминированно закрепляет
JSON-парсинг (без живого LLM).

**Базовая линия** (`nvidia/Qwen3.8-27B-NVFP4`, `--repeat 3`): **20/27 (74%)**.
`rule_lookup`, `spawn_monster`, `scene_survey` проходят 3/3; `attack_roll`,
`ability_check`, `multi_attack`, `encounter`, `social_bluff` — 2/3; аутляер —
`apply_damage` на 1/3: ДМ часто описывает попадание, не вызывая `update_entity`.
LLM — это переменная, поэтому прогон недетерминирован: как число для сравнения
после изменения используйте общую проходимость (желательно `--repeat 3`). Код
выхода равен 0, если проходность достигает `--min-pass-rate` (по умолчанию 1.0),
так что прогон готов к CI, когда стек поднят.

## Структура проекта

```
src/
  config.py        настройки из env (порты, модели, параметры ретривала)
  main.py          FastAPI-приложение + /api/v1/action
  gm/
    agent.py       GMAgent — tool loop поверх LLM
    tools.py       game-state инструменты + InMemoryToolHandler (состояние сцены)
  rag/
    models.py      эмбеддер, рейнкер, RRF, гибридное скоринг
    chunker.py     чанкование пассивов SRD
    indexer.py     сборка Qdrant-индекса из SRD
    retriever.py   Retriever + спека инструмента search_rules
evals/
  scenarios.py     фиксированный набор сценариев D&D 5e (многоходовые, assert по инструментам)
  judge.py         нарративный судья — второй LLM оценивает поток игрок↔DM
  run_eval.py      регрессионный харнесс живого стека (выбор инструментов + судья)
tests/
  test_main.py     тесты API — /health + /api/v1/action с мокнутым GM-агентом
  test_gm_agent.py loop GM-агента — диспатч инструментов, history, max-rounds, запись
  test_judge.py    детерминированные тесты JSON-парсинга нарративного судьи
frontend/          React + Electron клиент (см. frontend/README.md)
  src/             main.tsx, domain.ts, store.ts, services/ (GM service), ui/
  electron/        main.cjs + preload.cjs — desktop-оболочка
.github/
  workflows/
    ci_cd.yml      линт + тесты + Docker→GHCR образ + симуляция staging
infra/
  qdrant/          локальное хранилище Qdrant (коллекция dnd_rules)
data/srd/          корпус OGL SRD
.env.example       шаблон переменных окружения
```

## Командные направления

Репозиторий — один продукт, который ведут четыре направления. У каждого своя
поверхность и чистый шов к следующему.

| Направление | Что ведёт                                                         | Где живёт                                                        |
|-------------|-------------------------------------------------------------------|------------------------------------------------------------------|
| Ядро ML     | serving vLLM, ретривал/рейнк RAG, tool loop GM-агента              | `src/gm/`, `src/rag/`, `evals/`                                 |
| Backend     | FastAPI-API, хостинг сервисов, шов stateless→persistent            | `src/main.py`, `docker-compose.yml`, `Dockerfile`, `requirements.txt` |
| Фронтенд    | React + Electron клиент для игрока                                | `frontend/`                                                     |
| CI/CD       | контроль качества, конвейер Docker→GHCR, симуляция деплоя          | `.github/workflows/ci_cd.yml`                                   |

### Ядро ML

Мозг. vLLM сервит `nvidia/Qwen3.8-27B-NVFP4` (OpenAI-совместимый, `:9999`);
RAG заземляет его — коллекция `dnd_rules` в Qdrant (~2k пассивов SRD), гибридный
ретривал (dense Qwen3 + BM25, слияние RRF), топ-15 перерейнкивается Qwen3
кросс-энкодером на CPU до 8; tool loop `GMAgent` гоняет шесть игровых
инструментов (`search_rules`, `roll_dice`, `spawn_entity`, `update_entity`,
`get_entity`, `list_entities`). Это направление владеет выбором модели и
кнопками ретривала/рейнка (`src/config.py`). Подробно:
[Запуск стека](#запуск-стека),
[Латентность](#латентность-замерено-rtx-5090),
[Эвалы и регрессионное тестирование](#эвалы-и-регрессионное-тестирование).

### Backend

API и его хостинг. `src/main.py` — FastAPI-приложение (`AgenticDungeon API`,
v0.3.0) с `GET /health` и `POST /api/v1/action` — см. [API](#api). Разговор
**бессостоятельный** (stateless): `history` ведёт клиент; агент строится лениво
на первом вызове action (RAG-модели и vLLM-клиент дороги в создании, а `/health`
должен остаться без зависимостей), с конечным vLLM-таймаутом (180s read / 5s
connect, 2 ретраи), чтобы оборванный апстрим возвращал `502`, а не краш.
Состояние сцены — в `InMemoryToolHandler`; **персистентные сессии + состояние
сцены → Postgres — это открытый шов**, которым владеет это направление.
Инфраструктурный каркас — в `docker-compose.yml` (backend + `postgres:16-alpine`
+ `qdrant`, с healthcheck и именованными volumes), `Dockerfile`
(python:3.11-slim → `uvicorn src.main:app :8000`), `requirements.txt` и
`.env.example`. Compose пока не задаёт `LLM_BASE_URL` / `LLM_MODEL`, так что это
каркас, пока они не укажут на реальный vLLM-хост; backend-образ гоняет RAG на
CPU (см. примечание про CPU torch в `requirements.txt`).

### Фронтенд

Клиент для игрока — чат с GM, roster партии и 3D-d20. React 19 + TypeScript,
Vite 6, Zustand (persist), Three.js + Cannon-es (кубик с физикой), Framer
Motion, React Markdown; работает в браузере или как desktop-приложение на
Electron 33 (electron-builder: Linux AppImage/DEB, Windows NSIS, macOS DMG). С
backend он общается через шов `DungeonMasterService`: `VITE_USE_API=true`
выбирает живой `HttpDungeonMasterService`, который каждый ход постит в
`/api/v1/action` (проксируется Vite на `:8000`) и выводит полученный нарратив
построчно; без этого флага оффлайн-`MockDungeonMasterService` гоняет UI вообще
без backend. Из `frontend/`: `npm install`, `npm run dev` (браузер),
`npm run electron:dev` / `electron:build` (desktop), `npm run build`,
`npm run lint`. Подробности — в `frontend/README.md` (+ `README.ru.md`).

### CI/CD

`.github/workflows/ci_cd.yml`, запускается на push в `main` и
`feature/rag-gm-agent` и на PR в `main`. Три задачи, по порядку:
1. **`lint-and-test`** — `ruff check src tests` + `python -m pytest`, Python 3.11
   на `ubuntu-latest`.
2. **`build-image`** — собирает `Dockerfile` → `ghcr.io/<repo>`; теги (branch,
   PR, SHA и `latest` на ветке по умолчанию); при push пушит, на PR — только
   сборка.
3. **`deploy-simulation`** — симуляция staging-деплоя только для `main`
   (пока echo-заглушка, не реальный деплой).

Именно детерминированный слой тестов держит зелёным без GPU и живого LLM —
см. [Эвалы и регрессионное тестирование](#эвалы-и-регрессионное-тестирование).
