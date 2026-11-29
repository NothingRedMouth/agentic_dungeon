# Agentic Dungeon

[English](README.md) | [Русский](README.ru.md)

ИИ-мастер (GM) для D&D 5e — и не только. LLM-DM, «заземлённый» в System
Reference Document через RAG, который сам вызывает инструменты: сверяется с
правилами, бросает кубики и держит в точности сущности сцены (HP/AC/статусы).
Ядро ML-стека — serving модели + RAG + GM-агент + API — живёт здесь; фронтенд и
персистентное хранение сессий подключаются по швам, описанным ниже.

## Архитектура

```mermaid
flowchart LR
    P["Действие игрока (JSON)"] --> API["FastAPI :8000"]
    API --> GM["GM-агент — tool loop"]
    GM -- "search_rules" --> RAG["RAG-ретривер"]
    GM -- "dice / entities" --> STATE["Состояние сцены<br/>in-memory → Postgres"]
    GM -- "chat/completions" --> VLLM["vLLM<br/>Qwen3.8-27B-NVFP4 :9999"]
    RAG -- "dense + BM25 → RRF" --> QD["Qdrant :6333<br/>~2k пассивов SRD"]
    RAG -- "top-15 → rerank → top-8" --> QD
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
  config.py      настройки из env (порты, модели, параметры ретривала)
  main.py        FastAPI-приложение + /api/v1/action
  gm/
    agent.py     GMAgent — tool loop поверх LLM
    tools.py     game-state инструменты + InMemoryToolHandler (состояние сцены)
  rag/
    models.py    эмбеддер, рейнкер, RRF, гибридное скоринг
    indexer.py   сборка Qdrant-индекса из SRD
    retriever.py Retriever + спека инструмента search_rules
evals/
  scenarios.py   фиксированный набор сценариев D&D 5e (многоходовые, assert по инструментам)
  judge.py       нарративный судья — второй LLM оценивает поток игрок↔DM
  run_eval.py    регрессионный харнесс живого стека (выбор инструментов + судья)
tests/
  test_judge.py  детерминированные тесты JSON-парсинга нарративного судьи
data/srd/        корпус OGL SRD
```

## Швы для команды

- **Бессоостоятельность → персистентность.** `history` ведёт клиент;
  персистентные сессии + состояние сцены уходят в Postgres за
  `InMemoryToolHandler`.
- **CI/CD.** GitHub Actions запускает Ruff, тесты и сборку Docker для `main` и
  `feature/rag-gm-agent` (а также PR в `main`). При push образы публикуются в
  GHCR с тегами; симуляция staging-деплоя остаётся только для `main`. Также
  доступны Compose и Dockerfile. Добавьте `LLM_BASE_URL` / `LLM_MODEL` в
  backend-сервис, чтобы он доставал vLLM. Backend-образ гоняет RAG на CPU —
  установите CPU torch в Dockerfile ради более лёгкой сборки
  (см. примечание в `requirements.txt`).
- **Фронтенд.** Общается с `:8000`; владеет разговорным циклом (собирает
  `history`).
- **Ядро ML.** Выбор модели vLLM + ретривал/рейнк RAG — этот репозиторий.
