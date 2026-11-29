# Отчёт: player backend (`backend/`)

Документ описывает бэкенд-слой, добавленный поверх core ML этого репозитория.
Дата: 2026-11-29. Версия слоя: `0.1.0`.

## 1. Назначение и границы

Core ML (`src/`) отвечает за модель, RAG и tool loop: vLLM `Qwen3.8-27B-NVFP4`,
гибридный ретривал по SRD, `GMAgent` и контракт `ToolHandler`. Он остался без
изменений (кроме двух ссылок в корневых README).

`backend/` — всё, что находится **поверх** ядра и нужно игровому клиенту:

- персистентные сессии и состояние сцены вместо stateless-подхода, где `history`
  хранит клиент;
- управляемые промпт-профили (промпт-инжиниринг без правки ядра);
- плагины-хуки вокруг хода GM;
- собственный HTTP API и наблюдаемость (`tool_calls`, `events`, metadata).

Отдельный сервис на `:8001` сосуществует с core API `:8000`; это не замена, а
дополнительная точка входа с сохранением состояния.

## 2. Архитектура

```mermaid
flowchart LR
    F["Frontend"] --> A["backend/app.py :8001"]
    A --> S["GameBackend (service.py)"]
    S --> P["PromptRegistry"]
    S --> PL["PluginManager"]
    S --> DB[("SQLiteSessionStore<br/>data/backend/sessions.sqlite3")]
    S --> R["RecordingToolHandler"]
    R --> C["CompositeToolHandler (core)"]
    C -- "search_rules" --> Q["RAG / Qdrant :6333"]
    C --> ST["SessionToolHandler → InMemoryToolHandler (core)"]
    C --> LLM["GMAgent → vLLM :9999"]
```

Ключевые решения:

- **Агент создаётся на каждый ход** (`build_core_agent`) с текущим system prompt
  и хендлером сессии. Это позволяет менять промпт-профиль сессии без перезапуска
  процесса и без глобального общего агента.
- **Тяжёлые зависимости ленивые.** Импорт `src.gm.agent` тянет RAG-стек
  (torch / sentence-transformers / qdrant-client), поэтому `backend.service`
  импортирует ядро только внутри фабрики. RAG-хендлер (`_rules_handler`) и
  OpenAI-клиент кешируются на процесс; `/health` и справочные ручки не требуют
  GPU, Qdrant или сети.
- **Хендлеры слоятся**: `CompositeToolHandler` ядра маршрутизирует `search_rules`
  в RAG, остальные инструменты — в `SessionToolHandler`. Снаружи всё обёрнуто в
  `RecordingToolHandler`, поэтому в ответ попадают **все** вызовы инструментов,
  включая поиск по правилам.

## 3. Жизненный цикл одного хода

`POST /api/v1/sessions/{id}/actions` с `{"prompt": "..."}`:

1. `app.game_action` достаёт `GameBackend` через `Depends(get_service)`; сервис
   создаётся один раз (SQLite, реестр промптов, менеджер плагинов).
2. `GameBackend.act` читает `SessionRecord` и историю сообщений из хранилища.
   Нет сессии → `SessionNotFound` → HTTP 404.
3. `PromptRegistry.resolve(profile)` собирает полный system prompt: база ядра
   `DEFAULT_SYSTEM_PROMPT` → цепочка `extends` → `suffix`. Битый профиль →
   `AgentFailed` → 502.
4. Вызываются хуки `before_action` плагинов: они могут изменить
   `ctx.system_prompt`, `ctx.user_turn`, добавить `ctx.metadata`.
5. Строится цепочка хендлеров: `SessionToolHandler` → `PluginAwareToolHandler`
   (хук `on_tool_call`) → `RecordingToolHandler`. Затем фабрика создаёт
   `GMAgent` с этим хендлером и запускает `agent.act(user_turn, history)`.
6. Core-агент крутит стандартный tool loop OpenAI до текстового ответа. Каждый
   вызов инструмента валидируется моделями аргументов из `src.gm.tools`,
   состояние сцены читается из БД и сохраняется обратно (кроме `roll_dice`,
   который ничего не меняет).
7. Плагины `after_action` пост-обрабатывают нарратив и кладут метрики в
   `ctx.metadata`.
8. В БД пишутся пары `user`/`assistant`, события `kind="tool_call"` и
   обновляется `updated_at`. Клиенту возвращается `ActionResult.as_dict()`.
9. Любое исключение агента/апстрима на шаге 5 оборачивается в `AgentFailed`
   и превращается в HTTP 502 с `detail`, а не в падение процесса.

## 4. Состав файлов

| Файл | Роль |
|------|------|
| `backend/__init__.py` | Версия пакета, краткое описание слоя |
| `backend/config.py` | `BackendSettings.from_env()`: путь БД, папка промптов, CORS, style suffix |
| `backend/storage.py` | Протокол `SessionStore`, `SQLiteSessionStore`, `SessionRecord` |
| `backend/prompts.py` | `PromptProfile`, встроенные профили, `PromptRegistry` с разрешением `extends` |
| `backend/plugins.py` | `ActionContext`, базовый `Plugin`, `PluginManager`, 3 встроенных плагина |
| `backend/service.py` | `GameBackend`, хендлеры сессии/плагинов, фабрика core-агента, типы ошибок |
| `backend/app.py` | FastAPI-приложение, Pydantic-схемы запросов, DI-функция `get_service` |
| `backend/README.md` | Краткая инструкция: запуск, API, промпты, плагины |
| `backend/REPORT.md` | Этот отчёт |
| `backend/tests/` | 17 детерминированных тестов и фикстуры с фейковым агентом |

## 5. Модель данных (SQLite)

| Таблица | Поля | Комментарий |
|---------|------|-------------|
| `sessions` | `id`, `prompt_profile`, `created_at`, `updated_at` | `id` — `uuid4().hex`; профиль хранится на сессию |
| `messages` | `id`, `session_id`, `role`, `content`, `extra` (JSON), `created_at` | ролевая история `user`/`assistant` |
| `entities` | `session_id`, `entity_id`, `data` (JSON) | состояние сцены: HP/AC/status; PK `(session_id, entity_id)` |
| `events` | `id`, `session_id`, `kind`, `payload` (JSON), `created_at` | наблюдаемость; сейчас `kind="tool_call"` |

Внешние ключи с `ON DELETE CASCADE`: удаление сессии чистит всё остальное.
Временные метки — UTC ISO-8601. Файл БД по умолчанию `data/backend/sessions.sqlite3`
(папка `data/` уже в `.gitignore`).

Пример сохранённого события:

```json
{
  "kind": "tool_call",
  "name": "spawn_entity",
  "args": {"name": "goblin", "kind": "monster", "hp": 7, "ac": 15},
  "result": {"id": "e1", "name": "goblin", "kind": "monster", "hp": 7, "max_hp": 7, "ac": 15},
  "created_at": "2026-11-29T18:00:00+00:00"
}
```

## 6. HTTP API

| Метод | Путь | Успех | Ошибки |
|-------|------|-------|--------|
| GET | `/health` | 200 `{"status","service","version"}` | — |
| POST | `/api/v1/sessions` | 201 `{"session_id","prompt_profile","created_at","updated_at"}` | 400 — неизвестный профиль |
| GET | `/api/v1/sessions` | 200 — список сессий | — |
| GET | `/api/v1/sessions/{id}` | 200 `session`, `history`, `entities`, `events` | 404 |
| DELETE | `/api/v1/sessions/{id}` | 204 (пустое тело) | 404 |
| POST | `/api/v1/sessions/{id}/actions` | 200 `ActionResult` | 404 — нет сессии; 502 — агент/апстрим |
| GET | `/api/v1/prompts` | 200 — имя, версия, описание профилей | — |
| GET | `/api/v1/prompts/{name}` | 200 — профиль + собранный `system_prompt` | 404 / 500 (цикл) |
| GET | `/api/v1/plugins` | 200 `{"name","enabled"}` | — |
| POST | `/api/v1/plugins/{name}/toggle?enabled=true` | 200 — новое состояние | 404 |

Пример полного цикла:

```bash
curl -s localhost:8001/api/v1/sessions -H 'Content-Type: application/json' \
  -d '{"prompt_profile":"strict_rules"}'
# {"session_id":"9f…","prompt_profile":"strict_rules","created_at":"…","updated_at":"…"}

curl -s localhost:8001/api/v1/sessions/9f…/actions \
  -H 'Content-Type: application/json' -d '{"prompt":"I attack the goblin."}'
# {
#   "session_id": "9f…",
#   "narrative": "…",
#   "tool_calls": [{"name":"roll_dice","args":{...},"result":{...}}],
#   "metadata": {"tool_calls":[...], "narrative_chars":..., "narrative_words":...}
# }
```

## 7. Промпт-профили

Встроенные:

- `default` — persona из `src.gm.agent.DEFAULT_SYSTEM_PROMPT`;
- `strict_rules` — добавляет требование вызывать `search_rules` и цитировать
  числа из SRD;
- `storyteller` — короткая образная подача, голоса NPC, выбор в конце хода.

Разрешение имени: `system_prompt` профиля, иначе рекурсивный `extends`, иначе
(для встроенного `default`) ленивый импорт personas из ядра; поверх результата
добавляется `suffix`. Циклические цепочки и неизвестные имена тоже дают `ValueError`/`KeyError`.

Свои профили — файлы `*.json` в `BACKEND_PROMPTS_DIR`:

```json
{
  "name": "noir",
  "version": "2026-11-29",
  "description": "Mysterious tone",
  "extends": "default",
  "suffix": "Narrate like a hardboiled detective."
}
```

Полная замена базы — поле `system_prompt` вместо `extends`. Имя, совпадающее со
встроенным, переопределяет его. Битые/невалидные файлы пропускаются с warning'ом.
Смена профиля делается созданием новой сессии: старые сессии продолжают
использовать своё зафиксированное имя профиля.

## 8. Плагины

`ActionContext` несёт `session_id`, `user_turn`, `profile_name`,
`system_prompt`, `history` и произвольный `metadata`. Хуки базового `Plugin`:

| Хук | Когда | Что может |
|-----|-------|-----------|
| `before_action(ctx)` | до вызова агента | изменить промпт/ход игрока, добавить metadata |
| `on_tool_call(ctx, name, args, result)` | после каждого инструмента | логировать/считать вызовы |
| `after_action(ctx, narrative)` | после ответа модели | изменить текст ответа, добавить метрики |

Встроенные плагины:

- `tool_call_log` — кладёт все вызовы в `metadata["tool_calls"]`;
- `narrative_stats` — `metadata["narrative_chars"]`, `metadata["narrative_words"]`;
- `prompt_suffix` — дописывает `BACKEND_STYLE_SUFFIX` к system prompt; по
  умолчанию отключён, включается через env или `toggle`.

Исключение плагина ловится `PluginManager`, пишется в лог и в
`metadata["plugin_errors"]`; остальные плагины и сам ход продолжаются.
Свой плагин: подкласс `Plugin` + `PluginManager.register()` (в
`get_service()` или через `default_plugin_manager()`).

## 9. Конфигурация

| Переменная | По умолчанию | Назначение |
|------------|--------------|------------|
| `BACKEND_DB_PATH` | `data/backend/sessions.sqlite3` | Файл SQLite |
| `BACKEND_PROMPTS_DIR` | — | Папка кастомных JSON-профилей |
| `BACKEND_STYLE_SUFFIX` | `""` | Текст для `prompt_suffix` |
| `BACKEND_CORS_ORIGINS` | `*` | Разрешённые origins для фронтенда |

Модель/инфраструктура берутся из общего `src.config`: `LLM_BASE_URL`,
`LLM_API_KEY`, `LLM_MODEL`, `QDRANT_URL`, `QDRANT_COLLECTION`, knobs ретривала.

## 10. Тестирование и проверка

```bash
python -m pytest backend/tests     # 17 passed
ruff check backend                 # All checks passed!
```

Тесты не требуют LLM, GPU, Qdrant или сети: `RecordingFactory` подменяет
фабрику агента фейковым объектом с тем же интерфейсом `act()`, а хранилище
создаётся во временной папке `tmp_path`. Покрываются:

- сохранение истории, сцены и событий; персистентность между ходами;
- `roll_dice` не перезаписывает сцену;
- ошибки сессии/профиля/агента;
- разрешение профилей, кастомные JSON, переопределение built-in, циклы;
- хуки плагинов, отключение, изоляция ошибок;
- полный HTTP-цикл, 404/400/502, удаление сессии, toggle плагина.

Проверка в текущем окружении: тесты зелёные, `ruff` чистый, все маршруты
регистрируются (включая `/docs` и `/openapi.json`).

## 11. Ограничения и следующие шаги

1. **Postgres.** `SessionStore` — уже готовый шов; нужна транзакционная
   реализация вместо SQLite и миграции.
2. **Параллельные ходы одной сессии.** read-modify-write сцены пока не
   изолирован; concurrency-safe адаптер должен заблокировать строку сессии.
3. **Аутентификация/владелец сессии.** Сейчас `session_id` — просто UUID,
   доступен любому клиенту, который его знает.
4. **История tool-сообщений.** В `messages` хранятся только пары
   `user`/`assistant`; вызовы инструментов доступны в `events`. Для полного
   воспроизведения multimodal/tool history понадобится сохранять и их.
5. **Конфигурация плагинов во время исполнения.** `toggle` меняет только флаг
   `enabled`; параметры (например, `suffix`) задаются кодом/env при старте.
6. **Зависимость openai в репозитории.** `requirements.txt` фиксирует
   `openai==3.60.0`, а ядро использует v1-API (`openai.OpenAI`). Для реального
   запуска нужно обновить пакет до `openai>=1.x` — это общая проблема стека, а не
   слоя `backend/`.

## 12. Итог

Получился рабочий начальный бэкенд для роли «промпт-инжиниринг, плагины и
логика поверх core ML»: из коробки есть сессии, состояние сцены, версионируемые
промпты, плагины и наблюдаемость вызовов инструментов. Ядро ML не изменено,
все расширения используют существующие контракты `ToolHandler` и `GMAgent`.
