# Player backend (@goodisboobis lane)

Слой **поверх core ML**. Ядро (`src/`) отвечает за vLLM, RAG, tool loop и
инструменты; здесь живёт всё остальное: состояние игрока, промпты и плагины.

Подробный разбор работы и состава — в [REPORT.md](REPORT.md).

```
Frontend → backend/app.py (:8001) → GameBackend → core GMAgent (:9999 vLLM, :6333 Qdrant)
                                      ↑
                         SQLite сессии / сцена / промпт-профили / плагины
```

Core ML **не изменяется**: backend импортирует `GMAgent`, `CompositeToolHandler`,
`InMemoryToolHandler`, `RecordingToolHandler` через те же контракты `ToolHandler`.

## Запуск

Из корня репозитория (там же, где `src/`):

```bash
BACKEND_DB_PATH=data/backend/sessions.sqlite3 \
python -m uvicorn backend.app:app --host 0.0.0.0 --port 8001
```

Core API из `src.main` продолжает работать на `:8000` и остаётся stateless —
это отдельный сервис. Переменные окружения backend'а:

| Переменная             | По умолчанию                      | Что делает |
|------------------------|-----------------------------------|------------|
| `BACKEND_DB_PATH`      | `data/backend/sessions.sqlite3`   | Файл SQLite (папка `data/` в `.gitignore`) |
| `BACKEND_PROMPTS_DIR`  | —                                 | Папка с JSON-профилями промптов |
| `BACKEND_STYLE_SUFFIX` | `""`                              | Включает плагин `prompt_suffix` с этим текстом |
| `BACKEND_CORS_ORIGINS` | `*`                               | Origins для фронтенда, через запятую |

LLM/Qdrant-настройки берутся из `src.config` (общие `LLM_BASE_URL`, `LLM_MODEL`,
`QDRANT_URL`). Модели RAG и OpenAI-клиент создаются лениво, при первом ходе —
`/health` и справочные эндпоинты не требуют GPU.

## API

| Метод | Путь | Назначение |
|-------|------|------------|
| `GET`  | `/health` | Проверка сервиса |
| `POST` | `/api/v1/sessions` | Новая сессия, `{"prompt_profile": "default"}` |
| `GET`  | `/api/v1/sessions` | Список сессий |
| `GET`  | `/api/v1/sessions/{id}` | Сессия: `history`, `entities`, `events` |
| `DELETE` | `/api/v1/sessions/{id}` | Удалить сессию |
| `POST` | `/api/v1/sessions/{id}/actions` | Ход игрока: `{"prompt": "..."}` |
| `GET`  | `/api/v1/prompts` | Список промпт-профилей |
| `GET`  | `/api/v1/prompts/{name}` | Профиль с собранным `system_prompt` |
| `GET`  | `/api/v1/plugins` | Плагины и их состояние |
| `POST` | `/api/v1/plugins/{name}/toggle?enabled=true` | Включить/выключить плагин |

Пример:

```bash
curl -s localhost:8001/api/v1/sessions -H 'Content-Type: application/json' \
  -d '{"prompt_profile":"strict_rules"}'
# {"session_id":"...","prompt_profile":"strict_rules",...}

curl -s localhost:8001/api/v1/sessions/<id>/actions \
  -H 'Content-Type: application/json' -d '{"prompt":"I attack the goblin."}'
# {"session_id":"...","narrative":"...","tool_calls":[...],"metadata":{"narrative_words":42,...}}
```

Ответ хода содержит `tool_calls` (что реально вызвала модель) и `metadata`
плагинов — удобный сигнал для промпт-инжиниринга. Ошибки агента/апстрима → `502`,
неизвестная сессия → `404`, неизвестный профиль → `400`.

## Промпт-инжиниринг

Встроенные профили:

- `default` — persona из `src.gm.agent.DEFAULT_SYSTEM_PROMPT`;
- `strict_rules` — жёстче требует `search_rules` перед трактовкой правил;
- `storyteller` — короткая живая подача и голоса NPC.

Новый профиль — JSON в `BACKEND_PROMPTS_DIR`, без правок кода:

```json
{
  "name": "noir",
  "version": "2026-11-29",
  "description": "Mysterious noir tone",
  "extends": "default",
  "suffix": "Narrate like a hardboiled detective."
}
```

`extends` можно цепочкой; `system_prompt` (полный текст) вместо `extends`
заменяет базу. Совпадение имени с встроенным профилем переопределяет его.
Сессия хранит имя профиля, поэтому смену промпта можно проверять, не ломая
историю: создайте новую сессию с другим профилем.

## Плагины

`backend/plugins.py`: базовый `Plugin` с хуками `before_action(ctx)`,
`on_tool_call(ctx, name, args, result)`, `after_action(ctx, narrative)`.
`ctx.system_prompt`, `ctx.user_turn` и `ctx.metadata` можно менять —
изменения попадут в вызов агента и в ответ API. Плагин, который упал, не
срывает ход: ошибка пишется в `ctx.metadata["plugin_errors"]`.

В комплекте: `tool_call_log`, `narrative_stats`, `prompt_suffix` (по умолчанию
выключен, включается `BACKEND_STYLE_SUFFIX`). Свой плагин — подкласс `Plugin`,
регистрация через `PluginManager.register()` в `backend/app.py:get_service()`
или через `default_plugin_manager()`.

## Швы и ограничения

- `SessionStore` — протокол; текущая реализация SQLite. Под Postgres достаточно
  нового адаптера с теми же методами (`backend/storage.py`), API и агент не меняются.
- Состояние сцены читается/пишется одним ходом; параллельные ходы **одной**
  сессии пока не изолированы транзакцией.
- Плагины и профили задаются кодом/файлами на сервере; эндпоинт `toggle` меняет
  только флаг `enabled` на время жизни процесса.
- История сессии — пары `user`/`assistant`; tool-сообщения core-агента не
  сохраняются, но все вызовы инструментов пишутся в `events`.

## Тесты

Детерминированные, без LLM/GPU/сети:

```bash
python -m pytest backend/tests
```
