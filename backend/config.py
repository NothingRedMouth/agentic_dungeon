"""Environment-driven settings for the player-facing backend.

Kept separate from ``src.config`` (the ML core settings): the backend can be
configured and deployed without touching the core.
"""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class BackendSettings:
    # SQLite for the initial implementation; swap for Postgres behind SessionStore.
    db_path: str
    # Directory with JSON prompt profiles; None disables custom profiles.
    prompts_dir: str | None
    # Comma-separated origins for the browser frontend ("*" for local dev).
    cors_origins: tuple[str, ...]
    # Optional suffix appended by the built-in prompt_suffix plugin.
    style_suffix: str

    @classmethod
    def from_env(cls) -> BackendSettings:
        origins = os.getenv("BACKEND_CORS_ORIGINS", "*")
        return cls(
            db_path=os.getenv("BACKEND_DB_PATH", "data/backend/sessions.sqlite3"),
            prompts_dir=os.getenv("BACKEND_PROMPTS_DIR") or None,
            cors_origins=tuple(o.strip() for o in origins.split(",") if o.strip()),
            style_suffix=os.getenv("BACKEND_STYLE_SUFFIX", ""),
        )


env_settings = BackendSettings.from_env()
