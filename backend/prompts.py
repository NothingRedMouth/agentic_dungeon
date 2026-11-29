"""Versioned prompt profiles — the prompt-engineering surface above core ML.

Built-ins extend the core DM persona; custom profiles are plain JSON files in
``BACKEND_PROMPTS_DIR``, so prompt experiments do not require code changes or
edits to ``src.gm.agent``.

Custom profile format (``my_style.json``)::

    {
      "name": "my_style",
      "version": "2026-11-29",
      "description": "Experimental tone",
      "extends": "default",
      "suffix": "Speak like a weary tavern keeper."
    }

Use ``system_prompt`` instead of ``extends``/``suffix`` to replace the whole
persona. Reusing an existing name overrides the built-in profile.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PromptProfile:
    name: str
    description: str = ""
    version: str = "1"
    # None means "use the core ML persona" (DEFAULT_SYSTEM_PROMPT).
    system_prompt: str | None = None
    extends: str | None = None
    suffix: str = ""

    def as_dict(self, *, resolved: str | None = None) -> dict[str, Any]:
        data: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "version": self.version,
            "extends": self.extends,
            "suffix": self.suffix,
        }
        if resolved is not None:
            data["system_prompt"] = resolved
        return data


BUILTIN_PROFILES: tuple[PromptProfile, ...] = (
    PromptProfile(
        name="default",
        description="The core ML Dungeon Master persona (src.gm.agent).",
        version="core",
    ),
    PromptProfile(
        name="strict_rules",
        description="Extra SRD grounding before resolving any rules question.",
        version="1",
        extends="default",
        suffix=(
            "Rules discipline: when a rule, spell, item, ability or creature matters, call search_rules "
            "first and quote the relevant numbers in your narration. If two passages conflict, prefer the "
            "more specific one and say so. Never improvise a rule you have not looked up."
        ),
    ),
    PromptProfile(
        name="storyteller",
        description="Vivid, shorter narration with distinct NPC voices.",
        version="1",
        extends="default",
        suffix=(
            "Style: keep turns to a few vivid sentences, give each NPC a distinct voice, and end on a "
            "concrete choice for the player. Favour sensory detail over rule recitation, but still use "
            "the tools whenever the rules or scene state are involved."
        ),
    ),
)


def _core_default_prompt() -> str:
    """Imported lazily: the core agent module pulls in the RAG stack."""
    from src.gm.agent import DEFAULT_SYSTEM_PROMPT

    return DEFAULT_SYSTEM_PROMPT


class PromptRegistry:
    """Resolve profile names to full system prompts, with inheritance."""

    def __init__(self, profiles_dir: str | None = None, *, core_default: str | None = None) -> None:
        self._profiles: dict[str, PromptProfile] = {p.name: p for p in BUILTIN_PROFILES}
        self._core_default = core_default
        if profiles_dir:
            self.load_dir(profiles_dir)

    def load_dir(self, directory: str | Path) -> None:
        path = Path(directory)
        if not path.is_dir():
            logger.warning("prompt profiles directory does not exist: %s", path)
            return
        for file in sorted(path.glob("*.json")):
            try:
                profile = PromptProfile(**json.loads(file.read_text(encoding="utf-8")))
            except (OSError, ValueError, TypeError) as exc:
                logger.warning("skipping invalid prompt profile %s: %s", file, exc)
                continue
            if profile.system_prompt is None and profile.extends is None:
                logger.warning("skipping %s: needs system_prompt or extends", file)
                continue
            self._profiles[profile.name] = profile
            logger.info("loaded prompt profile %s from %s", profile.name, file)

    def get(self, name: str) -> PromptProfile:
        try:
            return self._profiles[name]
        except KeyError:
            raise KeyError(f"unknown prompt profile: {name!r}") from None

    def list(self) -> list[PromptProfile]:
        return list(self._profiles.values())

    def resolve(self, name: str, _seen: frozenset[str] = frozenset()) -> str:
        """Return the complete system prompt, following ``extends`` chains."""
        profile = self.get(name)
        if name in _seen:
            raise ValueError(f"cyclic prompt profile chain at {name!r}")

        if profile.system_prompt is not None:
            base = profile.system_prompt
        elif profile.extends is not None:
            base = self.resolve(profile.extends, _seen | {name})
        else:
            # Built-in "default": defer to the ML core persona.
            base = self._core_default if self._core_default is not None else _core_default_prompt()

        if profile.suffix:
            return f"{base}\n\n{profile.suffix}".strip()
        return base
