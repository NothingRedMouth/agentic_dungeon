from __future__ import annotations

import json

import pytest

from backend.prompts import PromptRegistry


def test_builtin_profiles_extend_the_core_persona():
    registry = PromptRegistry(core_default="CORE PROMPT")

    assert registry.resolve("default") == "CORE PROMPT"
    assert registry.resolve("strict_rules").startswith("CORE PROMPT\n\nRules discipline")
    assert registry.resolve("storyteller").startswith("CORE PROMPT\n\nStyle:")


def test_custom_profile_from_json(tmp_path):
    (tmp_path / "spooky.json").write_text(
        json.dumps(
            {
                "name": "spooky",
                "version": "2026-11-29",
                "description": "Experimental tone",
                "extends": "default",
                "suffix": "Speak softly.",
            }
        ),
        encoding="utf-8",
    )
    registry = PromptRegistry(str(tmp_path), core_default="CORE PROMPT")

    assert registry.resolve("spooky") == "CORE PROMPT\n\nSpeak softly."
    assert [p.name for p in registry.list()] == ["default", "strict_rules", "storyteller", "spooky"]


def test_custom_profile_can_override_builtin(tmp_path):
    (tmp_path / "default.json").write_text(
        json.dumps({"name": "default", "system_prompt": "MY OWN DM"}), encoding="utf-8"
    )
    registry = PromptRegistry(str(tmp_path), core_default="CORE PROMPT")

    assert registry.resolve("default") == "MY OWN DM"


def test_cyclic_profiles_are_rejected(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps({"name": "a", "extends": "b"}), encoding="utf-8")
    (tmp_path / "b.json").write_text(json.dumps({"name": "b", "extends": "a"}), encoding="utf-8")
    registry = PromptRegistry(str(tmp_path), core_default="CORE PROMPT")

    with pytest.raises(ValueError, match="cyclic prompt profile"):
        registry.resolve("a")


def test_invalid_json_file_is_skipped(tmp_path):
    (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")
    registry = PromptRegistry(str(tmp_path), core_default="CORE PROMPT")

    assert registry.resolve("default") == "CORE PROMPT"
