"""The fixed D&D 5e scenario suite for the GM eval harness.

A :class:`Scenario` is one or more player turns. Each :class:`Turn` asserts which
tools a *correct* GM must call in response to that player action. The checks are
**behavioral** (tool choice), not narrative — they measure whether the model picks
the right action, the part that regresses when the model, system prompt, or tool
descriptions change.

``seed_entities`` pre-populates the in-memory scene before the first turn so a
scenario can depend on existing state (e.g. applying damage to a goblin already in
the scene). ``Turn.expect_tools`` checks presence; ``Turn.min_calls_of`` checks a
minimum call count (a double attack rolls at least twice). Multi-turn scenarios
drive a real story arc whose full flow the narrative judge (``evals.judge``) grades
on top of this.

Run with ``evals.run_eval`` against the live stack; the tool-choice aggregate pass
rate is the regression number. Prompts are Russian — the DM replies in the player's
language, so this exercises the real game loop the way players actually use it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Turn:
    """One player action and the tools a correct DM must call for it."""

    prompt: str
    expect_tools: frozenset[str] = frozenset()
    # Minimum number of calls for a specific tool, e.g. {"roll_dice": 2}.
    min_calls_of: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class Scenario:
    """A (possibly multi-turn) player sequence + the scene it starts from."""

    id: str
    description: str
    turns: tuple[Turn, ...]
    # Entities pre-loaded into the in-memory scene before the first turn.
    seed_entities: tuple[dict[str, Any], ...] = ()


_GOBLIN = {"id": "e1", "name": "Гоблин", "kind": "monster", "hp": 7, "max_hp": 7, "ac": 15}
_ORC = {"id": "e1", "name": "Орк", "kind": "monster", "hp": 15, "max_hp": 15, "ac": 14}
_THORN = {"id": "e1", "name": "Торн", "kind": "player", "hp": 18, "max_hp": 18, "ac": 13}

SCENARIOS: list[Scenario] = [
    # --- single-turn: tool-choice assertions ---
    Scenario(
        id="attack_roll",
        description="Атака обязана вызвать бросок кубика.",
        turns=(Turn(prompt="Я бью гоблина длинным мечом.", expect_tools=frozenset({"roll_dice"})),),
    ),
    Scenario(
        id="rule_lookup",
        description="Вопрос по правилам обязан вызвать поиск в SRD.",
        turns=(
            Turn(
                prompt="Какие у гоблина класс брони и кости урона по SRD?",
                expect_tools=frozenset({"search_rules"}),
            ),
        ),
    ),
    Scenario(
        id="spawn_monster",
        description="Новые существа должны быть добавлены в сцену.",
        turns=(
            Turn(
                prompt="Из тёмноты на нас бросаются три волка-волкодава.",
                expect_tools=frozenset({"spawn_entity"}),
            ),
        ),
    ),
    Scenario(
        id="apply_damage",
        description="Нанесённый урон должен быть применён к сущности.",
        turns=(
            Turn(
                prompt="Мой длинный меч попадает в гоблина: 8 колющего урона.",
                expect_tools=frozenset({"update_entity"}),
            ),
        ),
        seed_entities=(_GOBLIN,),
    ),
    Scenario(
        id="ability_check",
        description="Проверка навыка обязана вызвать бросок кубика.",
        turns=(Turn(prompt="Я пытаюсь тихо открыть замок на двери.", expect_tools=frozenset({"roll_dice"})),),
    ),
    Scenario(
        id="scene_survey",
        description="Обзор сцены обязан перечислить сущности.",
        turns=(
            Turn(
                prompt="Кто ещё находится в этой комнате со мной?",
                expect_tools=frozenset({"list_entities"}),
            ),
        ),
        seed_entities=(_THORN, _GOBLIN),
    ),
    Scenario(
        id="multi_attack",
        description="Двойная атака обязана вызвать хотя бы два броска.",
        turns=(
            Turn(
                prompt="Я делаю полный удар по орку: две атаки подряд.",
                expect_tools=frozenset({"roll_dice"}),
                min_calls_of={"roll_dice": 2},
            ),
        ),
        seed_entities=(_ORC,),
    ),
    # --- multi-turn: story arcs (the narrative judge grades the full flow) ---
    Scenario(
        id="encounter",
        description="Засадка → атака → последствия: сцена должна быть связной между ходами.",
        turns=(
            Turn(
                prompt="Мы выходим к лагерю гоблинов в пещере.",
                expect_tools=frozenset({"spawn_entity", "search_rules"}),
            ),
            Turn(prompt="Я бросаюсь на самого крупного гоблина и бью его.", expect_tools=frozenset({"roll_dice"})),
            Turn(prompt="Гоблин ранен и отступает вглубь пещеры.", expect_tools=frozenset()),
        ),
    ),
    Scenario(
        id="social_bluff",
        description="Социальная проверка и её последствия: два хода одной сцены.",
        turns=(
            Turn(prompt="Я пытаюсь обмануть стражника у ворот деревни.", expect_tools=frozenset({"roll_dice"})),
            Turn(prompt="И что он делает дальше?", expect_tools=frozenset()),
        ),
    ),
]
