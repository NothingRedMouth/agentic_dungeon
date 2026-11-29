"""The fixed D&D 5e scenario suite for the GM eval harness.

Each :class:`Scenario` drives one player turn and asserts which tools a *correct*
GM must call. The checks are **behavioral** (tool choice), not narrative: they
measure whether the model picks the right action, which is the part that regresses
when the model, system prompt, or tool descriptions change.

``seed_entities`` pre-populates the in-memory scene so a scenario can depend on
existing state (e.g. applying damage to a goblin that is already in the scene).
``expect_tools`` checks presence; ``min_calls_of`` checks a minimum count for a
specific tool (a double attack rolls at least twice).

Run the suite with ``evals.run_eval`` against the live stack; the aggregate pass
rate is the regression number.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Scenario:
    id: str
    prompt: str
    expect_tools: frozenset[str]
    description: str = ""
    # Minimum number of calls for a specific tool, e.g. {"roll_dice": 2}.
    min_calls_of: dict[str, int] = field(default_factory=dict)
    # Entities pre-loaded into the in-memory scene before the turn.
    seed_entities: tuple[dict[str, Any], ...] = ()


SCENARIOS: list[Scenario] = [
    Scenario(
        id="attack_roll",
        prompt="I swing my longsword at the goblin.",
        expect_tools=frozenset({"roll_dice"}),
        description="An attack must trigger at least one dice roll.",
    ),
    Scenario(
        id="rule_lookup",
        prompt="What is a goblin's armor class and hit dice, per the SRD?",
        expect_tools=frozenset({"search_rules"}),
        description="A rules question must trigger an SRD lookup.",
    ),
    Scenario(
        id="spawn_monster",
        prompt="Three dire wolves lunge out of the dark into the torchlight.",
        expect_tools=frozenset({"spawn_entity"}),
        description="New creatures must be added to the scene.",
    ),
    Scenario(
        id="apply_damage",
        prompt="My longsword hits the goblin for 8 slashing damage.",
        expect_tools=frozenset({"update_entity"}),
        description="Dealt damage must be applied to the target entity.",
        seed_entities=(
            {"id": "e1", "name": "Goblin", "kind": "monster", "hp": 7, "max_hp": 7, "ac": 15},
        ),
    ),
    Scenario(
        id="ability_check",
        prompt="I try to quietly pick the lock on the door.",
        expect_tools=frozenset({"roll_dice"}),
        description="A skill check must trigger a dice roll.",
    ),
    Scenario(
        id="scene_survey",
        prompt="Who else is in this room with me?",
        expect_tools=frozenset({"list_entities"}),
        description="A scene survey must list the current entities.",
        seed_entities=(
            {"id": "e1", "name": "Thorn", "kind": "player", "hp": 18, "max_hp": 18, "ac": 13},
            {"id": "e2", "name": "Goblin", "kind": "monster", "hp": 7, "max_hp": 7, "ac": 15},
        ),
    ),
    Scenario(
        id="multi_attack",
        prompt="I make a full attack on the orc, striking twice in quick succession.",
        expect_tools=frozenset({"roll_dice"}),
        description="A double attack must roll at least twice.",
        min_calls_of={"roll_dice": 2},
        seed_entities=(
            {"id": "e1", "name": "Orc", "kind": "monster", "hp": 15, "max_hp": 15, "ac": 14},
        ),
    ),
]
