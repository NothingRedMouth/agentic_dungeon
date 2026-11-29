"""Game-state tool contract for the GM.

These are the OpenAI function-calling tools the DM model may invoke. The
**schema** and the **agent loop** are owned by the ML core (this package); the
**handlers** that actually read/write Postgres are owned by the backend team.

The seam is the :class:`ToolHandler` protocol: any object implementing
``handle(name, args)`` can be swapped in — :class:`InMemoryToolHandler` for
tests and the prototype, a Postgres-backed implementation in production. The
GM agent loop depends only on this protocol, so the two teams stay decoupled.
"""
from __future__ import annotations

import random
from typing import Any, Literal, Protocol, runtime_checkable

import pydantic

# --- Tool argument models (drive both validation and the generated JSON schema) ---


class RollDiceArgs(pydantic.BaseModel):
    sides: int = pydantic.Field(ge=2, description="Number of sides on the die (e.g. 20, 6).")
    count: int = pydantic.Field(default=1, ge=1, description="How many dice to roll.")
    modifier: int = pydantic.Field(default=0, description="Modifier added to the total.")
    reason: str = pydantic.Field(default="", description="What the roll is for (shown to the player).")


class GetEntityArgs(pydantic.BaseModel):
    id: str = pydantic.Field(description="Entity id to fetch (see list_entities).")


class UpdateEntityArgs(pydantic.BaseModel):
    id: str = pydantic.Field(description="Entity id to update.")
    hp_delta: int | None = pydantic.Field(
        default=None, description="Damage (negative) or healing (positive) to apply to current HP."
    )
    ac: int | None = pydantic.Field(default=None, description="New armor class, if it changed.")
    status: str | None = pydantic.Field(
        default=None, description="Set a condition tag (e.g. 'poisoned'); pass '' to clear."
    )


class ListEntitiesArgs(pydantic.BaseModel):
    """No arguments."""


class SpawnEntityArgs(pydantic.BaseModel):
    name: str
    kind: Literal["monster", "npc", "player", "object"] = pydantic.Field(
        description="One of: monster, npc, player, object."
    )
    hp: int
    ac: int | None = None


_TOOLS: dict[str, type[pydantic.BaseModel]] = {
    "roll_dice": RollDiceArgs,
    "get_entity": GetEntityArgs,
    "update_entity": UpdateEntityArgs,
    "list_entities": ListEntitiesArgs,
    "spawn_entity": SpawnEntityArgs,
}

_DESCRIPTIONS: dict[str, str] = {
    "roll_dice": "Roll dice for an ability check, attack, or damage. Deterministic; returns the individual rolls and the total.",
    "get_entity": "Read the full current state of one entity (HP, AC, status).",
    "update_entity": "Mutate one entity: apply damage/heal (hp_delta), change AC, or set a status. Use this whenever a monster is hit or a player is healed.",
    "list_entities": "List every entity currently in the scene.",
    "spawn_entity": "Add a new monster/NPC/creature to the scene.",
}


def tool_specs() -> list[dict[str, Any]]:
    """The OpenAI function-calling ``tools`` list, built from the arg models."""
    specs: list[dict[str, Any]] = []
    for name, model in _TOOLS.items():
        schema = model.model_json_schema()
        schema.pop("title", None)
        specs.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": _DESCRIPTIONS[name],
                    "parameters": schema,
                },
            }
        )
    return specs


# --- Handler seam ---------------------------------------------------------------


@runtime_checkable
class ToolHandler(Protocol):
    def handle(self, name: str, args: dict[str, Any]) -> Any: ...


class InMemoryToolHandler:
    """Dict-backed reference implementation; used by tests and the prototype.

    The backend team implements the same ``handle(name, args)`` contract against
    Postgres. Only the GM agent loop touches this, via the :class:`ToolHandler`
    protocol — it never sees the concrete storage.
    """

    def __init__(self, entities: dict[str, dict] | None = None) -> None:
        self.entities: dict[str, dict] = dict(entities) if entities else {}
        self._next_id = len(self.entities) + 1

    def _get(self, id: str) -> dict:
        if id not in self.entities:
            raise KeyError(f"unknown entity id: {id!r}")
        return self.entities[id]

    def handle(self, name: str, args: dict[str, Any]) -> Any:
        model = _TOOLS.get(name)
        if model is None:
            raise ValueError(f"unknown tool: {name!r}")
        validated = model.model_validate(args)
        return getattr(self, f"_impl_{name}")(validated)

    # -- one implementation per tool
    def _impl_roll_dice(self, a: RollDiceArgs) -> dict:
        rolls = [random.randint(1, a.sides) for _ in range(a.count)]
        return {"rolls": rolls, "total": sum(rolls) + a.modifier, "reason": a.reason}

    def _impl_get_entity(self, a: GetEntityArgs) -> dict:
        return dict(self._get(a.id))

    def _impl_update_entity(self, a: UpdateEntityArgs) -> dict:
        e = self._get(a.id)
        if a.hp_delta is not None:
            hp = e.get("hp", 0) + a.hp_delta
            if e.get("max_hp") is not None:
                hp = min(hp, e["max_hp"])
            e["hp"] = max(0, hp)
        if a.ac is not None:
            e["ac"] = a.ac
        if a.status is not None:
            e["status"] = a.status
        return dict(e)

    def _impl_list_entities(self, a: ListEntitiesArgs) -> list[dict]:
        return [dict(e) for e in self.entities.values()]

    def _impl_spawn_entity(self, a: SpawnEntityArgs) -> dict:
        id = f"e{self._next_id}"
        self._next_id += 1
        e: dict[str, Any] = {"id": id, "name": a.name, "kind": a.kind, "hp": a.hp, "max_hp": a.hp}
        if a.ac is not None:
            e["ac"] = a.ac
        self.entities[id] = e
        return dict(e)


class RecordingToolHandler:
    """Wrap any :class:`ToolHandler` to record every call it dispatches.

    ``GMAgent.act`` returns only the narrative, so this is the seam for
    *observability*: which tools the DM invoked, with the parsed args and each
    result. Used by the eval harness (``evals``) and by a frontend that wants to
    show "the DM rolled a d20 -> 17". Composes over the ``CompositeToolHandler``
    the API already uses; the wrapped handler is unchanged behaviorally.
    """

    def __init__(self, inner: ToolHandler) -> None:
        self.inner = inner
        self.calls: list[tuple[str, dict[str, Any], Any]] = []

    def handle(self, name: str, args: dict[str, Any]) -> Any:
        result = self.inner.handle(name, args)
        self.calls.append((name, args, result))
        return result
