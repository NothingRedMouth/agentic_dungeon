"""Plugin hooks around one GM turn.

Plugins observe or modify the turn without changing the core agent loop:

* ``before_action`` — tweak the system prompt / user turn, add metadata;
* ``on_tool_call`` — observe a tool invocation and its result;
* ``after_action`` — post-process the narrative and add metadata.

A failing plugin never breaks the turn: the error is logged and recorded in
``ctx.metadata["plugin_errors"]``.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class ActionContext:
    session_id: str
    user_turn: str
    profile_name: str
    system_prompt: str
    history: list[dict[str, Any]]
    metadata: dict[str, Any] = field(default_factory=dict)


class Plugin:
    """Base class with no-op hooks; subclass only what you need."""

    name = "base"
    enabled = True

    def before_action(self, ctx: ActionContext) -> None:
        pass

    def after_action(self, ctx: ActionContext, narrative: str) -> str:
        return narrative

    def on_tool_call(self, ctx: ActionContext, tool_name: str, args: dict[str, Any], result: Any) -> None:
        pass


class ToolCallLogPlugin(Plugin):
    """Expose tool calls in the API response (what the DM actually did)."""

    name = "tool_call_log"

    def on_tool_call(self, ctx: ActionContext, tool_name: str, args: dict[str, Any], result: Any) -> None:
        ctx.metadata.setdefault("tool_calls", []).append({"name": tool_name, "args": args, "result": result})


class NarrativeStatsPlugin(Plugin):
    """Cheap metadata for prompt experiments: narrative length per turn."""

    name = "narrative_stats"

    def after_action(self, ctx: ActionContext, narrative: str) -> str:
        ctx.metadata["narrative_chars"] = len(narrative)
        ctx.metadata["narrative_words"] = len(narrative.split())
        return narrative


class PromptSuffixPlugin(Plugin):
    """Append an extra style instruction to the resolved profile prompt.

    Disabled by default; set ``BACKEND_STYLE_SUFFIX`` (or enable it via the API
    after setting ``suffix`` in code) to turn it on.
    """

    name = "prompt_suffix"
    enabled = False

    def __init__(self, suffix: str = "") -> None:
        self.suffix = suffix
        self.enabled = bool(suffix)

    def before_action(self, ctx: ActionContext) -> None:
        if self.suffix:
            ctx.system_prompt = f"{ctx.system_prompt}\n\n{self.suffix}".strip()


class PluginManager:
    """Registry + hook dispatcher for plugins enabled on this backend."""

    def __init__(self, plugins: list[Plugin] | None = None) -> None:
        self._plugins: list[Plugin] = list(plugins or [])

    @property
    def plugins(self) -> list[Plugin]:
        return list(self._plugins)

    def register(self, plugin: Plugin) -> None:
        self._plugins.append(plugin)

    def list_info(self) -> list[dict[str, Any]]:
        return [{"name": p.name, "enabled": p.enabled} for p in self._plugins]

    def enable(self, name: str, enabled: bool) -> bool:
        for plugin in self._plugins:
            if plugin.name == name:
                plugin.enabled = enabled
                return True
        return False

    @staticmethod
    def _fail(ctx: ActionContext, plugin: Plugin, exc: Exception) -> None:
        logger.warning("plugin %s failed: %s: %s", plugin.name, type(exc).__name__, exc)
        ctx.metadata.setdefault("plugin_errors", []).append(f"{plugin.name}: {type(exc).__name__}: {exc}")

    def before_action(self, ctx: ActionContext) -> None:
        for plugin in self._plugins:
            if not plugin.enabled:
                continue
            try:
                plugin.before_action(ctx)
            except Exception as exc:  # noqa: BLE001  # a bad plugin must not kill the turn
                self._fail(ctx, plugin, exc)

    def on_tool_call(self, ctx: ActionContext, name: str, args: dict[str, Any], result: Any) -> None:
        for plugin in self._plugins:
            if not plugin.enabled:
                continue
            try:
                plugin.on_tool_call(ctx, name, args, result)
            except Exception as exc:  # noqa: BLE001
                self._fail(ctx, plugin, exc)

    def after_action(self, ctx: ActionContext, narrative: str) -> str:
        for plugin in self._plugins:
            if not plugin.enabled:
                continue
            try:
                narrative = plugin.after_action(ctx, narrative) or narrative
            except Exception as exc:  # noqa: BLE001
                self._fail(ctx, plugin, exc)
        return narrative


def default_plugin_manager(style_suffix: str = "") -> PluginManager:
    """The plugin set the API starts with; extend via ``register()`` in code."""
    return PluginManager([ToolCallLogPlugin(), NarrativeStatsPlugin(), PromptSuffixPlugin(style_suffix)])
