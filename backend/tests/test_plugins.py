from __future__ import annotations

from backend.plugins import ActionContext, Plugin, PluginManager, default_plugin_manager


class TaggingPlugin(Plugin):
    name = "tagger"

    def before_action(self, ctx):
        ctx.system_prompt += "\nBE BRIEF"

    def on_tool_call(self, ctx, tool_name, args, result):
        ctx.metadata["last_tool"] = tool_name

    def after_action(self, ctx, narrative):
        return narrative.upper()


class BrokenPlugin(Plugin):
    name = "broken"

    def before_action(self, ctx):
        raise RuntimeError("bad plugin")


def _ctx() -> ActionContext:
    return ActionContext(
        session_id="s1",
        user_turn="hello",
        profile_name="default",
        system_prompt="PROMPT",
        history=[],
    )


def test_hooks_run_in_order_and_can_modify_turn():
    ctx = _ctx()
    manager = PluginManager([TaggingPlugin()])

    manager.before_action(ctx)
    manager.on_tool_call(ctx, "roll_dice", {"sides": 20}, {"total": 17})
    narrative = manager.after_action(ctx, "a goblin appears")

    assert ctx.system_prompt == "PROMPT\nBE BRIEF"
    assert ctx.metadata["last_tool"] == "roll_dice"
    assert narrative == "A GOBLIN APPEARS"


def test_disabled_plugin_is_skipped():
    plugin = TaggingPlugin()
    manager = PluginManager([plugin])
    assert manager.enable("tagger", False)

    ctx = _ctx()
    manager.before_action(ctx)
    assert manager.after_action(ctx, "hello") == "hello"
    assert ctx.metadata == {}


def test_failing_plugin_does_not_break_the_turn():
    manager = PluginManager([BrokenPlugin(), TaggingPlugin()])
    ctx = _ctx()

    manager.before_action(ctx)

    assert ctx.system_prompt == "PROMPT\nBE BRIEF"
    assert ctx.metadata["plugin_errors"] == ["broken: RuntimeError: bad plugin"]


def test_default_plugin_manager():
    manager = default_plugin_manager("Talk like a pirate.")
    info = {p["name"]: p["enabled"] for p in manager.list_info()}

    assert info == {"tool_call_log": True, "narrative_stats": True, "prompt_suffix": True}
    assert manager.enable("prompt_suffix", False)
    assert not manager.enable("unknown", True)
