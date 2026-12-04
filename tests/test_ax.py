from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from .conftest import ScriptedProvider, act, png
from voicenav.actions import Action, ActionResult
from voicenav.ax import AXClient, AXError, render_menu, render_tree
from voicenav.executor import DryRunExecutor, PyAutoGUIExecutor
from voicenav.goal_mode import GoalRunner
from voicenav.intents import IntentProvider, match_press
from voicenav.learning import RoutineProvider, RoutineStore, RunLog, replayable
from voicenav.providers.base import Turn, system_prompt
from .test_executor import FakeGUI, retina_grab

FAKE = [sys.executable, str(Path(__file__).with_name("fake_axhelper.py"))]

SEND_LOC = {"role": "AXButton", "desc": "Send", "bundle": "com.apple.mail", "app": "Mail", "count": 1}


# -- the client against a fake helper process -------------------------------------------


def test_client_round_trip_matches_by_id():
    c = AXClient(FAKE)
    try:
        assert c.call("ping")["trusted"] is True
        assert c.call("echo", a=1, skip=None) == {"a": 1}
        assert c.call("tree")["nodes"][1]["desc"] == "New Note"
    finally:
        c.close()


def test_client_raises_helper_errors_with_code_and_data():
    c = AXClient(FAKE)
    try:
        with pytest.raises(AXError) as e:
            c.call("nope")
        assert e.value.code == "unknown_method" and e.value.data == {"method": "nope"}
    finally:
        c.close()


def test_client_times_out_and_recovers():
    c = AXClient(FAKE, timeout=0.5)
    try:
        with pytest.raises(AXError) as e:
            c.call("sleep", seconds=5)
        assert e.value.code == "timeout"
        assert c.call("ping")["version"] == "fake"  # a fresh helper was started
    finally:
        c.close()


def test_client_does_not_resend_after_a_crash_mid_request():
    c = AXClient(FAKE)
    try:
        with pytest.raises(AXError) as e:
            c.call("die")
        assert e.value.code == "crashed"
        assert c.call("ping")["trusted"]
    finally:
        c.close()


# -- rendering ---------------------------------------------------------------------------


def test_render_tree_is_compact_and_uses_model_coordinates():
    tree = {
        "app": "Mail", "window": "Inbox", "truncated": True,
        "nodes": [
            {"id": "e1", "role": "AXWindow", "title": "Inbox", "depth": 0},
            {"id": "e2", "role": "AXButton", "desc": "Send", "depth": 1, "frame": [100, 50, 40, 20]},
            {"id": "e3", "role": "AXTextField", "subrole": "AXSearchField", "placeholder": "Search",
             "value": "ana", "focused": True, "depth": 1},
            {"id": "e4", "role": "AXButton", "title": "Archive", "enabled": False, "depth": 2},
        ],
    }
    text = render_tree(tree, lambda x, y: (int(x / 2), int(y / 2)))
    lines = text.splitlines()
    assert lines[0] == 'Mail, window "Inbox"'
    assert lines[2] == '  [e2] Button "Send" @60,30'
    assert lines[3] == '  [e3] SearchField "Search" = "ana" (focused)'
    assert lines[4] == '    [e4] Button "Archive" (disabled)'
    assert "more elements" in lines[-1]


def test_render_menu_lists_or_confirms():
    listing = {"path": ["File"], "items": [
        {"title": "New Note", "shortcut": "cmd+n"}, {"title": "Export", "submenu": True},
        {"title": "Print…", "enabled": False}]}
    assert render_menu(listing) == "File: New Note (cmd+n); Export >; Print… [greyed out]"
    assert render_menu({"path": ["File", "New Note"], "done": "AXPress", "app": "Notes"}) == \
        "Chose File > New Note in Notes."


# -- executor with an in-process fake helper ----------------------------------------------


class FakeAX:
    def __init__(self, responses: dict | None = None):
        self.calls: list[tuple[str, dict]] = []
        self.responses = responses or {}

    def call(self, method, **params):
        params = {k: v for k, v in params.items() if v is not None}
        self.calls.append((method, params))
        r = self.responses.get(method)
        if callable(r):
            r = r(**params)
        if isinstance(r, AXError):
            raise r
        return r if r is not None else {}


def make(ax: FakeAX, **kw):
    gui = FakeGUI()
    ex = PyAutoGUIExecutor(gui=gui, grab=retina_grab, platform="macos", sleep=lambda s: None, ax=ax, **kw)
    return gui, ex


def test_screen_reports_ax_and_prompt_mentions_ui_tools():
    _, ex = make(FakeAX())
    assert ex.screen.ax
    assert "ui_tree" in system_prompt(ex.screen)
    _, plain = make(None)
    assert not plain.screen.ax and "ui_tree" not in system_prompt(plain.screen)


def test_left_click_on_a_unique_element_records_a_press_replay():
    ax = FakeAX({"hit": {"actionable": True, "locator": SEND_LOC}})
    gui, ex = make(ax)
    res = ex.execute(Action("left_click", {"coordinate": [640, 400]}))
    assert res.ok and gui.calls[-1][0] == "click"  # the real click still happens
    assert ax.calls[0] == ("hit", {"x": 720.0, "y": 450.0})  # logical points
    assert res.replay == Action("ui_press", {"locator": {k: v for k, v in SEND_LOC.items() if k != "count"}})


@pytest.mark.parametrize("hit", [
    {"actionable": True, "locator": {**SEND_LOC, "count": 2}},  # several "Send" buttons
    {"actionable": False},
    AXError("not_found", "nothing there"),
])
def test_clicks_that_cannot_be_tied_to_one_element_record_nothing(hit):
    ax = FakeAX({"hit": hit})
    _, ex = make(ax)
    res = ex.execute(Action("left_click", {"coordinate": [1, 1]}))
    assert res.ok and res.replay is None


def test_modifier_and_double_clicks_are_not_recorded_and_recording_can_be_off():
    ax = FakeAX({"hit": {"actionable": True, "locator": SEND_LOC}})
    _, ex = make(ax)
    ex.execute(Action("double_click", {"coordinate": [1, 1]}))
    assert ax.calls == []
    _, off = make(ax, record_elements=False)
    assert off.execute(Action("left_click", {"coordinate": [1, 1]})).replay is None


def test_ui_tree_renders_text():
    ax = FakeAX({"tree": {"app": "Notes", "window": "Notes", "nodes": [
        {"id": "e2", "role": "AXButton", "desc": "New Note", "depth": 0, "frame": [0, 0, 144, 90]}]}})
    _, ex = make(ax)
    res = ex.execute(Action("ui_tree", {}))
    assert res.ok and '[e2] Button "New Note" @64,40' in res.text
    assert ax.calls[0] == ("tree", {"scope": "window", "max_nodes": 200})


def test_ui_press_by_id_returns_locator_replay():
    ax = FakeAX({"press": {"done": "AXPress", "element": {"role": "AXButton", "desc": "Send"}, "locator": SEND_LOC}})
    _, ex = make(ax)
    res = ex.execute(Action("ui_press", {"element": "e7"}))
    assert res.ok and res.text == 'Pressed Button "Send".'
    assert ax.calls[0] == ("press", {"element": "e7", "want_locator": True})
    assert res.replay.input["locator"]["desc"] == "Send"


def test_ui_press_by_locator_waits_for_the_window_then_gives_up():
    attempts = {"n": 0}

    def press(**params):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise AXError("not_found", "not yet")
        return {"done": "AXPress", "element": {"role": "AXButton", "desc": "Send"}}

    _, ex = make(FakeAX({"press": press}))
    res = ex.execute(Action("ui_press", {"locator": SEND_LOC}))
    assert res.ok and attempts["n"] == 3 and res.replay is None

    _, ex2 = make(FakeAX({"press": AXError("not_found", "Button \"Send\" is not in Mail's front window.")}))
    res2 = ex2.execute(Action("ui_press", {"locator": SEND_LOC}))
    assert not res2.ok and "not in Mail" in res2.error


def test_ui_press_without_press_action_clicks_the_element_centre():
    ax = FakeAX({"press": AXError("no_action", "Image has no press action.", {"frame": [100, 100, 50, 20]})})
    gui, ex = make(ax)
    res = ex.execute(Action("ui_press", {"element": "e3"}))
    assert res.ok and "Clicked the middle" in res.text
    assert gui.calls[-1][2]["x"] == 125 and gui.calls[-1][2]["y"] == 110


def test_ui_set_value_and_menu():
    ax = FakeAX({
        "set_value": {"done": "AXValue", "element": {"role": "AXTextField", "desc": "To", "value": "ana@x"},
                      "locator": {"role": "AXTextField", "desc": "To", "count": 1}},
        "menu": {"path": ["File", "New Note"], "done": "AXPress", "app": "Notes"},
    })
    _, ex = make(ax)
    res = ex.execute(Action("ui_set_value", {"element": "e4", "text": "ana@x"}))
    assert res.ok and res.text == 'Set TextField "To" to "ana@x".'
    assert res.replay == Action("ui_set_value", {"locator": {"role": "AXTextField", "desc": "To"}, "text": "ana@x"})
    res = ex.execute(Action("ui_menu", {"path": "File > New Note"}))
    assert res.ok and res.text == "Chose File > New Note in Notes."
    assert ax.calls[-1] == ("menu", {"path": ["File", "New Note"]})


def test_ui_actions_fail_cleanly_without_the_helper():
    _, ex = make(None)
    res = ex.execute(Action("ui_tree", {}))
    assert not res.ok and "isn't available" in res.error


def test_dry_run_reads_the_tree_but_does_not_press():
    ax = FakeAX({"tree": {"app": "X", "nodes": []}})
    _, ex = make(ax)
    dry = DryRunExecutor(ex, log=lambda s: None)
    assert dry.execute(Action("ui_tree", {})).ok
    assert dry.execute(Action("ui_press", {"element": "e1"})).ok
    assert [c[0] for c in ax.calls] == ["tree"]


# -- routines built from element presses --------------------------------------------------


def test_replayable_uses_recorded_replays_and_rejects_bare_ids():
    loc = {"role": "AXButton", "desc": "Send", "bundle": "com.apple.mail"}
    seq = [
        {"name": "ui_tree", "input": {}},
        {"name": "left_click", "input": {"coordinate": [5, 5]}, "replay": {"name": "ui_press", "input": {"locator": loc}}},
        {"name": "ui_menu", "input": {"path": ["File", "New"]}},
    ]
    assert replayable(seq) == [
        {"name": "ui_press", "input": {"locator": loc}},
        {"name": "ui_menu", "input": {"path": ["File", "New"]}},
    ]
    assert replayable([{"name": "ui_press", "input": {"element": "e3"}}]) is None
    assert replayable([{"name": "left_click", "input": {"coordinate": [5, 5]}}]) is None


class ClickExecutor:
    """FakeExecutor whose clicks come back tied to an element, like the real one on a Mac."""

    def __init__(self):
        from voicenav.actions import ScreenInfo

        self.screen = ScreenInfo(1280, 800, "macos", ax=True)
        self.ran: list[Action] = []

    def screenshot(self):
        return png()

    def execute(self, action):
        self.ran.append(action)
        replay = None
        if action.name == "left_click":
            replay = Action("ui_press", {"locator": {"role": "AXButton", "desc": "Send", "bundle": "com.apple.mail"}})
        return ActionResult(action=action, text="OK", replay=replay)


def test_click_runs_become_a_routine_that_replays_by_element(home):

    turns = [Turn(actions=[Action("open_app", {"name": "Mail"}, id="t0"), act("left_click", 1, coordinate=[10, 10])]),
             Turn(done=True, message="Sent.")]
    log = RunLog()
    ex = ClickExecutor()
    for _ in range(3):
        claude = ScriptedProvider("claude", list(turns), is_cloud=True)
        outcome = GoalRunner([RoutineProvider(), claude], ex, run_log=log).run("send the draft")
    assert outcome.promotion is not None
    assert outcome.promotion.actions[1] == {
        "name": "ui_press", "input": {"locator": {"role": "AXButton", "desc": "Send", "bundle": "com.apple.mail"}}}
    stored = json.loads(log.path.read_text().splitlines()[-1])
    assert stored["actions"][1]["input"] == {"coordinate": [10, 10]}  # the log keeps what really ran

    RoutineStore().promote(outcome.promotion)
    ex.ran.clear()
    claude = ScriptedProvider("claude", [], is_cloud=True)
    outcome = GoalRunner([RoutineProvider(), claude], ex, run_log=log).run("send the draft")
    assert outcome.provider == "routine" and outcome.status == "done"
    assert [a.name for a in ex.ran] == ["open_app", "ui_press"]
    assert claude.sessions == []


# -- "click Save" fast path ---------------------------------------------------------------


@pytest.mark.parametrize("text,label", [
    ("click Save", "Save"),
    ("computer, press the OK button", "OK"),
    ("click on New Note please", "New Note"),
    ("tap reply all", "reply all"),
    ("press enter", None),
    ("press command s", None),
    ("click save and then close", None),
    ("open notes", None),
])
def test_match_press(text, label):
    assert match_press(text) == label


def test_intent_presses_only_when_ui_is_available():
    from voicenav.actions import ScreenInfo

    with_ui = IntentProvider().new_session(ScreenInfo(10, 10, "macos", ax=True), png)
    turn = with_ui.start("click Save")
    assert turn.actions[0] == Action("ui_press", {"name": "Save"}, id="intent-0")
    without = IntentProvider().new_session(ScreenInfo(10, 10, "macos"), png)
    assert without.start("click Save").failed
