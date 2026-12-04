from __future__ import annotations

import io

from PIL import Image

from voicenav.actions import Action, ActionResult, ScreenInfo
from voicenav.executor import PyAutoGUIExecutor, _downscale
from voicenav.goal_mode import GoalRunner
from voicenav.learning import RunLog
from voicenav.providers.base import Turn, system_prompt
from voicenav.providers.claude import ClaudeProvider
from voicenav.settle import DEFAULT, OPEN_APP, Profile, fingerprint_tree, settle_profile, wait_for_settle

from .conftest import FakeExecutor, ScriptedProvider, act, png
from .test_ax import FakeAX
from .test_claude_provider import FakeClient, message, tool_use
from .test_executor import FakeGUI, retina_grab


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += s


# -- settling ------------------------------------------------------------------------


def test_settle_returns_once_the_change_holds_still():
    clock = Clock()
    seq = iter(["B", "C", "C", "C", "C", "C", "C"])
    changed = wait_for_settle(lambda: next(seq), "A", Profile(0.3, 0.12, 2.0), sleep=clock.sleep, clock=clock)
    assert changed and 0.15 <= clock.t <= 0.25


def test_settle_gives_up_quickly_when_nothing_changes_and_caps_a_busy_screen():
    clock = Clock()
    assert not wait_for_settle(lambda: "A", "A", DEFAULT, sleep=clock.sleep, clock=clock)
    assert DEFAULT.first_change <= clock.t < DEFAULT.first_change + 0.05
    clock = Clock()
    n = iter(range(10_000))
    wait_for_settle(lambda: str(next(n)), "x", DEFAULT, sleep=clock.sleep, clock=clock)
    assert DEFAULT.max_wait <= clock.t < DEFAULT.max_wait + 0.05


def test_profiles_and_fingerprint_ignore_ids():
    assert settle_profile(Action("screenshot")) is None and settle_profile(Action("wait")) is None
    assert settle_profile(Action("open_app", {"name": "Notes"})) is OPEN_APP
    assert settle_profile(Action("ui_menu", {"path": []})) is None
    a = {"app": "Notes", "nodes": [{"id": "e1", "role": "AXButton", "desc": "New"}]}
    b = {"app": "Notes", "nodes": [{"id": "e9", "role": "AXButton", "desc": "New"}]}
    c = {"app": "Notes", "nodes": [{"id": "e9", "role": "AXButton", "desc": "New", "focused": True}]}
    assert fingerprint_tree(a) == fingerprint_tree(b) != fingerprint_tree(c)


def make(ax=None, **kw):
    clock = Clock()
    gui = FakeGUI()
    ex = PyAutoGUIExecutor(gui=gui, grab=retina_grab, platform="macos", sleep=clock.sleep, clock=clock, ax=ax, **kw)
    return gui, ex, clock


def test_event_settling_replaces_the_fixed_wait():
    trees = iter([{"app": "Notes", "nodes": []}] + [{"app": "Notes", "nodes": [{"role": "AXSheet"}]}] * 50)
    ax = FakeAX({"tree": lambda **p: next(trees)})
    _, ex, clock = make(ax, settle="event")
    res = ex.execute(Action("key", {"text": "cmd+n"}))
    assert res.ok and 100 <= ex.last_times.settle_ms <= 250
    _, fixed, _ = make(FakeAX(), settle="fixed")
    fixed.execute(Action("key", {"text": "cmd+n"}))
    assert 140 <= fixed.last_times.settle_ms <= 160
    _, opener, _ = make(FakeAX(), settle="fixed", launcher=lambda name, platform: None)
    opener.execute(Action("open_app", {"name": "Notes"}))
    assert opener.last_times.settle_ms >= 1000


# -- screenshots ---------------------------------------------------------------------


WINDOW = {"tree": {"app": "Notes", "window": "Notes", "nodes": [
    {"id": "e1", "role": "AXWindow", "title": "Notes", "depth": 0, "frame": [200, 100, 800, 500]}]}}


def test_screenshot_crops_to_the_front_window_and_maps_clicks_back():
    gui, ex, _ = make(FakeAX(WINDOW), crop_window=True)
    assert ex.screen.crop and "full_screenshot" in system_prompt(ex.screen)
    img = Image.open(io.BytesIO(ex.screenshot()))
    assert img.size == (824, 524)  # window plus a 12-point margin, no upscaling
    assert ex.view.left == 188 and ex.view.top == 88
    ex.execute(Action("left_click", {"coordinate": [12, 12]}))
    click = [c for c in gui.calls if c[0] == "click"][-1]
    assert (click[2]["x"], click[2]["y"]) == (200, 100)  # the window's corner on screen
    res = ex.execute(Action("screenshot"))
    assert "only the front window (Notes)" in res.text
    full = ex.execute(Action("full_screenshot"))
    assert Image.open(io.BytesIO(full.image_png)).size == (1280, 800) and full.text.startswith("Whole screen")
    ex.execute(Action("left_click", {"coordinate": [640, 400]}))
    click = [c for c in gui.calls if c[0] == "click"][-1]
    assert (click[2]["x"], click[2]["y"]) == (720, 450)


def test_big_or_unknown_windows_are_not_cropped():
    big = {"tree": {"app": "Safari", "nodes": [{"role": "AXWindow", "frame": [0, 0, 1440, 900]}]}}
    _, ex, _ = make(FakeAX(big), crop_window=True)
    ex.screenshot()
    assert not ex.view.cropped
    _, ex2, _ = make(FakeAX({"tree": {"nodes": []}}), crop_window=True)
    ex2.screenshot()
    assert not ex2.view.cropped


def test_ui_tree_coordinates_follow_the_crop():
    resp = {"tree": lambda **p: WINDOW["tree"] if p.get("max_nodes") == 1 else {
        "app": "Notes", "nodes": [{"id": "e2", "role": "AXButton", "desc": "New", "frame": [290, 190, 20, 20]}]}}
    _, ex, _ = make(FakeAX(resp), crop_window=True)
    ex.screenshot()
    assert "@112,112" in ex.execute(Action("ui_tree", {})).text


def test_downscale_matches_target_size_and_legacy_still_works(monkeypatch):
    big = Image.new("RGB", (5120, 2880), (200, 200, 200))
    assert _downscale(big, (1280, 720)).size == (1280, 720)
    assert _downscale(big, (1000, 700)).size == (1000, 700)
    monkeypatch.setenv("VOICENAV_SHOT", "legacy")
    _, ex, _ = make()
    assert Image.open(io.BytesIO(ex.screenshot())).size == (1280, 800)


# -- Claude: unchanged frames and the full-screen tool --------------------------------


def test_identical_screenshot_is_not_uploaded_twice_and_full_screenshot_is_offered():
    r1 = message([tool_use("a", "screenshot")], "tool_use")
    r2 = message([tool_use("b", "screenshot")], "tool_use")
    r3 = message([{"type": "text", "text": "ok"}], "end_turn")
    client = FakeClient([r1, r2, r3])
    screen = ScreenInfo(1280, 800, "macos", ax=True, crop=True)
    session = ClaudeProvider(client).new_session(screen, lambda: png(color=(1, 2, 3)))
    turn = session.start("x")
    assert "full_screenshot" in [t.get("name") for t in client.messages.calls[0]["tools"]]
    session.resume([ActionResult(action=turn.actions[0], image_png=png(color=(9, 9, 9)), text="caption")])
    first = client.messages.calls[1]["messages"][-1]["content"][0]["content"]
    assert first[0]["type"] == "image" and first[1] == {"type": "text", "text": "caption"}
    turn2 = act("screenshot")
    session._pending_ids = ["b"]
    session.resume([ActionResult(action=Action("screenshot", id="b"), image_png=png(color=(9, 9, 9)))])
    second = client.messages.calls[2]["messages"][-1]["content"][0]["content"]
    assert "unchanged" in second[1]["text"] and len(second[0]["source"]["data"]) < 200
    assert turn2.name == "screenshot"


# -- timings -------------------------------------------------------------------------


def test_runner_records_step_timings_in_the_outcome_and_run_log(tmp_path):
    p = ScriptedProvider("claude", [Turn(actions=[act("key", 1, text="a")]), Turn(done=True, message="ok")], is_cloud=True)
    log = RunLog(tmp_path / "runs.jsonl", enabled=True)
    events = []
    out = GoalRunner([p], FakeExecutor(), run_log=log, on_event=lambda k, v: events.append(k)).run("x")
    assert len(out.timings) == 2 and out.timings[0].actions == 1
    assert "timing" in events
    rec = log.records()[0]["timings"]
    assert len(rec) == 2 and set(rec[0]) == {"model_ms", "exec_ms", "settle_ms", "shot_ms", "actions"}


def test_demo_table_and_claude_usage_cost():
    from voicenav.demo import Result, table
    from voicenav.providers.claude import Usage

    rs = [Result("screens", "g1", 1, 9.0, "done", "claude", 5, 0.05),
          Result("fast", "g1", 1, 3.0, "done", "claude", 3, 0.02),
          Result("jev", "g1", 1, 0.4, "failed", "jev", 0, 0.0, 1, 0.00002)]
    t = table(rs, ["screens", "ax", "fast", "jev"], ["g1"])
    assert "9.0s 5c" in t and "3.0s 3c" in t and "0.4s 0c!" in t and " ax" not in t.splitlines()[0]
    u = Usage()
    u.add("claude-opus-5-5", {"input_tokens": 1000, "output_tokens": 100, "cache_read_input_tokens": 10_000})
    assert u.calls == 1 and abs(u.cost - (1000 * 4 + 100 * 20 + 10_000 * 0.2) / 1e6) < 1e-12


# -- fewer round trips: observations attached, finish -----------------------------------


class ObservingExecutor(FakeExecutor):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.observed = 0

    def observation(self, fresh=False):
        self.observed += 1
        return f"[e{self.observed}] AXButton \"AC\""


def test_runner_attaches_the_settled_controls_to_the_last_result_of_a_batch():
    p = ScriptedProvider("claude", [
        Turn(actions=[act("ui_press", 1, element="e1"), act("key", 2, text="7")]),
        Turn(actions=[act("ui_tree", 3)]),
        Turn(done=True, message="ok"),
    ], is_cloud=True)
    ex = ObservingExecutor()
    GoalRunner([p], ex).run("x")
    first, second = p.sessions[0].results
    assert "controls now" not in (first[0].text or "") and "controls now" in first[1].text
    assert "AXButton" in first[1].text
    assert "controls now" not in (second[0].text or "")  # an observe-only batch gets nothing extra
    assert ex.observed == 1


def test_finish_ends_the_goal_with_its_batch_but_not_after_a_failure():
    p = ScriptedProvider("claude", [Turn(actions=[act("key", 1, text="escape"), act("finish", 2, message="Cleared.")])], is_cloud=True)
    out = GoalRunner([p], ObservingExecutor()).run("clear it")
    assert out.status == "done" and out.message == "Cleared." and p.sessions[0].results == []
    assert [a.name for a in out.actions] == ["key"]

    p = ScriptedProvider("claude", [
        Turn(actions=[act("key", 1, text="escape"), act("finish", 2, message="Cleared.")]),
        Turn(done=True, message="Fixed it."),
    ], is_cloud=True)
    out = GoalRunner([p], ObservingExecutor(fail={"key"})).run("clear it")
    res = p.sessions[0].results[0]
    assert [r.action.name for r in res] == ["key", "finish"] and not res[1].ok
    assert "controls now" in res[0].error
    assert out.message == "Fixed it."


def test_observation_reports_unchanged_and_polling_registers_no_ids():
    tree = {"app": "Calculator", "nodes": [{"id": "e1", "role": "AXButton", "desc": "AC", "frame": [10, 10, 20, 20]}]}
    calls = iter(range(1000))
    ax = FakeAX({"tree": lambda **p: {**tree, "nodes": [{**tree["nodes"][0], "id": f"e{next(calls)}"}]}})
    _, ex, _ = make(ax, settle="event")
    first = ex.observation()
    assert "Button \"AC\"" in first
    assert "unchanged" in ex.observation()
    assert "Button" in ex.observation(fresh=True)
    n = len(ax.calls)
    ex.execute(Action("key", {"text": "escape"}))
    polls = [p for m, p in ax.calls[n:] if m == "tree"]
    assert polls and all(p.get("register") is False for p in polls)
    ex.observe_after = False
    assert ex.observation() is None


def test_claude_start_carries_the_controls_when_bound():
    r1 = message([{"type": "text", "text": "ok"}], "end_turn")
    client = FakeClient([r1])
    provider = ClaudeProvider(client)
    provider.bind_observer(lambda fresh=False: "[e1] AXButton \"AC\"" if fresh else "(unchanged)")
    session = provider.new_session(ScreenInfo(1280, 800, "macos", ax=True), lambda: png())
    session.start("clear the calculator")
    texts = [b.get("text", "") for b in client.messages.calls[0]["messages"][0]["content"] if b.get("type") == "text"]
    assert any("AXButton" in t for t in texts)
    assert "finish" in [t.get("name") for t in client.messages.calls[0]["tools"]]
