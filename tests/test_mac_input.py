from __future__ import annotations

from types import SimpleNamespace

import pytest

from voicenav.actions import Action
from voicenav.executor import PyAutoGUIExecutor
from voicenav.mac_input import MacInput

from .test_executor import FakeGUI, retina_grab

CMD, SHIFT, ALT, CTRL, FN = 1 << 20, 1 << 17, 1 << 19, 1 << 18, 1 << 23


class FakeQuartz:
    kCGEventSourceStateHIDSystemState = 1
    kCGEventFlagMaskCommand, kCGEventFlagMaskShift = CMD, SHIFT
    kCGEventFlagMaskAlternate, kCGEventFlagMaskControl, kCGEventFlagMaskSecondaryFn = ALT, CTRL, FN
    kCGHIDEventTap = 0
    kCGEventLeftMouseDown, kCGEventLeftMouseUp = 1, 2
    kCGEventRightMouseDown, kCGEventRightMouseUp = 3, 4
    kCGEventOtherMouseDown, kCGEventOtherMouseUp = 25, 26
    kCGMouseButtonLeft, kCGMouseButtonRight, kCGMouseButtonCenter = 0, 1, 2
    kCGMouseEventClickState = 1

    def __init__(self):
        self.posted = []

    def CGEventSourceCreate(self, state):
        return "src"

    def CGEventCreateKeyboardEvent(self, src, code, down):
        assert src == "src"
        return SimpleNamespace(kind="key", code=code, down=down, flags=0)

    def CGEventCreateMouseEvent(self, src, kind, xy, button):
        return SimpleNamespace(kind="mouse", type=kind, xy=xy, button=button, flags=0, state=0)

    def CGEventSetFlags(self, ev, flags):
        ev.flags = flags

    def CGEventSetIntegerValueField(self, ev, field, value):
        ev.state = value

    def CGEventPost(self, tap, ev):
        self.posted.append(ev)


KEYMAP = {"space": 0x31, "v": 0x09, "a": 0x00, "enter": 0x24, "tab": 0x30}


def make_mac():
    q = FakeQuartz()
    return q, MacInput(quartz=q, keymap=KEYMAP, sleep=lambda s: None)


def test_cmd_space_carries_command_flag_on_the_space_events():
    q, mac = make_mac()
    mac.combo(["command", "space"])
    seq = [(e.code, e.down, e.flags) for e in q.posted]
    assert seq == [(0x37, True, CMD), (0x31, True, CMD), (0x31, False, CMD), (0x37, False, 0)]


def test_multiple_modifiers_accumulate_and_release_in_reverse():
    q, mac = make_mac()
    mac.combo(["command", "shift", "a"])
    seq = [(e.code, e.down, e.flags) for e in q.posted]
    assert seq[2] == (0x00, True, CMD | SHIFT)
    assert seq[-2:] == [(0x38, False, CMD), (0x37, False, 0)]


def test_unknown_key_releases_modifiers():
    q, mac = make_mac()
    with pytest.raises(ValueError):
        mac.combo(["command", "volumeup"])
    assert (q.posted[-1].code, q.posted[-1].down) == (0x37, False)
    assert not mac.can_type(["command", "volumeup"])


def test_modifier_click_sets_flags_and_click_state():
    q, mac = make_mac()
    mac.click(100, 200, "left", 2, ["command"])
    mouse = [e for e in q.posted if e.kind == "mouse"]
    assert [(e.type, e.state, e.flags, e.xy) for e in mouse] == [
        (1, 1, CMD, (100, 200)), (2, 1, CMD, (100, 200)), (1, 2, CMD, (100, 200)), (2, 2, CMD, (100, 200))
    ]


def make_executor():
    q, mac = make_mac()
    gui = FakeGUI()
    launched = []
    ex = PyAutoGUIExecutor(gui=gui, grab=retina_grab, platform="macos", sleep=lambda s: None,
                           mac_input=mac, launcher=lambda name, plat: launched.append((name, plat)))
    return q, gui, ex, launched


def test_executor_sends_mac_key_combos_through_quartz_not_pyautogui():
    q, gui, ex, _ = make_executor()
    assert ex.execute(Action("key", {"text": "cmd+space"})).ok
    assert gui.calls == [] and q.posted[1].flags == CMD


def test_executor_falls_back_to_pyautogui_for_keys_quartz_cannot_map():
    q, gui, ex, _ = make_executor()
    ex.execute(Action("key", {"text": "volumeup"}))
    assert gui.calls[-1][:2] == ("press", ("volumeup",)) and q.posted == []


def test_executor_modifier_click_uses_quartz_in_logical_points():
    q, gui, ex, _ = make_executor()
    ex.execute(Action("left_click", {"coordinate": [640, 400], "text": "cmd"}))
    assert [e.xy for e in q.posted if e.kind == "mouse"][0] == (720, 450)
    ex.execute(Action("left_click", {"coordinate": [640, 400]}))  # no modifiers: pyautogui
    assert gui.calls[-1][0] == "click"


def test_open_app_uses_launcher():
    _, _, ex, launched = make_executor()
    res = ex.execute(Action("open_app", {"name": "Notes"}))
    assert res.ok and launched == [("Notes", "macos")] and "Opened Notes" in res.text
    assert not ex.execute(Action("open_app", {})).ok


def test_launch_app_on_macos_runs_open_and_reports_missing_apps(monkeypatch):
    import subprocess

    from voicenav import executor

    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        if cmd[-1] == "Nope":
            return SimpleNamespace(returncode=1, stderr="Unable to find application named 'Nope'", stdout="")
        return SimpleNamespace(returncode=0, stderr="", stdout="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    executor.launch_app("Notes", "macos")
    assert calls[-1] == ["open", "-a", "Notes"]
    with pytest.raises(RuntimeError, match="Unable to find application"):
        executor.launch_app("Nope", "macos")


def test_open_app_sequences_can_become_routines():
    from voicenav.learning import replayable

    assert replayable([{"name": "open_app", "input": {"name": "Notes"}}, {"name": "screenshot", "input": {}}]) == [
        {"name": "open_app", "input": {"name": "Notes"}}
    ]
