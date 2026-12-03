from __future__ import annotations

import io

from PIL import Image

from voicenav.actions import Action
from voicenav.executor import DryRunExecutor, PyAutoGUIExecutor, map_key, split_combo


class FakeGUI:
    def __init__(self, size=(1440, 900)):
        self._size = size
        self.calls = []
        self.pos = (0, 0)

    def size(self):
        return self._size

    def position(self):
        return self.pos

    def __getattr__(self, name):
        def rec(*a, **k):
            self.calls.append((name, a, k))
        return rec


def retina_grab():
    return Image.new("RGB", (2880, 1800), (255, 255, 255))


def make(platform="macos", size=(1440, 900)):
    gui = FakeGUI(size)
    ex = PyAutoGUIExecutor(gui=gui, grab=retina_grab, platform=platform, sleep=lambda s: None)
    return gui, ex


def test_model_space_fits_long_edge_and_keeps_aspect():
    _, ex = make()
    assert (ex.screen.width, ex.screen.height) == (1280, 800)
    img = Image.open(io.BytesIO(ex.screenshot()))
    assert img.size == (1280, 800)


def test_small_screens_are_not_upscaled():
    _, ex = make(size=(1024, 768))
    assert (ex.screen.width, ex.screen.height) == (1024, 768)


def test_click_maps_model_coords_to_logical_points():
    gui, ex = make()
    res = ex.execute(Action("left_click", {"coordinate": [640, 400]}))
    assert res.ok
    name, _, kw = gui.calls[-1]
    assert name == "click" and (kw["x"], kw["y"]) == (720, 450) and kw["clicks"] == 1


def test_click_with_modifiers_holds_and_releases_keys():
    gui, ex = make()
    ex.execute(Action("left_click", {"coordinate": [1, 1], "text": "shift+cmd"}))
    names = [(c[0], c[1]) for c in gui.calls]
    assert names[0] == ("keyDown", ("shift",)) and names[1] == ("keyDown", ("command",))
    assert names[-2:] == [("keyUp", ("command",)), ("keyUp", ("shift",))]


def test_double_and_right_click():
    gui, ex = make()
    ex.execute(Action("double_click", {"coordinate": [0, 0]}))
    assert gui.calls[-1][2]["clicks"] == 2
    ex.execute(Action("right_click", {}))
    assert gui.calls[-1][2] == {"button": "right", "clicks": 1, "interval": 0.05}


def test_zoom_crops_full_resolution():
    _, ex = make()
    res = ex.execute(Action("zoom", {"region": [0, 0, 640, 400]}))
    assert Image.open(io.BytesIO(res.image_png)).size == (1440, 900)  # physical pixels


def test_cursor_position_is_reported_in_model_space():
    gui, ex = make()
    gui.pos = (720, 450)
    assert ex.execute(Action("cursor_position", {})).text == "[640, 400]"


def test_keys_and_combos():
    assert map_key("Return", "macos") == "enter"
    assert map_key("super", "linux") == "win"
    assert split_combo("cmd+shift+t", "macos") == ["command", "shift", "t"]
    assert split_combo("ctrl+plus", "linux") == ["ctrl", "+"]
    gui, ex = make()
    ex.execute(Action("key", {"text": "cmd+space"}))
    assert gui.calls[-1][:2] == ("hotkey", ("command", "space"))
    ex.execute(Action("key", {"text": "Down", "repeat": 3}))
    assert [c[:2] for c in gui.calls[-3:]] == [("press", ("down",))] * 3


def test_scroll_direction_and_scale():
    gui, ex = make()
    ex.execute(Action("scroll", {"scroll_direction": "down", "scroll_amount": 2}))
    assert gui.calls[-1][:2] == ("scroll", (-20,))
    ex.execute(Action("scroll", {"scroll_direction": "left", "scroll_amount": 1, "coordinate": [10, 10]}))
    assert gui.calls[-1][:2] == ("hscroll", (-10,))


def test_drag_releases_button():
    gui, ex = make()
    ex.execute(Action("left_click_drag", {"start_coordinate": [0, 0], "coordinate": [100, 100]}))
    assert [c[0] for c in gui.calls][-4:] == ["moveTo", "mouseDown", "moveTo", "mouseUp"]


def test_errors_are_returned_not_raised():
    _, ex = make()
    assert not ex.execute(Action("mouse_move", {})).ok
    assert not ex.execute(Action("teleport", {})).ok
    assert not ex.execute(Action("zoom", {"region": [5, 5, 1, 1]})).ok


def test_dry_run_does_not_touch_input():
    gui, ex = make()
    logs = []
    dry = DryRunExecutor(ex, log=logs.append)
    assert dry.execute(Action("left_click", {"coordinate": [1, 1]})).ok
    assert gui.calls == [] and "left_click" in logs[0]
    assert dry.execute(Action("screenshot", {})).image_png
