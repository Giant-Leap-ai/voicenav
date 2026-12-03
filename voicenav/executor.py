"""Runs actions on the real computer.

Three coordinate spaces are in play:
- physical pixels: what the screen grabber returns (2x the logical size on Retina),
- logical points: what pyautogui moves and clicks in,
- model space: the downscaled screenshot the backend sees (long edge <= ``max_long_edge``).

Backends only ever see model space; this module converts in both directions.
"""

from __future__ import annotations

import io
import sys
import time
from abc import ABC, abstractmethod
from typing import Any, Callable

from .actions import Action, ActionResult, ScreenInfo

MAX_ZOOM_EDGE = 2576  # the model's long-edge image limit
DEFAULT_LONG_EDGE = 1280


def current_platform() -> str:
    if sys.platform == "darwin":
        return "macos"
    if sys.platform.startswith("win"):
        return "windows"
    return "linux"


# xdotool/X11-style names Claude tends to use -> pyautogui key names.
_KEY_ALIASES = {
    "return": "enter",
    "kp_enter": "enter",
    "escape": "esc",
    "page_up": "pageup",
    "prior": "pageup",
    "page_down": "pagedown",
    "next": "pagedown",
    "backspace": "backspace",
    "back_space": "backspace",
    "del": "delete",
    "caps_lock": "capslock",
    "control": "ctrl",
    "control_l": "ctrl",
    "control_r": "ctrl",
    "ctrl_l": "ctrl",
    "ctrl_r": "ctrl",
    "shift_l": "shift",
    "shift_r": "shift",
    "alt_l": "alt",
    "alt_r": "alt",
    "option": "alt",
    "opt": "alt",
    "arrowup": "up",
    "arrowdown": "down",
    "arrowleft": "left",
    "arrowright": "right",
    "spacebar": "space",
    " ": "space",
    "plus": "+",
    "minus": "-",
    "print": "printscreen",
}


def map_key(name: str, platform: str) -> str:
    k = name.strip().lower()
    if k in ("super", "super_l", "super_r", "cmd", "command", "meta", "win", "windows"):
        return "command" if platform == "macos" else "win"
    return _KEY_ALIASES.get(k, k)


def split_combo(combo: str, platform: str) -> list[str]:
    # "ctrl+plus" style is handled by alias; a bare "+" key stays a single key.
    if combo.strip() == "+":
        return ["+"]
    return [map_key(part, platform) for part in combo.split("+") if part.strip()]


class Executor(ABC):
    screen: ScreenInfo

    @abstractmethod
    def screenshot(self) -> bytes:
        """PNG of the whole screen in model space."""

    @abstractmethod
    def execute(self, action: Action) -> ActionResult: ...


class PyAutoGUIExecutor(Executor):
    """Drives the mouse and keyboard with pyautogui and grabs the screen with mss.

    ``gui`` and ``grab`` are injectable for tests: ``grab()`` returns a PIL image in
    physical pixels.
    """

    def __init__(
        self,
        *,
        gui: Any | None = None,
        grab: Callable[[], Any] | None = None,
        max_long_edge: int = DEFAULT_LONG_EDGE,
        platform: str | None = None,
        scroll_clicks_per_unit: int | None = None,
        sleep: Callable[[float], None] = time.sleep,
        settle_seconds: float = 0.15,
    ) -> None:
        if gui is None:
            gui = import_pyautogui()
        self._gui = gui
        self._grab = grab or _mss_grab
        self._sleep = sleep
        self._settle = settle_seconds
        self.platform = platform or current_platform()
        # macOS wheel "clicks" are tiny compared with Windows/Linux.
        self._scroll_unit = scroll_clicks_per_unit or (10 if self.platform == "macos" else 3)

        logical_w, logical_h = gui.size()
        self._logical = (int(logical_w), int(logical_h))
        scale = min(1.0, max_long_edge / max(self._logical))
        self.screen = ScreenInfo(
            width=max(1, round(self._logical[0] * scale)),
            height=max(1, round(self._logical[1] * scale)),
            platform=self.platform,
        )

    # -- coordinate conversion -----------------------------------------------------

    def to_logical(self, x: float, y: float) -> tuple[int, int]:
        lx = round(x * self._logical[0] / self.screen.width)
        ly = round(y * self._logical[1] / self.screen.height)
        return (min(max(lx, 0), self._logical[0] - 1), min(max(ly, 0), self._logical[1] - 1))

    def to_model(self, lx: float, ly: float) -> tuple[int, int]:
        return (
            round(lx * self.screen.width / self._logical[0]),
            round(ly * self.screen.height / self._logical[1]),
        )

    # -- screen --------------------------------------------------------------------

    def _grab_physical(self) -> Any:
        return self._grab()

    def screenshot(self) -> bytes:
        img = self._grab_physical()
        if img.size != (self.screen.width, self.screen.height):
            from PIL import Image

            img = img.resize((self.screen.width, self.screen.height), Image.LANCZOS)
        return _to_png(img)

    def _zoom(self, region: list[float]) -> bytes:
        x0, y0, x1, y1 = (float(v) for v in region)
        if x1 <= x0 or y1 <= y0:
            raise ValueError("region must be [x0, y0, x1, y1] with x1 > x0 and y1 > y0")
        img = self._grab_physical()
        pw, ph = img.size
        sx, sy = pw / self.screen.width, ph / self.screen.height
        box = (
            max(0, int(x0 * sx)),
            max(0, int(y0 * sy)),
            min(pw, int(round(x1 * sx))),
            min(ph, int(round(y1 * sy))),
        )
        crop = img.crop(box)
        longest = max(crop.size)
        if longest > MAX_ZOOM_EDGE:
            from PIL import Image

            f = MAX_ZOOM_EDGE / longest
            crop = crop.resize((max(1, int(crop.width * f)), max(1, int(crop.height * f))), Image.LANCZOS)
        return _to_png(crop)

    # -- actions -------------------------------------------------------------------

    def execute(self, action: Action) -> ActionResult:
        handler = getattr(self, "_do_" + action.name, None)
        if handler is None:
            return ActionResult.failure(action, f"Action {action.name!r} is not supported here.")
        try:
            out = handler(action.input)
        except Exception as exc:  # report to the model rather than crash the goal
            return ActionResult.failure(action, f"{type(exc).__name__}: {exc}")
        if isinstance(out, bytes):
            return ActionResult(action=action, image_png=out)
        if action.name not in ("screenshot", "zoom", "cursor_position", "wait"):
            self._sleep(self._settle)
        return ActionResult(action=action, text=out if isinstance(out, str) else "OK")

    def _xy(self, inp: dict[str, Any], key: str = "coordinate") -> tuple[int, int] | None:
        c = inp.get(key)
        if c is None:
            return None
        if len(c) != 2:
            raise ValueError(f"{key} must be [x, y]")
        return self.to_logical(c[0], c[1])

    def _with_modifiers(self, inp: dict[str, Any], fn: Callable[[], None]) -> None:
        mods = split_combo(inp["text"], self.platform) if inp.get("text") else []
        for m in mods:
            self._gui.keyDown(m)
        try:
            fn()
        finally:
            for m in reversed(mods):
                self._gui.keyUp(m)

    def _click(self, inp: dict[str, Any], button: str, clicks: int) -> None:
        xy = self._xy(inp)

        def go() -> None:
            if xy is None:
                self._gui.click(button=button, clicks=clicks, interval=0.05)
            else:
                self._gui.click(x=xy[0], y=xy[1], button=button, clicks=clicks, interval=0.05)

        self._with_modifiers(inp, go)

    def _do_screenshot(self, inp: dict[str, Any]) -> bytes:
        return self.screenshot()

    def _do_zoom(self, inp: dict[str, Any]) -> bytes:
        return self._zoom(inp["region"])

    def _do_left_click(self, inp: dict[str, Any]) -> None:
        self._click(inp, "left", 1)

    def _do_right_click(self, inp: dict[str, Any]) -> None:
        self._click(inp, "right", 1)

    def _do_middle_click(self, inp: dict[str, Any]) -> None:
        self._click(inp, "middle", 1)

    def _do_double_click(self, inp: dict[str, Any]) -> None:
        self._click(inp, "left", 2)

    def _do_triple_click(self, inp: dict[str, Any]) -> None:
        self._click(inp, "left", 3)

    def _do_left_click_drag(self, inp: dict[str, Any]) -> None:
        start = self._xy(inp, "start_coordinate")
        end = self._xy(inp)
        if start is None or end is None:
            raise ValueError("left_click_drag needs start_coordinate and coordinate")

        def go() -> None:
            self._gui.moveTo(*start)
            self._gui.mouseDown(button="left")
            try:
                self._gui.moveTo(*end, duration=0.3)
            finally:
                self._gui.mouseUp(button="left")

        self._with_modifiers(inp, go)

    def _do_mouse_move(self, inp: dict[str, Any]) -> None:
        xy = self._xy(inp)
        if xy is None:
            raise ValueError("mouse_move needs coordinate")
        self._gui.moveTo(*xy)

    def _do_left_mouse_down(self, inp: dict[str, Any]) -> None:
        self._gui.mouseDown(button="left")

    def _do_left_mouse_up(self, inp: dict[str, Any]) -> None:
        self._gui.mouseUp(button="left")

    def _do_cursor_position(self, inp: dict[str, Any]) -> str:
        lx, ly = self._gui.position()
        x, y = self.to_model(lx, ly)
        return f"[{x}, {y}]"

    def _do_scroll(self, inp: dict[str, Any]) -> None:
        direction = inp.get("scroll_direction", "down")
        amount = int(inp.get("scroll_amount", 3)) * self._scroll_unit
        xy = self._xy(inp)

        def go() -> None:
            if xy is not None:
                self._gui.moveTo(*xy)
            if direction == "up":
                self._gui.scroll(amount)
            elif direction == "down":
                self._gui.scroll(-amount)
            elif direction == "left":
                self._gui.hscroll(-amount)
            elif direction == "right":
                self._gui.hscroll(amount)
            else:
                raise ValueError(f"unknown scroll_direction {direction!r}")

        self._with_modifiers(inp, go)

    def _do_type(self, inp: dict[str, Any]) -> None:
        text = inp.get("text", "")
        if text.isascii():
            self._gui.write(text, interval=0.01)
            return
        # pyautogui.write drops non-ASCII; paste those through the clipboard instead.
        _paste(text, self._gui, self.platform)

    def _do_key(self, inp: dict[str, Any]) -> None:
        keys = split_combo(inp["text"], self.platform)
        repeat = max(1, min(100, int(inp.get("repeat", 1))))
        for _ in range(repeat):
            if len(keys) == 1:
                self._gui.press(keys[0])
            else:
                self._gui.hotkey(*keys)

    def _do_hold_key(self, inp: dict[str, Any]) -> None:
        keys = split_combo(inp["text"], self.platform)
        duration = min(300.0, float(inp.get("duration", 1)))
        for k in keys:
            self._gui.keyDown(k)
        try:
            self._sleep(duration)
        finally:
            for k in reversed(keys):
                self._gui.keyUp(k)

    def _do_wait(self, inp: dict[str, Any]) -> None:
        self._sleep(min(300.0, float(inp.get("duration", 1))))


class DryRunExecutor(Executor):
    """Takes real screenshots but only logs what it would have done."""

    def __init__(self, inner: Executor, log: Callable[[str], None] = print) -> None:
        self._inner = inner
        self._log = log
        self.screen = inner.screen

    def screenshot(self) -> bytes:
        return self._inner.screenshot()

    def execute(self, action: Action) -> ActionResult:
        if action.name in ("screenshot", "zoom", "cursor_position"):
            return self._inner.execute(action)
        self._log(f"[dry run] {action.describe()}")
        return ActionResult(action=action, text="OK (dry run: not actually performed)")


def import_pyautogui() -> Any:
    """Import pyautogui, surviving Linux Pythons without tkinter.

    pyautogui imports its optional ``mouseinfo`` helper, which calls ``sys.exit`` when
    tkinter is missing on Linux. We never use mouseinfo, so stand in an empty module.
    """
    try:
        import pyautogui
    except SystemExit:
        import types

        sys.modules.pop("pyautogui", None)
        sys.modules["mouseinfo"] = types.ModuleType("mouseinfo")
        import pyautogui
    pyautogui.PAUSE = 0.05
    return pyautogui


def _to_png(img: Any) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False)
    return buf.getvalue()


def _mss_grab() -> Any:
    import mss
    from PIL import Image

    factory = getattr(mss, "MSS", None) or mss.mss
    with factory() as sct:
        mon = sct.monitors[1]  # primary display
        shot = sct.grab(mon)
        return Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")


def _paste(text: str, gui: Any, platform: str) -> None:
    import subprocess

    if platform == "macos":
        subprocess.run(["pbcopy"], input=text.encode("utf-8"), check=True)
        gui.hotkey("command", "v")
    elif platform == "windows":
        subprocess.run(["clip"], input=text.encode("utf-16le"), check=True)
        gui.hotkey("ctrl", "v")
    else:
        subprocess.run(["xclip", "-selection", "clipboard"], input=text.encode("utf-8"), check=True)
        gui.hotkey("ctrl", "v")
