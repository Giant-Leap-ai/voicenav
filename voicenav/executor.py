"""Runs actions on the real computer.

Three coordinate spaces are in play:
- physical pixels: what the screen grabber returns (2x the logical size on Retina),
- logical points: what pyautogui moves and clicks in,
- model space: the downscaled screenshot the backend sees (long edge <= ``max_long_edge``).

Backends only ever see model space; this module converts in both directions.

On macOS, when the accessibility helper is built (see ax.py), the executor also runs the
ui_* actions, which act on named elements, and it ties each plain left click to the element
under the pointer so a routine can replay "press Send" rather than a coordinate.
"""

from __future__ import annotations

import io
import json
import os
import sys
import time
from abc import ABC, abstractmethod
from typing import Any, Callable

from .actions import Action, ActionResult, ScreenInfo
from .ax import RETRYABLE, AXClient, AXError, clean_locator, describe_node, frame_center, render_menu, render_tree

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
        mac_input: Any | None = None,
        launcher: Callable[[str, str], None] | None = None,
        ax: Any | None = None,
        record_elements: bool | None = None,
        locator_wait: float = 2.0,
    ) -> None:
        injected = gui is not None
        if gui is None:
            gui = import_pyautogui()
        self._gui = gui
        self._grab = grab or _mss_grab
        self._sleep = sleep
        self._settle = settle_seconds
        self.platform = platform or current_platform()
        self._launch = launcher or launch_app
        # Quartz input with explicit modifier flags; pyautogui's own combos don't reach
        # system shortcuts on macOS. See mac_input.py.
        self._mac = mac_input
        if self._mac is None and self.platform == "macos" and not injected:
            try:
                from .mac_input import MacInput

                self._mac = MacInput()
            except ImportError:
                self._mac = None
        # Accessibility helper: element-level actions and click-to-element recording.
        self._ax = ax
        self.ax_problem: str | None = None
        if self._ax is None and self.platform == "macos" and not injected:
            self._ax = _discover_ax(self)
        if record_elements is None:
            record_elements = os.environ.get("VOICENAV_AX_RECORD", "1") != "0"
        self._record = record_elements
        self._locator_wait = locator_wait
        self._replay: Action | None = None
        # macOS wheel "clicks" are tiny compared with Windows/Linux.
        self._scroll_unit = scroll_clicks_per_unit or (10 if self.platform == "macos" else 3)

        logical_w, logical_h = gui.size()
        self._logical = (int(logical_w), int(logical_h))
        scale = min(1.0, max_long_edge / max(self._logical))
        self.screen = ScreenInfo(
            width=max(1, round(self._logical[0] * scale)),
            height=max(1, round(self._logical[1] * scale)),
            platform=self.platform,
            ax=self._ax is not None,
        )

    # -- coordinate conversion -----------------------------------------------------

    def describe_scaling(self) -> str:
        try:
            pw, ph = self._grab_physical().size
        except Exception as exc:  # pragma: no cover - diagnostic only
            return f"logical {self._logical[0]}x{self._logical[1]}; capture failed: {exc}"
        return (
            f"physical {pw}x{ph} -> logical {self._logical[0]}x{self._logical[1]} "
            f"-> model {self.screen.width}x{self.screen.height} "
            f"(model x{self._logical[0] / self.screen.width:.2f} = logical, "
            f"logical x{pw / self._logical[0]:.2f} = physical)"
        )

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
        self._replay = None
        try:
            out = handler(action.input)
        except AXError as exc:
            return ActionResult.failure(action, str(exc))
        except Exception as exc:  # report to the model rather than crash the goal
            return ActionResult.failure(action, f"{type(exc).__name__}: {exc}")
        if isinstance(out, bytes):
            return ActionResult(action=action, image_png=out)
        if action.name not in ("screenshot", "zoom", "cursor_position", "wait", "ui_tree"):
            self._sleep(self._settle)
        return ActionResult(action=action, text=out if isinstance(out, str) else "OK", replay=self._replay)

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
        mods = split_combo(inp["text"], self.platform) if inp.get("text") else []
        if button == "left" and clicks == 1 and not mods and xy is not None:
            self._record_element_at(*xy)
        if mods and self._mac is not None:
            x, y = xy if xy is not None else self._gui.position()
            self._mac.click(int(x), int(y), button, clicks, mods)
            return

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
        _paste(text, self._gui, self.platform, self._mac)

    def _do_open_app(self, inp: dict[str, Any]) -> str:
        name = str(inp.get("name", "")).strip()
        if not name:
            raise ValueError("open_app needs a name")
        self._launch(name, self.platform)
        self._sleep(1.0)  # let the window come forward before the next screenshot
        return f"Opened {name}; take a screenshot to confirm it is in front."

    def _do_key(self, inp: dict[str, Any]) -> None:
        keys = split_combo(inp["text"], self.platform)
        repeat = max(1, min(100, int(inp.get("repeat", 1))))
        use_mac = self._mac is not None and self._mac.can_type(keys)
        for _ in range(repeat):
            if use_mac:
                self._mac.combo(keys)
            elif len(keys) == 1:
                self._gui.press(keys[0])
            else:
                self._gui.hotkey(*keys)

    def _do_hold_key(self, inp: dict[str, Any]) -> None:
        keys = split_combo(inp["text"], self.platform)
        duration = min(300.0, float(inp.get("duration", 1)))
        if self._mac is not None and self._mac.can_type(keys):
            self._mac.hold(keys, duration)
            return
        for k in keys:
            self._gui.keyDown(k)
        try:
            self._sleep(duration)
        finally:
            for k in reversed(keys):
                self._gui.keyUp(k)

    def _do_wait(self, inp: dict[str, Any]) -> None:
        self._sleep(min(300.0, float(inp.get("duration", 1))))

    # -- accessibility (ui_*) ------------------------------------------------------

    def _need_ax(self) -> Any:
        if self._ax is None:
            raise AXError(
                "unavailable",
                self.ax_problem or "The accessibility helper isn't available here; use screenshots and clicks.",
            )
        return self._ax

    def _record_element_at(self, lx: int, ly: int) -> None:
        """Before a plain left click: note which element is under the pointer, so the click can
        be replayed later as a press on that element. Only a uniquely labelled element counts."""
        if self._ax is None or not self._record:
            return
        try:
            hit = self._ax.call("hit", x=float(lx), y=float(ly))
        except AXError:
            return
        loc = hit.get("locator")
        if hit.get("actionable") and loc and loc.get("count") == 1:
            self._replay = Action(name="ui_press", input={"locator": clean_locator(loc)})

    def _target(self, inp: dict[str, Any]) -> dict[str, Any]:
        if inp.get("element"):
            return {"element": str(inp["element"])}
        if isinstance(inp.get("locator"), dict):
            return {"locator": inp["locator"]}
        if inp.get("name"):
            return {"name": str(inp["name"]), "app": inp.get("app")}
        raise ValueError("give element (an id from ui_tree) or name")

    def _ax_target_call(self, method: str, inp: dict[str, Any], **extra: Any) -> dict[str, Any]:
        """Call an element method. A replayed locator gets a short grace period, because the
        window it lives in may still be opening."""
        ax = self._need_ax()
        target = self._target(inp)
        record = "locator" not in target and self._record
        tries = max(1, int(self._locator_wait / 0.15)) if "locator" in target else 1
        for i in range(tries):
            try:
                return ax.call(method, want_locator=record or None, **target, **extra)
            except AXError as exc:
                if exc.code not in RETRYABLE or i == tries - 1 or "locator" not in target:
                    raise
                self._sleep(0.15)
        raise AssertionError("unreachable")

    def _remember(self, name: str, inp: dict[str, Any], res: dict[str, Any], **extra: Any) -> None:
        if "locator" in inp:
            return  # already position-free; the action itself is the replay
        loc = res.get("locator")
        if loc and loc.get("count") == 1:
            self._replay = Action(name=name, input={"locator": clean_locator(loc), **extra})

    def _do_ui_tree(self, inp: dict[str, Any]) -> str:
        tree = self._need_ax().call(
            "tree",
            app=inp.get("app") or None,
            scope=inp.get("scope") or "window",
            max_nodes=int(inp.get("max_elements", 200)),
        )
        return render_tree(tree, self.to_model)

    def _do_ui_press(self, inp: dict[str, Any]) -> str:
        try:
            res = self._ax_target_call("press", inp)
        except AXError as exc:
            center = frame_center(exc.data.get("frame")) if exc.code == "no_action" else None
            if center is None:
                raise
            # No press action (a custom-drawn control): click the middle of its current frame.
            # Still element-targeted, because the frame was looked up just now.
            x, y = round(center[0]), round(center[1])
            self._gui.click(x=x, y=y, button="left", clicks=1, interval=0.05)
            return f"{exc} Clicked the middle of it instead; check it worked."
        self._remember("ui_press", inp, res)
        what = describe_node(res.get("element", {}))
        verb = {"AXFocused": "Focused", "AXSelected": "Selected"}.get(res.get("done", ""), "Pressed")
        note = f" {res['note']}" if res.get("note") else ""
        return f"{verb} {what}.{note}"

    def _do_ui_set_value(self, inp: dict[str, Any]) -> str:
        text = inp.get("text")
        if text is None:
            raise ValueError("ui_set_value needs text")
        res = self._ax_target_call("set_value", inp, text=str(text))
        self._remember("ui_set_value", inp, res, text=str(text))
        node = res.get("element", {})
        return f"Set {describe_node(node)} to {json.dumps(node.get('value', text), ensure_ascii=False)}."

    def _do_ui_menu(self, inp: dict[str, Any]) -> str:
        path = inp.get("path") or []
        if isinstance(path, str):
            path = [p.strip() for p in path.split(">") if p.strip()]
        res = self._need_ax().call("menu", app=inp.get("app") or None, path=[str(p) for p in path])
        return render_menu(res)


def _discover_ax(ex: "PyAutoGUIExecutor") -> Any | None:
    client = AXClient.discover()
    if client is None:
        return None
    try:
        trusted = client.call("ping").get("trusted")
    except AXError:
        trusted = False
    if not trusted:
        ex.ax_problem = "Accessibility is off for this terminal, so ui_* actions can't run."
        client.close()
        return None
    return client


class DryRunExecutor(Executor):
    """Takes real screenshots but only logs what it would have done."""

    def __init__(self, inner: Executor, log: Callable[[str], None] = print) -> None:
        self._inner = inner
        self._log = log
        self.screen = inner.screen

    def screenshot(self) -> bytes:
        return self._inner.screenshot()

    def execute(self, action: Action) -> ActionResult:
        if action.name in ("screenshot", "zoom", "cursor_position", "ui_tree"):
            return self._inner.execute(action)
        if action.name == "ui_menu" and not (action.input.get("path") or []):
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


def launch_app(name: str, platform: str) -> None:
    """Open or bring forward an app by name, without going through any launcher UI."""
    import shutil
    import subprocess

    if platform == "macos":
        proc = subprocess.run(["open", "-a", name], capture_output=True, text=True, timeout=30)
        if proc.returncode != 0:
            msg = (proc.stderr or proc.stdout).strip() or f"open -a exited {proc.returncode}"
            raise RuntimeError(f"{msg}. Check the exact app name, or open it another way.")
    elif platform == "windows":
        subprocess.run(["cmd", "/c", "start", "", name], check=True, timeout=30)
    else:
        if shutil.which("gtk-launch"):
            proc = subprocess.run(["gtk-launch", name.lower()], capture_output=True, text=True, timeout=30)
            if proc.returncode == 0:
                return
        exe = shutil.which(name) or shutil.which(name.lower())
        if exe is None:
            raise RuntimeError(f"No application named {name!r} found.")
        subprocess.Popen([exe], start_new_session=True)


def _paste(text: str, gui: Any, platform: str, mac: Any | None = None) -> None:
    import subprocess

    if platform == "macos":
        subprocess.run(["pbcopy"], input=text.encode("utf-8"), check=True)
        if mac is not None:
            mac.combo(["command", "v"])
        else:
            gui.hotkey("command", "v")
    elif platform == "windows":
        subprocess.run(["clip"], input=text.encode("utf-16le"), check=True)
        gui.hotkey("ctrl", "v")
    else:
        subprocess.run(["xclip", "-selection", "clipboard"], input=text.encode("utf-8"), check=True)
        gui.hotkey("ctrl", "v")
