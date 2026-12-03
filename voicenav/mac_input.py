"""Keyboard and modifier-click input for macOS, posted through Quartz with explicit flags.

pyautogui sends a combo like cmd+space as separate key events created with no event
source and no modifier flags. Ordinary typing works that way, but system shortcuts
(Spotlight, app switching, cmd+click) look at the flags on the key or click event itself,
so they never fire. Here every event carries the flags of the modifiers held at that
moment, from a HID-state event source, the way a physical keyboard's events do.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Iterable

# Virtual keycodes of the modifier keys (left-hand ones).
MOD_KEYCODES = {"command": 0x37, "shift": 0x38, "alt": 0x3A, "ctrl": 0x3B, "fn": 0x3F}


class MacInput:
    def __init__(
        self,
        quartz: Any | None = None,
        keymap: dict[str, Any] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        gap: float = 0.012,
    ) -> None:
        if quartz is None:
            import Quartz as quartz  # pyobjc-framework-Quartz, installed with pyautogui on macOS
        if keymap is None:
            from pyautogui import _pyautogui_osx

            keymap = _pyautogui_osx.keyboardMapping
        self.Q = quartz
        self.keymap = keymap
        self._sleep = sleep
        self._gap = gap
        self._src = quartz.CGEventSourceCreate(quartz.kCGEventSourceStateHIDSystemState)
        self.flag_for = {
            "command": quartz.kCGEventFlagMaskCommand,
            "shift": quartz.kCGEventFlagMaskShift,
            "alt": quartz.kCGEventFlagMaskAlternate,
            "ctrl": quartz.kCGEventFlagMaskControl,
            "fn": quartz.kCGEventFlagMaskSecondaryFn,
        }

    # -- helpers -------------------------------------------------------------------

    def keycode(self, key: str) -> int | None:
        if key in MOD_KEYCODES:
            return MOD_KEYCODES[key]
        code = self.keymap.get(key)
        if code is None and len(key) == 1:
            code = self.keymap.get(key.lower())
        return code if isinstance(code, int) else None

    def can_type(self, keys: Iterable[str]) -> bool:
        return all(self.keycode(k) is not None for k in keys)

    def _post_key(self, code: int, down: bool, flags: int) -> None:
        ev = self.Q.CGEventCreateKeyboardEvent(self._src, code, down)
        self.Q.CGEventSetFlags(ev, flags)
        self.Q.CGEventPost(self.Q.kCGHIDEventTap, ev)
        self._sleep(self._gap)

    def _split(self, keys: list[str]) -> tuple[list[str], list[str]]:
        mods = [k for k in keys if k in self.flag_for]
        rest = [k for k in keys if k not in self.flag_for]
        return mods, rest

    # -- keyboard ------------------------------------------------------------------

    def press_modifiers(self, mods: list[str]) -> int:
        flags = 0
        for m in mods:
            flags |= self.flag_for[m]
            self._post_key(MOD_KEYCODES[m], True, flags)
        return flags

    def release_modifiers(self, mods: list[str], flags: int) -> None:
        for m in reversed(mods):
            flags &= ~self.flag_for[m]
            self._post_key(MOD_KEYCODES[m], False, flags)

    def combo(self, keys: list[str]) -> None:
        """Press ``keys`` together, e.g. ["command", "space"], and release them."""
        mods, rest = self._split(keys)
        flags = self.press_modifiers(mods)
        try:
            for k in rest:
                code = self.keycode(k)
                if code is None:
                    raise ValueError(f"no macOS keycode for {k!r}")
                self._post_key(code, True, flags)
                self._post_key(code, False, flags)
        finally:
            self.release_modifiers(mods, flags)

    def hold(self, keys: list[str], seconds: float) -> None:
        mods, rest = self._split(keys)
        flags = self.press_modifiers(mods)
        codes = [self.keycode(k) for k in rest]
        try:
            for code in codes:
                if code is None:
                    raise ValueError("no macOS keycode for one of the held keys")
                self._post_key(code, True, flags)
            self._sleep(seconds)
        finally:
            for code in reversed(codes):
                if code is not None:
                    self._post_key(code, False, flags)
            self.release_modifiers(mods, flags)

    # -- mouse ---------------------------------------------------------------------

    def click(self, x: int, y: int, button: str, clicks: int, mods: list[str]) -> None:
        """Click at logical point (x, y) with modifiers held, e.g. cmd+click."""
        Q = self.Q
        down_t, up_t, btn = {
            "left": (Q.kCGEventLeftMouseDown, Q.kCGEventLeftMouseUp, Q.kCGMouseButtonLeft),
            "right": (Q.kCGEventRightMouseDown, Q.kCGEventRightMouseUp, Q.kCGMouseButtonRight),
            "middle": (Q.kCGEventOtherMouseDown, Q.kCGEventOtherMouseUp, Q.kCGMouseButtonCenter),
        }[button]
        flags = self.press_modifiers([m for m in mods if m in self.flag_for])
        try:
            for n in range(1, clicks + 1):
                for kind in (down_t, up_t):
                    ev = Q.CGEventCreateMouseEvent(self._src, kind, (x, y), btn)
                    Q.CGEventSetIntegerValueField(ev, Q.kCGMouseEventClickState, n)
                    Q.CGEventSetFlags(ev, flags)
                    Q.CGEventPost(Q.kCGHIDEventTap, ev)
                    self._sleep(self._gap)
        finally:
            self.release_modifiers([m for m in mods if m in self.flag_for], flags)


def accessibility_trusted() -> bool | None:
    """Whether this process may post input events (System Settings > Accessibility).
    None when it can't be determined (not macOS)."""
    import ctypes
    import sys

    if sys.platform != "darwin":
        return None
    try:
        lib = ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
        )
        fn = lib.AXIsProcessTrusted
        fn.restype = ctypes.c_bool
        return bool(fn())
    except (OSError, AttributeError):
        return None


def screen_recording_allowed() -> bool | None:
    """Whether this process may capture other apps' windows (Screen Recording)."""
    import ctypes
    import sys

    if sys.platform != "darwin":
        return None
    try:
        lib = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
        fn = lib.CGPreflightScreenCaptureAccess
        fn.restype = ctypes.c_bool
        return bool(fn())
    except (OSError, AttributeError):
        return None
