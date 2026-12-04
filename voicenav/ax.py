"""Python side of the macOS accessibility helper (``axhelper/``, Swift).

The helper reads the Accessibility (AX) tree of any app: buttons, fields, rows and menus
with their labels, values and frames. That lets the app act on named elements instead of
screenshot coordinates, which is faster (no image round trip), more reliable (no missed
clicks) and makes click routines safe to replay: a routine stores *which* element to press
(a locator), and replay fails cleanly if that element isn't there.

The helper runs as one long-lived child process speaking JSON lines on stdin/stdout. If it
isn't built, or this isn't a Mac, ``AXClient.discover()`` returns None and everything falls
back to screenshots.
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Sequence

TEXT_INPUT_ROLES = frozenset({"AXTextField", "AXTextArea", "AXComboBox", "AXSearchField"})
# Roles whose subrole says more than the role ("CloseButton", "SearchField", "Dialog").
_SUBROLE_WINS = frozenset({"AXButton", "AXTextField", "AXWindow"})
# Locator keys that identify the element; the rest is bookkeeping.
_LOCATOR_BOOKKEEPING = ("count",)
# Errors a locator replay can outlast by waiting a moment (a window still opening).
RETRYABLE = frozenset({"not_found", "no_window", "stale"})


class AXError(RuntimeError):
    def __init__(self, code: str, message: str, data: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.data = data or {}


def default_helper_cmd() -> list[str] | None:
    """Where the built helper is: $VOICENAV_AX_HELPER, then axhelper/.build, then PATH."""
    env = os.environ.get("VOICENAV_AX_HELPER")
    if env:
        return [env]
    root = Path(__file__).resolve().parent.parent / "axhelper" / ".build"
    for candidate in (root / "release" / "voicenav-ax", root / "debug" / "voicenav-ax"):
        if candidate.exists():
            return [str(candidate)]
    found = shutil.which("voicenav-ax")
    return [found] if found else None


class AXClient:
    """JSON-lines client for the helper. Not thread-safe; voicenav calls it from one thread."""

    def __init__(self, cmd: Sequence[str], *, timeout: float = 6.0):
        self.cmd = list(cmd)
        self.timeout = timeout
        self._proc: subprocess.Popen[str] | None = None
        self._lines: queue.Queue[str | None] | None = None
        self._next_id = 0

    @classmethod
    def discover(cls) -> "AXClient | None":
        """A working client, or None when there is no helper (not a Mac, not built, disabled)."""
        if sys.platform != "darwin" or os.environ.get("VOICENAV_AX", "1") == "0":
            return None
        cmd = default_helper_cmd()
        if cmd is None:
            return None
        client = cls(cmd)
        try:
            client.call("ping")
        except (AXError, OSError):
            client.close()
            return None
        return client

    # -- process -------------------------------------------------------------------

    def _start(self) -> None:
        self._proc = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        lines: queue.Queue[str | None] = queue.Queue()
        stdout = self._proc.stdout

        def pump() -> None:
            assert stdout is not None
            for line in stdout:
                lines.put(line)
            lines.put(None)

        threading.Thread(target=pump, name="voicenav-ax-reader", daemon=True).start()
        self._lines = lines

    def _kill(self) -> None:
        if self._proc is not None:
            try:
                self._proc.kill()
                self._proc.wait(timeout=2)
            except Exception:  # pragma: no cover - best effort
                pass
        self._proc = None
        self._lines = None

    def close(self) -> None:
        if self._proc is not None and self._proc.stdin is not None:
            try:
                self._proc.stdin.close()
                self._proc.wait(timeout=2)
            except Exception:
                pass
        self._kill()

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    # -- calls ---------------------------------------------------------------------

    def call(self, method: str, **params: Any) -> dict[str, Any]:
        params = {k: v for k, v in params.items() if v is not None}
        for attempt in range(2):
            if not self.alive:
                self._start()
            assert self._proc is not None and self._proc.stdin is not None and self._lines is not None
            self._next_id += 1
            rid = self._next_id
            try:
                self._proc.stdin.write(json.dumps({"id": rid, "method": method, "params": params}) + "\n")
                self._proc.stdin.flush()
            except (BrokenPipeError, OSError):
                # Dead before it saw the request, so nothing happened: safe to start over once.
                self._kill()
                continue
            return self._await(rid, method)
        raise AXError("crashed", "The accessibility helper keeps exiting; rebuild it or set VOICENAV_AX=0.")

    def _await(self, rid: int, method: str) -> dict[str, Any]:
        assert self._lines is not None
        deadline = time.monotonic() + self.timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._kill()
                raise AXError("timeout", f"The accessibility helper took too long on {method}; the app may be busy.")
            try:
                line = self._lines.get(timeout=remaining)
            except queue.Empty:
                continue
            if line is None:
                # Died after receiving the request: it may have acted, so don't resend.
                self._kill()
                raise AXError("crashed", f"The accessibility helper exited during {method}.")
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if msg.get("id") != rid:
                continue
            if "error" in msg:
                err = msg["error"] or {}
                raise AXError(err.get("code", "error"), err.get("message", "accessibility error"), err.get("data"))
            result = msg.get("result")
            return result if isinstance(result, dict) else {"value": result}


# -- presentation ------------------------------------------------------------------


def clean_locator(loc: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in loc.items() if k not in _LOCATOR_BOOKKEEPING}


def role_name(node: dict[str, Any]) -> str:
    role = str(node.get("role", ""))
    sub = str(node.get("subrole", ""))
    if sub and role in _SUBROLE_WINS and sub not in ("AXStandardWindow", "AXUnknown"):
        role = sub
    return role[2:] if role.startswith("AX") else role or "Element"


def node_label(node: dict[str, Any]) -> str:
    for key in ("title", "desc", "label", "placeholder", "identifier"):
        v = node.get(key)
        if v:
            return str(v)
    return ""


def describe_node(node: dict[str, Any]) -> str:
    label = node_label(node)
    return f'{role_name(node)} "{label}"' if label else role_name(node)


def frame_center(frame: Sequence[float] | None) -> tuple[float, float] | None:
    if not frame or len(frame) != 4:
        return None
    x, y, w, h = frame
    return (x + w / 2, y + h / 2)


def render_tree(tree: dict[str, Any], to_model: Callable[[float, float], tuple[int, int]] | None = None) -> str:
    """The tree as compact text for a model: one element per line, indented by depth."""
    app = tree.get("app") or "?"
    window = tree.get("window") or ""
    lines = [f'{app}, window "{window}"' if window else str(app)]
    for n in tree.get("nodes", []):
        parts = [f"[{n.get('id', '?')}]", role_name(n)]
        label = node_label(n)
        if label:
            parts.append(json.dumps(label, ensure_ascii=False))
        value = n.get("value")
        if value and value != label:
            parts.append("= " + json.dumps(str(value), ensure_ascii=False))
        if n.get("enabled") is False:
            parts.append("(disabled)")
        if n.get("focused"):
            parts.append("(focused)")
        center = frame_center(n.get("frame"))
        if center and to_model is not None:
            mx, my = to_model(*center)
            parts.append(f"@{mx},{my}")
        lines.append("  " * min(int(n.get("depth", 0)), 12) + " ".join(parts))
    if tree.get("truncated"):
        lines.append("(more elements not shown: name an app, raise max_elements, or take a screenshot)")
    if len(lines) == 1:
        lines.append("(no accessible elements: this app may draw its own UI; take a screenshot)")
    return "\n".join(lines)


def render_menu(result: dict[str, Any]) -> str:
    path = " > ".join(result.get("path", [])) or "Menu bar"
    if result.get("done"):
        return f"Chose {path} in {result.get('app', 'the app')}."
    items = []
    for it in result.get("items", []):
        s = str(it.get("title", ""))
        if it.get("shortcut"):
            s += f" ({it['shortcut']})"
        if it.get("submenu"):
            s += " >"
        if it.get("enabled") is False:
            s += " [greyed out]"
        items.append(s)
    return f"{path}: " + ("; ".join(items) if items else "(empty)")
