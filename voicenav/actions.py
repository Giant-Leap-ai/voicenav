"""The action vocabulary shared by every goal-mode backend.

The names and inputs match the member tools of Claude's ``computer_toolset_20260801``
so the cloud backend needs no translation layer. Local backends are prompted to emit
the same vocabulary, which keeps the executor backend-agnostic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

COMPUTER_MEMBERS: frozenset[str] = frozenset(
    {
        "screenshot",
        "zoom",
        "left_click",
        "right_click",
        "middle_click",
        "double_click",
        "triple_click",
        "left_click_drag",
        "mouse_move",
        "left_mouse_down",
        "left_mouse_up",
        "cursor_position",
        "scroll",
        "type",
        "key",
        "hold_key",
        "wait",
    }
)

# Our own actions beyond the toolset. open_app launches or focuses an app by name
# (``open -a`` on macOS) instead of driving a launcher whose shortcut may be rebound.
# The ui_* actions act on the macOS accessibility tree (see ax.py): by element, not pixel.
UI_ACTIONS: frozenset[str] = frozenset({"ui_tree", "ui_press", "ui_set_value", "ui_menu"})
# full_screenshot: the whole screen, when screenshots are cropped to the front window.
# finish: the model ends the goal together with its last batch; the runner handles it and
# only accepts it when every action in that batch worked.
EXTRA_ACTIONS: frozenset[str] = frozenset({"open_app", "full_screenshot", "finish"}) | UI_ACTIONS
ALL_ACTIONS: frozenset[str] = COMPUTER_MEMBERS | EXTRA_ACTIONS

# Members whose result must carry an image.
IMAGE_MEMBERS: frozenset[str] = frozenset({"screenshot", "zoom"})
# Every action whose result is an image, toolset member or not.
IMAGE_ACTIONS: frozenset[str] = IMAGE_MEMBERS | {"full_screenshot"}


@dataclass(frozen=True)
class Action:
    """One thing to do on the computer, in the model's screenshot coordinate space."""

    name: str
    input: dict[str, Any] = field(default_factory=dict)
    id: str | None = None  # the backend's call id, echoed back on the result
    # A position-free equivalent recorded while this action ran (a click on a button becomes
    # "press the button labelled X"). Routines replay this instead of the original.
    replay: "Action | None" = field(default=None, compare=False, repr=False)

    def describe(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in self.input.items())
        return f"{self.name}({args})"


@dataclass
class ActionResult:
    action: Action
    ok: bool = True
    text: str | None = None
    image_png: bytes | None = None
    error: str | None = None
    replay: Action | None = None  # see Action.replay

    @classmethod
    def failure(cls, action: Action, error: str) -> "ActionResult":
        return cls(action=action, ok=False, error=error)


@dataclass(frozen=True)
class ScreenInfo:
    """The coordinate space the model sees: the size of the screenshots we send it."""

    width: int
    height: int
    platform: str  # "macos", "windows" or "linux"
    ax: bool = False  # the accessibility helper is running: ui_* actions work
    crop: bool = False  # screenshots show only the front window; full_screenshot shows everything
