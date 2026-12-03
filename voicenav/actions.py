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
EXTRA_ACTIONS: frozenset[str] = frozenset({"open_app"})
ALL_ACTIONS: frozenset[str] = COMPUTER_MEMBERS | EXTRA_ACTIONS

# Members whose result must carry an image.
IMAGE_MEMBERS: frozenset[str] = frozenset({"screenshot", "zoom"})


@dataclass(frozen=True)
class Action:
    """One thing to do on the computer, in the model's screenshot coordinate space."""

    name: str
    input: dict[str, Any] = field(default_factory=dict)
    id: str | None = None  # the backend's call id, echoed back on the result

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

    @classmethod
    def failure(cls, action: Action, error: str) -> "ActionResult":
        return cls(action=action, ok=False, error=error)


@dataclass(frozen=True)
class ScreenInfo:
    """The coordinate space the model sees: the size of the screenshots we send it."""

    width: int
    height: int
    platform: str  # "macos", "windows" or "linux"
