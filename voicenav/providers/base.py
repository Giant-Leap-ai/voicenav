"""The provider interface goal mode is built on.

A provider turns a spoken goal plus what is on screen into actions. Each goal gets its
own ``GoalSession`` that holds whatever conversation state the backend needs. The runner
only ever talks to these two classes, so a cloud or local backend plugs in by
implementing them.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable

from ..actions import Action, ActionResult, ScreenInfo

CaptureFn = Callable[[], bytes]


@dataclass
class Turn:
    """What the backend wants next.

    ``actions`` empty and ``done`` True means the backend has finished (or is asking the
    user something, in ``message``). ``failed`` means it cannot continue.
    """

    actions: list[Action] = field(default_factory=list)
    done: bool = False
    message: str = ""
    failed: bool = False


class GoalSession(ABC):
    """One goal's conversation with a backend."""

    @abstractmethod
    def start(self, goal: str) -> Turn:
        """Begin working on ``goal``."""

    @abstractmethod
    def resume(self, results: list[ActionResult]) -> Turn:
        """Report the results of the last turn's actions, in order, and get the next turn."""

    @abstractmethod
    def reply(self, text: str) -> Turn:
        """Pass the user's spoken answer after the backend finished with a question."""


class GoalProvider(ABC):
    name: str = "provider"
    # True when the data this backend sends leaves the machine.
    is_cloud: bool = False

    @abstractmethod
    def new_session(self, screen: ScreenInfo, capture: CaptureFn) -> GoalSession:
        """Create a session for one goal. ``capture`` returns a PNG screenshot in the
        model coordinate space described by ``screen``."""


class ProviderError(RuntimeError):
    pass


SYSTEM_PROMPT = """\
You operate a {platform} computer for a user who controls it entirely by voice and cannot \
use a mouse or keyboard. They speak a goal; you carry it out with the computer tools.

How to work:
- {check_line}
- To open or switch to an app, use open_app with the app's name. It is faster and more \
reliable than any launcher. Only if it fails, try {launcher}, and take a screenshot to \
check what actually opened: the user may have rebound that shortcut to another app.
- Never assume a keyboard shortcut did what it usually does; {shortcut_check}.
- Prefer keyboard shortcuts over long chains of clicks.
- Coordinates are pixels in the {width}x{height} screenshots you receive.{crop_note}
- After every action the app waits until the screen has settled before reporting back, so \
do not add wait actions to let a click or key press take effect. Use wait only for something \
genuinely slow, such as a web page or a download still loading.
- Batch several actions in one turn when you are confident of the outcome (for example: \
click a field, type, press Return), then {batch_check}.
- Stay on the user's goal. Do not change settings, close windows or open apps the goal \
does not need.

Before anything that cannot be undone or that speaks for the user (sending a message or \
email, posting, buying, paying, deleting files, submitting a form, accepting terms), stop \
and ask for confirmation instead of acting: end your turn with a one-sentence question \
that says exactly what you are about to do. Do the same when the goal is ambiguous.

Your final message is read aloud. When you finish, say in one or two plain sentences what \
you did or what you found. No markdown, lists or URLs unless the user asked for one.\
"""

UI_GUIDE = """

You can also read and act on apps through the macOS accessibility tree, by element rather \
than by pixel: ui_press presses a control by id, ui_set_value fills a text field, ui_menu \
chooses a menu command, ui_tree lists controls. These are faster, cheaper and more reliable \
than screenshots and coordinates, so prefer them for native apps.

You already have the front window's controls: the goal comes with a list, and the last result \
of every batch of actions ends with the list as it is after the screen settled. Act on those \
ids straight away, and check the outcome in that list rather than calling ui_tree or taking a \
screenshot again. Call ui_tree only for another app, the menu bar or a scope the list doesn't \
cover. Use ui_menu with the full path when you know it (for example Format > Font > Bold) instead \
of hunting for a shortcut. Put every step you are sure of into one batch. When that batch \
completes the goal for certain and there is nothing to read back, end it with finish; \
otherwise finish with a short final message once the list shows the goal is done. Fall back \
to screenshots and clicks for web page content, canvases, images, games, or anything the list \
doesn't show.\
"""

CROP_NOTE = (
    " When an app window is in front, screenshots show only that window, so their size changes "
    "with the window; coordinates are always pixels in the most recent screenshot, and its "
    "result says what it shows. To see the menu bar, the Dock, other windows or a menu that "
    "opened outside the window, call full_screenshot."
)

LAUNCHERS = {
    "macos": "Spotlight, cmd+space",
    "windows": "the Start menu, the super key",
    "linux": "the desktop's app launcher, usually the super key",
}


def system_prompt(screen: ScreenInfo) -> str:
    return SYSTEM_PROMPT.format(
        platform={"macos": "macOS", "windows": "Windows", "linux": "Linux"}.get(
            screen.platform, screen.platform
        ),
        launcher=LAUNCHERS.get(screen.platform, "the system app launcher"),
        width=screen.width,
        height=screen.height,
        crop_note=CROP_NOTE if screen.crop else "",
        check_line=(
            "You were given a screenshot and the front window's controls with the goal. Check that "
            "an action worked in the controls list attached to its result; take a screenshot only "
            "when the list can't tell you. Do not assume a click landed."
            if screen.ax else
            "Take a screenshot first unless you were just given one, and again whenever you need "
            "to check that an action worked. Do not assume a click landed."
        ),
        shortcut_check="confirm it in the result" if screen.ax else "confirm with a screenshot",
        batch_check="check the controls list attached to the last result" if screen.ax else "take a screenshot",
    ) + (UI_GUIDE if screen.ax else "")
