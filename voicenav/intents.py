"""Deterministic fast path for requests that need no model at all.

"open Notes", "launch Safari", "switch to Mail" become a single ``open_app`` action. If
the app isn't found, the request falls through to the next backend (usually Claude) with
a note saying what was tried.
"""

from __future__ import annotations

import re

from .actions import Action, ActionResult, ScreenInfo
from .learning import normalize_utterance
from .providers.base import CaptureFn, GoalProvider, GoalSession, Turn

_OPEN = re.compile(
    r"^(?:open|launch|start|run|switch to|bring up|show me|show)\s+(?:up\s+)?(?:the\s+|my\s+)?"
    r"(?P<name>[a-z0-9][a-z0-9 .'&+-]{0,40}?)(?:\s+(?:app|application|program))?$"
)
# Things that look like "open X" but are not an app name.
_NOT_APPS = re.compile(r"\b(?:file|folder|document|tab|window|website|page|link|email|message|settings for)\b|\.com\b|/")


def match_open_app(utterance: str) -> str | None:
    """The app name if ``utterance`` is just "open <app>", else None."""
    key = normalize_utterance(utterance)
    m = _OPEN.match(key)
    if not m:
        return None
    name = m.group("name").strip()
    if (
        not name
        or _NOT_APPS.search(name)
        or _NOT_APPS.search(utterance.lower())
        or re.search(r"\b(?:and|then)\b", name)
        or len(name.split()) > 4
    ):
        return None
    # Keep the user's own capitalisation when they typed it; otherwise title-case it.
    original = re.search(re.escape(name), utterance, flags=re.I)
    return original.group(0) if original and original.group(0) != name else name.title()


class IntentSession(GoalSession):
    def __init__(self) -> None:
        self._name = ""

    def start(self, goal: str) -> Turn:
        name = match_open_app(goal)
        if name is None:
            return Turn(done=True, failed=True, message="")  # decline
        self._name = name
        return Turn(actions=[Action(name="open_app", input={"name": name}, id="intent-0")])

    def resume(self, results: list[ActionResult]) -> Turn:
        r = results[0] if results else None
        if r is None or not r.ok:
            why = r.error if r is not None else "not run"
            return Turn(done=True, failed=True, message=f"Couldn't open an app called {self._name}: {why}")
        return Turn(done=True, message=f"Opened {self._name}.")

    def reply(self, text: str) -> Turn:
        return Turn(done=True, failed=True, message="")


class IntentProvider(GoalProvider):
    name = "intent"
    is_cloud = False

    def new_session(self, screen: ScreenInfo, capture: CaptureFn) -> GoalSession:
        return IntentSession()
