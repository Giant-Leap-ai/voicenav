from __future__ import annotations

import io
from typing import Any

import pytest
from PIL import Image

from voicenav.actions import Action, ActionResult, ScreenInfo
from voicenav.executor import Executor
from voicenav.providers.base import GoalProvider, GoalSession, Turn


def png(w: int = 64, h: int = 40, color=(10, 20, 30)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="PNG")
    return buf.getvalue()


class FakeExecutor(Executor):
    def __init__(self, fail: set[str] | None = None):
        self.screen = ScreenInfo(1280, 800, "macos")
        self.ran: list[Action] = []
        self.fail = fail or set()
        self.screenshots = 0

    def screenshot(self) -> bytes:
        self.screenshots += 1
        return png()

    def execute(self, action: Action) -> ActionResult:
        self.ran.append(action)
        if action.name in self.fail:
            return ActionResult.failure(action, "boom")
        if action.name in ("screenshot", "zoom"):
            return ActionResult(action=action, image_png=png())
        return ActionResult(action=action, text="OK")


class ScriptedSession(GoalSession):
    """Plays back a list of Turns; records what it was given."""

    def __init__(self, turns: list[Turn]):
        self.turns = list(turns)
        self.started_with: str | None = None
        self.results: list[list[ActionResult]] = []
        self.replies: list[str] = []

    def _next(self) -> Turn:
        return self.turns.pop(0) if self.turns else Turn(done=True, message="Done.")

    def start(self, goal: str) -> Turn:
        self.started_with = goal
        return self._next()

    def resume(self, results: list[ActionResult]) -> Turn:
        self.results.append(results)
        return self._next()

    def reply(self, text: str) -> Turn:
        self.replies.append(text)
        return self._next()


class ScriptedProvider(GoalProvider):
    def __init__(self, name: str, turns: list[Turn], is_cloud: bool = False):
        self.name = name
        self.is_cloud = is_cloud
        self._turns = turns
        self.sessions: list[ScriptedSession] = []

    def new_session(self, screen, capture) -> GoalSession:
        s = ScriptedSession(self._turns)
        self.sessions.append(s)
        return s


def act(name: str, i: int = 0, **inp: Any) -> Action:
    return Action(name=name, input=inp, id=f"t{i}")


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICENAV_HOME", str(tmp_path))
    return tmp_path
