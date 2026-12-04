"""Local backend: a vision model served by Ollama, nothing leaves the machine.

Local models have no native computer toolset, so the model is asked for JSON in the same
action vocabulary (constrained with Ollama's ``format`` JSON schema), and every turn
gets a fresh screenshot. Expect it to be slower and less reliable than Claude; its job
is to handle the easy, repeated goals cheaply and privately.
"""

from __future__ import annotations

import base64
import json
import os
import urllib.request
from typing import Any, Callable

from ..actions import ALL_ACTIONS, Action, ActionResult, ScreenInfo
from .base import CaptureFn, GoalProvider, GoalSession, ProviderError, Turn, system_prompt

DEFAULT_HOST = "http://localhost:11434"
DEFAULT_MODEL = "qwen2.5vl:7b"

ACTIONS_HELP = """\
Reply with JSON only: {"actions": [...], "done": bool, "message": str}.
Each action is {"name": <one of the names below>, "input": {...}}:
- left_click / right_click / middle_click / double_click / triple_click: {"coordinate": [x, y]}
- left_click_drag: {"start_coordinate": [x, y], "coordinate": [x, y]}
- mouse_move: {"coordinate": [x, y]}
- scroll: {"scroll_direction": "up"|"down"|"left"|"right", "scroll_amount": n, "coordinate": [x, y]}
- type: {"text": "..."}
- key: {"text": "ctrl+s"}  (keys joined with +; use cmd on macOS)
- wait: {"duration": seconds}
- open_app: {"name": "Notes"}  (opens or focuses an app by name; prefer this to a launcher)
- full_screenshot: {}  (the whole screen, when screenshots show only the front window)
Set "done": true with an empty "actions" list when the goal is finished, or when you need \
to ask the user something; put the sentence to say aloud in "message". You will get a new \
screenshot after your actions run.\
"""

UI_ACTIONS_HELP = """
Accessibility actions (macOS; prefer these to clicking coordinates for native apps):
- ui_tree: {} lists the front window's controls with ids like e12
- ui_press: {"element": "e12"} or {"name": "Save"} presses a control (focuses a text field)
- ui_set_value: {"element": "e12", "text": "..."} replaces a text field's contents
- ui_menu: {"path": ["File", "New Note"]} chooses a menu command; ["File"] lists that menu\
"""

RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "actions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"name": {"type": "string"}, "input": {"type": "object"}},
                "required": ["name", "input"],
            },
        },
        "done": {"type": "boolean"},
        "message": {"type": "string"},
    },
    "required": ["actions", "done", "message"],
}

PostFn = Callable[[str, dict[str, Any]], dict[str, Any]]


def _http_post(url: str, payload: dict[str, Any], timeout: float = 180.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - local host
        return json.loads(resp.read().decode("utf-8"))


class OllamaGoalSession(GoalSession):
    MAX_PARSE_RETRIES = 2

    def __init__(self, post: PostFn, host: str, model: str, screen: ScreenInfo, capture: CaptureFn):
        self._post = post
        self._url = host.rstrip("/") + "/api/chat"
        self._model = model
        self._capture = capture
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt(screen) + "\n\n" + ACTIONS_HELP
             + (UI_ACTIONS_HELP if screen.ax else "")}
        ]

    def _screen_message(self, text: str) -> dict[str, Any]:
        return {
            "role": "user",
            "content": text,
            "images": [base64.b64encode(self._capture()).decode("ascii")],
        }

    def start(self, goal: str) -> Turn:
        self.messages.append(self._screen_message(f"Goal (spoken by the user): {goal}\nCurrent screen attached."))
        return self._call()

    def resume(self, results: list[ActionResult]) -> Turn:
        lines = []
        for r in results:
            status = "ok" if r.ok else f"failed: {r.error}"
            extra = f" -> {r.text}" if r.text else ""
            lines.append(f"- {r.action.describe()}: {status}{extra}")
        self.messages.append(
            self._screen_message("Results:\n" + "\n".join(lines) + "\nNew screenshot attached.")
        )
        return self._call()

    def reply(self, text: str) -> Turn:
        self.messages.append(self._screen_message(f"The user answered: {text}\nCurrent screen attached."))
        return self._call()

    def _call(self) -> Turn:
        last_error = ""
        for _ in range(self.MAX_PARSE_RETRIES + 1):
            try:
                data = self._post(
                    self._url,
                    {
                        "model": self._model,
                        "messages": self.messages,
                        "format": RESPONSE_SCHEMA,
                        "stream": False,
                        "options": {"temperature": 0},
                    },
                )
            except OSError as exc:
                raise ProviderError(f"Could not reach Ollama at {self._url}: {exc}") from exc
            raw = (data.get("message") or {}).get("content", "")
            try:
                turn = self._parse(raw)
            except ValueError as exc:
                last_error = str(exc)
                self.messages.append({"role": "assistant", "content": raw})
                self.messages.append(
                    {"role": "user", "content": f"That was not valid: {exc}. Reply with JSON only."}
                )
                continue
            self.messages.append({"role": "assistant", "content": raw})
            return turn
        return Turn(done=True, failed=True, message=f"The local model gave unusable answers ({last_error}).")

    @staticmethod
    def _parse(raw: str) -> Turn:
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON ({exc.msg})") from exc
        if not isinstance(obj, dict):
            raise ValueError("expected a JSON object")
        actions = []
        for i, a in enumerate(obj.get("actions") or []):
            name = a.get("name") if isinstance(a, dict) else None
            if name not in ALL_ACTIONS:
                raise ValueError(f"unknown action {name!r}")
            inp = a.get("input") or {}
            if not isinstance(inp, dict):
                raise ValueError(f"input of {name} must be an object")
            actions.append(Action(name=name, input=inp, id=f"local-{i}"))
        # Actions always run before the goal can end; with none left, the turn is final.
        done = not actions
        return Turn(actions=actions, done=done, message=str(obj.get("message") or ""))


class OllamaProvider(GoalProvider):
    name = "ollama"
    is_cloud = False

    def __init__(self, *, host: str | None = None, model: str | None = None, post: PostFn | None = None):
        self.host = host or os.environ.get("OLLAMA_HOST", DEFAULT_HOST)
        if not self.host.startswith("http"):
            self.host = "http://" + self.host
        self.model = model or os.environ.get("VOICENAV_OLLAMA_MODEL", DEFAULT_MODEL)
        self._post = post or _http_post

    def new_session(self, screen: ScreenInfo, capture: CaptureFn) -> GoalSession:
        return OllamaGoalSession(self._post, self.host, self.model, screen, capture)
