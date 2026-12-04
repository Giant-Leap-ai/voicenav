"""Cloud backend: Claude with the computer toolset (``computer_toolset_20260801``).

Every member call arrives as its own ``tool_use`` block whose ``name`` is the action and
which carries ``toolset_name: "computer"``. Results go back one per call, in one user
message, each echoing ``toolset_name``. Assistant content is appended unchanged so
preserved thinking stays valid across turns.
"""

from __future__ import annotations

import base64
import hashlib
import os
from typing import Any, Callable

from ..actions import COMPUTER_MEMBERS, EXTRA_ACTIONS, IMAGE_ACTIONS, Action, ActionResult, ScreenInfo
from .base import CaptureFn, GoalProvider, GoalSession, ProviderError, Turn, system_prompt

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT = "high"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
MAX_PAUSE_CONTINUES = 3
# $ per million tokens: input, output, cache read, cache write (5-minute). For the demo's cost
# column and `-v` output only; check current prices before quoting them.
PRICES: dict[str, tuple[float, float, float, float]] = {
    "claude-opus-5-5": (4.0, 20.0, 0.20, 5.0),
    "claude-sonnet-5-5": (2.0, 10.0, 0.10, 2.5),
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
}


class Usage:
    """Running totals across every session of one provider."""

    def __init__(self) -> None:
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.cache_read = 0
        self.cache_write = 0
        self.cost = 0.0

    def add(self, model: str, usage: Any) -> None:
        if usage is None:
            return
        i = int(_field(usage, "input_tokens", 0) or 0)
        o = int(_field(usage, "output_tokens", 0) or 0)
        cr = int(_field(usage, "cache_read_input_tokens", 0) or 0)
        cw = int(_field(usage, "cache_creation_input_tokens", 0) or 0)
        self.calls += 1
        self.input_tokens += i
        self.output_tokens += o
        self.cache_read += cr
        self.cache_write += cw
        p = next((v for k, v in PRICES.items() if model.startswith(k)), None)
        if p is not None:
            self.cost += (i * p[0] + o * p[1] + cr * p[2] + cw * p[3]) / 1_000_000

OPEN_APP_TOOL: dict[str, Any] = {
    "name": "open_app",
    "description": (
        "Open an application by name, or bring it to the front if it is already running. "
        "On macOS this runs `open -a <name>`. Use it whenever the goal needs an app: it is "
        "faster and more reliable than a launcher shortcut, which the user may have rebound. "
        "Returns an error if no app has that name."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "The app's name as it appears in Applications, e.g. Notes, Safari, Microsoft Word.",
            }
        },
        "required": ["name"],
        "additionalProperties": False,
    },
    "strict": True,
}


FULL_SCREENSHOT_TOOL: dict[str, Any] = {
    "name": "full_screenshot",
    "description": (
        "Take a screenshot of the whole screen. Normal screenshots show only the front window; use "
        "this to see the menu bar, the Dock, other windows, notifications, or a menu or popover that "
        "opened outside the window. Coordinates then refer to this full-screen image until the next "
        "screenshot."
    ),
    "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
}

FINISH_TOOL: dict[str, Any] = {
    "name": "finish",
    "description": (
        "End the goal together with this batch, saving a round trip. Put it last, after the "
        "actions that complete the goal, only when you are sure they will (for example choosing "
        "a menu command, or pressing a control whose effect is certain). If any action before it "
        "fails, you get the results back and carry on. Do not use it when you need to read the "
        "outcome, such as a result the user asked about."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "message": {"type": "string", "description": "What to say to the user: one or two plain sentences."}
        },
        "required": ["message"],
        "additionalProperties": False,
    },
    "strict": True,
}

# Sent instead of a screenshot that is byte-for-byte the same as the previous one.
_UNCHANGED_NOTE = "The screen is unchanged since your previous screenshot (same pixels), so it is not sent again."
_TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAAAAAA6fptVAAAACklEQVR4nGNgAAAAAgABSK+kcQAAAABJRU5ErkJggg=="
)

UI_TOOLS: list[dict[str, Any]] = [
    {
        "name": "ui_tree",
        "description": (
            "List the controls in the front window from the macOS accessibility tree: buttons, text "
            "fields, checkboxes, tabs, table rows and so on, one per line, with label, current value "
            "and an element id like [e12]. Text only, so it is much faster and cheaper than a "
            "screenshot for finding a control or reading a field. Each line ends with @x,y, the "
            "element's centre in screenshot coordinates. Ids stay valid until that part of the UI "
            "changes. Web page content and custom-drawn apps may be missing; use a screenshot then."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "app": {"type": "string", "description": "App name or bundle id. Default: the frontmost app."},
                "scope": {
                    "type": "string",
                    "enum": ["window", "app"],
                    "description": "window (default): the focused window. app: every window of the app.",
                },
                "max_elements": {"type": "integer", "description": "Default 200."},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "ui_press",
        "description": (
            "Press a control by its element id from ui_tree: buttons, checkboxes, radio buttons, "
            "links, tabs, pop-up and menu buttons. A text field gets keyboard focus; a table row gets "
            "selected. More reliable than clicking coordinates. Or give name instead of element to "
            "press the single control in the front window with that label."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "element": {"type": "string", "description": "Element id from ui_tree, e.g. e12."},
                "name": {"type": "string", "description": "The control's visible label, if not using element."},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "ui_set_value",
        "description": (
            "Replace the text of a text field, search field or combo box (element id from ui_tree) "
            "directly through accessibility. Faster than click, select all, type. Some apps, notably "
            "many web pages, don't notice values set this way: if nothing reacts, click the field "
            "and use type instead."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "element": {"type": "string", "description": "Element id from ui_tree."},
                "text": {"type": "string", "description": "The new text, replacing what is there."},
            },
            "required": ["element", "text"],
            "additionalProperties": False,
        },
    },
    {
        "name": "ui_menu",
        "description": (
            "Choose a menu-bar command by its path, without opening the menu, e.g. "
            '["File", "New Note"] or ["Format", "Font", "Bold"]. A path that ends at a menu '
            '(e.g. ["File"]) lists its items with their keyboard shortcuts instead of choosing one. '
            "The menu after Apple is named after the app. Acts on the frontmost app unless app is given."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "array", "items": {"type": "string"}},
                "app": {"type": "string", "description": "App name or bundle id. Default: the frontmost app."},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
]


def _png_block(png: bytes) -> dict[str, Any]:
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/png",
            "data": base64.b64encode(png).decode("ascii"),
        },
    }


def _field(block: Any, name: str, default: Any = None) -> Any:
    if isinstance(block, dict):
        return block.get(name, default)
    return getattr(block, name, default)


class ClaudeGoalSession(GoalSession):
    def __init__(
        self,
        client: Any,
        screen: ScreenInfo,
        capture: CaptureFn,
        *,
        model: str,
        effort: str,
        max_tokens: int,
        use_fallbacks: bool,
        usage: "Usage | None" = None,
        observe: "Callable[[bool], str | None] | None" = None,
    ) -> None:
        self._client = client
        self._observe = observe
        self._usage = usage if usage is not None else Usage()
        self._screen = screen
        self._capture = capture
        self._model = model
        self._effort = effort
        self._max_tokens = max_tokens
        self._use_fallbacks = use_fallbacks
        self._system = system_prompt(screen)
        self._tools: list[dict[str, Any]] = [{"type": "computer_toolset_20260801"}, OPEN_APP_TOOL]
        if screen.ax:
            self._tools += UI_TOOLS + [FINISH_TOOL]
        if screen.crop:
            self._tools.append(FULL_SCREENSHOT_TOOL)
        # Hash of the last image sent, so an identical screenshot isn't uploaded twice.
        self._last_image: str | None = None
        self.messages: list[dict[str, Any]] = []
        # tool_use ids of the last turn whose results we still owe the API.
        self._pending_ids: list[str] = []
        # ids of calls to our own tools (not toolset members): their results carry no toolset_name.
        self._custom_ids: set[str] = set()

    # -- GoalSession ---------------------------------------------------------------

    def start(self, goal: str) -> Turn:
        content: list[dict[str, Any]] = [
            {"type": "text", "text": f"Goal (spoken by the user): {goal}"},
            {"type": "text", "text": "Current screen:"},
            self._image(self._capture()),
        ] + self._controls()
        self.messages.append({"role": "user", "content": content})
        return self._call()

    def resume(self, results: list[ActionResult]) -> Turn:
        by_id = {r.action.id: r for r in results}
        blocks: list[dict[str, Any]] = []
        for tool_id in self._pending_ids:
            result = by_id.get(tool_id)
            blocks.append(self._tool_result(tool_id, result))
        self._pending_ids = []
        self.messages.append({"role": "user", "content": blocks})
        return self._call()

    def reply(self, text: str) -> Turn:
        if self._pending_ids:
            raise ProviderError("reply() while tool results are still owed; call resume()")
        self.messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"The user answered: {text}"},
                    {"type": "text", "text": "Current screen:"},
                    self._image(self._capture()),
                ] + self._controls(),
            }
        )
        return self._call()

    # -- internals -----------------------------------------------------------------

    def _controls(self) -> list[dict[str, Any]]:
        """The front window's controls, read after the screenshot, so the first turn can act."""
        if self._observe is None:
            return []
        try:
            obs = self._observe(True)  # a fresh session hasn't seen any list yet
        except Exception:
            return []
        return [{"type": "text", "text": "Controls in the front window (as ui_tree lists them):\n" + obs}] if obs else []

    def _tool_result(self, tool_id: str, result: ActionResult | None) -> dict[str, Any]:
        block: dict[str, Any] = {"type": "tool_result", "tool_use_id": tool_id}
        if tool_id not in self._custom_ids:
            block["toolset_name"] = "computer"

        if result is None:
            block["is_error"] = True
            block["content"] = "Not run: the goal was interrupted before this action."
        elif not result.ok:
            block["is_error"] = True
            block["content"] = result.error or "The action failed."
        elif result.action.name in IMAGE_ACTIONS and result.image_png is not None:
            if result.action.name != "zoom" and self._is_repeat(result.image_png):
                block["content"] = [_png_block(_TINY_PNG), {"type": "text", "text": _UNCHANGED_NOTE}]
            else:
                block["content"] = [_png_block(result.image_png)]
                if result.text:
                    block["content"].append({"type": "text", "text": result.text})
        else:
            block["content"] = result.text or "OK"
        return block

    def _is_repeat(self, png: bytes) -> bool:
        h = hashlib.blake2b(png, digest_size=16).hexdigest()
        repeat = h == self._last_image
        self._last_image = h
        return repeat

    def _image(self, png: bytes) -> dict[str, Any]:
        self._last_image = hashlib.blake2b(png, digest_size=16).hexdigest()
        return _png_block(png)

    def _request(self) -> Any:
        kwargs: dict[str, Any] = dict(
            model=self._model,
            max_tokens=self._max_tokens,
            system=self._system,
            tools=self._tools,
            thinking={"type": "adaptive"},
            output_config={"effort": self._effort},
            # Caches the tools + system prefix and the growing history between steps.
            cache_control={"type": "ephemeral"},
            messages=self.messages,
        )
        if self._use_fallbacks:
            return self._client.beta.messages.create(
                betas=[FALLBACK_BETA], fallbacks="default", **kwargs
            )
        return self._client.messages.create(**kwargs)

    def _send(self) -> Any:
        import anthropic

        try:
            return self._request()
        except anthropic.AuthenticationError as exc:
            raise ProviderError(
                "Claude rejected the credentials. Run `ant auth login` or set ANTHROPIC_API_KEY."
            ) from exc
        except anthropic.RateLimitError as exc:
            raise ProviderError("Claude is rate limited right now; try again in a minute.") from exc
        except anthropic.APIStatusError as exc:
            raise ProviderError(f"Claude API error {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise ProviderError("Could not reach the Claude API. Check the network connection.") from exc
        except TypeError as exc:
            if "authentication" not in str(exc).lower():
                raise
            raise ProviderError(
                "No Claude credentials found. Run `ant auth login` or set ANTHROPIC_API_KEY."
            ) from exc

    def _call(self) -> Turn:
        for _ in range(MAX_PAUSE_CONTINUES + 1):
            response = self._send()
            self._usage.add(str(_field(response, "model", self._model) or self._model), _field(response, "usage"))
            content = list(_field(response, "content", []) or [])
            # Append unchanged: thinking blocks are only valid if replayed as-is.
            self.messages.append({"role": "assistant", "content": content})
            stop = _field(response, "stop_reason")
            if stop == "pause_turn":
                continue
            return self._turn_from(content, stop, response)
        return Turn(done=True, failed=True, message="Claude kept pausing; giving up on this goal.")

    def _turn_from(self, content: list[Any], stop: str | None, response: Any) -> Turn:
        text = " ".join(
            t.strip() for b in content if _field(b, "type") == "text" for t in [_field(b, "text", "")] if t
        ).strip()

        if stop == "refusal":
            details = _field(response, "stop_details")
            why = _field(details, "explanation") if details is not None else None
            return Turn(done=True, failed=True, message=why or text or "Claude declined this request.")

        actions: list[Action] = []
        bad: list[str] = []
        for block in content:
            if _field(block, "type") != "tool_use":
                continue
            name = _field(block, "name")
            tool_id = _field(block, "id")
            raw_input = _field(block, "input") or {}
            if hasattr(raw_input, "model_dump"):
                raw_input = raw_input.model_dump(exclude_none=True)
            self._pending_ids.append(tool_id)
            toolset = _field(block, "toolset_name")
            if toolset == "computer" and name in COMPUTER_MEMBERS:
                actions.append(Action(name=name, input=dict(raw_input), id=tool_id))
            elif not toolset and name in EXTRA_ACTIONS:
                self._custom_ids.add(tool_id)
                actions.append(Action(name=name, input=dict(raw_input), id=tool_id))
            else:
                if not toolset:
                    self._custom_ids.add(tool_id)
                bad.append(tool_id)
                actions.append(Action(name=f"unsupported:{name}", input=dict(raw_input), id=tool_id))

        if stop == "max_tokens":
            # A tool call cut off mid-way is unsafe to run.
            self._pending_ids = []
            return Turn(done=True, failed=True, message="Claude's reply was cut off; please try again.")

        if actions:
            return Turn(actions=actions, message=text)
        return Turn(done=True, message=text or "Done.")


class ClaudeProvider(GoalProvider):
    name = "claude"
    is_cloud = True

    def __init__(
        self,
        client: Any | None = None,
        *,
        model: str | None = None,
        effort: str | None = None,
        max_tokens: int = 16000,
        use_fallbacks: bool | None = None,
    ) -> None:
        if client is None:
            import anthropic  # deferred so local-only installs never import it

            client = anthropic.Anthropic()
        self._client = client
        self.model = model or os.environ.get("VOICENAV_MODEL", DEFAULT_MODEL)
        self.effort = effort or os.environ.get("VOICENAV_EFFORT", DEFAULT_EFFORT)
        self.max_tokens = max_tokens
        if use_fallbacks is None:
            use_fallbacks = os.environ.get("VOICENAV_FALLBACKS", "1") != "0"
        self.use_fallbacks = use_fallbacks
        self.usage = Usage()
        self._observe: Callable[[bool], str | None] | None = None

    def bind_observer(self, observe: Callable[[bool], str | None] | None) -> None:
        self._observe = observe

    def new_session(self, screen: ScreenInfo, capture: CaptureFn) -> GoalSession:
        return ClaudeGoalSession(
            self._client,
            screen,
            capture,
            model=self.model,
            effort=self.effort,
            max_tokens=self.max_tokens,
            use_fallbacks=self.use_fallbacks,
            usage=self.usage,
            observe=self._observe,
        )
