"""Cloud backend: Claude with the computer toolset (``computer_toolset_20260801``).

Every member call arrives as its own ``tool_use`` block whose ``name`` is the action and
which carries ``toolset_name: "computer"``. Results go back one per call, in one user
message, each echoing ``toolset_name``. Assistant content is appended unchanged so
preserved thinking stays valid across turns.
"""

from __future__ import annotations

import base64
import os
from typing import Any

from ..actions import COMPUTER_MEMBERS, EXTRA_ACTIONS, IMAGE_MEMBERS, Action, ActionResult, ScreenInfo
from .base import CaptureFn, GoalProvider, GoalSession, ProviderError, Turn, system_prompt

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT = "high"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
MAX_PAUSE_CONTINUES = 3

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
    ) -> None:
        self._client = client
        self._screen = screen
        self._capture = capture
        self._model = model
        self._effort = effort
        self._max_tokens = max_tokens
        self._use_fallbacks = use_fallbacks
        self._system = system_prompt(screen)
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
            _png_block(self._capture()),
        ]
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
                    _png_block(self._capture()),
                ],
            }
        )
        return self._call()

    # -- internals -----------------------------------------------------------------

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
        elif result.action.name in IMAGE_MEMBERS and result.image_png is not None:
            block["content"] = [_png_block(result.image_png)]
        else:
            block["content"] = result.text or "OK"
        return block

    def _request(self) -> Any:
        kwargs: dict[str, Any] = dict(
            model=self._model,
            max_tokens=self._max_tokens,
            system=self._system,
            tools=[{"type": "computer_toolset_20260801"}, OPEN_APP_TOOL],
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

    def new_session(self, screen: ScreenInfo, capture: CaptureFn) -> GoalSession:
        return ClaudeGoalSession(
            self._client,
            screen,
            capture,
            model=self.model,
            effort=self.effort,
            max_tokens=self.max_tokens,
            use_fallbacks=self.use_fallbacks,
        )
