from __future__ import annotations

from typing import Any

from anthropic.types.beta import BetaMessage

from voicenav.actions import ActionResult, ScreenInfo
from voicenav.providers.claude import FALLBACK_BETA, ClaudeProvider

from .conftest import act, png

SCREEN = ScreenInfo(1280, 800, "macos")


def message(content: list[dict[str, Any]], stop: str, **extra: Any) -> BetaMessage:
    return BetaMessage.model_validate(
        {
            "id": "msg_x",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-5",
            "stop_reason": stop,
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
            "content": content,
            **extra,
        }
    )


def tool_use(tid: str, name: str, **inp: Any) -> dict[str, Any]:
    return {"type": "tool_use", "id": tid, "name": name, "toolset_name": "computer", "input": inp, "caller": {"type": "direct"}}


class FakeMessages:
    def __init__(self, responses: list[BetaMessage]):
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> BetaMessage:
        # Snapshot the messages: the session mutates the same list afterwards.
        kwargs = {**kwargs, "messages": [dict(m) for m in kwargs["messages"]]}
        self.calls.append(kwargs)
        return self.responses.pop(0)


class FakeClient:
    def __init__(self, responses: list[BetaMessage]):
        self.messages = FakeMessages(responses)

        class Beta:
            pass

        self.beta = Beta()
        self.beta.messages = self.messages


def test_first_request_shape_uses_toolset_fallbacks_and_adaptive_thinking():
    client = FakeClient([message([{"type": "text", "text": "All set."}], "end_turn")])
    session = ClaudeProvider(client, effort="high").new_session(SCREEN, lambda: png())
    turn = session.start("open safari")

    call = client.messages.calls[0]
    assert call["model"] == "claude-opus-5-5"
    assert call["tools"][0] == {"type": "computer_toolset_20260801"}
    assert call["tools"][1]["name"] == "open_app" and call["tools"][1]["strict"] is True
    assert call["betas"] == [FALLBACK_BETA]
    assert call["fallbacks"] == "default"
    assert call["thinking"] == {"type": "adaptive"}
    assert call["output_config"] == {"effort": "high"}
    assert "macOS" in call["system"] and "1280x800" in call["system"]
    first = call["messages"][0]["content"]
    assert "open safari" in first[0]["text"]
    assert first[2]["type"] == "image"
    assert turn.done and not turn.failed and turn.message == "All set."


def test_fallbacks_can_be_turned_off():
    client = FakeClient([message([{"type": "text", "text": "ok"}], "end_turn")])
    ClaudeProvider(client, use_fallbacks=False).new_session(SCREEN, png).start("x")
    assert "betas" not in client.messages.calls[0]
    assert "fallbacks" not in client.messages.calls[0]


def test_batch_of_member_calls_becomes_actions_and_results_echo_toolset_name():
    thinking = {"type": "thinking", "thinking": "", "signature": "sig-1"}
    r1 = message(
        [thinking, tool_use("a", "left_click", coordinate=[10, 20]), tool_use("b", "type", text="hi"), tool_use("c", "screenshot")],
        "tool_use",
    )
    r2 = message([{"type": "text", "text": "Typed it."}], "end_turn")
    client = FakeClient([r1, r2])
    session = ClaudeProvider(client).new_session(SCREEN, png)

    turn = session.start("say hi")
    assert [a.name for a in turn.actions] == ["left_click", "type", "screenshot"]
    assert turn.actions[0].input == {"coordinate": [10, 20]}
    assert [a.id for a in turn.actions] == ["a", "b", "c"]

    results = [
        ActionResult(action=turn.actions[0], text="OK"),
        ActionResult.failure(turn.actions[1], "keyboard busy"),
        ActionResult(action=turn.actions[2], image_png=png()),
    ]
    final = session.resume(results)
    assert final.done and final.message == "Typed it."

    sent = client.messages.calls[1]["messages"]
    # Assistant turn replayed unchanged, thinking block included.
    assert sent[1]["role"] == "assistant"
    assert sent[1]["content"][0].type == "thinking" and sent[1]["content"][0].signature == "sig-1"
    blocks = sent[2]["content"]
    assert [b["tool_use_id"] for b in blocks] == ["a", "b", "c"]
    assert all(b["toolset_name"] == "computer" for b in blocks)
    assert blocks[0]["content"] == "OK"
    assert blocks[1]["is_error"] is True and "keyboard busy" in blocks[1]["content"]
    assert blocks[2]["content"][0]["type"] == "image"


def test_missing_results_are_reported_as_errors():
    r1 = message([tool_use("a", "key", text="cmd+space"), tool_use("b", "type", text="x")], "tool_use")
    client = FakeClient([r1, message([{"type": "text", "text": "ok"}], "end_turn")])
    session = ClaudeProvider(client).new_session(SCREEN, png)
    turn = session.start("x")
    session.resume([ActionResult(action=turn.actions[0])])
    blocks = client.messages.calls[1]["messages"][2]["content"]
    assert blocks[1]["tool_use_id"] == "b" and blocks[1]["is_error"] is True


def test_refusal_fails_with_explanation():
    r = message([], "refusal", stop_details={"type": "refusal", "category": "cyber", "explanation": "Not allowed."})
    turn = ClaudeProvider(FakeClient([r])).new_session(SCREEN, png).start("x")
    assert turn.failed and turn.done and turn.message == "Not allowed."


def test_max_tokens_with_tool_call_is_not_run():
    r = message([tool_use("a", "type", text="partial")], "max_tokens")
    turn = ClaudeProvider(FakeClient([r])).new_session(SCREEN, png).start("x")
    assert turn.failed and not turn.actions


def test_pause_turn_is_continued():
    r1 = message([{"type": "text", "text": "thinking"}], "pause_turn")
    r2 = message([{"type": "text", "text": "Done now."}], "end_turn")
    client = FakeClient([r1, r2])
    turn = ClaudeProvider(client).new_session(SCREEN, png).start("x")
    assert len(client.messages.calls) == 2 and turn.message == "Done now."


def test_reply_after_question_sends_answer_and_fresh_screen():
    r1 = message([{"type": "text", "text": "Which account, work or personal?"}], "end_turn")
    r2 = message([{"type": "text", "text": "Opened work."}], "end_turn")
    client = FakeClient([r1, r2])
    session = ClaudeProvider(client).new_session(SCREEN, png)
    assert session.start("open my email").message.endswith("?")
    assert session.reply("work").message == "Opened work."
    last = client.messages.calls[1]["messages"][-1]["content"]
    assert "work" in last[0]["text"] and last[2]["type"] == "image"


def test_non_toolset_tool_use_becomes_unsupported_action():
    r = message([{"type": "tool_use", "id": "z", "name": "mystery", "input": {}, "caller": {"type": "direct"}}], "tool_use")
    turn = ClaudeProvider(FakeClient([r])).new_session(SCREEN, png).start("x")
    assert turn.actions[0].name == "unsupported:mystery"


def test_open_app_is_our_tool_and_its_result_has_no_toolset_name():
    r1 = message(
        [{"type": "tool_use", "id": "o", "name": "open_app", "input": {"name": "Notes"}, "caller": {"type": "direct"}},
         tool_use("s", "screenshot")],
        "tool_use",
    )
    client = FakeClient([r1, message([{"type": "text", "text": "Notes is open."}], "end_turn")])
    session = ClaudeProvider(client).new_session(SCREEN, png)
    turn = session.start("open notes")
    assert [(a.name, a.input) for a in turn.actions] == [("open_app", {"name": "Notes"}), ("screenshot", {})]
    session.resume([ActionResult(turn.actions[0], text="Opened Notes."), ActionResult(turn.actions[1], image_png=png())])
    blocks = client.messages.calls[1]["messages"][2]["content"]
    assert "toolset_name" not in blocks[0] and blocks[0]["content"] == "Opened Notes."
    assert blocks[1]["toolset_name"] == "computer"


def test_prompt_prefers_open_app_and_distrusts_shortcuts():
    client = FakeClient([message([{"type": "text", "text": "ok"}], "end_turn")])
    ClaudeProvider(client).new_session(SCREEN, png).start("x")
    system = client.messages.calls[0]["system"]
    assert "open_app" in system and "rebound" in system


def test_ui_tools_are_offered_only_with_the_accessibility_helper():
    client = FakeClient([message([{"type": "text", "text": "ok"}], "end_turn")] * 2)
    ClaudeProvider(client).new_session(SCREEN, png).start("x")
    assert [t.get("name") for t in client.messages.calls[0]["tools"]] == [None, "open_app"]
    ClaudeProvider(client).new_session(ScreenInfo(1280, 800, "macos", ax=True), png).start("x")
    names = [t.get("name") for t in client.messages.calls[1]["tools"]]
    assert names == [None, "open_app", "ui_tree", "ui_press", "ui_set_value", "ui_menu", "finish"]
    assert "ui_tree" in client.messages.calls[1]["system"]


def test_ui_tool_calls_become_actions_and_results_have_no_toolset_name():
    client = FakeClient([
        message(
            [{"type": "tool_use", "id": "u1", "name": "ui_tree", "input": {}, "caller": {"type": "direct"}},
             {"type": "tool_use", "id": "u2", "name": "ui_press", "input": {"element": "e4"}, "caller": {"type": "direct"}}],
            "tool_use",
        ),
        message([{"type": "text", "text": "Done."}], "end_turn"),
    ])
    session = ClaudeProvider(client).new_session(ScreenInfo(1280, 800, "macos", ax=True), png)
    turn = session.start("press send")
    assert [(a.name, a.input) for a in turn.actions] == [("ui_tree", {}), ("ui_press", {"element": "e4"})]
    session.resume([ActionResult(turn.actions[0], text="[e4] Button \"Send\""), ActionResult(turn.actions[1], text="Pressed")])
    results = client.messages.calls[1]["messages"][-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["u1", "u2"]
    assert all("toolset_name" not in r for r in results)
    assert results[0]["content"] == "[e4] Button \"Send\""
