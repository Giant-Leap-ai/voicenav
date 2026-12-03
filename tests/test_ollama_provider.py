from __future__ import annotations

import json

from voicenav.actions import ActionResult, ScreenInfo
from voicenav.providers.ollama import OllamaProvider

from .conftest import png

SCREEN = ScreenInfo(1280, 800, "linux")


class FakePost:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, url, payload):
        self.calls.append((url, json.loads(json.dumps(payload))))
        return {"message": {"role": "assistant", "content": self.replies.pop(0)}}


def test_actions_parse_and_results_go_back_with_new_screenshot():
    post = FakePost([
        json.dumps({"actions": [{"name": "key", "input": {"text": "super"}}, {"name": "type", "input": {"text": "files"}}], "done": False, "message": ""}),
        json.dumps({"actions": [], "done": True, "message": "Files is open."}),
    ])
    session = OllamaProvider(host="localhost:11434", post=post).new_session(SCREEN, png)
    turn = session.start("open files")
    url, payload = post.calls[0]
    assert url == "http://localhost:11434/api/chat"
    assert payload["format"]["required"] == ["actions", "done", "message"]
    assert payload["messages"][1]["images"]
    assert [a.name for a in turn.actions] == ["key", "type"]
    final = session.resume([ActionResult(a) for a in turn.actions])
    assert final.done and final.message == "Files is open."
    assert "key(text='super'): ok" in post.calls[1][1]["messages"][-1]["content"]


def test_bad_output_is_retried_then_fails():
    post = FakePost(["not json", json.dumps({"actions": [{"name": "fly", "input": {}}], "done": False, "message": ""}), "{}"])
    turn = OllamaProvider(post=post).new_session(SCREEN, png).start("x")
    # "{}" parses as no actions -> a final turn
    assert turn.done and len(post.calls) == 3


def test_persistent_garbage_fails():
    post = FakePost(["nope"] * 3)
    turn = OllamaProvider(post=post).new_session(SCREEN, png).start("x")
    assert turn.failed


def test_unreachable_server_raises_provider_error():
    from voicenav.providers.base import ProviderError

    def down(url, payload):
        raise ConnectionRefusedError("refused")

    try:
        OllamaProvider(post=down).new_session(SCREEN, png).start("x")
    except ProviderError as exc:
        assert "Ollama" in str(exc)
    else:
        raise AssertionError("expected ProviderError")
