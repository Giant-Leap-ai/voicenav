"""End to end on a real (virtual) display: Claude provider -> runner -> pyautogui + mss.

The Claude API is scripted, everything below it is real: screen capture, scaling,
mouse movement and the tool_result round trip. Run under Xvfb on Linux:
    xvfb-run -s '-screen 0 1600x1000x24' .venv/bin/python -m pytest -m display
"""

from __future__ import annotations

import os

import pytest

from voicenav.goal_mode import GoalRunner
from voicenav.learning import RunLog

from .test_claude_provider import FakeClient, message, tool_use

pytestmark = [
    pytest.mark.display,
    pytest.mark.skipif(not os.environ.get("DISPLAY") and os.name != "nt" and os.uname().sysname != "Darwin",
                       reason="needs a display"),
]


def test_goal_moves_real_mouse_and_reports_real_screen(home):
    from voicenav.executor import PyAutoGUIExecutor
    from voicenav.providers.claude import ClaudeProvider

    ex = PyAutoGUIExecutor(max_long_edge=1280)
    w, h = ex.screen.width, ex.screen.height
    target = [w // 2, h // 3]
    client = FakeClient([
        message([tool_use("a", "screenshot")], "tool_use"),
        message([tool_use("b", "mouse_move", coordinate=target), tool_use("c", "cursor_position"),
                 tool_use("d", "zoom", region=[0, 0, 100, 50])], "tool_use"),
        message([{"type": "text", "text": "The pointer is in place."}], "end_turn"),
    ])
    runner = GoalRunner([ClaudeProvider(client)], ex, run_log=RunLog())
    out = runner.run("move the pointer to the upper middle of the screen")

    assert out.status == "done" and out.message == "The pointer is in place."
    from voicenav.executor import import_pyautogui
    lx, ly = import_pyautogui().position()
    assert ex.to_model(lx, ly) == tuple(target)

    calls = client.messages.calls
    # First request carried a real screenshot; second carried its result as an image.
    assert calls[0]["messages"][0]["content"][2]["type"] == "image"
    shot = calls[1]["messages"][2]["content"][0]
    assert shot["toolset_name"] == "computer" and shot["content"][0]["type"] == "image"
    results = calls[2]["messages"][4]["content"]
    assert results[1]["content"] == f"[{target[0]}, {target[1]}]"
    assert results[2]["content"][0]["type"] == "image"
    assert RunLog().records()[-1]["status"] == "done"
