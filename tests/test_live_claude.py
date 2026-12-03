"""One real goal against the Claude API on a real display. Opt in:
    VOICENAV_LIVE=1 xvfb-run -s '-screen 0 1600x1000x24' .venv/bin/python -m pytest -m live
(On a Mac, run it without xvfb-run; it will take screenshots of your screen.)
"""

from __future__ import annotations

import os

import pytest

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.environ.get("VOICENAV_LIVE") != "1", reason="set VOICENAV_LIVE=1 to call the real API"),
]


def test_real_goal_round_trip(home):
    from voicenav.executor import PyAutoGUIExecutor
    from voicenav.goal_mode import GoalRunner
    from voicenav.providers.claude import ClaudeProvider

    ex = PyAutoGUIExecutor()
    out = GoalRunner([ClaudeProvider(effort="low")], ex, max_steps=6).run(
        "Move the mouse pointer to the centre of the screen, then tell me what you see on screen in one sentence."
    )
    assert out.status == "done", out.message
    assert any(a.name == "mouse_move" for a in out.actions)
