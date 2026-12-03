from __future__ import annotations

from voicenav.goal_mode import GoalRunner
from voicenav.learning import RoutineProvider, RoutineStore, RunLog
from voicenav.providers.base import ProviderError, Turn

from .conftest import FakeExecutor, ScriptedProvider, act


def test_runs_actions_until_done_and_passes_results_back():
    p = ScriptedProvider("claude", [Turn(actions=[act("key", 1, text="cmd+space"), act("type", 2, text="safari")]), Turn(done=True, message="Safari is open.")], is_cloud=True)
    ex = FakeExecutor()
    out = GoalRunner([p], ex).run("open safari")
    assert out.status == "done" and out.message == "Safari is open." and out.provider == "claude"
    assert [a.name for a in ex.ran] == ["key", "type"]
    assert [r.action.id for r in p.sessions[0].results[0]] == ["t1", "t2"]


def test_question_waits_for_reply_then_continues():
    p = ScriptedProvider("claude", [Turn(done=True, message="Send it to Dana or Dan?"), Turn(actions=[act("type", text="Dana")]), Turn(done=True, message="Sent.")])
    runner = GoalRunner([p], FakeExecutor())
    out = runner.run("email the report")
    assert out.status == "needs_input" and runner.awaiting_reply
    out = runner.reply("Dana")
    assert out.status == "done" and p.sessions[0].replies == ["Dana"]
    assert not runner.awaiting_reply


def test_step_limit():
    looping = [Turn(actions=[act("wait", duration=0)]) for _ in range(10)]
    out = GoalRunner([ScriptedProvider("claude", looping)], FakeExecutor(), max_steps=3).run("x")
    assert out.status == "step_limit" and out.steps == 3


def test_stop_between_actions():
    flags = iter([False, True])
    p = ScriptedProvider("claude", [Turn(actions=[act("key", 1, text="a"), act("key", 2, text="b")])])
    ex = FakeExecutor()
    out = GoalRunner([p], ex, should_stop=lambda: next(flags)).run("x")
    assert out.status == "stopped" and len(ex.ran) == 1


def test_guard_blocks_action_and_reports_it():
    p = ScriptedProvider("claude", [Turn(actions=[act("key", text="cmd+q")]), Turn(done=True, message="ok")])
    ex = FakeExecutor()
    out = GoalRunner([p], ex, guard=lambda a: "no quitting" if a.input.get("text") == "cmd+q" else None).run("x")
    assert out.status == "done" and ex.ran == []
    res = p.sessions[0].results[0][0]
    assert not res.ok and "no quitting" in res.error


def test_declining_provider_is_skipped_and_failure_falls_through_with_note():
    declines = ScriptedProvider("routine", [Turn(done=True, failed=True)])
    local = ScriptedProvider("ollama", [Turn(actions=[act("key", text="x")]), Turn(done=True, failed=True, message="lost.")])
    cloud = ScriptedProvider("claude", [Turn(done=True, message="Fixed it.")], is_cloud=True)
    out = GoalRunner([declines, local, cloud], FakeExecutor()).run("do thing")
    assert out.status == "done" and out.provider == "claude"
    assert "previous attempt" in cloud.sessions[0].started_with


def test_unavailable_provider_is_skipped():
    class Down(ScriptedProvider):
        def new_session(self, screen, capture):
            s = super().new_session(screen, capture)
            s.start = lambda goal: (_ for _ in ()).throw(ProviderError("offline"))
            return s

    cloud = ScriptedProvider("claude", [Turn(done=True, message="ok")])
    assert GoalRunner([Down("ollama", []), cloud], FakeExecutor()).run("x").provider == "claude"


def _claude_run(turns):
    return ScriptedProvider("claude", turns, is_cloud=True)


def test_repeated_identical_cloud_runs_offer_promotion_then_routine_replays(home):
    log, store = RunLog(), RoutineStore()
    script = lambda: [
        Turn(actions=[act("screenshot", 0), act("key", 1, text="cmd+space"), act("type", 2, text="notes"), act("key", 3, text="Return")]),
        Turn(done=True, message="Notes is open."),
    ]
    ex = FakeExecutor()
    outs = [GoalRunner([RoutineProvider(store), _claude_run(script())], ex, run_log=log).run(u)
            for u in ["Open Notes", "computer, open notes please", "open notes."]]
    assert outs[0].promotion is None and outs[1].promotion is None
    cand = outs[2].promotion
    assert cand is not None and cand.key == "open notes" and cand.runs == 3
    assert [a["name"] for a in cand.actions] == ["key", "type", "key"]  # screenshot dropped

    store.promote(cand)
    cloud = _claude_run([Turn(done=True, message="should not run")])
    ex2 = FakeExecutor()
    out = GoalRunner([RoutineProvider(store), cloud], ex2, run_log=log).run("open notes")
    assert out.provider == "routine" and out.status == "done"
    assert cloud.sessions == [] and [a.name for a in ex2.ran] == ["key", "type", "key"]
    assert store.get("open notes")["uses"] == 1


def test_failed_routine_is_dropped_and_claude_takes_over(home):
    store = RoutineStore()
    from voicenav.learning import Candidate
    store.promote(Candidate("open notes", "open notes", [{"name": "key", "input": {"text": "cmd+space"}}], 3))
    cloud = _claude_run([Turn(done=True, message="Opened it another way.")])
    out = GoalRunner([RoutineProvider(store), cloud], FakeExecutor(fail={"key"})).run("open notes")
    assert out.provider == "claude" and store.get("open notes") is None


def test_click_sequences_are_never_promoted(home):
    log = RunLog()
    for _ in range(3):
        GoalRunner([_claude_run([Turn(actions=[act("left_click", coordinate=[1, 2])]), Turn(done=True, message="ok")])],
                   FakeExecutor(), run_log=log).run("click it")
    assert log.candidate_for("click it") is None


def test_differing_sequences_are_not_promoted(home):
    log = RunLog()
    for text in ["a", "b", "a"]:
        GoalRunner([_claude_run([Turn(actions=[act("type", text=text)]), Turn(done=True, message="ok")])],
                   FakeExecutor(), run_log=log).run("type it")
    assert log.candidate_for("type it") is None


def test_logging_can_be_disabled(home):
    log = RunLog(enabled=False)
    GoalRunner([_claude_run([Turn(done=True, message="ok")])], FakeExecutor(), run_log=log).run("x")
    assert log.records() == []


def test_open_app_fast_path_skips_claude():
    from voicenav.intents import IntentProvider

    cloud = _claude_run([Turn(done=True, message="should not run")])
    ex = FakeExecutor()
    out = GoalRunner([IntentProvider(), cloud], ex).run("computer, open notes please")
    assert out.provider == "intent" and out.message == "Opened Notes."
    assert [(a.name, a.input) for a in ex.ran] == [("open_app", {"name": "Notes"})]
    assert cloud.sessions == []


def test_open_app_fast_path_falls_back_to_claude_when_app_missing():
    from voicenav.intents import IntentProvider

    cloud = _claude_run([Turn(done=True, message="Found it another way.")])
    out = GoalRunner([IntentProvider(), cloud], FakeExecutor(fail={"open_app"})).run("open frobnicator")
    assert out.provider == "claude" and "previous attempt" in cloud.sessions[0].started_with
