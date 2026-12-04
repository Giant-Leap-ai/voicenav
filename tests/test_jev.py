from __future__ import annotations

import json

import pytest

from voicenav.actions import Action, ActionResult, ScreenInfo
from voicenav.ax import render_tree
from voicenav.goal_mode import GoalRunner
from voicenav.jev import (
    NONE_KEY,
    DecisionLog,
    JevClient,
    JevConfig,
    JevError,
    JevProvider,
    element_options,
    interpret,
    label_from_actions,
    labelled_examples,
    parse_tree,
)
from voicenav.learning import RoutineStore, RunLog
from voicenav.providers.base import Turn

from .conftest import FakeExecutor, ScriptedProvider

TREE = {
    "app": "Notes",
    "window": "Notes",
    "nodes": [
        {"id": "e1", "role": "AXWindow", "title": "Notes", "depth": 0},
        {"id": "e2", "role": "AXButton", "desc": "New Note", "depth": 1},
        {"id": "e3", "role": "AXButton", "desc": "Delete", "depth": 1},
        {"id": "e4", "role": "AXButton", "desc": "Share", "depth": 1, "enabled": False},
        {"id": "e5", "role": "AXTextField", "subrole": "AXSearchField", "placeholder": "Search", "depth": 1},
        {"id": "e6", "role": "AXButton", "title": "Done", "depth": 2},
        {"id": "e7", "role": "AXButton", "title": "Done", "depth": 2},
        {"id": "e8", "role": "AXStaticText", "value": "Shopping \"list\"", "depth": 2},
        {"id": "e9", "role": "AXCheckBox", "title": "Pin", "value": "0", "depth": 1, "focused": True},
    ],
}
TREE_TEXT = render_tree(TREE)


class AXFakeExecutor(FakeExecutor):
    def __init__(self, fail: set[str] | None = None):
        super().__init__(fail)
        self.screen = ScreenInfo(1280, 800, "macos", ax=True)

    def execute(self, action: Action) -> ActionResult:
        if action.name == "ui_tree":
            self.ran.append(action)
            return ActionResult(action=action, text=TREE_TEXT)
        res = super().execute(action)
        if res.ok and action.name == "ui_press":
            replay = Action("ui_press", {"locator": {"role": "AXButton", "desc": "New Note", "app": "Notes"}})
            return ActionResult(action=action, text='Pressed Button "New Note".', replay=replay)
        return res


def config(**kw) -> JevConfig:
    return JevConfig(enabled=True, **kw)


def answer(choice: str, confidence: float = 0.97, single: float = 0.95) -> dict:
    return {
        "model": "typesafe/jev-1.14-20261014",
        "answers": {
            "target": {"type": "choice", "choice": choice, "confidence": confidence,
                       "probabilities": {choice: confidence, NONE_KEY: 1 - confidence}},
            "single_step": {"type": "noul", "noul": single},
        },
        "usage": {"input_tokens": 400, "output_tokens": 70, "cost": 0.00002},
    }


class FakePost:
    def __init__(self, response=None, error: Exception | None = None):
        self.response = response
        self.error = error
        self.calls: list[dict] = []

    def __call__(self, url, payload, headers, timeout):
        self.calls.append({"url": url, "payload": payload, "headers": headers})
        if self.error:
            raise self.error
        return self.response


def make_provider(tmp_path, post, routines=None, **cfg) -> JevProvider:
    store = RoutineStore(tmp_path / "routines.json")
    for key, r in (routines or {}).items():
        data = store.all()
        data[key] = r
        store._save(data)
    c = config(**cfg)
    return JevProvider(c, client=JevClient(c, post), store=store, decisions=DecisionLog(tmp_path / "jev.jsonl"))


# -- parsing and options -------------------------------------------------------------


def test_parse_tree_reads_render_tree_output():
    header, els = parse_tree(TREE_TEXT)
    assert header == 'Notes, window "Notes"'
    by_id = {e["id"]: e for e in els}
    assert by_id["e2"]["role"] == "Button" and by_id["e2"]["label"] == "New Note"
    assert by_id["e4"]["disabled"] and by_id["e9"]["focused"] and by_id["e9"]["value"] == "0"
    assert by_id["e5"]["role"] == "SearchField" and by_id["e5"]["label"] == "Search"
    assert by_id["e8"]["value"] == 'Shopping "list"'


def test_options_skip_risky_disabled_duplicate_and_static_elements():
    _, els = parse_tree(TREE_TEXT)
    keys = {o.key: o for o in element_options(els)}
    assert set(keys) == {"e2", "e5", "e9"}
    assert keys["e5"].description == 'Go to the search field "Search", ready to search'
    assert keys["e9"].description.startswith("Toggle")


def test_interpret_applies_both_thresholds():
    c = config()
    assert interpret(answer("e2"), c).verdict == "execute"
    assert interpret(answer("e2", confidence=0.6), c).verdict == "escalate_low_confidence"
    assert interpret(answer("e2", single=0.2), c).verdict == "escalate_multi_step"
    assert interpret(answer("routine_1", single=0.05), c).verdict == "execute"  # no step gate for shortcuts
    assert interpret(answer("routine_1", confidence=0.7), c).verdict == "escalate_low_confidence"
    assert interpret(answer(NONE_KEY), c).verdict == "escalate_none"
    assert interpret({"answers": {"target": {"type": "refusal"}}}, c).verdict == "refusal"


def test_backend_follows_whichever_key_is_set(monkeypatch):
    for k in ("TYPESAFE_API_KEY", "OPENROUTER_API_KEY", "AIMLAPI_API_KEY", "VOICENAV_JEV_BACKEND", "VOICENAV_JEV_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    c = JevConfig.from_env(enabled=True)
    assert c.backend == "openrouter" and c.url.endswith("/api/alpha/decisions") and c.problem() is None
    monkeypatch.setenv("TYPESAFE_API_KEY", "y")
    c = JevConfig.from_env(enabled=True)
    assert c.backend == "typesafe" and c.url == "https://api.typesafe.ai/v1/systemone"
    monkeypatch.delenv("TYPESAFE_API_KEY")
    monkeypatch.delenv("OPENROUTER_API_KEY")
    assert "TYPESAFE_API_KEY" in JevConfig.from_env(enabled=True).problem()
    assert "off" in JevConfig.from_env(enabled=False).problem()


# -- in the runner -------------------------------------------------------------------


def test_confident_pick_runs_locally_and_logs_with_run_id(tmp_path, monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "k")
    post = FakePost(answer("e2"))
    jev = make_provider(tmp_path, post)
    claude = ScriptedProvider("claude", [Turn(done=True, message="should not run")], is_cloud=True)
    ex = AXFakeExecutor()
    runs = RunLog(tmp_path / "runs.jsonl", enabled=True)
    out = GoalRunner([jev, claude], ex, run_log=runs).run("make a new note")
    assert out.status == "done" and out.provider == "jev"
    assert [a.name for a in ex.ran] == ["ui_tree", "ui_press"] and ex.ran[1].input == {"element": "e2"}
    assert not claude.sessions
    sent = post.calls[0]
    assert sent["headers"]["Authorization"] == "Bearer k"
    assert set(sent["payload"]["questions"]["target"]["criteria"]) == {"e2", "e5", "e9", NONE_KEY}
    assert sent["payload"]["state"]["request"] == "make a new note"
    d = jev.decisions.records()[0]
    r = runs.records()[0]
    assert d["run_id"] == r["run_id"] == jev.run_id and d["verdict"] == "execute"
    assert r["provider"] == "jev" and r["actions"][1]["replay"]["input"]["locator"]["desc"] == "New Note"


@pytest.mark.parametrize("post", [FakePost(answer("e2", confidence=0.5)), FakePost(answer(NONE_KEY)),
                                  FakePost(error=JevError("network: timed out"))])
def test_unsure_or_unreachable_jev_passes_cleanly_to_claude(tmp_path, post):
    jev = make_provider(tmp_path, post)
    claude = ScriptedProvider("claude", [Turn(done=True, message="Done by Claude.")], is_cloud=True)
    runs = RunLog(tmp_path / "runs.jsonl", enabled=True)
    out = GoalRunner([jev, claude], AXFakeExecutor(), run_log=runs).run("make a new note")
    assert out.provider == "claude" and out.status == "done"
    assert claude.sessions[0].started_with == "make a new note"  # no "previous attempt" note
    assert [r["provider"] for r in runs.records()] == ["claude"]
    assert jev.decisions.records()[0]["verdict"] != "execute"


def test_failed_pick_hands_over_with_a_note(tmp_path):
    jev = make_provider(tmp_path, FakePost(answer("e2")))
    claude = ScriptedProvider("claude", [Turn(done=True, message="Fixed.")], is_cloud=True)
    out = GoalRunner([jev, claude], AXFakeExecutor(fail={"ui_press"})).run("make a new note")
    assert out.provider == "claude"
    assert "previous attempt" in claude.sessions[0].started_with


def test_without_accessibility_jev_can_still_pick_a_saved_routine(tmp_path):
    routines = {"open notes": {"utterance": "open notes", "actions": [{"name": "open_app", "input": {"name": "Notes"}}]}}
    jev = make_provider(tmp_path, FakePost(answer("routine_1")), routines=routines)
    ex = FakeExecutor()
    out = GoalRunner([jev], ex).run("launch my notes app")
    assert out.status == "done" and [a.name for a in ex.ran] == ["open_app"]
    assert jev.store.get("open notes")["uses"] == 1


def test_nothing_to_choose_from_declines_without_a_call(tmp_path):
    post = FakePost(answer("e2"))
    jev = make_provider(tmp_path, post)
    claude = ScriptedProvider("claude", [Turn(done=True, message="ok")], is_cloud=True)
    GoalRunner([jev, claude], FakeExecutor()).run("anything")
    assert post.calls == [] and claude.sessions


# -- labels --------------------------------------------------------------------------


def test_claude_run_after_a_pass_labels_the_decision(tmp_path):
    jev = make_provider(tmp_path, FakePost(answer("e2", confidence=0.5)))
    claude = ScriptedProvider(
        "claude",
        [Turn(actions=[Action("ui_tree", {}, "c1"), Action("ui_press", {"element": "e40"}, "c2")]), Turn(done=True, message="ok")],
        is_cloud=True,
    )
    runs = RunLog(tmp_path / "runs.jsonl", enabled=True)
    GoalRunner([jev, claude], AXFakeExecutor(), run_log=runs).run("make a new note")
    ex = labelled_examples(jev.decisions.records(), runs.records())
    assert len(ex) == 1 and ex[0]["label"] == "e2" and ex[0]["label_source"] == "claude" and ex[0]["agree"]


def test_multi_step_claude_run_labels_none():
    opts = {"e2": {"kind": "element", "role": "Button", "label": "New Note"}}
    actions = [{"name": "ui_press", "input": {"element": "e2"}}, {"name": "type", "input": {"text": "hi"}}]
    assert label_from_actions(actions, opts) == NONE_KEY
    assert label_from_actions([{"name": "ui_press", "input": {"name": "new note"}}], opts) == "e2"


def test_build_chain_skips_jev_without_a_key(monkeypatch, capsys):
    from voicenav.cli import build_chain

    for k in ("TYPESAFE_API_KEY", "OPENROUTER_API_KEY", "AIMLAPI_API_KEY", "VOICENAV_JEV_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr("voicenav.cli.make_provider", lambda name: ScriptedProvider(name, []))
    chain = build_chain("claude", routines=True, local=None, jev=True)
    assert [p.name for p in chain] == ["routine", "intent", "claude"]
    assert "TYPESAFE_API_KEY" in capsys.readouterr().err
    monkeypatch.setenv("TYPESAFE_API_KEY", "k")
    assert [p.name for p in build_chain("claude", routines=True, local=None, jev=True)] == ["routine", "intent", "jev", "claude"]
    assert [p.name for p in build_chain("claude", routines=True, local=None, jev=False)] == ["routine", "intent", "claude"]


def test_bench_cases_resolve_to_real_options():
    from voicenav.jev_bench import CASES, ROUTINES, _MemoryRoutines, gold_key, render_screen

    p = JevProvider(config(), store=_MemoryRoutines(ROUTINES), decisions=DecisionLog(enabled=False))
    for screen, request, gold in CASES:
        opts = {o.key: o for o in p.options_for(render_screen(screen))}
        g = gold_key(gold, opts)
        assert (g == NONE_KEY) == (gold == NONE_KEY), (request, gold)


def test_routine_options_say_what_the_shortcut_does_without_typed_text():
    from voicenav.jev import routine_options

    opts = routine_options({"open notes": {"utterance": "open notes", "actions": [
        {"name": "open_app", "input": {"name": "Notes"}}, {"name": "type", "input": {"text": "secret"}}]}})
    assert opts[0].description == 'Run the saved shortcut "open notes": open the Notes app, then type some text'


def test_bench_sweep_counts_handled_and_wrong():
    from voicenav.jev_bench import Pick, sweep

    rows = [{"gold": "e1", "jev": Pick("e1", True, 1, confidence=0.9, single_step=0.6)},
            {"gold": "e2", "jev": Pick("e3", False, 1, confidence=0.55, single_step=0.9)},
            {"gold": NONE_KEY, "jev": Pick(NONE_KEY, False, 1, confidence=0.99, single_step=0.1)}]
    text = sweep(rows, 0.85, 0.8)
    lines = {l.split()[0]: l for l in text.splitlines()[1:-1]}
    assert "s>=0.0  1/2 1w" in lines["c>=0.50"]
    assert "s>=0.5  1/2 0w" in lines["c>=0.85"] and "s>=0.7  0/2 0w" in lines["c>=0.85"]
