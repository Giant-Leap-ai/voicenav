"""``voicenav demo``: the same real goals under each stage of the project, side by side.

Every stage runs from this one checkout, switched by flags rather than old tags:

=========  ==================================================================  ==========
stage      what runs                                                           like
=========  ==================================================================  ==========
screens    Claude only, screenshots and clicks, fixed waits, old screenshots   v0.4
ax         Claude with the accessibility helper, fixed waits, old screenshots  v0.5
fast       Claude with the helper, event settling, window-cropped screenshots  v0.7
jev        fixed phrases, then Jev, then Claude (fast executor)                v0.6 + v0.7
routine    shortcuts saved from the fast stage's own runs, then Claude         learned
=========  ==================================================================  ==========

The goals use Calculator, because nothing it does reaches outside it. Before each goal the
demo puts Calculator in a known state (open, Basic view, cleared); that setup is not timed.
The clock starts when the goal is handed over (the moment "send" is heard in voice mode)
and stops when the goal is done.

Nothing is written to your own run log or routines: the demo keeps its logs, routines and
Jev decisions in a temporary folder.
"""

from __future__ import annotations

import csv
import statistics
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .actions import Action
from .learning import RoutineProvider, RoutineStore, RunLog, normalize_utterance, replayable

GOALS: list[str] = [
    "clear the calculator",
    "switch the calculator to scientific mode",
    "in Calculator, work out 12 times 7 and leave the answer showing",
    "use Calculator to work out 15 percent of 80",
]
STAGES = ["screens", "ax", "fast", "jev", "routine"]


@dataclass
class Result:
    stage: str
    goal: str
    run: int
    seconds: float
    status: str
    provider: str
    claude_calls: int = 0
    claude_cost: float = 0.0
    jev_calls: int = 0
    jev_cost: float = 0.0
    steps: list[dict[str, Any]] = field(default_factory=list)


def _executor(stage: str) -> Any:
    from .executor import PyAutoGUIExecutor

    if stage == "screens":
        ex = PyAutoGUIExecutor(use_ax=False, settle="fixed", crop_window=False)
        ex._legacy_shots = True
    elif stage == "ax":
        ex = PyAutoGUIExecutor(settle="fixed", crop_window=False)
        ex._legacy_shots = True
    else:
        ex = PyAutoGUIExecutor(settle="event", crop_window=True)
        ex._legacy_shots = False
    return ex


def _reset(ex: Any) -> None:
    """Calculator open, Basic view, cleared. Not timed."""
    ex.execute(Action("open_app", {"name": "Calculator"}))
    if ex.screen.ax:
        ex.execute(Action("ui_menu", {"path": ["View", "Basic"], "app": "Calculator"}))
    for _ in range(2):
        ex.execute(Action("key", {"text": "escape"}))


def run_demo(
    stages: list[str] | None = None,
    *,
    repeat: int = 1,
    csv_path: str | None = None,
    goals: list[str] | None = None,
    out: Callable[[str], None] = print,
) -> int:
    from .goal_mode import GoalRunner
    from .intents import IntentProvider
    from .jev import DecisionLog, JevConfig, JevProvider
    from .providers.claude import ClaudeProvider

    stages = stages or STAGES
    goals = goals or GOALS
    home = Path(tempfile.mkdtemp(prefix="voicenav-demo-"))
    store = RoutineStore(home / "routines.json")
    results: list[Result] = []
    learned: dict[str, list[dict[str, Any]]] = {}  # goal -> actions from the fast stage

    jev_cfg = JevConfig.from_env(enabled=True)
    executors: dict[str, Any] = {}
    # The fast executor also does the (untimed) reset before every goal, in every stage,
    # because resetting the view needs the accessibility helper.
    executors["fast"] = _executor("fast")

    for stage in stages:
        if stage == "jev" and jev_cfg.problem():
            out(f"skipping jev: {jev_cfg.problem()}")
            continue
        key = "screens" if stage == "screens" else "ax" if stage == "ax" else "fast"
        ex = executors.get(key) or executors.setdefault(key, _executor(key))
        if stage != "screens" and not ex.screen.ax:
            out(f"skipping {stage}: the accessibility helper is off")
            continue
        claude = ClaudeProvider()
        jev = None
        if stage in ("screens", "ax", "fast"):
            chain: list[Any] = [claude]
        elif stage == "jev":
            jev = JevProvider(jev_cfg, store=store, decisions=DecisionLog(home / "jev.jsonl"))
            chain = [IntentProvider(), jev, claude]
        else:
            chain = [RoutineProvider(store), claude]
        runner = GoalRunner(chain, ex, run_log=RunLog(home / "runs.jsonl", enabled=True), max_steps=25)
        setup = executors["fast"]
        out(f"\n== {stage}")
        for goal in goals:
            for i in range(repeat):
                _reset(setup if setup.screen.ax else ex)
                calls0, cost0 = claude.usage.calls, claude.usage.cost
                jcalls0, jcost0 = (jev.calls, jev.spent) if jev else (0, 0.0)
                t0 = time.perf_counter()
                outcome = runner.run(goal)
                while outcome.awaiting_reply:  # the demo answers yes to a confirmation question
                    outcome = runner.reply("yes")
                secs = time.perf_counter() - t0
                r = Result(
                    stage, goal, i + 1, secs, outcome.status, outcome.provider,
                    claude.usage.calls - calls0, claude.usage.cost - cost0,
                    (jev.calls - jcalls0) if jev else 0, (jev.spent - jcost0) if jev else 0.0,
                    [t.record() for t in outcome.timings],
                )
                results.append(r)
                out(f"  {goal!r:45} {secs:6.2f} s  {outcome.status:9} via {outcome.provider or '-':8} "
                    f"Claude calls {r.claude_calls}, ${r.claude_cost:.4f}")
                if stage == "fast" and outcome.status == "done" and outcome.provider == "claude":
                    seq = replayable([{"name": a.name, "input": a.input,
                                       **({"replay": {"name": a.replay.name, "input": a.replay.input}} if a.replay else {})}
                                      for a in outcome.actions])
                    if seq:
                        learned[goal] = seq
        if stage == "fast" and "routine" in stages:
            for goal, seq in learned.items():
                data = store.all()
                data[normalize_utterance(goal)] = {"utterance": goal, "actions": seq, "created": time.time(), "uses": 0}
                store._save(data)
            missing = [g for g in goals if g not in learned]
            if missing:
                out(f"  (no shortcut could be saved for: {', '.join(missing)}; they use screen positions)")

    for ex in executors.values():
        ax = getattr(ex, "_ax", None)
        if ax is not None:
            ax.close()
    out("")
    out(table(results, stages, goals))
    if csv_path:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["stage", "goal", "run", "seconds", "status", "provider",
                        "claude_calls", "claude_cost_usd", "jev_calls", "jev_cost_usd",
                        "model_ms", "actions_ms", "settle_ms", "screenshot_ms"])
            for r in results:
                w.writerow([r.stage, r.goal, r.run, f"{r.seconds:.3f}", r.status, r.provider,
                            r.claude_calls, f"{r.claude_cost:.5f}", r.jev_calls, f"{r.jev_cost:.6f}",
                            round(sum(s["model_ms"] for s in r.steps)), round(sum(s["exec_ms"] for s in r.steps)),
                            round(sum(s["settle_ms"] for s in r.steps)), round(sum(s["shot_ms"] for s in r.steps))])
        out(f"\nWrote {len(results)} rows to {csv_path}.")
    out(f"(demo logs in {home})")
    return 0


def table(results: list[Result], stages: list[str], goals: list[str]) -> str:
    """Median seconds per goal and stage, with Claude calls and cost."""
    present = [s for s in stages if any(r.stage == s for r in results)]
    if not present:
        return "Nothing ran."
    width = 16
    lines = ["goal".ljust(42) + "".join(s.rjust(width) for s in present)]
    totals = {s: [0.0, 0, 0.0] for s in present}
    for goal in goals:
        row = goal[:41].ljust(42)
        for s in present:
            rs = [r for r in results if r.stage == s and r.goal == goal]
            if not rs:
                row += "-".rjust(width)
                continue
            secs = statistics.median(r.seconds for r in rs)
            calls = statistics.median(r.claude_calls for r in rs)
            ok = all(r.status == "done" for r in rs)
            cell = f"{secs:.1f}s {calls:g}c" + ("" if ok else "!")
            row += cell.rjust(width)
            totals[s][0] += secs
            totals[s][1] += calls
            totals[s][2] += statistics.median(r.claude_cost + r.jev_cost for r in rs)
        lines.append(row)
    lines.append("total".ljust(42) + "".join(f"{totals[s][0]:.1f}s {totals[s][1]:g}c".rjust(width) for s in present))
    lines.append("cost".ljust(42) + "".join(f"${totals[s][2]:.3f}".rjust(width) for s in present))
    lines.append("(s = seconds from send to done, c = Claude calls, ! = a run did not finish)")
    return "\n".join(lines)
