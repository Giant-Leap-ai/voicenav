"""Command line entry point: ``voicenav goal|listen|routines|ui|jev|check``."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from typing import Sequence

from . import BUILD, __version__
from .actions import Action, ActionResult
from .goal_mode import GoalRunner
from .learning import RoutineProvider, RoutineStore, RunLog
from .providers import GoalProvider, make_provider


def build_chain(primary: str, *, routines: bool, local: str | None, jev: bool | None = None) -> list[GoalProvider]:
    """Cheapest first: saved routines, fixed phrases, Jev (opt-in), the optional local model,
    then ``primary``."""
    from .intents import IntentProvider
    from .jev import JevConfig, JevProvider

    chain: list[GoalProvider] = []
    if routines:
        chain.append(RoutineProvider())
    chain.append(IntentProvider())
    jev_config = JevConfig.from_env(enabled=jev)
    if jev_config.enabled:
        problem = jev_config.problem()
        if problem:
            print(f"Jev fast path {problem}; continuing without it.", file=sys.stderr)
        else:
            chain.append(JevProvider(jev_config))
    if local and local != primary:
        chain.append(make_provider(local))
    chain.append(make_provider(primary))
    return chain


def _event_printer(verbose: bool):
    def on_event(kind: str, payload: object) -> None:
        if kind == "backend":
            print(f"→ using {payload}")
        elif kind == "action":
            assert isinstance(payload, Action)
            print(f"  • {payload.describe()}")
        elif kind == "result" and verbose:
            assert isinstance(payload, ActionResult)
            if not payload.ok:
                print(f"    ✗ {payload.error}")
        elif kind == "note" and verbose:
            print(f"  … {payload}")
        elif kind == "timing" and verbose:
            t = payload
            print(f"    ⏱ model {t.model_ms:.0f} ms · actions {t.exec_ms:.0f} ms "
                  f"(settle {t.settle_ms:.0f}, screenshots {t.shot_ms:.0f})")

    return on_event


def _permission_warnings() -> list[str]:
    from .mac_input import accessibility_trusted, screen_recording_allowed

    out = []
    if accessibility_trusted() is False:
        out.append(
            "Accessibility is off for this terminal: clicks and key presses will be ignored. "
            "System Settings > Privacy & Security > Accessibility, enable your terminal app, then restart it."
        )
    if screen_recording_allowed() is False:
        out.append(
            "Screen Recording is off for this terminal: screenshots will show only the desktop. "
            "System Settings > Privacy & Security > Screen Recording, enable your terminal app, then restart it."
        )
    return out


def _make_executor(dry_run: bool):
    from .executor import DryRunExecutor, PyAutoGUIExecutor

    print(f"voicenav {__version__} ({BUILD})", file=sys.stderr)
    for warning in _permission_warnings():
        print(f"⚠️  {warning}", file=sys.stderr)

    real = PyAutoGUIExecutor(max_long_edge=int(os.environ.get("VOICENAV_MAX_EDGE", "1280")))
    if real.platform == "macos":
        print(f"accessibility helper: {_ax_status(real)}", file=sys.stderr)
    return DryRunExecutor(real) if dry_run else real


def _ax_status(ex) -> str:
    from .ax import default_helper_cmd

    if ex.screen.ax:
        return "on (controls by name)"
    if ex.ax_problem:
        return f"off: {ex.ax_problem}"
    if os.environ.get("VOICENAV_AX") == "0":
        return "off (VOICENAV_AX=0)"
    if default_helper_cmd() is None:
        return "off: not built (swift build -c release --package-path axhelper)"
    return "off: the helper didn't answer"


def _add_backend_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--provider",
        choices=["claude", "ollama"],
        default=os.environ.get("VOICENAV_PROVIDER", "claude"),
        help="main backend (default: claude; 'ollama' keeps everything on this machine)",
    )
    p.add_argument(
        "--local",
        choices=["ollama"],
        default=os.environ.get("VOICENAV_LOCAL") or None,
        help="try this local model before the main backend",
    )
    p.add_argument("--no-routines", action="store_true", help="skip saved routines")
    p.add_argument("--jev", action=argparse.BooleanOptionalAction, default=None,
                   help="try the Jev fast decider before Claude (default: VOICENAV_JEV)")
    p.add_argument("--dry-run", action="store_true", help="take screenshots but do not click or type")
    p.add_argument("--max-steps", type=int, default=40)
    p.add_argument("-v", "--verbose", action="store_true")


def cmd_goal(args: argparse.Namespace) -> int:
    runner = GoalRunner(
        build_chain(args.provider, routines=not args.no_routines, local=args.local, jev=args.jev),
        _make_executor(args.dry_run),
        max_steps=args.max_steps,
        on_event=_event_printer(args.verbose),
        run_log=RunLog(),
    )
    goal = " ".join(args.text)
    outcome = runner.run(goal)
    while outcome.awaiting_reply:
        print(f"? {outcome.message}")
        try:
            answer = input("> ").strip()
        except EOFError:
            break
        if not answer:
            break
        outcome = runner.reply(answer)
    print(f"[{outcome.status} via {outcome.provider or '-'}, {outcome.steps} steps] {outcome.message}")
    if args.verbose and outcome.timings:
        model = sum(t.model_ms for t in outcome.timings)
        work = sum(t.exec_ms for t in outcome.timings)
        print(f"time: model {model:.0f} ms, actions {work:.0f} ms over {len(outcome.timings)} model calls")
    if outcome.promotion:
        print(
            f"Tip: this has run the same way {outcome.promotion.runs} times. "
            f"Save it with: voicenav routines promote {outcome.promotion.key!r}"
        )
    return 0 if outcome.status in ("done", "needs_input") else 1


def cmd_listen(args: argparse.Namespace) -> int:
    from .voice import Listener, Speaker, VoiceApp, stdin_source, whisper_source

    if args.input == "stdin":
        source = stdin_source()
    else:
        source = whisper_source(args.whisper_model, mic=args.mic, threshold=args.mic_threshold,
                                end_word=args.send_word, stream=args.stream)
    listener = Listener(source)
    store = RoutineStore()
    runner = GoalRunner(
        build_chain(args.provider, routines=not args.no_routines, local=args.local, jev=args.jev),
        _make_executor(args.dry_run),
        max_steps=args.max_steps,
        on_event=_event_printer(args.verbose),
        should_stop=lambda: listener.stop_requested(args.wake),
        run_log=RunLog(),
    )
    VoiceApp(runner, listener, Speaker(enabled=not args.mute), wake=args.wake, routines=store,
             end_word=args.send_word, draft_timeout=args.send_timeout).run()
    return 0


def cmd_mics(args: argparse.Namespace) -> int:
    from .audio import list_inputs, mic_test, resolve_device

    devices = list_inputs()
    if not devices:
        print("No microphones found.")
        return 1
    try:
        chosen = resolve_device(args.mic, devices)
    except ValueError as exc:
        print(exc)
        return 1
    for d in devices:
        tags = []
        if d.is_default:
            tags.append("system default")
        if d.index == chosen.index:
            tags.append("voicenav will use this")
        tag = f"  <- {', '.join(tags)}" if tags else ""
        print(f"[{d.index}] {d.name}  ({d.channels} ch, {int(d.default_rate)} Hz){tag}")
    print("\nPick one with: voicenav listen --mic <index or part of the name>, or export VOICENAV_MIC=...")
    if args.hear:
        from .audio import hear_once

        hear_once(args.mic)
        return 0
    if args.test:
        peak = mic_test(args.mic)
        if peak < 0.0005:
            print("Silent. Wrong device, or the terminal lacks Microphone permission "
                  "(System Settings > Privacy & Security > Microphone).")
        elif peak < 0.015:
            print(f"Quiet (peak {peak:.4f}). Speech needs 0.015 by default; try --mic-threshold {max(peak * 0.6, 0.001):.3f}.")
        else:
            print(f"Working (peak {peak:.4f}).")
    return 0


def cmd_routines(args: argparse.Namespace) -> int:
    store, run_log = RoutineStore(), RunLog()
    if args.action == "list":
        routines = store.all()
        if not routines:
            print("No saved routines.")
        for key, r in routines.items():
            steps = ", ".join(a["name"] for a in r["actions"])
            print(f"{key!r}: {len(r['actions'])} steps ({steps}); used {r.get('uses', 0)} times")
    elif args.action == "candidates":
        cands = run_log.candidates(args.min_runs)
        if not cands:
            print("No candidates yet.")
        for c in cands:
            saved = " (saved)" if store.get(c.key) else ""
            print(f"{c.key!r}: {len(c.actions)} steps, same in last {c.runs} runs{saved}")
    elif args.action == "promote":
        cand = run_log.candidate_for(args.key, args.min_runs)
        if cand is None:
            print(f"{args.key!r} is not a candidate (needs {args.min_runs} identical successful runs "
                  "that use no screen positions; clicks count only when tied to one labelled control).")
            return 1
        store.promote(cand)
        print(f"Saved {args.key!r}.")
    elif args.action == "remove":
        print("Removed." if store.remove(args.key) else "No such routine.")
        return 0
    return 0


def cmd_ui(args: argparse.Namespace) -> int:
    """Try the accessibility helper by hand: what voicenav sees, without any model."""
    from .executor import PyAutoGUIExecutor

    ex = PyAutoGUIExecutor()
    if not ex.screen.ax:
        print(f"accessibility helper {_ax_status(ex)}")
        return 1
    if args.delay > 0:
        import time

        print(f"Switch to the app you want; reading it in {args.delay:g} seconds...")
        time.sleep(args.delay)
    if args.what == "tree":
        action = Action("ui_tree", {"app": args.app, "scope": "app" if args.all else "window",
                                    "max_elements": args.max})
    elif args.what == "press":
        if not args.args:
            print("usage: voicenav ui press <label>")
            return 2
        action = Action("ui_press", {"name": " ".join(args.args), "app": args.app})
    else:
        action = Action("ui_menu", {"path": args.args, "app": args.app})
    res = ex.execute(action)
    print(res.text if res.ok else f"error: {res.error}")
    if res.replay is not None:
        print(f"replays as: {res.replay.describe()}")
    return 0 if res.ok else 1


def cmd_jev(args: argparse.Namespace) -> int:
    from .jev import DecisionLog, JevConfig, labelled_examples, summarize

    if args.action == "status":
        cfg = JevConfig.from_env()
        print(f"Jev fast path: {cfg.problem() or 'on'}")
        print(f"backend {cfg.backend} ({cfg.url}), model {cfg.model}, key from {cfg.key_env}")
        print(f"thresholds: confidence {cfg.threshold}, single step {cfg.step_threshold}; timeout {cfg.timeout}s")
        print(f"decisions logged: {len(DecisionLog().records())}")
        return 0
    if args.action == "bench":
        from .jev_bench import run_bench

        return run_bench(jev=not args.no_jev, claude=not args.no_claude,
                         claude_model=args.claude_model, claude_effort=args.claude_effort)
    decisions = DecisionLog().records()
    examples = labelled_examples(decisions, RunLog().records())
    if args.action == "export":
        import json

        out = open(args.out, "w", encoding="utf-8") if args.out else sys.stdout
        try:
            for e in examples:
                out.write(json.dumps(e, ensure_ascii=False) + "\n")
        finally:
            if args.out:
                out.close()
        if args.out:
            print(f"Wrote {len(examples)} labelled examples to {args.out}.", file=sys.stderr)
        return 0
    print(summarize(examples, decisions))
    return 0


def cmd_speed(args: argparse.Namespace) -> int:
    from .speed import run_speed

    return run_speed(rounds=args.rounds)


def cmd_demo(args: argparse.Namespace) -> int:
    from .demo import run_demo

    return run_demo(args.stages or None, repeat=args.repeat, csv_path=args.csv)


def cmd_check(args: argparse.Namespace) -> int:
    from .executor import PyAutoGUIExecutor

    from .mac_input import accessibility_trusted, screen_recording_allowed

    ex = PyAutoGUIExecutor()
    print(f"voicenav {__version__} ({BUILD})")
    print(f"platform: {ex.platform}")
    print(f"display: {ex.describe_scaling()}")
    labels = {True: "allowed", False: "NOT allowed", None: "n/a"}
    print(f"accessibility (clicks/keys): {labels[accessibility_trusted()]}")
    print(f"screen recording: {labels[screen_recording_allowed()]}")
    if ex.platform == "macos":
        print(f"key combos via Quartz with modifier flags: {'yes' if ex._mac is not None else 'NO (pyobjc Quartz missing)'}")
        print(f"accessibility helper: {_ax_status(ex)}")
    png = ex.screenshot()
    print(f"screenshot ok: {len(png):,} bytes")
    has_key = bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))
    print(f"Anthropic credentials in env: {'yes' if has_key else 'no (ant auth login also works)'}")
    from .jev import JevConfig

    print(f"Jev fast path: {JevConfig.from_env().problem() or 'on'}")
    print(f"routines saved: {len(RoutineStore().all())}; runs logged: {len(RunLog().records())}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="voicenav", description=__doc__)
    parser.add_argument("--version", action="version", version=f"voicenav {__version__} ({BUILD})")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("goal", help="carry out one goal, typed")
    p.add_argument("text", nargs="+")
    _add_backend_args(p)
    p.set_defaults(func=cmd_goal)

    p = sub.add_parser("listen", help="listen for spoken goals")
    _add_backend_args(p)
    p.add_argument("--input", choices=["mic", "stdin"], default="mic")
    p.add_argument("--wake", default=os.environ.get("VOICENAV_WAKE", "computer"),
                   help="wake word ('' to treat every utterance as a goal)")
    p.add_argument("--send-word", default=os.environ.get("VOICENAV_SEND_WORD", "send"),
                   help="say this to finish a request (default 'send'; '' ends a request at the first pause)")
    p.add_argument("--send-timeout", type=float, default=float(os.environ.get("VOICENAV_SEND_TIMEOUT", "60")),
                   help="drop an unfinished request after this many seconds with no speech (default 60)")
    p.add_argument("--whisper-model", default=os.environ.get("VOICENAV_WHISPER_MODEL", "base.en"))
    p.add_argument("--mute", action="store_true", help="print replies instead of speaking them")
    p.add_argument("--mic", default=os.environ.get("VOICENAV_MIC") or None,
                   help="microphone index or part of its name (see `voicenav mics`); default: system input")
    p.add_argument("--mic-threshold", type=float, default=float(os.environ.get("VOICENAV_MIC_THRESHOLD", "0.015")),
                   help="input level that counts as speech (default 0.015)")
    p.add_argument("--stream", action=argparse.BooleanOptionalAction, default=None,
                   help="transcribe while you speak (default on; VOICENAV_STREAM=0 turns it off)")
    p.set_defaults(func=cmd_listen)

    p = sub.add_parser("mics", help="list microphones, or test one with --test")
    p.add_argument("--test", action="store_true", help="show a live level meter for 5 seconds")
    p.add_argument("--hear", action="store_true", help="record 5 seconds, print levels and what Whisper heard")
    p.add_argument("--mic", default=os.environ.get("VOICENAV_MIC") or None)
    p.set_defaults(func=cmd_mics)

    p = sub.add_parser("routines", help="manage saved routines")
    p.add_argument("action", choices=["list", "candidates", "promote", "remove"])
    p.add_argument("key", nargs="?")
    p.add_argument("--min-runs", type=int, default=3)
    p.set_defaults(func=cmd_routines)

    p = sub.add_parser("ui", help="try the accessibility helper: tree, press <label>, menu <path...>")
    p.add_argument("what", choices=["tree", "press", "menu"])
    p.add_argument("args", nargs="*", help="press: the control's label; menu: path, e.g. File \"New Note\"")
    p.add_argument("--app", default=None, help="app name or bundle id (default: frontmost)")
    p.add_argument("--all", action="store_true", help="tree: every window, not just the focused one")
    p.add_argument("--max", type=int, default=200, help="tree: most elements to list")
    p.add_argument("--delay", type=float, default=0, help="wait this many seconds first, to switch apps")
    p.set_defaults(func=cmd_ui)

    p = sub.add_parser("jev", help="Jev fast path: status, stats, export (labelled examples), bench")
    p.add_argument("action", choices=["status", "stats", "export", "bench"])
    p.add_argument("--out", help="export: write JSONL here instead of stdout")
    p.add_argument("--no-jev", action="store_true", help="bench: Claude only")
    p.add_argument("--no-claude", action="store_true", help="bench: Jev only")
    p.add_argument("--claude-model", default=None, help="bench: default VOICENAV_MODEL or claude-opus-5-5")
    p.add_argument("--claude-effort", default="low", help="bench: effort for the Claude decision (default low)")
    p.set_defaults(func=cmd_jev)

    p = sub.add_parser("speed", help="time screenshots and post-action waits, old vs new (no model calls)")
    p.add_argument("--rounds", type=int, default=3)
    p.set_defaults(func=cmd_speed)

    from .demo import STAGES

    p = sub.add_parser("demo", help="run the same Calculator goals under each stage and compare times")
    p.add_argument("--stages", nargs="+", choices=STAGES, help=f"default: all ({' '.join(STAGES)})")
    p.add_argument("--repeat", type=int, default=1, help="runs per goal and stage; the table shows the median")
    p.add_argument("--csv", help="also write every run to this CSV file")
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("check", help="check screen capture and credentials")
    p.set_defaults(func=cmd_check)

    args = parser.parse_args(argv)
    if getattr(args, "action", None) in ("promote", "remove") and not args.key:
        parser.error(f"routines {args.action} needs a key")
    logging.basicConfig(level=logging.INFO if getattr(args, "verbose", False) else logging.WARNING)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
