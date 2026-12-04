"""``voicenav speed``: before/after timings for the screenshot pipeline and the post-action wait.

Runs on the real Mac with no model calls and no cost:

1. screenshots, 5 of each: the v0.5 pipeline (whole screen, LANCZOS, default PNG), the new
   pipeline on the whole screen, and the new pipeline cropped to the front window;
2. a short Calculator sequence (1 + 2 =, then clear), first with the old fixed waits and then
   with accessibility-event settling, reporting the time from each key press until the app is
   ready for the next step.

Calculator is used because pressing its keys changes nothing outside it.
"""

from __future__ import annotations

import statistics
import time
from typing import Callable

from .actions import Action

SEQUENCE = ["1", "+", "2", "=", "escape"]


def _median(xs: list[float]) -> float:
    return statistics.median(xs) if xs else 0.0


def run_speed(rounds: int = 3, out: Callable[[str], None] = print) -> int:
    from .executor import PyAutoGUIExecutor

    ex = PyAutoGUIExecutor()
    out(f"display: {ex.describe_scaling()}")
    out(f"accessibility helper: {'on' if ex.screen.ax else 'off (settling and window crops need it)'}")

    out("\nScreenshots (median of 5):")
    modes = [("v0.5: whole screen, LANCZOS, default PNG", "legacy", False),
             ("new: whole screen", "new", True)]
    if ex.screen.crop:
        modes.append(("new: front window only", "new", False))
    for label, kind, full in modes:
        ex._legacy_shots = kind == "legacy"
        times, sizes = [], []
        for _ in range(6):
            t0 = time.perf_counter()
            png = ex.screenshot(full=full)
            times.append((time.perf_counter() - t0) * 1000)
            sizes.append(len(png))
        times = times[1:]
        out(f"  {label:44} {_median(times):6.0f} ms  {_median(sizes) / 1024:5.0f} KB  {ex.view.model_w}x{ex.view.model_h}")
    ex._legacy_shots = False

    out("\nCalculator, key press until ready for the next step (median per key):")
    for mode in ("fixed", "event"):
        if mode == "event" and not ex.screen.ax:
            out("  event: skipped, the accessibility helper is off")
            continue
        ex.settle_mode = mode
        r = ex.execute(Action("open_app", {"name": "Calculator"}))
        open_ms = ex.last_times.action_ms + ex.last_times.settle_ms
        if not r.ok:
            out(f"  could not open Calculator: {r.error}")
            return 1
        per_key: list[float] = []
        for _ in range(rounds):
            for key in SEQUENCE:
                ex.execute(Action("key", {"text": key}))
                per_key.append(ex.last_times.action_ms + ex.last_times.settle_ms)
        label = "fixed waits (v0.5)" if mode == "fixed" else "accessibility-event settling"
        out(f"  {label:32} key {_median(per_key):5.0f} ms (max {max(per_key):4.0f}), open_app {open_ms:5.0f} ms")
    out("\nIn a goal run, -v prints the same split for every step: model, actions, settle, screenshots.")
    return 0
