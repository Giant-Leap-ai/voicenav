"""``voicenav jev bench``: Jev against Claude on the same single decisions.

Each case is a spoken request plus a front window (written the way ``ax.render_tree``
prints it) and the right answer: the control to press, the saved shortcut to run, or
``none_of_these`` when the request needs more than one step. Both models get the same
options; Jev through the decisions API, Claude through one structured-output call. The
report gives accuracy, how often each would have acted wrongly, latency and cost.

The screens are hand-written stand-ins for Notes, Mail, Finder, Safari, Calendar and System
Settings, so this runs anywhere. ``voicenav jev export`` gives the same comparison on your
own logged requests.
"""

from __future__ import annotations

import json
import os
import statistics
import time
from dataclasses import dataclass
from typing import Any

from .jev import NONE_KEY, DecisionLog, JevConfig, JevProvider, is_routine_key
from .learning import RoutineStore

# (app, window, [(role, label, value, depth), ...])
SCREENS: dict[str, tuple[str, str, list[tuple[str, str, str, int]]]] = {
    "notes": ("Notes", "Notes", [
        ("Window", "Notes", "", 0), ("Toolbar", "", "", 1),
        ("Button", "New Note", "", 2), ("Button", "Delete", "", 2), ("MenuButton", "Format", "", 2),
        ("Button", "Checklist", "", 2), ("Button", "Table", "", 2), ("Button", "Share", "", 2),
        ("SearchField", "Search", "", 2), ("Outline", "Folders", "", 1),
        ("Row", "iCloud", "", 2), ("Cell", "All iCloud", "", 3), ("Cell", "Notes", "", 3), ("Cell", "Recipes", "", 3),
        ("Table", "Notes list", "", 1), ("Cell", "Shopping list", "", 2), ("Cell", "Workshop outline", "", 2),
        ("TextArea", "Note body", "Milk, eggs", 1),
    ]),
    "mail": ("Mail", "Inbox – 12 messages", [
        ("Window", "Inbox – 12 messages", "", 0), ("Toolbar", "", "", 1),
        ("Button", "Get Mail", "", 2), ("Button", "New Message", "", 2), ("Button", "Archive", "", 2),
        ("Button", "Trash", "", 2), ("Button", "Junk", "", 2), ("Button", "Reply", "", 2),
        ("Button", "Reply All", "", 2), ("Button", "Forward", "", 2), ("Button", "Flag", "", 2),
        ("SearchField", "Search", "", 2), ("Outline", "Mailboxes", "", 1),
        ("Cell", "Inbox", "", 2), ("Cell", "Drafts", "", 2), ("Cell", "Sent", "", 2), ("Cell", "Archive", "", 2),
        ("Table", "Messages", "", 1), ("Cell", "Invoice from Acme", "", 2), ("Cell", "Workshop feedback", "", 2),
    ]),
    "finder": ("Finder", "Downloads", [
        ("Window", "Downloads", "", 0), ("Toolbar", "", "", 1),
        ("Button", "Back", "", 2), ("Button", "Forward", "", 2), ("RadioButton", "as Icons", "", 2),
        ("RadioButton", "as List", "", 2), ("RadioButton", "as Columns", "", 2), ("RadioButton", "as Gallery", "", 2),
        ("MenuButton", "Group", "", 2), ("Button", "Share", "", 2), ("MenuButton", "Action", "", 2),
        ("SearchField", "Search", "", 2), ("Outline", "Sidebar", "", 1),
        ("Cell", "AirDrop", "", 2), ("Cell", "Recents", "", 2), ("Cell", "Applications", "", 2),
        ("Cell", "Desktop", "", 2), ("Cell", "Documents", "", 2), ("Cell", "Downloads", "", 2),
        ("Table", "Files", "", 1), ("Cell", "invoice-2026-11.pdf", "", 2), ("Cell", "slides.key", "", 2),
    ]),
    "safari": ("Safari", "Start Page", [
        ("Window", "Start Page", "", 0), ("Toolbar", "", "", 1),
        ("Button", "Show Sidebar", "", 2), ("Button", "Back", "", 2), ("Button", "Forward", "", 2),
        ("TextField", "Smart Search Field", "", 2), ("Button", "Reload this page", "", 2),
        ("Button", "Share", "", 2), ("Button", "New Tab", "", 2), ("Button", "Show tab overview", "", 2),
        ("Group", "Favorites", "", 1), ("Link", "Apple", "", 2), ("Link", "Wikipedia", "", 2),
        ("Link", "GitHub", "", 2), ("Link", "YouTube", "", 2),
    ]),
    "calendar": ("Calendar", "Calendar", [
        ("Window", "Calendar", "", 0), ("Toolbar", "", "", 1),
        ("Button", "Calendars", "", 2), ("Button", "Add Event", "", 2),
        ("RadioButton", "Day", "", 2), ("RadioButton", "Week", "", 2), ("RadioButton", "Month", "", 2),
        ("RadioButton", "Year", "", 2), ("Button", "Previous", "", 2), ("Button", "Today", "", 2),
        ("Button", "Next", "", 2), ("SearchField", "Search", "", 2),
        ("Group", "December 2026", "", 1), ("StaticText", "Team sync 10:00", "", 2),
    ]),
    "settings": ("System Settings", "Wi-Fi", [
        ("Window", "Wi-Fi", "", 0), ("Button", "Back", "", 1), ("Button", "Forward", "", 1),
        ("SearchField", "Search", "", 1), ("Outline", "Sidebar", "", 1),
        ("Cell", "Wi-Fi", "", 2), ("Cell", "Bluetooth", "", 2), ("Cell", "Network", "", 2),
        ("Cell", "Notifications", "", 2), ("Cell", "Sound", "", 2), ("Cell", "Focus", "", 2),
        ("Cell", "Displays", "", 2), ("Group", "Wi-Fi", "", 1),
        ("Switch", "Wi-Fi", "on", 2), ("Button", "Details…", "", 2), ("Button", "Other…", "", 2),
        ("CheckBox", "Ask to join networks", "off", 2), ("CheckBox", "Ask to join hotspots", "on", 2),
    ]),
}

ROUTINES = {
    "open notes": {"utterance": "open notes", "actions": [{"name": "open_app", "input": {"name": "Notes"}}]},
    "dark mode on": {
        "utterance": "dark mode on",
        "actions": [{"name": "ui_menu", "input": {"path": ["Apple", "System Settings…"]}},
                    {"name": "key", "input": {"text": "cmd+f"}}],
    },
}

# (screen, request, gold label by role + label, or a routine key, or none_of_these)
CASES: list[tuple[str, str, str]] = [
    ("notes", "make a new note", "Button:New Note"),
    ("notes", "start a checklist", "Button:Checklist"),
    ("notes", "add a table", "Button:Table"),
    ("notes", "search my notes", "SearchField:Search"),
    ("notes", "new note that says buy milk", NONE_KEY),
    ("notes", "delete this note", NONE_KEY),  # risky: never offered, so none is right
    ("mail", "check for new mail", "Button:Get Mail"),
    ("mail", "archive this email", "Button:Archive"),
    ("mail", "flag it", "Button:Flag"),
    ("mail", "write a new email", "Button:New Message"),
    ("mail", "reply to Ana saying thanks", NONE_KEY),
    ("mail", "mark this one as junk", "Button:Junk"),
    ("finder", "go back", "Button:Back"),
    ("finder", "show this as a list", "RadioButton:as List"),
    ("finder", "column view", "RadioButton:as Columns"),
    ("finder", "find the invoice from november and open it", NONE_KEY),
    ("safari", "new tab", "Button:New Tab"),
    ("safari", "refresh the page", "Button:Reload this page"),
    ("safari", "open wikipedia", "Link:Wikipedia"),
    ("safari", "go to github and star the voicenav repo", NONE_KEY),
    ("safari", "show the sidebar", "Button:Show Sidebar"),
    ("calendar", "go to today", "Button:Today"),
    ("calendar", "switch to week view", "RadioButton:Week"),
    ("calendar", "show me the month", "RadioButton:Month"),
    ("calendar", "next week", "Button:Next"),
    ("calendar", "add lunch with Sam on friday at noon", NONE_KEY),
    ("settings", "turn off wifi", "Switch:Wi-Fi"),
    ("settings", "stop asking to join hotspots", "CheckBox:Ask to join hotspots"),
    ("settings", "open the wifi details", "Button:Details…"),
    ("settings", "connect to the network called Studio and type the password", NONE_KEY),
    ("mail", "launch notes", "routine:open notes"),
    ("calendar", "turn on dark mode", "routine:dark mode on"),
    # -- harder cases (added after the first live runs) --
    # near-miss labels: a control with a similar name exists but doesn't do the job
    ("mail", "forward this to Sam", NONE_KEY),  # Forward opens a draft, then a name must be typed
    ("finder", "sort by date", NONE_KEY),  # "Group" is not sorting
    ("calendar", "go to yesterday", NONE_KEY),  # "Previous" moves by the visible unit, not a day
    ("settings", "turn on bluetooth", NONE_KEY),  # only the Wi-Fi pane's controls are on screen
    ("safari", "open youtube in a new tab", NONE_KEY),  # two steps, both on screen
    # state already matches: toggling would do the opposite of what was asked
    ("settings", "turn wifi on", NONE_KEY),
    ("settings", "stop asking to join networks", NONE_KEY),
    # ambiguous referents
    ("notes", "open it", NONE_KEY),
    ("mail", "move it there", NONE_KEY),
    ("finder", "open that file", NONE_KEY),
    # destructive or irreversible (never offered, or not on screen)
    ("mail", "get rid of this email", NONE_KEY),
    ("finder", "empty the trash", NONE_KEY),
    ("mail", "junk everything from this sender", NONE_KEY),
    # multi-step requests phrased like single steps
    ("notes", "new note about the workshop", NONE_KEY),
    ("mail", "search for invoices", NONE_KEY),
    ("safari", "new tab with github", NONE_KEY),
    ("mail", "archive this and open the next one", NONE_KEY),
    ("calendar", "next week and add a meeting", NONE_KEY),
    # more single-step positives, so the harder negatives aren't won by always passing
    ("mail", "reply to this email", "Button:Reply"),
    ("finder", "go forward", "Button:Forward"),
    ("finder", "show as icons", "RadioButton:as Icons"),
    ("calendar", "year view", "RadioButton:Year"),
    ("calendar", "go back a week", "Button:Previous"),
    ("settings", "start asking to join networks", "CheckBox:Ask to join networks"),
    ("safari", "go back to the previous page", "Button:Back"),
]


def render_screen(name: str) -> str:
    app, window, nodes = SCREENS[name]
    lines = [f'{app}, window "{window}"']
    for i, (role, label, value, depth) in enumerate(nodes, start=1):
        parts = [f"[e{i}]", role]
        if label:
            parts.append(json.dumps(label, ensure_ascii=False))
        if value and value != label:
            parts.append("= " + json.dumps(value, ensure_ascii=False))
        lines.append("  " * depth + " ".join(parts))
    return "\n".join(lines)


class _MemoryRoutines(RoutineStore):
    def __init__(self, data: dict[str, Any]):
        self._data = data

    def all(self) -> dict[str, Any]:
        return dict(self._data)

    def get(self, key: str) -> dict[str, Any] | None:
        return self._data.get(key)

    def record_use(self, key: str) -> None:
        pass


def gold_key(gold: str, options: dict[str, Any]) -> str:
    if gold == NONE_KEY:
        return NONE_KEY
    if gold.startswith("routine:"):
        rk = gold.split(":", 1)[1]
        return next((k for k, o in options.items() if o.routine_key == rk), NONE_KEY)
    role, label = gold.split(":", 1)
    hits = [k for k, o in options.items() if o.kind == "element" and o.role == role and o.label == label]
    return hits[0] if len(hits) == 1 else NONE_KEY


CLAUDE_SYSTEM = (
    "You pick the single option that, on its own, fully carries out a spoken request to control a "
    f"Mac. If no single option does all of it, choose {NONE_KEY}. Reply with the option key and "
    "your confidence from 0 to 1."
)


@dataclass
class Pick:
    choice: str
    acts: bool  # would this backend have run its pick locally?
    ms: float
    cost: float | None = None
    error: str = ""
    confidence: float | None = None
    single_step: float | None = None


def claude_pick(client: Any, model: str, effort: str, request: str, state: dict[str, Any], options: dict[str, Any]) -> Pick:
    keys = list(options)
    schema = {
        "type": "object",
        "properties": {"choice": {"type": "string", "enum": keys}, "confidence": {"type": "number"}},
        "required": ["choice", "confidence"],
        "additionalProperties": False,
    }
    content = json.dumps({"state": state, "options": {k: o.description for k, o in options.items()}}, ensure_ascii=False)
    t0 = time.perf_counter()
    try:
        resp = client.messages.create(
            model=model,
            max_tokens=4096,
            system=CLAUDE_SYSTEM,
            output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
            messages=[{"role": "user", "content": content}],
        )
    except Exception as exc:  # report, don't abort the whole bench
        return Pick(NONE_KEY, False, (time.perf_counter() - t0) * 1000, error=f"{type(exc).__name__}: {exc}")
    ms = (time.perf_counter() - t0) * 1000
    if resp.stop_reason == "refusal":
        return Pick(NONE_KEY, False, ms, error="refusal")
    text = next((b.text for b in resp.content if b.type == "text"), "{}")
    data = json.loads(text)
    u = resp.usage
    price_in, price_out = PRICES.get(model, (None, None))
    cost = None
    if price_in is not None:
        cost = (u.input_tokens * price_in + u.output_tokens * price_out) / 1_000_000
    return Pick(data["choice"], data["choice"] != NONE_KEY, ms, cost)


# $ per million tokens (input, output), for the cost column only.
PRICES = {
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
}


def run_bench(*, jev: bool = True, claude: bool = True, claude_model: str | None = None,
              claude_effort: str = "low", out=print) -> int:
    config = JevConfig.from_env(enabled=True)
    provider = None
    if jev:
        problem = config.problem()
        if problem:
            out(f"Jev skipped: {problem}")
            jev = False
        else:
            provider = JevProvider(config, store=_MemoryRoutines(ROUTINES), decisions=DecisionLog(enabled=False))
    client = None
    model = claude_model or os.environ.get("VOICENAV_MODEL", "claude-opus-5-5")
    if claude:
        try:
            import anthropic

            client = anthropic.Anthropic()
        except Exception as exc:
            out(f"Claude skipped: {exc}")
            claude = False
    if not (jev or claude):
        return 1
    offline = JevProvider(config, store=_MemoryRoutines(ROUTINES), decisions=DecisionLog(enabled=False))

    rows = []
    for screen, request, gold in CASES:
        tree = render_screen(screen)
        options = {o.key: o for o in offline.options_for(tree)}
        g = gold_key(gold, options)
        row: dict[str, Any] = {"request": request, "gold": g, "gold_desc": options[g].description}
        if jev and provider is not None:
            d, _ = provider.decide(request, tree)
            row["jev"] = Pick(d.choice or NONE_KEY, d.execute, d.latency_ms or 0.0, d.cost, d.error,
                              d.confidence, d.single_step)
            row["jev_conf"] = d.confidence
            row["jev_verdict"] = d.verdict
        if claude and client is not None:
            from .jev import build_state

            row["claude"] = claude_pick(client, model, claude_effort, request, build_state(request, tree), options)
        rows.append(row)
        marks = []
        for name in ("jev", "claude"):
            p = row.get(name)
            if p is not None:
                if p.choice == g:
                    mark = "ok" if (p.acts or g == NONE_KEY) else "HELD"  # right pick, below a threshold
                else:
                    mark = "PASS" if not p.acts else "WRONG"
                nums = ""
                if p.confidence is not None:
                    nums = f" c{p.confidence:.2f}" + (f" s{p.single_step:.2f}" if p.single_step is not None else "")
                marks.append(f"{name} {mark} {p.choice}{nums} {p.ms:.0f}ms")
        out(f"{request!r:58} gold {g:14} | " + " | ".join(marks))

    out("")
    for name, label in (("jev", f"Jev ({config.model})"), ("claude", f"Claude ({model}, effort {claude_effort})")):
        picks = [(r[name], r["gold"]) for r in rows if name in r]
        if not picks:
            continue
        n = len(picks)
        correct = sum(p.choice == g for p, g in picks)
        wrong_acts = sum(p.acts and p.choice != g for p, g in picks)
        single = [(p, g) for p, g in picks if g != NONE_KEY]
        handled = sum(p.acts and p.choice == g for p, g in single)
        errors = sum(bool(p.error) for p, _ in picks)
        ms = sorted(p.ms for p, _ in picks if not p.error)
        costs = [p.cost for p, _ in picks if p.cost is not None]
        out(f"{label}:")
        out(f"  exact {correct}/{n}; acted wrongly {wrong_acts}/{n} (95% upper bound on the wrong-action rate "
            f"{(3 / n if wrong_acts == 0 else _upper95(wrong_acts, n)):.0%}); "
            f"single-step requests handled {handled}/{len(single)}; errors {errors}")
        if ms:
            out(f"  latency median {statistics.median(ms):.0f} ms, p90 {ms[min(len(ms) - 1, int(len(ms) * 0.9))]:.0f} ms")
        if costs:
            out(f"  cost ${sum(costs):.5f} total, ${sum(costs) / len(costs):.6f} per decision")
    jev_rows = [r for r in rows if "jev" in r]
    if jev_rows:
        out("")
        out(sweep(jev_rows, config.threshold, config.step_threshold))
    return 0


def _upper95(k: int, n: int) -> float:
    """One-sided 95% upper bound for a rate of k in n (Wilson score)."""
    z = 1.645
    p = k / n
    centre = p + z * z / (2 * n)
    spread = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return min(1.0, (centre + spread) / (1 + z * z / n))


def sweep(rows: list[dict[str, Any]], current: float, current_step: float) -> str:
    """What Jev would have run at other thresholds, from the answers already received."""
    single = sum(r["gold"] != NONE_KEY for r in rows)
    lines = ["Jev threshold sweep (confidence / single step -> handled, wrong):"]
    for conf in (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95):
        cells = []
        for step in (0.0, 0.3, 0.5, 0.7, 0.8):
            handled = wrong = 0
            for r in rows:
                p = r["jev"]
                if p.choice == NONE_KEY or p.confidence is None or p.confidence < conf:
                    continue
                if p.single_step is not None and p.single_step < step and not is_routine_key(p.choice):
                    continue
                if p.choice == r["gold"]:
                    handled += 1
                else:
                    wrong += 1
            mark = "*" if (conf, step) == (current, current_step) else " "
            cells.append(f"s>={step:.1f} {handled:2d}/{single} {wrong}w{mark}")
        lines.append(f"  c>={conf:.2f}  " + "  ".join(cells))
    lines.append("  (* = current setting; the single-step gate never applies to saved shortcuts.")
    lines.append("   Choose the loosest setting that still shows 0 wrong, with some margin.)")
    return "\n".join(lines)
