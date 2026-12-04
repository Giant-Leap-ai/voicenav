"""Jev: a fast decision model between saved routines and Claude.

Jev (TypeSafe AI, "System One") does not write text or plan. Given a state and a typed
question it picks one of the options you supply and returns calibrated probabilities, in
roughly a tenth of a second. That fits the most common voice request exactly: "do the one
obvious thing on this screen".

Per request, the Jev tier:

1. reads the front window's accessibility tree (one ``ui_tree`` action, no screenshot),
2. turns every uniquely labelled, enabled control into an option, adds the saved routines
   (so "open my notes app" can reuse the shortcut saved for "open notes"), and adds
   ``none_of_these``,
3. asks Jev two questions in one call: which option fully carries out the request, and
   whether the request is a single step at all,
4. runs the pick locally when both answers clear their thresholds, and otherwise passes the
   request on to Claude untouched (a pass after only reading the tree is a decline, so Claude
   gets no "a previous attempt failed" note).

Every decision is written to ``~/.voicenav/jev_decisions.jsonl`` with the run id the run log
also uses. When Jev passes and Claude then does the job, ``voicenav jev export`` derives the
label from what Claude actually did, which turns ordinary use into training and evaluation
data for Jev (or for a local JEV-9B later).

Controls whose label suggests something that can't be undone (send, delete, buy, ...) are
never offered to Jev; those requests go to Claude, which confirms first.

Opt in with ``VOICENAV_JEV=1`` (or ``--jev``) and a key: ``TYPESAFE_API_KEY`` (TypeSafe's own
API), or ``OPENROUTER_API_KEY`` / ``AIMLAPI_API_KEY`` for those gateways. With no key the tier
is skipped with one warning.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from .actions import Action, ActionResult, ScreenInfo
from .learning import OBSERVE_ONLY, RoutineStore, normalize_utterance, replayable, voicenav_home
from .providers.base import CaptureFn, GoalProvider, GoalSession, Turn

log = logging.getLogger(__name__)

NONE_KEY = "none_of_these"

# backend name -> (endpoint, env var holding the key, default model)
BACKENDS: dict[str, tuple[str, str, str]] = {
    "typesafe": ("https://api.typesafe.ai/v1/systemone", "TYPESAFE_API_KEY", "jev-latest"),
    "openrouter": ("https://openrouter.ai/api/alpha/decisions", "OPENROUTER_API_KEY", "typesafe/jev-1.14"),
    "aimlapi": ("https://api.aimlapi.com/v1/decisions", "AIMLAPI_API_KEY", "typesafe/jev"),
}

# Roles (as ax.role_name prints them) that are containers or text, never something to press.
NOT_PRESSABLE = frozenset(
    {
        "StaticText", "Group", "ScrollArea", "SplitGroup", "Splitter", "Toolbar", "List", "Table",
        "Outline", "Image", "Unknown", "Application", "Layout", "LayoutArea", "Column", "Browser",
        "WebArea", "Heading", "ValueIndicator", "ScrollBar", "Element", "Sheet", "Dialog", "Drawer",
        "Grid", "Matte", "Ruler", "LevelIndicator", "ProgressIndicator", "BusyIndicator", "Text",
        "TextArea", "Window", "StandardWindow", "FloatingWindow", "SystemDialog", "Popover",
        "GrowArea", "Handle", "Cell", "Row",
    }
)
TEXT_ROLES = frozenset({"TextField", "SearchField", "ComboBox", "SecureTextField"})
TOGGLE_ROLES = frozenset({"CheckBox", "Switch", "RadioButton", "Toggle"})

# Labels Jev may not press: irreversible, or speaking for the user. Claude asks first.
RISKY = re.compile(
    r"\b(?:send|delete|remove|erase|trash|empty|buy|purchase|pay|order|checkout|submit|post|publish|"
    r"reply all|discard|don't save|do not save|replace|overwrite|sign out|log ?out|quit|"
    r"shut ?down|restart|uninstall|format|transfer|confirm|accept|agree|unsubscribe|block|report)\b",
    re.I,
)

_TREE_LINE = re.compile(
    r'^(?P<indent>\s*)\[(?P<id>[^\]]+)\]\s+(?P<role>\S+)'
    r'(?:\s+(?P<label>"(?:[^"\\]|\\.)*"))?'
    r'(?:\s+=\s+(?P<value>"(?:[^"\\]|\\.)*"))?'
    r'(?P<rest>.*)$'
)

STATE_MAX_CHARS = 20_000  # keeps requests in Jev's short-context mode (~32 KB)


# -- configuration -------------------------------------------------------------------


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass
class JevConfig:
    enabled: bool = False
    backend: str = "typesafe"
    url: str = BACKENDS["typesafe"][0]
    key_env: str = BACKENDS["typesafe"][1]
    model: str = BACKENDS["typesafe"][2]
    # Tuned on the 32-request bench (2026-12-04): 0 wrong at every setting down to 0.5 / 0.0;
    # 0.80 / 0.3 keeps a margin and runs 21 of 25 single-step requests locally.
    threshold: float = 0.80  # confidence in the chosen option
    step_threshold: float = 0.3  # probability that one press does the whole job (not applied to routines)
    timeout: float = 4.0
    max_options: int = 200

    @classmethod
    def from_env(cls, enabled: bool | None = None) -> "JevConfig":
        backend = os.environ.get("VOICENAV_JEV_BACKEND", "").strip().lower()
        if not backend:
            # Whichever key is present: TypeSafe's own API first, then the gateways.
            backend = next((b for b, (_, k, _) in BACKENDS.items() if os.environ.get(k)), "typesafe")
        url, key_env, model = BACKENDS.get(backend, BACKENDS["typesafe"])
        if enabled is None:
            enabled = os.environ.get("VOICENAV_JEV", "0") not in ("", "0", "false", "no")
        return cls(
            enabled=enabled,
            backend=backend if backend in BACKENDS else "custom",
            url=os.environ.get("VOICENAV_JEV_URL", url),
            key_env="VOICENAV_JEV_API_KEY" if os.environ.get("VOICENAV_JEV_API_KEY") else key_env,
            model=os.environ.get("VOICENAV_JEV_MODEL", model),
            threshold=_env_float("VOICENAV_JEV_THRESHOLD", 0.80),
            step_threshold=_env_float("VOICENAV_JEV_STEP_THRESHOLD", 0.3),
            timeout=_env_float("VOICENAV_JEV_TIMEOUT", 4.0),
            max_options=int(_env_float("VOICENAV_JEV_MAX_OPTIONS", 200)),
        )

    @property
    def api_key(self) -> str:
        return os.environ.get(self.key_env, "").strip()

    def problem(self) -> str | None:
        """Why the tier can't run, or None when it can."""
        if not self.enabled:
            return "off (VOICENAV_JEV=1 or --jev turns it on)"
        if not self.api_key:
            return f"off: {self.key_env} is not set"
        return None


# -- HTTP ----------------------------------------------------------------------------


class JevError(RuntimeError):
    pass


PostFn = Callable[[str, dict[str, Any], dict[str, str], float], dict[str, Any]]


def _http_post(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - fixed https endpoint
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            body = json.loads(exc.read().decode("utf-8"))
            msg = (body.get("error") or {}).get("message") or str(body)[:200]
        except Exception:
            msg = exc.reason
        raise JevError(f"HTTP {exc.code}: {msg}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise JevError(f"network: {exc}") from None
    except json.JSONDecodeError:
        raise JevError("the response was not JSON") from None


class JevClient:
    def __init__(self, config: JevConfig, post: PostFn | None = None):
        self.config = config
        self._post = post or _http_post

    def decide(self, state: Any, questions: dict[str, Any]) -> tuple[dict[str, Any], float]:
        """The raw response and the round trip in milliseconds."""
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
            "X-Title": "voicenav",
        }
        payload = {"model": self.config.model, "state": state, "questions": questions}
        t0 = time.perf_counter()
        resp = self._post(self.config.url, payload, headers, self.config.timeout)
        ms = (time.perf_counter() - t0) * 1000
        if not isinstance(resp, dict) or "answers" not in resp:
            err = resp.get("error") if isinstance(resp, dict) else None
            raise JevError(f"unexpected response: {err or str(resp)[:200]}")
        return resp, ms


# -- options -------------------------------------------------------------------------


@dataclass
class Option:
    key: str
    kind: str  # "element" | "routine" | "none"
    description: str
    role: str = ""
    label: str = ""
    routine_key: str = ""
    actions: list[dict[str, Any]] = field(default_factory=list)

    def record(self) -> dict[str, Any]:
        rec: dict[str, Any] = {"kind": self.kind, "description": self.description}
        for k in ("role", "label", "routine_key"):
            if getattr(self, k):
                rec[k] = getattr(self, k)
        if self.actions:
            rec["actions"] = self.actions
        return rec


def parse_tree(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Split ``ax.render_tree`` output back into its header and elements."""
    lines = text.splitlines()
    header = lines[0] if lines else ""
    out = []
    for line in lines[1:]:
        m = _TREE_LINE.match(line)
        if not m:
            continue
        rest = m.group("rest") or ""
        out.append(
            {
                "id": m.group("id"),
                "role": m.group("role"),
                "label": json.loads(m.group("label")) if m.group("label") else "",
                "value": json.loads(m.group("value")) if m.group("value") else "",
                "disabled": "(disabled)" in rest,
                "focused": "(focused)" in rest,
                "depth": len(m.group("indent")) // 2,
            }
        )
    return header, out


def _words(role: str) -> str:
    """"SearchField" -> "search field", "PopUpButton" -> "pop-up button"."""
    w = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", role).lower()
    return w.replace("pop up", "pop-up").replace("check box", "checkbox")


def _describe(role: str, label: str, value: str) -> str:
    kind = _words(role)
    if role in TEXT_ROLES:
        what = "search" if role == "SearchField" or "search" in label.lower() else "type"
        return f'Go to the {kind} "{label}", ready to {what}'
    if role in TOGGLE_ROLES:
        state = f" (now {value})" if value else ""
        return f'Toggle the {kind} "{label}"{state}'
    if role == "MenuItem":
        return f'Choose the menu item "{label}"'
    if role == "Link":
        return f'Open the link "{label}"'
    if role in ("PopUpButton", "MenuButton"):
        return f'Open the {kind} "{label}"' + (f" (now {value})" if value else "")
    return f'Press the {kind} "{label}"'


def element_options(elements: Iterable[dict[str, Any]]) -> list[Option]:
    """One option per enabled, labelled control whose role + label is unique on screen."""
    elements = list(elements)
    counts: dict[tuple[str, str], int] = {}
    for e in elements:
        counts[(e["role"], e["label"])] = counts.get((e["role"], e["label"]), 0) + 1
    out = []
    for e in elements:
        role, label = e["role"], e["label"]
        if not label or e["disabled"] or role in NOT_PRESSABLE or counts[(role, label)] != 1:
            continue
        if RISKY.search(label):
            continue
        out.append(Option(key=e["id"], kind="element", description=_describe(role, label, e["value"]), role=role, label=label))
    return out


def _step_words(a: dict[str, Any]) -> str:
    """A routine step in plain words. Typed text is left out: it may be private."""
    name, inp = a.get("name", ""), a.get("input", {}) or {}
    if name == "open_app":
        return f"open the {inp.get('name', '')} app"
    if name == "ui_menu":
        return "choose " + " > ".join(str(x) for x in inp.get("path", []))
    if name == "key":
        return f"press {inp.get('text', '')}"
    if name in ("ui_press", "ui_set_value"):
        loc = inp.get("locator") or {}
        label = loc.get("title") or loc.get("desc") or inp.get("name") or "a control"
        return f'{"press" if name == "ui_press" else "fill in"} "{label}"'
    if name == "type":
        return "type some text"
    return name.replace("_", " ")


def routine_options(routines: dict[str, Any]) -> list[Option]:
    out = []
    for i, (key, r) in enumerate(routines.items(), start=1):
        steps = ", then ".join(_step_words(a) for a in r.get("actions", []))
        out.append(
            Option(
                key=f"routine_{i}",
                kind="routine",
                description=f'Run the saved shortcut "{r.get("utterance", key)}": {steps}',
                routine_key=key,
                actions=r.get("actions", []),
            )
        )
    return out


NONE_OPTION = Option(
    key=NONE_KEY,
    kind="none",
    description=(
        "None of these: the request needs text typed, more than one step, a control or app that "
        "isn't listed, or it is unclear"
    ),
)

TARGET_INSTRUCTIONS = (
    "A user who cannot use a mouse or keyboard spoke this request to control their Mac. Pick the one "
    "option that, on its own, fully carries out the request on the current screen. If no single "
    f"option does all of it, pick {NONE_KEY}."
)
STEP_INSTRUCTIONS = (
    "Can the request be completely carried out by pressing exactly one on-screen control or running "
    "exactly one saved shortcut, with no text to type and nothing else to do afterwards?"
)


def build_questions(options: list[Option]) -> dict[str, Any]:
    return {
        "target": {
            "type": "choice",
            "instructions": TARGET_INSTRUCTIONS,
            "criteria": {o.key: o.description for o in options},
        },
        "single_step": {
            "type": "noul",
            "instructions": STEP_INSTRUCTIONS,
            "criteria": {
                "true": "One press or one saved shortcut does the whole request",
                "false": "It needs typing, several steps, information from elsewhere, or a question back",
            },
        },
    }


def build_state(request: str, tree_text: str | None) -> dict[str, Any]:
    state: dict[str, Any] = {"request": request}
    if tree_text:
        header, _ = parse_tree(tree_text)
        state["front_window"] = header
        state["controls"] = tree_text[:STATE_MAX_CHARS]
    return state


# -- deciding ------------------------------------------------------------------------


@dataclass
class Decision:
    verdict: str  # execute | escalate_none | escalate_low_confidence | escalate_multi_step | refusal | error | no_options
    choice: str | None = None
    confidence: float | None = None
    single_step: float | None = None
    probabilities: dict[str, float] = field(default_factory=dict)
    latency_ms: float | None = None
    cost: float | None = None
    model: str = ""
    error: str = ""

    @property
    def execute(self) -> bool:
        return self.verdict == "execute"


def _top(probs: dict[str, Any], n: int = 5) -> dict[str, float]:
    items = sorted(((k, float(v)) for k, v in probs.items() if isinstance(v, (int, float))), key=lambda kv: -kv[1])
    return {k: round(v, 4) for k, v in items[:n]}


def is_routine_key(key: str | None) -> bool:
    return bool(key) and key.startswith("routine_")


def interpret(resp: dict[str, Any], config: JevConfig) -> Decision:
    answers = resp.get("answers") or {}
    target = answers.get("target") or {}
    step = answers.get("single_step") or {}
    usage = resp.get("usage") or {}
    cost = usage.get("cost")
    if cost is None:
        cost = ((resp.get("meta") or {}).get("usage") or {}).get("usd_spent")
    d = Decision(verdict="error", model=str(resp.get("model", "")), cost=cost)
    if target.get("type") == "refusal" or "choice" not in target:
        d.verdict = "refusal"
        return d
    d.choice = str(target["choice"])
    probs = target.get("probabilities") or {}
    d.probabilities = _top(probs)
    conf = target.get("confidence")
    if conf is None:
        conf = probs.get(d.choice)
    d.confidence = float(conf) if conf is not None else 0.0
    if "noul" in step:
        d.single_step = float(step["noul"])
    if d.choice == NONE_KEY:
        d.verdict = "escalate_none"
    elif d.confidence < config.threshold:
        d.verdict = "escalate_low_confidence"
    elif d.single_step is not None and d.single_step < config.step_threshold and not is_routine_key(d.choice):
        # A saved shortcut is several steps by design, so Jev's single-step doubt says nothing
        # about it; the choice question already asked whether it does the whole request.
        d.verdict = "escalate_multi_step"
    else:
        d.verdict = "execute"
    return d


# -- decision log --------------------------------------------------------------------


class DecisionLog:
    def __init__(self, path: Path | None = None, enabled: bool | None = None):
        self.path = path or voicenav_home() / "jev_decisions.jsonl"
        if enabled is None:
            enabled = os.environ.get("VOICENAV_LOG", "1") != "0"
        self.enabled = enabled

    def append(self, record: dict[str, Any]) -> None:
        if not self.enabled:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as exc:
            log.warning("could not write the Jev decision log: %s", exc)

    def records(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        out = []
        with self.path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        return out


# -- the provider --------------------------------------------------------------------


class JevSession(GoalSession):
    def __init__(self, provider: "JevProvider", screen: ScreenInfo):
        self._p = provider
        self._screen = screen
        self._goal = ""
        self._phase = ""
        self._picked: Option | None = None

    def _decline(self) -> Turn:
        return Turn(done=True, failed=True, message="")

    def start(self, goal: str) -> Turn:
        self._goal = goal
        if self._screen.ax:
            self._phase = "observe"
            return Turn(actions=[Action(name="ui_tree", input={}, id="jev-tree")])
        if self._p.store.all():
            return self._decide(None)
        return self._decline()

    def resume(self, results: list[ActionResult]) -> Turn:
        if self._phase == "observe":
            r = results[0] if results else None
            return self._decide(r.text if r is not None and r.ok else None)
        if self._phase == "act":
            failed = [r for r in results if not r.ok]
            picked = self._picked
            assert picked is not None
            if failed:
                return Turn(done=True, failed=True, message=f"The fast path's pick ({picked.description}) failed: {failed[0].error}")
            if picked.kind == "routine":
                self._p.store.record_use(picked.routine_key)
                return Turn(done=True, message="Done.")
            return Turn(done=True, message=results[-1].text or "Done.")
        return self._decline()

    def reply(self, text: str) -> Turn:
        return self._decline()

    def _decide(self, tree_text: str | None) -> Turn:
        decision, options = self._p.decide(self._goal, tree_text)
        if not decision.execute or decision.choice is None:
            return self._decline()
        picked = options[decision.choice]
        self._picked = picked
        self._phase = "act"
        if picked.kind == "element":
            return Turn(actions=[Action(name="ui_press", input={"element": picked.key}, id="jev-0")])
        actions = [
            Action(name=a["name"], input=dict(a.get("input", {})), id=f"jev-{i}") for i, a in enumerate(picked.actions)
        ]
        return Turn(actions=actions) if actions else self._decline()


class JevProvider(GoalProvider):
    """Picks one control or saved routine with Jev; passes everything else on."""

    name = "jev"

    def __init__(
        self,
        config: JevConfig | None = None,
        *,
        client: JevClient | None = None,
        store: RoutineStore | None = None,
        decisions: DecisionLog | None = None,
    ) -> None:
        self.config = config or JevConfig.from_env(enabled=True)
        self.client = client or JevClient(self.config)
        self.store = store or RoutineStore()
        self.decisions = decisions or DecisionLog()
        self.run_id = ""
        self.calls = 0
        self.spent = 0.0  # USD, as reported by the API
        # Hosted Jev sends the request and the control list off this machine.
        self.is_cloud = not self.config.url.startswith(("http://localhost", "http://127.0.0.1"))

    def bind_run(self, run_id: str) -> None:
        self.run_id = run_id

    def new_session(self, screen: ScreenInfo, capture: CaptureFn) -> GoalSession:
        return JevSession(self, screen)

    def options_for(self, tree_text: str | None) -> list[Option]:
        opts: list[Option] = []
        if tree_text:
            _, elements = parse_tree(tree_text)
            opts += element_options(elements)
        routines = routine_options(self.store.all())
        room = max(0, self.config.max_options - len(routines))
        return opts[:room] + routines + [NONE_OPTION]

    def decide(self, goal: str, tree_text: str | None) -> tuple[Decision, dict[str, Option]]:
        options = self.options_for(tree_text)
        by_key = {o.key: o for o in options}
        state = build_state(goal, tree_text)
        if len(options) == 1:
            decision = Decision(verdict="no_options")
        else:
            try:
                resp, ms = self.client.decide(state, build_questions(options))
                decision = interpret(resp, self.config)
                self.calls += 1
                self.spent += float(decision.cost or 0.0)
                decision.latency_ms = round(ms, 1)
                if decision.choice is not None and decision.choice not in by_key:
                    decision.error = f"unknown option {decision.choice!r}"
                    decision.verdict = "error"
            except JevError as exc:
                log.warning("Jev unavailable, passing to the next backend: %s", exc)
                decision = Decision(verdict="error", error=str(exc))
        log.info(
            "jev %s: %s (confidence %s, single step %s, %s ms)",
            decision.verdict, decision.choice, decision.confidence, decision.single_step, decision.latency_ms,
        )
        self.decisions.append(
            {
                "ts": time.time(),
                "run_id": self.run_id,
                "utterance": goal,
                "key": normalize_utterance(goal),
                "backend": self.config.backend,
                "model": decision.model or self.config.model,
                "state": state,
                "options": {o.key: o.record() for o in options},
                "choice": decision.choice,
                "confidence": decision.confidence,
                "single_step": decision.single_step,
                "probabilities": decision.probabilities,
                "verdict": decision.verdict,
                "threshold": self.config.threshold,
                "step_threshold": self.config.step_threshold,
                "latency_ms": decision.latency_ms,
                "cost": decision.cost,
                "error": decision.error,
            }
        )
        return decision, by_key


# -- labels from Claude runs ---------------------------------------------------------


def _locator_role_label(loc: dict[str, Any]) -> tuple[str, str]:
    from .ax import role_name

    role = role_name({"role": loc.get("role", ""), "subrole": loc.get("subrole", "")})
    label = loc.get("title") or loc.get("desc") or loc.get("identifier") or ""
    return role, str(label)


def label_from_actions(actions: list[dict[str, Any]], options: dict[str, dict[str, Any]]) -> str:
    """The option a finished run's actions correspond to, or none_of_these."""
    effective = [a for a in actions if a.get("name") not in OBSERVE_ONLY]
    seq = replayable(actions)
    if seq is not None:
        for key, o in options.items():
            if o.get("kind") == "routine" and o.get("actions") == seq:
                return key
    if len(effective) != 1:
        return NONE_KEY
    a = effective[0]
    target = a.get("replay") or a
    if target.get("name") != "ui_press":
        return NONE_KEY
    inp = target.get("input", {})
    candidates: list[str] = []
    if isinstance(inp.get("locator"), dict):
        role, label = _locator_role_label(inp["locator"])
        candidates = [k for k, o in options.items() if o.get("kind") == "element" and o.get("label") == label and o.get("role") == role]
        if not candidates:
            candidates = [k for k, o in options.items() if o.get("kind") == "element" and o.get("label") == label]
    elif inp.get("name"):
        name = str(inp["name"]).lower()
        candidates = [k for k, o in options.items() if o.get("kind") == "element" and o.get("label", "").lower() == name]
    elif inp.get("element") in options:
        candidates = [inp["element"]]
    return candidates[0] if len(candidates) == 1 else NONE_KEY


def labelled_examples(decisions: list[dict[str, Any]], runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Join decisions with the run that finished the same request.

    label_source: "jev" (Jev's pick ran and the goal finished), or the backend that did the job
    after Jev passed (usually "claude"), whose actions decide the label.
    """
    by_run: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        if r.get("run_id"):
            by_run.setdefault(r["run_id"], []).append(r)
    out = []
    for d in decisions:
        if not d.get("run_id") or d.get("verdict") in ("no_options", "error"):
            continue
        finished = [r for r in by_run.get(d["run_id"], []) if r.get("status") == "done"]
        if not finished:
            continue
        run = finished[-1]
        if run.get("provider") == "jev":
            label, source = d.get("choice"), "jev"
        else:
            label, source = label_from_actions(run.get("actions", []), d.get("options", {})), run.get("provider")
        out.append(
            {
                "run_id": d["run_id"],
                "utterance": d.get("utterance"),
                "state": d.get("state"),
                "options": {k: o.get("description") for k, o in d.get("options", {}).items()},
                "label": label,
                "label_source": source,
                "jev_choice": d.get("choice"),
                "jev_confidence": d.get("confidence"),
                "jev_single_step": d.get("single_step"),
                "jev_verdict": d.get("verdict"),
                "agree": d.get("choice") == label,
                "latency_ms": d.get("latency_ms"),
            }
        )
    return out


def summarize(examples: list[dict[str, Any]], decisions: list[dict[str, Any]]) -> str:
    n = len(decisions)
    if not n:
        return "No Jev decisions logged yet."
    verdicts: dict[str, int] = {}
    for d in decisions:
        verdicts[d.get("verdict", "?")] = verdicts.get(d.get("verdict", "?"), 0) + 1
    lat = sorted(d["latency_ms"] for d in decisions if isinstance(d.get("latency_ms"), (int, float)))
    lines = [f"{n} decisions: " + ", ".join(f"{k} {v}" for k, v in sorted(verdicts.items()))]
    if lat:
        p50 = lat[len(lat) // 2]
        p90 = lat[min(len(lat) - 1, int(len(lat) * 0.9))]
        lines.append(f"latency p50 {p50:.0f} ms, p90 {p90:.0f} ms")
    labelled_by_other = [e for e in examples if e["label_source"] != "jev"]
    if labelled_by_other:
        agree = sum(e["agree"] for e in labelled_by_other)
        lines.append(f"agreement with the backend that finished after Jev passed: {agree}/{len(labelled_by_other)}")
        missed = [e for e in labelled_by_other if e["label"] != NONE_KEY]
        if missed:
            lines.append(f"single-step requests Jev passed on but could have done: {len(missed)}")
    ran = [e for e in examples if e["label_source"] == "jev"]
    if ran:
        lines.append(f"Jev picks that ran and finished: {len(ran)}")
    return "\n".join(lines)
