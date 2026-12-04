"""Make repeated goals cheaper over time.

Every goal run is appended to a local JSONL log (utterance, which backend ran it, the
actions that actually ran, the outcome). That log does two jobs:

1. Routines, in this release: when the same spoken request has succeeded the same way
   several times through Claude, and the sequence uses no screen positions, it becomes a
   candidate. Keys, typing, waits and menu commands qualify, and so do clicks that the
   accessibility helper could tie to one uniquely labelled element: those are stored as
   "press the element with this role and label" and replay fails cleanly if it isn't there. After the user says yes, it is saved and replayed
   directly next time, with no model call. If a replay fails, the routine is dropped and
   the request falls through to the next backend.
2. Training data, later: the log is the dataset for fine-tuning a local model on
   utterance -> action sequences. Nothing here trains a model yet.

Everything stays on this machine under ``~/.voicenav`` (or ``VOICENAV_HOME``). Typed text
is logged as typed, so set ``VOICENAV_LOG=0`` before dictating anything sensitive.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .actions import Action, ActionResult, ScreenInfo
from .providers.base import CaptureFn, GoalProvider, GoalSession, Turn

# Observation-only actions: dropped from a routine, they change nothing on screen.
OBSERVE_ONLY = frozenset({"screenshot", "full_screenshot", "zoom", "cursor_position", "ui_tree"})
# Actions that need no screen position, so they replay reliably.
POSITION_FREE = frozenset({"key", "type", "wait", "hold_key", "open_app", "ui_menu"})
# Element actions: replayable only by locator (role + label), never by a session element id.
BY_LOCATOR = frozenset({"ui_press", "ui_set_value"})

_FILLER_PREFIX = re.compile(
    r"^(?:(?:hey |ok |okay )?computer[, ]+)?(?:(?:please|can you|could you|would you|i want you to|go ahead and)\s+)*"
)
_FILLER_SUFFIX = re.compile(r"(?:\s+(?:please|thanks|thank you|for me|now))+$")


def voicenav_home() -> Path:
    return Path(os.environ.get("VOICENAV_HOME", Path.home() / ".voicenav"))


def normalize_utterance(text: str) -> str:
    t = text.lower().strip()
    t = re.sub(r"[^\w\s+']", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    t = _FILLER_PREFIX.sub("", t)
    t = _FILLER_SUFFIX.sub("", t)
    return t.strip()


def replayable(actions: Iterable[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """The actions as a routine, or None if any of them depends on a screen position."""
    out: list[dict[str, Any]] = []
    for a in actions:
        if a.get("replay"):
            a = a["replay"]
        name = a["name"]
        if name in OBSERVE_ONLY:
            continue
        if name in BY_LOCATOR:
            inp = a.get("input", {})
            if "locator" not in inp:
                return None
            out.append({"name": name, "input": {k: v for k, v in inp.items() if k != "element"}})
            continue
        if name == "scroll" and "coordinate" not in a.get("input", {}):
            out.append({"name": name, "input": dict(a.get("input", {}))})
            continue
        if name not in POSITION_FREE:
            return None
        out.append({"name": name, "input": dict(a.get("input", {}))})
    return out or None


def _action_record(a: Action) -> dict[str, Any]:
    rec: dict[str, Any] = {"name": a.name, "input": a.input}
    if a.replay is not None:
        rec["replay"] = {"name": a.replay.name, "input": a.replay.input}
    return rec


@dataclass
class Candidate:
    key: str
    utterance: str
    actions: list[dict[str, Any]]
    runs: int


class RunLog:
    def __init__(self, path: Path | None = None, enabled: bool | None = None):
        self.path = path or voicenav_home() / "runs.jsonl"
        if enabled is None:
            enabled = os.environ.get("VOICENAV_LOG", "1") != "0"
        self.enabled = enabled

    def append(
        self,
        *,
        utterance: str,
        provider: str,
        status: str,
        actions: list[Action],
        message: str,
        run_id: str = "",
        timings: list[dict[str, Any]] | None = None,
    ) -> None:
        if not self.enabled:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "ts": time.time(),
            "utterance": utterance,
            "key": normalize_utterance(utterance),
            "provider": provider,
            "status": status,
            "actions": [_action_record(a) for a in actions],
            "message": message,
        }
        if run_id:
            record["run_id"] = run_id
        if timings:
            record["timings"] = timings
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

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

    def candidate_for(self, key: str, min_runs: int = 3, source: str = "claude") -> Candidate | None:
        """A routine candidate for ``key``: its last ``min_runs`` runs by ``source`` all
        succeeded with the same position-free action sequence."""
        runs = [r for r in self.records() if r.get("key") == key and r.get("provider") == source]
        recent = runs[-min_runs:]
        if len(recent) < min_runs or any(r.get("status") != "done" for r in recent):
            return None
        seqs = [replayable(r.get("actions", [])) for r in recent]
        first = seqs[0]
        if first is None or any(s != first for s in seqs[1:]):
            return None
        return Candidate(key=key, utterance=recent[-1]["utterance"], actions=first, runs=len(recent))

    def candidates(self, min_runs: int = 3) -> list[Candidate]:
        keys = dict.fromkeys(r.get("key") for r in self.records() if r.get("key"))
        return [c for k in keys if (c := self.candidate_for(k, min_runs)) is not None]


class RoutineStore:
    def __init__(self, path: Path | None = None):
        self.path = path or voicenav_home() / "routines.json"

    def _load(self) -> dict[str, Any]:
        if not self.path.exists():
            return {}
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}

    def _save(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)

    def all(self) -> dict[str, Any]:
        return self._load()

    def get(self, key: str) -> dict[str, Any] | None:
        return self._load().get(key)

    def promote(self, candidate: Candidate) -> None:
        data = self._load()
        data[candidate.key] = {
            "utterance": candidate.utterance,
            "actions": candidate.actions,
            "created": time.time(),
            "uses": 0,
        }
        self._save(data)

    def record_use(self, key: str) -> None:
        data = self._load()
        if key in data:
            data[key]["uses"] = data[key].get("uses", 0) + 1
            self._save(data)

    # -- requests the user said no to saving, so we stop asking --------------------

    @property
    def _declined_path(self) -> Path:
        return self.path.with_name("declined.json")

    def decline(self, key: str) -> None:
        keys = set(self.declined())
        keys.add(key)
        self._declined_path.parent.mkdir(parents=True, exist_ok=True)
        self._declined_path.write_text(json.dumps(sorted(keys), indent=2), encoding="utf-8")

    def declined(self) -> list[str]:
        try:
            return list(json.loads(self._declined_path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            return []

    def remove(self, key: str) -> bool:
        data = self._load()
        if data.pop(key, None) is None:
            return False
        self._save(data)
        return True


class RoutineSession(GoalSession):
    def __init__(self, store: RoutineStore):
        self._store = store
        self._key = ""

    def start(self, goal: str) -> Turn:
        self._key = normalize_utterance(goal)
        routine = self._store.get(self._key)
        if routine is None:
            return Turn(done=True, failed=True, message="")
        actions = [
            Action(name=a["name"], input=dict(a.get("input", {})), id=f"routine-{i}")
            for i, a in enumerate(routine["actions"])
        ]
        return Turn(actions=actions)

    def resume(self, results: list[ActionResult]) -> Turn:
        failed = [r for r in results if not r.ok]
        if failed:
            # A routine that breaks once is not trusted again; the next run relearns it.
            self._store.remove(self._key)
            return Turn(done=True, failed=True, message=f"The saved shortcut failed: {failed[0].error}")
        self._store.record_use(self._key)
        return Turn(done=True, message="Done.")

    def reply(self, text: str) -> Turn:
        return Turn(done=True, failed=True, message="")


class RoutineProvider(GoalProvider):
    """Replays saved routines. Declines (fails at start with no actions) on a miss."""

    name = "routine"
    is_cloud = False

    def __init__(self, store: RoutineStore | None = None):
        self.store = store or RoutineStore()

    def new_session(self, screen: ScreenInfo, capture: CaptureFn) -> GoalSession:
        return RoutineSession(self.store)
