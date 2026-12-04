"""Wait for the screen to settle after an action, instead of sleeping a fixed time.

Before an action that changes something, the executor fingerprints the front window's
accessibility tree (roles, labels, values, focus, frames; not the per-call element ids).
Afterwards it polls the fingerprint:

- once it differs from the "before" fingerprint, it waits until it holds still for ``quiet``
  seconds (a window finishing its animation, a list filling in) and returns;
- if nothing changes within ``first_change``, the action probably has no visible effect in
  the tree (a key the app ignores, a web page the tree doesn't show) and it returns;
- it never waits longer than ``max_wait``.

A click that opens a dialog typically returns in 100 to 250 ms where the old fixed waits
plus the model's own ``wait`` calls cost 1 to 2 seconds. Set ``VOICENAV_SETTLE=fixed`` to get
the old behaviour back for comparison.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Callable

from .actions import Action

POLL = 0.04


@dataclass
class SettleTimes:
    """How long the last action took, in milliseconds, for the timing log."""

    action_ms: float = 0.0
    settle_ms: float = 0.0
    shot_ms: float = 0.0


@dataclass(frozen=True)
class Profile:
    first_change: float  # give up waiting for any change after this long
    quiet: float  # after a change, the tree must hold still this long
    max_wait: float


DEFAULT = Profile(first_change=0.30, quiet=0.12, max_wait=2.0)
# Opening or switching apps: the window can take a while to appear.
OPEN_APP = Profile(first_change=3.0, quiet=0.20, max_wait=5.0)
# Typing: the value changes almost at once; a short quiet is enough.
TYPING = Profile(first_change=0.20, quiet=0.08, max_wait=1.0)

_NO_SETTLE = frozenset({"screenshot", "full_screenshot", "zoom", "cursor_position", "wait", "ui_tree", "mouse_move", "left_mouse_down"})


def settle_profile(action: Action) -> Profile | None:
    if action.name in _NO_SETTLE:
        return None
    if action.name == "ui_menu" and not action.input.get("path"):
        return None  # listing the menu bar changes nothing
    if action.name == "open_app":
        return OPEN_APP
    if action.name in ("type", "ui_set_value"):
        return TYPING
    return DEFAULT


_DROP = ("id",)


def fingerprint_tree(tree: dict[str, Any]) -> str:
    nodes = [{k: v for k, v in n.items() if k not in _DROP} for n in tree.get("nodes", [])]
    blob = json.dumps([tree.get("app"), tree.get("window"), nodes], sort_keys=True, ensure_ascii=False)
    return hashlib.blake2b(blob.encode("utf-8"), digest_size=16).hexdigest()


def wait_for_settle(
    fingerprint: Callable[[], str | None],
    before: str | None,
    profile: Profile,
    *,
    sleep: Callable[[float], None],
    clock: Callable[[], float],
) -> bool:
    """Block until the tree has changed and held still, or nothing changed in time.
    Returns True when a change was seen."""
    start = clock()
    last = before
    changed_at: float | None = None
    stable_since = start
    while True:
        now = clock()
        elapsed = now - start
        if elapsed >= profile.max_wait:
            return changed_at is not None
        sleep(POLL)
        fp = fingerprint()
        now = clock()
        if fp is None:
            continue  # helper hiccup: keep polling until a limit
        if fp != last:
            last = fp
            stable_since = now
            if fp != before and changed_at is None:
                changed_at = now
            continue
        if changed_at is not None and now - stable_since >= profile.quiet:
            return True
        if changed_at is None and now - start >= profile.first_change:
            return False
