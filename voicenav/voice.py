"""Speech in, speech out, and the listening loop around goal mode.

Input sources produce transcripts; a background ``Listener`` puts them on a queue so the
user can say "stop" while a goal is running. Speech out uses the system voice (``say`` on
macOS, ``espeak`` on Linux, SAPI on Windows) and always prints too.
"""

from __future__ import annotations

import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from typing import Callable, Iterable, Iterator

from .goal_mode import GoalOutcome, GoalRunner
from .learning import Candidate, RoutineStore

STOP_PHRASES = frozenset({"stop", "stop stop", "cancel", "never mind", "nevermind", "abort", "halt", "stop that"})
QUIT_PHRASES = frozenset({"goodbye", "stop listening", "exit voice control", "quit voice control", "turn off voice control"})
YES = frozenset({"yes", "yeah", "yep", "sure", "do it", "save it", "please do", "yes please", "ok", "okay"})
NO = frozenset({"no", "nope", "don't", "do not", "not now", "no thanks", "no thank you", "skip"})


def _clean(text: str) -> str:
    t = re.sub(r"[^\w\s']", " ", text.lower())
    return re.sub(r"\s+", " ", t).strip()


@dataclass(frozen=True)
class Command:
    kind: str  # "goal" | "reply" | "stop" | "quit" | "wake" | "ignore"
    text: str = ""


def parse_command(utterance: str, *, wake: str = "computer", awaiting_reply: bool = False) -> Command:
    cleaned = _clean(utterance)
    if not cleaned:
        return Command("ignore")
    wake_l = wake.lower().strip()
    body = cleaned
    had_wake = False
    if wake_l:
        m = re.match(rf"^(?:hey |ok |okay )?{re.escape(wake_l)}\b\s*(.*)$", cleaned)
        if m:
            had_wake, body = True, m.group(1).strip()
    if body in STOP_PHRASES:
        return Command("stop")
    if body in QUIT_PHRASES:
        return Command("quit")
    if awaiting_reply:
        return Command("reply", _strip_wake(utterance, wake_l) if had_wake else utterance.strip())
    if not wake_l:
        return Command("goal", utterance.strip())
    if had_wake:
        return Command("goal", _strip_wake(utterance, wake_l)) if body else Command("wake")
    return Command("ignore")


def _strip_wake(utterance: str, wake: str) -> str:
    return re.sub(rf"^\W*(?:hey |ok |okay )?{re.escape(wake)}\b[\s,.:!-]*", "", utterance.strip(), flags=re.I).strip()


# Words Whisper commonly writes for a spoken end word.
_END_ALIASES = {"send": ("send", "sent")}


def split_end_word(text: str, end_word: str) -> tuple[str, bool]:
    """Strip a trailing end word ("... send") from a transcript.

    Returns the text without it, and whether it was there. Only the final word counts, so
    "send the report to Ana send" becomes "send the report to Ana".
    """
    end = end_word.lower().strip()
    if not end:
        return text.strip(), False
    words = "|".join(re.escape(w) for w in _END_ALIASES.get(end, (end,)))
    m = re.search(rf"[\s,.;:!?-]*\b(?:{words})\W*$", text, flags=re.I)
    if not m:
        return text.strip(), False
    return text[: m.start()].strip(), True


def yes_or_no(utterance: str) -> bool | None:
    c = _clean(utterance)
    if c in YES or c.startswith("yes "):
        return True
    if c in NO or c.startswith("no "):
        return False
    return None


# -- speech out ------------------------------------------------------------------------


class Speaker:
    def __init__(self, enabled: bool = True, out: Callable[[str], None] = print):
        self._out = out
        self._cmd: list[str] | None = None
        if enabled:
            if sys.platform == "darwin" and shutil.which("say"):
                self._cmd = ["say"]
            elif shutil.which("espeak-ng"):
                self._cmd = ["espeak-ng"]
            elif shutil.which("espeak"):
                self._cmd = ["espeak"]
            elif sys.platform.startswith("win"):
                self._cmd = [
                    "powershell", "-NoProfile", "-Command",
                    "Add-Type -AssemblyName System.Speech; "
                    "(New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak($args[0])",
                ]

    def chime(self) -> None:
        """A short sound meaning "I'm listening", so no spoken word lands in the request."""
        if self._cmd and sys.platform == "darwin" and shutil.which("afplay"):
            try:
                subprocess.Popen(["afplay", "/System/Library/Sounds/Tink.aiff"])
            except OSError:
                pass

    def say(self, text: str) -> None:
        if not text:
            return
        self._out(f"🔊 {text}")
        if self._cmd:
            try:
                subprocess.run([*self._cmd, text], check=False, timeout=120)
            except (OSError, subprocess.TimeoutExpired):
                pass


# -- speech in -------------------------------------------------------------------------


def stdin_source(prompt: str = "🎙  ") -> Iterator[str]:
    """Typed input standing in for speech, for development and testing."""
    while True:
        try:
            line = input(prompt)
        except EOFError:
            return
        if line.strip():
            yield line


def whisper_source(*args, **kwargs) -> Iterator[str]:
    """Microphone input; see :mod:`voicenav.audio`."""
    from .audio import whisper_source as _ws

    return _ws(*args, **kwargs)


class Listener:
    """Reads a transcript source on a background thread so "stop" works mid-goal."""

    def __init__(self, source: Iterable[str]):
        self._q: "queue.Queue[str | None]" = queue.Queue()
        self._held: list[str] = []
        self._thread = threading.Thread(target=self._pump, args=(source,), daemon=True)
        self._thread.start()

    def _pump(self, source: Iterable[str]) -> None:
        try:
            for text in source:
                self._q.put(text)
        finally:
            self._q.put(None)

    def next(self, timeout: float | None = None) -> str | None:
        """The next transcript; None when the source ended. Raises queue.Empty on timeout."""
        if self._held:
            return self._held.pop(0)
        return self._q.get(timeout=timeout)

    def stop_requested(self, wake: str) -> bool:
        """Non-blocking: True if the user said a stop phrase. Other speech is held."""
        while True:
            try:
                text = self._q.get_nowait()
            except queue.Empty:
                return False
            if text is None:
                self._q.put(None)
                return False
            if parse_command(text, wake=wake).kind == "stop" or _clean(text) in STOP_PHRASES:
                return True
            self._held.append(text)


# -- the loop --------------------------------------------------------------------------


class VoiceApp:
    def __init__(
        self,
        runner: GoalRunner,
        listener: Listener,
        speaker: Speaker,
        *,
        wake: str = "computer",
        routines: RoutineStore | None = None,
        end_word: str = "",
        draft_timeout: float = 60.0,
        log: Callable[[str], None] = lambda s: print(s, file=sys.stderr, flush=True),
    ) -> None:
        self._note = log
        self.end_word = end_word.strip()
        self.draft_timeout = draft_timeout
        # While the user is still speaking a request: the pieces heard so far, and whether
        # it is a new goal or the answer to a question.
        self._draft: list[str] | None = None
        self._draft_kind = "goal"
        self.runner = runner
        self.listener = listener
        self.speaker = speaker
        self.wake = wake
        self.routines = routines
        self._offer: Candidate | None = None

    def run(self) -> None:
        hint = f"Say '{self.wake}' and then what you want done" if self.wake else "Say what you want done"
        hint += f", then '{self.end_word}'." if self.end_word else "."
        self.speaker.say(f"Voice navigation is ready. {hint}")
        while True:
            try:
                utterance = self.listener.next(timeout=self.draft_timeout if self.drafting else None)
            except queue.Empty:
                self.draft_timed_out()
                continue
            if utterance is None:
                return
            if not self.handle(utterance):
                return

    @property
    def drafting(self) -> bool:
        return self._draft is not None

    def draft_timed_out(self) -> None:
        text = " ".join(self._draft or []).strip()
        self._draft = None
        if text:
            self._note(f"   (dropped after {self.draft_timeout:.0f}s without '{self.end_word}': {text})")
        self.speaker.say(f"I didn't hear {self.end_word}, so I dropped that request.")

    def handle(self, utterance: str) -> bool:
        """Process one utterance. Returns False when the user asked to quit."""
        if self._draft is not None:
            return self._continue_draft(utterance)
        if self._offer is not None:
            answer = yes_or_no(utterance)
            if answer is not None:
                self._answer_offer(answer)
                return True
            self._offer = None  # anything else: treat as a new request

        cmd = parse_command(utterance, wake=self.wake, awaiting_reply=self.runner.awaiting_reply)
        if cmd.kind == "quit":
            self.speaker.say("Goodbye.")
            return False
        if cmd.kind == "stop":
            if self.runner.awaiting_reply:
                self.runner.cancel_reply()
            self.speaker.say("Okay, cancelled.")
            return True
        if cmd.kind == "wake":
            if self.end_word:
                self._start_draft("reply" if self.runner.awaiting_reply else "goal", "")
            else:
                self.speaker.say("Yes?")
            return True
        if cmd.kind == "ignore":
            if utterance.strip():
                self._note(f'   (ignored: it didn\'t start with "{self.wake}")')
            return True
        if self.end_word and cmd.kind in ("goal", "reply"):
            self._start_draft(cmd.kind, cmd.text)
            return True
        self._submit(cmd.kind, cmd.text)
        return True

    # -- requests that end with the end word ------------------------------------------

    def _start_draft(self, kind: str, text: str) -> None:
        self._draft, self._draft_kind = [], kind
        self.speaker.chime()
        self._note(f"   (listening until you say '{self.end_word}'; 'cancel' drops it)")
        self._absorb(text)

    def _continue_draft(self, utterance: str) -> bool:
        body = _clean(utterance)
        if self.wake:
            body = re.sub(rf"^(?:hey |ok |okay )?{re.escape(self.wake.lower())}\b\s*", "", body)
            utterance = _strip_wake(utterance, self.wake.lower())
        if body in STOP_PHRASES:
            self._draft = None
            self.speaker.say("Okay, dropped that.")
            return True
        if body in QUIT_PHRASES:
            self._draft = None
            self.speaker.say("Goodbye.")
            return False
        self._absorb(utterance)
        return True

    def _absorb(self, text: str) -> None:
        assert self._draft is not None
        text, ended = split_end_word(text, self.end_word)
        if text:
            self._draft.append(text)
        if not ended:
            if self._draft:
                self._note(f"   📝 so far: {' '.join(self._draft)}")
            return
        request, kind = " ".join(self._draft).strip(), self._draft_kind
        self._draft = None
        if not request:
            self.speaker.say("I didn't catch a request.")
            return
        self._note(f"   ✉️  request: {request}")
        if kind == "reply" and not self.runner.awaiting_reply:
            kind = "goal"
        self._submit(kind, request)

    def _submit(self, kind: str, text: str) -> None:
        if kind == "goal":
            self.speaker.say("On it.")
            self._report(self.runner.run(text))
        elif kind == "reply":
            self._report(self.runner.reply(text))

    def _report(self, outcome: GoalOutcome) -> None:
        self.speaker.say(outcome.message)
        cand = outcome.promotion
        if (
            cand is not None
            and self.routines is not None
            and self.routines.get(cand.key) is None
            and cand.key not in self.routines.declined()
        ):
            self._offer = cand
            self.speaker.say(
                f"I've done that the same way {cand.runs} times. "
                "Want me to save it as a shortcut so it runs instantly next time?"
            )

    def _answer_offer(self, yes: bool) -> None:
        cand, self._offer = self._offer, None
        assert cand is not None and self.routines is not None
        if yes:
            self.routines.promote(cand)
            self.speaker.say("Saved. Next time it will run without asking Claude.")
        else:
            self.routines.decline(cand.key)
            self.speaker.say("Okay, I won't ask about that one again.")
