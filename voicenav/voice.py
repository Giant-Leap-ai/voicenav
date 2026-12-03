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


def whisper_source(
    model_size: str = "base.en",
    *,
    sample_rate: int = 16000,
    threshold: float = 0.015,
    silence_seconds: float = 0.8,
    max_seconds: float = 20.0,
) -> Iterator[str]:
    """Microphone -> utterances, transcribed locally with faster-whisper.

    Segmentation is a simple energy gate; speech audio never leaves the machine. Needs
    the ``voice`` extra (``pip install -e '.[voice]'``).
    """
    import numpy as np
    import sounddevice as sd
    from faster_whisper import WhisperModel

    model = WhisperModel(model_size, device="auto", compute_type="int8")
    block = int(sample_rate * 0.03)
    frames: "queue.Queue[np.ndarray]" = queue.Queue()

    def on_audio(indata, _frames, _time, _status):  # pragma: no cover - audio thread
        frames.put(indata[:, 0].copy())

    with sd.InputStream(samplerate=sample_rate, channels=1, dtype="float32", blocksize=block, callback=on_audio):
        speech: list[np.ndarray] = []
        quiet = 0.0
        while True:
            chunk = frames.get()
            loud = float(np.sqrt(np.mean(chunk**2))) > threshold
            if loud or speech:
                speech.append(chunk)
            if not speech:
                continue
            quiet = 0.0 if loud else quiet + len(chunk) / sample_rate
            length = sum(len(c) for c in speech) / sample_rate
            if quiet >= silence_seconds or length >= max_seconds:
                audio = np.concatenate(speech)
                speech, quiet = [], 0.0
                if length - silence_seconds < 0.25:
                    continue  # a click or cough
                segments, _ = model.transcribe(audio, language="en", vad_filter=True)
                text = " ".join(s.text.strip() for s in segments).strip()
                if text:
                    yield text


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

    def next(self) -> str | None:
        if self._held:
            return self._held.pop(0)
        return self._q.get()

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
    ) -> None:
        self.runner = runner
        self.listener = listener
        self.speaker = speaker
        self.wake = wake
        self.routines = routines
        self._offer: Candidate | None = None

    def run(self) -> None:
        hint = f"Say '{self.wake}' and then what you want done." if self.wake else "Say what you want done."
        self.speaker.say(f"Voice navigation is ready. {hint}")
        while True:
            utterance = self.listener.next()
            if utterance is None:
                return
            if not self.handle(utterance):
                return

    def handle(self, utterance: str) -> bool:
        """Process one utterance. Returns False when the user asked to quit."""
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
            self.speaker.say("Yes?")
            return True
        if cmd.kind == "goal":
            self.speaker.say("On it.")
            self._report(self.runner.run(cmd.text))
        elif cmd.kind == "reply":
            self._report(self.runner.reply(cmd.text))
        return True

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
