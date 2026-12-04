"""Transcribe while you speak, so the text is ready when you stop.

The old path waited for 0.8 s of silence and then transcribed the whole piece of speech,
so the wait after "send" was the silence gate plus a full Whisper pass over everything said
since the last pause. Here:

- **While you talk**, every ``step`` seconds of new audio the buffer is transcribed again
  with word timestamps. Words that two passes in a row agree on, and that end more than
  ``guard`` seconds before the end of the audio, are committed ("local agreement", as in
  whisper_streaming) and their audio is dropped from the buffer. Later passes only see the
  uncommitted tail, with the committed text as the prompt.
- **When you pause** for ``early_quiet`` seconds, the tail is transcribed straight away. If
  it ends with the end word ("send"), the piece is finished there instead of after the full
  silence gate. If not, the gate runs as before, and the result is reused when nothing loud
  came in meanwhile, so no second pass is needed.

So after "send" the wait is roughly ``early_quiet`` plus one pass over the last second or
two of speech. ``VOICENAV_STREAM=0`` turns this off for comparison.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class Word:
    text: str
    start: float  # seconds from the start of the audio handed to the model
    end: float


# audio at 16 kHz, prompt -> words
TranscribeFn = Callable[[Any, str], "list[Word]"]


def _norm(w: str) -> str:
    return re.sub(r"[^\w']", "", w.lower())


def ends_with_word(text: str, word: str, aliases: dict[str, tuple[str, ...]] | None = None) -> bool:
    if not word.strip():
        return False
    words = re.findall(r"[\w']+", text.lower())
    if not words:
        return False
    w = word.lower().strip()
    return words[-1] in (aliases or {}).get(w, (w,))


class StreamingTranscriber:
    """Incremental transcription of one piece of speech. Not thread-safe; call from one loop.

    ``add`` takes raw audio at ``rate``; ``resample`` turns the buffer into 16 kHz for the
    model. Times are audio time, so tests need no clock.
    """

    def __init__(
        self,
        transcribe: TranscribeFn,
        *,
        rate: float = 16000,
        step: float = 1.0,
        guard: float = 0.6,
        max_buffer: float = 12.0,
        resample: Callable[[Any, float], Any] | None = None,
    ):
        self._transcribe = transcribe
        self.rate = float(rate)
        self.step = step
        self.guard = guard
        self.max_buffer = max_buffer
        self._resample = resample or (lambda a, r: a)
        self.passes = 0
        self.reset()

    def reset(self) -> None:
        self._chunks: list[Any] = []
        self._samples = 0  # samples in the buffer
        self._since_pass = 0  # samples added since the last pass
        self._loud_since_pass = False
        self.committed: list[str] = []
        self._hyp: list[Word] = []  # last pass's words after the committed ones, buffer-relative
        self._have_pass = False

    # -- feeding -------------------------------------------------------------------------

    def add(self, audio: Any, loud: bool) -> None:
        n = len(audio)
        if n == 0:
            return
        self._chunks.append(audio)
        self._samples += n
        self._since_pass += n
        if loud:
            self._loud_since_pass = True

    @property
    def buffered(self) -> float:
        return self._samples / self.rate

    def due(self) -> bool:
        """Enough new speech for another pass."""
        return self._loud_since_pass and self._since_pass / self.rate >= self.step

    @property
    def stale(self) -> bool:
        """Something loud came in since the last pass (or there was none yet)."""
        return self._loud_since_pass or not self._have_pass

    # -- passes --------------------------------------------------------------------------

    def _buffer(self) -> Any:
        import numpy as np

        if len(self._chunks) > 1:
            self._chunks = [np.concatenate(self._chunks)]
        return self._chunks[0] if self._chunks else np.zeros(0, dtype=np.float32)

    def _prompt(self) -> str:
        return " ".join(self.committed)[-200:]

    def run_pass(self) -> str:
        """Transcribe the uncommitted buffer, commit what is stable; return the text so far."""
        audio = self._buffer()
        words = self._transcribe(self._resample(audio, self.rate), self._prompt()) if len(audio) else []
        self.passes += 1
        self._have_pass = True
        self._since_pass = 0
        self._loud_since_pass = False
        horizon = self.buffered - self.guard
        n = 0
        prev = self._hyp
        while n < len(words) and n < len(prev) and _norm(words[n].text) == _norm(prev[n].text) and words[n].end <= horizon:
            n += 1
        if n == 0 and self.buffered > self.max_buffer:
            # Nothing agreed for a long time: commit what is safely behind the guard anyway.
            while n < len(words) and words[n].end <= horizon:
                n += 1
        if n:
            cut = words[n - 1].end
            self.committed += [w.text for w in words[:n]]
            self._trim(cut)
            self._hyp = [Word(w.text, w.start - cut, w.end - cut) for w in words[n:]]
        else:
            self._hyp = words
        return self.text

    def _trim(self, seconds: float) -> None:
        cut = min(self._samples, max(0, int(round(seconds * self.rate))))
        buf = self._buffer()
        self._chunks = [buf[cut:]] if cut < len(buf) else []
        self._samples -= cut

    @property
    def text(self) -> str:
        return " ".join(self.committed + [w.text for w in self._hyp]).strip()

    def finish(self) -> str:
        """The whole piece. Reuses the last pass when only quiet audio came in since."""
        if self.stale:
            self.run_pass()
        out = self.text
        self.reset()
        return out


def faster_whisper_words(model: Any) -> TranscribeFn:
    """Adapt a faster-whisper model to ``TranscribeFn`` (word timestamps on)."""

    def run(audio: Any, prompt: str) -> list[Word]:
        segments, _ = model.transcribe(
            audio, language="en", vad_filter=True, word_timestamps=True,
            initial_prompt=prompt or None, condition_on_previous_text=False,
        )
        out: list[Word] = []
        for s in segments:
            for w in s.words or []:
                t = w.word.strip()
                if t:
                    out.append(Word(t, float(w.start), float(w.end)))
        return out

    return run
