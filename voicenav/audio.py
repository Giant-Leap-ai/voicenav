"""Microphone input: device choice, level metering, silence warnings, local Whisper.

Everything here is about telling "the mic isn't reaching us" apart from "we heard you
but didn't understand": a live level meter while idle, a warning when the input is
silent, and every transcript echoed whether or not it started with the wake word.
"""

from __future__ import annotations

import os
import platform
import queue
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator

TARGET_RATE = 16000  # what Whisper expects


@dataclass
class InputDevice:
    index: int
    name: str
    channels: int
    default_rate: float
    is_default: bool


def list_inputs(sd: Any | None = None) -> list[InputDevice]:
    if sd is None:
        import sounddevice as sd
    default_in = sd.default.device[0] if isinstance(sd.default.device, (list, tuple)) else sd.default.device
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d.get("max_input_channels", 0) > 0:
            out.append(
                InputDevice(i, d["name"], int(d["max_input_channels"]), float(d["default_samplerate"]), i == default_in)
            )
    return out


def resolve_device(spec: str | int | None, devices: list[InputDevice]) -> InputDevice:
    """Pick an input by index or by (case-insensitive) part of its name; None = default."""
    if not devices:
        raise ValueError("No microphones found. Plug one in, or check System Settings > Sound > Input.")
    if spec is None or str(spec).strip() == "":
        for d in devices:
            if d.is_default:
                return d
        return devices[0]
    s = str(spec).strip()
    if s.isdigit():
        for d in devices:
            if d.index == int(s):
                return d
        raise ValueError(f"No input device with index {s}. Run `voicenav mics` to list them.")
    hits = [d for d in devices if s.lower() in d.name.lower()]
    if len(hits) == 1:
        return hits[0]
    if not hits:
        names = ", ".join(f"{d.index}: {d.name}" for d in devices)
        raise ValueError(f"No microphone matching {s!r}. Inputs: {names}")
    exact = [d for d in hits if d.name.lower() == s.lower()]
    if len(exact) == 1:
        return exact[0]
    names = ", ".join(f"{d.index}: {d.name}" for d in hits)
    raise ValueError(f"{s!r} matches several microphones ({names}); use the index instead.")


def meter_bar(rms: float, width: int = 24) -> str:
    """A bar for an RMS level, on a log scale from -60 dBFS to 0."""
    import math

    db = 20 * math.log10(max(rms, 1e-6))
    filled = int(round(max(0.0, min(1.0, (db + 60) / 60)) * width))
    return "█" * filled + "·" * (width - filled)


class LevelWatch:
    """Tracks input levels and decides when to warn that the mic is silent or too quiet."""

    def __init__(self, threshold: float, warn_after: float = 6.0, clock: Callable[[], float] = time.monotonic):
        self.threshold = threshold
        self.warn_after = warn_after
        self._clock = clock
        self._start = clock()
        self.peak = 0.0
        self.warned_silent = False
        self.warned_quiet = False

    def update(self, rms: float) -> str | None:
        """Feed one level; returns a warning the first time one applies."""
        self.peak = max(self.peak, rms)
        if self._clock() - self._start < self.warn_after:
            return None
        if self.peak < 0.0005 and not self.warned_silent:
            self.warned_silent = True
            return (
                "No sound is reaching voicenav. Either this is the wrong microphone (run "
                "`voicenav mics`, then `listen --mic <name>`), or the terminal lacks Microphone "
                "permission (System Settings > Privacy & Security > Microphone, then restart the terminal)."
            )
        if self.threshold > self.peak >= 0.0005 and not self.warned_quiet:
            self.warned_quiet = True
            return (
                f"The microphone works but never got loud enough to count as speech "
                f"(peak {self.peak:.4f}, needs {self.threshold:.4f}). Speak closer, raise the input "
                f"gain, or lower the bar with `--mic-threshold {max(self.peak * 0.6, 0.001):.3f}`."
            )
        return None


def load_whisper(model_size: str) -> tuple[Any, str]:
    """faster-whisper on the Apple Silicon GPU (MPS) when available, else CPU int8."""
    from faster_whisper import WhisperModel

    wanted = os.environ.get("VOICENAV_WHISPER_DEVICE", "").strip().lower()
    tries: list[tuple[str, str]] = []
    if wanted:
        tries.append((wanted, "default"))
    elif sys.platform == "darwin" and platform.machine() == "arm64":
        tries.append(("mps", "float16"))
    tries.append(("cpu", "int8"))
    last: Exception | None = None
    for device, compute in tries:
        try:
            return WhisperModel(model_size, device=device, compute_type=compute), f"{device}/{compute}"
        except (ValueError, RuntimeError) as exc:
            last = exc
    raise RuntimeError(f"Could not load Whisper: {last}")


def _resample(audio: Any, rate: float) -> Any:
    import numpy as np

    if int(rate) == TARGET_RATE or len(audio) == 0:
        return audio
    n = int(round(len(audio) * TARGET_RATE / rate))
    x_old = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


@dataclass
class Heard:
    """One piece of speech, transcribed."""

    text: str
    ready_s: float  # from the end of the last loud audio to the text being ready
    early: bool  # finished on the end word, before the full silence gate
    passes: int  # Whisper passes spent on it


def _env_flag(name: str, default: bool) -> bool:
    v = os.environ.get(name, "").strip().lower()
    return default if not v else v not in ("0", "false", "no", "off")


def segment_speech(
    chunks: Iterable[tuple[float, Any]],
    *,
    rate: float,
    threshold: float,
    silence_seconds: float,
    max_seconds: float,
    transcribe_full: Callable[[Any], str],
    streamer: Any | None = None,
    end_word: str = "",
    early_quiet: float = 0.25,
    clock: Callable[[], float] = time.monotonic,
    on_level: Callable[[float, bool], None] | None = None,
) -> Iterator[Heard]:
    """Energy-gated speech segmentation over ``(capture_time, mono_chunk)`` pairs.

    Without ``streamer`` a piece is transcribed in one pass after ``silence_seconds`` of
    quiet (the old behaviour). With a :class:`~voicenav.stream_stt.StreamingTranscriber` it
    is transcribed as it comes in, and a piece ending in ``end_word`` finishes after
    ``early_quiet`` instead of the full gate.
    """
    import numpy as np

    from .stream_stt import ends_with_word
    from .voice import _END_ALIASES

    speech: list[Any] = []
    active = False
    quiet = length = 0.0
    last_loud = 0.0
    passes0 = streamer.passes if streamer is not None else 0

    def reset() -> None:
        nonlocal speech, active, quiet, length
        speech, active, quiet, length = [], False, 0.0, 0.0
        if streamer is not None:
            streamer.reset()

    for t, chunk in chunks:
        rms = float(np.sqrt(np.mean(chunk**2))) if len(chunk) else 0.0
        loud = rms > threshold
        if on_level is not None:
            on_level(rms, loud or active)
        if not (loud or active):
            continue
        active = True
        if streamer is not None:
            streamer.add(chunk, loud)
        else:
            speech.append(chunk)
        dur = len(chunk) / rate
        length += dur
        if loud:
            quiet, last_loud = 0.0, t
        else:
            quiet += dur
        early = False
        if streamer is not None:
            if loud and streamer.due():
                streamer.run_pass()
            elif not loud and quiet >= early_quiet and streamer.stale and length - quiet >= 0.15:
                text = streamer.run_pass()
                early = bool(end_word) and ends_with_word(text, end_word, _END_ALIASES)
        if not (early or quiet >= silence_seconds or length >= max_seconds):
            continue
        if length - quiet < 0.15:
            reset()  # a click; a lone "send" is about 0.3 s, so that stays
            continue
        if streamer is not None:
            text = streamer.finish()
            passes = streamer.passes - passes0
            passes0 = streamer.passes
        else:
            text = transcribe_full(np.concatenate(speech))
            passes = 1
        ready = max(0.0, clock() - last_loud)
        reset()
        yield Heard(text.strip(), ready, early, passes)


def whisper_source(
    model_size: str = "base.en",
    *,
    mic: str | int | None = None,
    threshold: float = 0.015,
    silence_seconds: float = 0.8,
    max_seconds: float = 20.0,
    meter: bool = True,
    end_word: str | None = None,
    stream: bool | None = None,
    out: Callable[[str], None] = lambda s: print(s, file=sys.stderr, flush=True),
) -> Iterator[str]:
    """Microphone -> utterances, transcribed locally with faster-whisper.

    Segmentation is an energy gate; audio never leaves the machine. With streaming on (the
    default, ``VOICENAV_STREAM=0`` turns it off) the text is built while you speak and a
    piece ending in ``end_word`` is finished as soon as you pause. Needs the ``voice``
    extra. Status (device, meter, warnings, transcripts) goes to ``out`` / stderr.
    """
    import numpy as np
    import sounddevice as sd

    from .stream_stt import StreamingTranscriber, faster_whisper_words

    if stream is None:
        stream = _env_flag("VOICENAV_STREAM", True)
    if end_word is None:
        end_word = os.environ.get("VOICENAV_SEND_WORD", "send")
    device = resolve_device(mic, list_inputs(sd))
    rate = device.default_rate or TARGET_RATE
    out(f"🎙  microphone: [{device.index}] {device.name} @ {int(rate)} Hz")
    model, how = load_whisper(model_size)
    out(f"🧠 whisper {model_size} on {how}" + (", streaming" if stream else ""))

    block = int(rate * 0.03)
    frames: "queue.Queue[tuple[float, np.ndarray]]" = queue.Queue()

    def on_audio(indata, _frames, _time, _status):  # pragma: no cover - audio thread
        frames.put((time.monotonic(), indata[:, 0].copy()))

    watch = LevelWatch(threshold)
    tty = meter and sys.stderr.isatty()
    last_draw = 0.0

    def clear_meter() -> None:
        if tty:
            sys.stderr.write("\r" + " " * 70 + "\r")

    def on_level(rms: float, speaking: bool) -> None:
        nonlocal last_draw
        warning = watch.update(rms)
        if warning:
            clear_meter()
            out(f"⚠️  {warning}")
        now = time.monotonic()
        if tty and now - last_draw > 0.1:
            state = "speech" if speaking else "listening"
            sys.stderr.write(f"\r  level {meter_bar(rms)} {state:<9}")
            sys.stderr.flush()
            last_draw = now

    def transcribe_full(audio: Any) -> str:
        clear_meter()
        out("  … transcribing")
        segments, _ = model.transcribe(_resample(audio, rate), language="en", vad_filter=True)
        return " ".join(s.text.strip() for s in segments).strip()

    streamer = StreamingTranscriber(faster_whisper_words(model), rate=rate, resample=_resample) if stream else None

    def chunks() -> Iterator[tuple[float, Any]]:
        while True:
            yield frames.get()

    with sd.InputStream(device=device.index, samplerate=rate, channels=1, dtype="float32",
                        blocksize=block, callback=on_audio):
        for heard in segment_speech(
            chunks(), rate=rate, threshold=threshold, silence_seconds=silence_seconds,
            max_seconds=max_seconds, transcribe_full=transcribe_full, streamer=streamer,
            end_word=end_word, on_level=on_level,
        ):
            clear_meter()
            note = f"{heard.ready_s:.2f} s after you stopped" + (", on the end word" if heard.early else "")
            if heard.text:
                out(f"👂 heard: {heard.text}  ({note})")
                yield heard.text
            else:
                out("👂 heard sound but no words")


def mic_test(mic: str | int | None, seconds: float = 5.0, out: Callable[[str], None] = print) -> float:
    """Show a live meter for ``seconds`` and return the peak level."""
    import numpy as np
    import sounddevice as sd

    device = resolve_device(mic, list_inputs(sd))
    rate = device.default_rate or TARGET_RATE
    out(f"Testing [{device.index}] {device.name} for {seconds:.0f}s. Say something...")
    peak = 0.0
    end = time.monotonic() + seconds
    with sd.InputStream(device=device.index, samplerate=rate, channels=1, dtype="float32") as stream:
        while time.monotonic() < end:
            data, _ = stream.read(int(rate * 0.1))
            rms = float(np.sqrt(np.mean(data[:, 0] ** 2)))
            peak = max(peak, rms)
            sys.stdout.write(f"\r  level {meter_bar(rms)}  peak {peak:.4f}")
            sys.stdout.flush()
    print()
    return peak


def hear_once(mic: str | int | None, seconds: float = 5.0, model_size: str = "base.en",
              out: Callable[[str], None] = print) -> str:
    """Record ``seconds`` from the mic, report levels, and transcribe it: a one-shot check
    of the whole input path without the wake word or the energy gate."""
    import numpy as np
    import sounddevice as sd

    device = resolve_device(mic, list_inputs(sd))
    rate = device.default_rate or TARGET_RATE
    out(f"Recording {seconds:.0f}s from [{device.index}] {device.name} @ {int(rate)} Hz. Say something...")
    audio = sd.rec(int(seconds * rate), samplerate=rate, channels=1, dtype="float32", device=device.index)
    sd.wait()
    mono = audio[:, 0]
    win = max(1, int(rate * 0.03))
    frames = mono[: len(mono) // win * win].reshape(-1, win)
    rms = np.sqrt(np.mean(frames**2, axis=1)) if len(frames) else np.zeros(1)
    out(f"levels: mean RMS {float(np.mean(rms)):.4f}, peak RMS {float(np.max(rms)):.4f}, "
        f"loudest sample {float(np.max(np.abs(mono))):.4f}; speech gate is 0.015")
    model, how = load_whisper(model_size)
    segments, _ = model.transcribe(_resample(mono, rate), language="en")
    text = " ".join(s.text.strip() for s in segments).strip()
    out(f"whisper ({how}): {text or '(no words)'}")
    return text
