from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from voicenav.audio import segment_speech  # noqa: E402
from voicenav.stream_stt import StreamingTranscriber, Word, ends_with_word  # noqa: E402

RATE = 16000
CHUNK = 480  # 30 ms

WORDS = "please open the notes app and make a new note called groceries".split()
SCRIPT = [(w, i * 0.3, i * 0.3 + 0.25) for i, w in enumerate(WORDS)]


def with_send(script):
    t = script[-1][2] + 0.05
    return script + [("send", t, t + 0.25)]


class FakeWhisper:
    """Answers from a script of (word, start, end) in absolute seconds. It knows where the
    buffer starts from how much audio was fed in total. A word still being spoken comes back
    cut short, so passes disagree on it until it is complete."""

    def __init__(self, script):
        self.script = script
        self.total = 0
        self.calls = 0
        self.prompts: list[str] = []

    def __call__(self, audio, prompt):
        self.calls += 1
        self.prompts.append(prompt)
        off = (self.total - len(audio)) / RATE
        end = self.total / RATE
        out = []
        for w, a, b in self.script:
            if a < off - 1e-6:
                continue
            if a >= end:
                break
            out.append(Word(w, a - off, b - off) if b <= end else Word(w[: max(1, len(w) // 2)], a - off, end - off))
        return out


def feed(fake, speech_s, silence_s, clock_box):
    """(capture_time, chunk) pairs: loud speech, then silence."""
    t = 0.0
    for n in range(int(round(speech_s / 0.03))):
        fake.total += CHUNK
        t += 0.03
        clock_box[0] = t
        yield t, np.full(CHUNK, 0.1, dtype=np.float32)
    for n in range(int(round(silence_s / 0.03))):
        fake.total += CHUNK
        t += 0.03
        clock_box[0] = t
        yield t, np.zeros(CHUNK, dtype=np.float32)


def run(script, speech_s, silence_s=2.0, stream=True, end_word="send"):
    fake = FakeWhisper(script)
    box = [0.0]
    full_calls = []

    def full(audio):
        full_calls.append(len(audio))
        fake.total = len(audio)
        return " ".join(w.text for w in fake(audio, ""))

    st = StreamingTranscriber(fake, rate=RATE) if stream else None
    heard = list(segment_speech(
        feed(fake, speech_s, silence_s, box), rate=RATE, threshold=0.015, silence_seconds=0.8,
        max_seconds=20.0, transcribe_full=full, streamer=st, end_word=end_word, clock=lambda: box[0],
    ))
    return heard, fake, st, full_calls


def test_streaming_commits_agreed_words_and_keeps_the_buffer_short():
    fake = FakeWhisper(SCRIPT)
    st = StreamingTranscriber(fake, rate=RATE, step=1.0, guard=0.6)
    for _ in range(int(3.6 / 0.03)):
        fake.total += CHUNK
        st.add(np.full(CHUNK, 0.1, dtype=np.float32), True)
        if st.due():
            st.run_pass()
    assert len(st.committed) >= 6 and st.buffered < 2.0
    assert fake.prompts[-1] and " ".join(st.committed).startswith(fake.prompts[-1])  # committed text is the prompt
    assert st.finish() == " ".join(WORDS)
    assert st.committed == [] and st.buffered == 0


def test_end_word_finishes_early_without_waiting_for_the_silence_gate():
    script = with_send(SCRIPT)
    heard, fake, st, _ = run(script, script[-1][2] + 0.05)
    assert len(heard) == 1
    h = heard[0]
    assert h.text == " ".join(WORDS + ["send"]) and h.early
    assert 0.2 <= h.ready_s <= 0.35


def test_without_the_end_word_the_gate_runs_and_the_pause_pass_is_reused():
    heard, fake, st, _ = run(SCRIPT, SCRIPT[-1][2] + 0.05)
    h = heard[0]
    assert h.text == " ".join(WORDS) and not h.early
    assert 0.75 <= h.ready_s <= 0.9
    calls_at_pause = fake.calls
    assert h.passes == calls_at_pause  # finish() did not transcribe again


def test_no_end_word_configured_never_finishes_early():
    script = with_send(SCRIPT)
    heard, *_ = run(script, script[-1][2] + 0.05, end_word="")
    assert not heard[0].early and heard[0].ready_s >= 0.75


def test_classic_mode_transcribes_once_after_the_gate():
    script = with_send(SCRIPT)
    heard, fake, _, full_calls = run(script, script[-1][2] + 0.05, stream=False)
    assert len(full_calls) == 1 and heard[0].passes == 1 and not heard[0].early
    assert heard[0].text.endswith("send") and heard[0].ready_s >= 0.75


def test_a_click_is_ignored_and_two_pieces_come_out_separately():
    fake = FakeWhisper([("hi", 0.0, 0.3)])
    st = StreamingTranscriber(fake, rate=RATE)
    loud = np.full(CHUNK, 0.1, dtype=np.float32)
    quiet = np.zeros(CHUNK, dtype=np.float32)
    chunks = [(0.03, loud)] + [(0.03 * i, quiet) for i in range(2, 40)]
    assert list(segment_speech(chunks, rate=RATE, threshold=0.015, silence_seconds=0.8, max_seconds=20,
                               transcribe_full=lambda a: "x", streamer=st, end_word="send")) == []
    assert fake.calls == 0


def test_ends_with_word_handles_punctuation_and_aliases():
    aliases = {"send": ("send", "sent")}
    assert ends_with_word("open notes, Send.", "send", aliases)
    assert ends_with_word("open notes sent", "send", aliases)
    assert not ends_with_word("send the notes", "send", aliases)
    assert not ends_with_word("anything", "", aliases)
