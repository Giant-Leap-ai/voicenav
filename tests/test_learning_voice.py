from __future__ import annotations

import pytest

from voicenav.goal_mode import GoalOutcome
from voicenav.learning import Candidate, RoutineStore, normalize_utterance, replayable
from voicenav.voice import Listener, VoiceApp, parse_command, split_end_word, yes_or_no


@pytest.mark.parametrize(
    "said,key",
    [
        ("Computer, please open Notes.", "open notes"),
        ("could you open notes for me please", "open notes"),
        ("OPEN   notes!", "open notes"),
        ("ok computer go ahead and mute the volume thanks", "mute the volume"),
    ],
)
def test_normalize(said, key):
    assert normalize_utterance(said) == key


def test_replayable_drops_observation_and_rejects_positions():
    acts = [{"name": "screenshot", "input": {}}, {"name": "key", "input": {"text": "cmd+space"}},
            {"name": "scroll", "input": {"scroll_direction": "down", "scroll_amount": 3}}]
    assert [a["name"] for a in replayable(acts)] == ["key", "scroll"]
    assert replayable([{"name": "scroll", "input": {"coordinate": [1, 1]}}]) is None
    assert replayable([{"name": "screenshot", "input": {}}]) is None


@pytest.mark.parametrize(
    "said,awaiting,kind,text",
    [
        ("Computer, open Safari.", False, "goal", "open Safari."),
        ("hey computer check my calendar", False, "goal", "check my calendar"),
        ("open safari", False, "ignore", ""),
        ("Computer", False, "wake", ""),
        ("Stop!", False, "stop", ""),
        ("computer stop", True, "stop", ""),
        ("goodbye", False, "quit", ""),
        ("the work one", True, "reply", "the work one"),
        ("computer, the work one", True, "reply", "the work one"),
    ],
)
def test_parse_command(said, awaiting, kind, text):
    cmd = parse_command(said, awaiting_reply=awaiting)
    assert cmd.kind == kind and cmd.text == text


def test_no_wake_word_treats_everything_as_goal():
    assert parse_command("open safari", wake="").kind == "goal"


def test_yes_no():
    assert yes_or_no("Yes please.") is True and yes_or_no("nope") is False and yes_or_no("open mail") is None


def test_listener_holds_other_speech_while_watching_for_stop():
    import time
    listener = Listener(iter(["computer open mail", "stop"]))
    time.sleep(0.05)
    assert listener.stop_requested("computer") is True
    assert listener.next() == "computer open mail"


class FakeRunner:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.goals, self.replies = [], []
        self.awaiting_reply = False

    def run(self, goal):
        self.goals.append(goal)
        out = self.outcomes.pop(0)
        self.awaiting_reply = out.awaiting_reply
        return out

    def reply(self, text):
        self.replies.append(text)
        out = self.outcomes.pop(0)
        self.awaiting_reply = out.awaiting_reply
        return out

    def cancel_reply(self):
        self.awaiting_reply = False


class FakeSpeaker:
    def __init__(self):
        self.said = []

    def say(self, text):
        self.said.append(text)

    def chime(self):
        self.said.append("<chime>")


def test_voice_app_clarifies_then_offers_and_saves_shortcut(home):
    cand = Candidate("open notes", "open notes", [{"name": "key", "input": {"text": "cmd+space"}}], 3)
    runner = FakeRunner([
        GoalOutcome("needs_input", "Which notes app?"),
        GoalOutcome("done", "Notes is open.", promotion=cand),
    ])
    store, speaker = RoutineStore(), FakeSpeaker()
    app = VoiceApp(runner, listener=None, speaker=speaker, routines=store)
    assert app.handle("computer, open notes")
    assert speaker.said[-1] == "Which notes app?"
    app.handle("Apple Notes")
    assert runner.replies == ["Apple Notes"]
    assert "save it as a shortcut" in speaker.said[-1]
    app.handle("yes")
    assert store.get("open notes") is not None
    assert app.handle("goodbye") is False


def test_voice_app_remembers_a_declined_offer(home):
    cand = Candidate("open notes", "open notes", [{"name": "key", "input": {"text": "x"}}], 3)
    runner = FakeRunner([GoalOutcome("done", "ok", promotion=cand), GoalOutcome("done", "ok", promotion=cand)])
    store, speaker = RoutineStore(), FakeSpeaker()
    app = VoiceApp(runner, None, speaker, routines=store)
    app.handle("computer open notes")
    app.handle("no")
    assert "open notes" in store.declined()
    app.handle("computer open notes")
    assert not any("shortcut" in s for s in speaker.said[-1:])


def test_stop_cancels_pending_question(home):
    runner = FakeRunner([GoalOutcome("needs_input", "Which one?")])
    app = VoiceApp(runner, None, FakeSpeaker())
    app.handle("computer open it")
    app.handle("cancel")
    assert runner.awaiting_reply is False


@pytest.mark.parametrize(
    "said,app",
    [
        ("open notes", "Notes"),
        ("Computer, open the Notes app.", "Notes"),
        ("launch Microsoft Word", "Microsoft Word"),
        ("switch to safari please", "Safari"),
        ("open my email and archive the newsletter", None),
        ("open the file budget.xlsx", None),
        ("open google.com", None),
        ("check my calendar", None),
    ],
)
def test_match_open_app(said, app):
    from voicenav.intents import match_open_app

    assert match_open_app(said) == app


def test_ignored_speech_is_explained(home):
    notes = []
    app = VoiceApp(FakeRunner([]), None, FakeSpeaker(), log=notes.append)
    app.handle("open safari")
    assert notes and "computer" in notes[0]


@pytest.mark.parametrize(
    "said,text,ended",
    [
        ("open notes send", "open notes", True),
        ("Open notes. Send.", "Open notes", True),
        ("Send.", "", True),
        ("sent", "", True),
        ("send the report to Ana send", "send the report to Ana", True),
        ("send the report to Ana", "send the report to Ana", False),
        ("open notes and", "open notes and", False),
        ("resend", "resend", False),
    ],
)
def test_split_end_word(said, text, ended):
    assert split_end_word(said, "send") == (text, ended)


def test_request_keeps_going_across_pauses_until_send(home):
    runner = FakeRunner([GoalOutcome("done", "Done.")])
    notes = []
    app = VoiceApp(runner, None, FakeSpeaker(), end_word="send", log=notes.append)
    app.handle("Computer, open notes")
    app.handle("and start a new note")
    assert runner.goals == [] and app.drafting
    app.handle("called groceries. Send.")
    assert runner.goals == ["open notes and start a new note called groceries"]
    assert not app.drafting


def test_bare_wake_then_request_then_send(home):
    runner = FakeRunner([GoalOutcome("done", "Done.")])
    speaker = FakeSpeaker()
    app = VoiceApp(runner, None, speaker, end_word="send", log=lambda s: None)
    app.handle("computer")
    assert "Yes?" not in speaker.said and "<chime>" in speaker.said
    app.handle("open safari")
    app.handle("send")
    assert runner.goals == ["open safari"]


def test_cancel_discards_a_request_in_progress(home):
    runner = FakeRunner([GoalOutcome("done", "Done.")])
    speaker = FakeSpeaker()
    app = VoiceApp(runner, None, speaker, end_word="send", log=lambda s: None)
    app.handle("computer delete all my files")
    app.handle("Cancel.")
    assert not app.drafting and runner.goals == []
    app.handle("computer open notes send")
    assert runner.goals == ["open notes"]


def test_unfinished_request_is_dropped_after_timeout(home):
    import queue

    runner = FakeRunner([])
    speaker = FakeSpeaker()

    class SlowListener:
        def __init__(self):
            self.items = ["computer open notes"]

        def next(self, timeout=None):
            if self.items:
                return self.items.pop(0)
            if timeout is not None and not self.dropped:
                self.dropped = True
                raise queue.Empty
            return None

        dropped = False

    app = VoiceApp(runner, SlowListener(), speaker, end_word="send", draft_timeout=0.01, log=lambda s: None)
    app.run()
    assert runner.goals == []
    assert any("dropped that request" in s for s in speaker.said)


def test_answer_to_a_question_also_ends_with_send(home):
    runner = FakeRunner([GoalOutcome("needs_input", "Which notebook?"), GoalOutcome("done", "Done.")])
    app = VoiceApp(runner, None, FakeSpeaker(), end_word="send", log=lambda s: None)
    app.handle("computer new note send")
    app.handle("the work one")
    assert runner.replies == []
    app.handle("send")
    assert runner.replies == ["the work one"]
