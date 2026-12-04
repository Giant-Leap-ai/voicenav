# Voice Navigation

Voice-controlled computer navigation: the user operates the whole computer by voice, with no
mouse or keyboard. Read README.md for the overview and docs/REFERENCE.md for the full architecture and settings.

- Python package `voicenav`, venv in `.venv` (`pip install -e '.[all]'`). Run tests with
  `.venv/bin/python -m pytest`; display tests need `xvfb-run` on Linux.
- Claude is the default goal-mode backend (decided by Lucas on 2026-12-03). Every backend goes
  through `voicenav/providers/base.py`; keep the executor backend-agnostic.
- Claude calls use the `computer_toolset_20260801` toolset. Results must echo
  `toolset_name: "computer"`, and assistant content must be replayed unchanged.
- Repeated Claude runs become routines only with the user's spoken yes, and only when they use
  no screen positions. Do not relax that without asking. A click counts as position-free only
  when the accessibility helper tied it to exactly one labelled element (stored as a locator:
  role + label + app, replayed as an AX press that fails if the element isn't there). Lucas
  approved this on 2026-12-04.
- `axhelper/` is a Swift package (`voicenav-ax`) that exposes the macOS accessibility tree over
  JSON lines; `voicenav/ax.py` is its client. Swift can't be built on Linux, so Python tests use
  `tests/fake_axhelper.py`. Ask Lucas before adding anything that needs code signing.
- `voicenav/jev.py` is the opt-in Jev tier (TypeSafe decision model) between intents and
  Claude. It may only run one press or one saved routine, never a control whose label matches
  `RISKY` (send, delete, buy...); widen that only with Lucas's say-so. A pass after only reading
  the tree must stay a decline (runner status "declined"), so Claude gets no handoff note.
  Decisions and runs share `run_id`; keep that join intact.
- Model coordinates refer to the latest screenshot, which may be a front-window crop: convert
  only through `PyAutoGUIExecutor.to_logical`/`to_model` (they use `self.view`). Post-action
  waits go through `settle.py`; don't add fixed sleeps.
- The run log stores typed text in plain JSONL under `~/.voicenav`; never commit it.
- Speech is segmented in `audio.segment_speech` (testable without a mic); streaming lives in
  `voicenav/stream_stt.py`. The end word may finish a piece early only when the streaming
  pass's text ends with it; the `VoiceApp` still decides what "send" means.
- With the helper, the runner attaches `executor.observation()` (the front window's controls)
  to the last result of each batch and Claude gets a fresh list with the goal; `finish` ends a
  goal with its batch only when every action in it worked. Settle polling calls the helper's
  `tree` with `register: false` so it never hands out (or flushes) element ids; keep it that
  way, or the model's ids go stale mid-goal.
