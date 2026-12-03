# Voice Navigation

Voice-controlled computer navigation: the user operates the whole computer by voice, with no
mouse or keyboard. Read README.md for the architecture.

- Python package `voicenav`, venv in `.venv` (`pip install -e '.[all]'`). Run tests with
  `.venv/bin/python -m pytest`; display tests need `xvfb-run` on Linux.
- Claude is the default goal-mode backend (decided by Lucas on 2026-12-03). Every backend goes
  through `voicenav/providers/base.py`; keep the executor backend-agnostic.
- Claude calls use the `computer_toolset_20260801` toolset. Results must echo
  `toolset_name: "computer"`, and assistant content must be replayed unchanged.
- Repeated Claude runs become routines only with the user's spoken yes, and only when they use
  no screen positions. Do not relax that without asking.
- The run log stores typed text in plain JSONL under `~/.voicenav`; never commit it.
