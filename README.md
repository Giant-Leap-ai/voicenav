# Voice Navigation

Operate the whole computer by voice, with no mouse or keyboard. This first slice is
**goal mode**: say what you want done ("computer, open my calendar and tell me what's
next"), and the app looks at the screen and clicks, types and scrolls until it's done.

## How it works

```
mic ──► local Whisper ──► wake word / stop / reply parsing ──► GoalRunner
                                                                  │  cheapest first
                                ┌─────────────────────────────────┼───────────────────────┐
                                ▼                                 ▼                       ▼
                      saved routines (free)          local model (Ollama, opt-in)    Claude (default)
                                └──────────── actions in one shared vocabulary ───────────┘
                                                                  │
                                                     executor: pyautogui + mss
                                                                  │
                                       run log (~/.voicenav/runs.jsonl) ──► routine candidates
```

- **Providers** (`voicenav/providers/`) implement one interface: `GoalProvider.new_session()`
  returns a `GoalSession` with `start(goal)`, `resume(results)` and `reply(text)`. Every
  backend speaks the action vocabulary of Claude's computer toolset (`left_click`, `type`,
  `key`, `scroll`, `zoom`, ...), so the executor never cares which one is running.
- **Claude** (default) uses `claude-opus-5-5` with the `computer_toolset_20260801`
  toolset, adaptive thinking, effort `high`, prompt caching and server-side refusal
  fallbacks.
- **Ollama** is the local backend: a vision model (default `qwen2.5vl:7b`) asked for JSON
  actions under a schema. Nothing leaves the machine. Use `--provider ollama` for
  local-only, or `--local ollama` to try it before Claude.
- **Clarifying questions**: when a request is ambiguous, or before anything that can't be
  undone (sending, buying, deleting, submitting), the backend asks one spoken question
  and waits. Your next utterance is the answer; "cancel" drops it.
- **Getting cheaper over time**: every run is logged locally. When the same request has
  succeeded the same way three times through Claude, using only keys, typing and waits,
  the app offers to save it as a shortcut. Saved shortcuts replay with no model call; one
  that fails is dropped and the request goes to the next backend.
- **Stop** at any time by saying "stop" or "cancel"; the runner checks between actions.

## Setup (macOS)

```bash
cd voicenav
python3 -m venv .venv          # needs Python 3.10+ (macOS /usr/bin/python3 is too old; use Homebrew)
.venv/bin/pip install -e '.[all]'
ant auth login        # or export ANTHROPIC_API_KEY=...
```

Grant your terminal (or the app that runs it) **Accessibility**, **Screen Recording** and
**Microphone** in System Settings > Privacy & Security, or clicks and screenshots fail
silently.

```bash
.venv/bin/voicenav check                              # screen capture + credentials
.venv/bin/voicenav goal --dry-run open the notes app  # sees the screen, clicks nothing
.venv/bin/voicenav goal open the notes app            # does it
.venv/bin/voicenav listen                             # mic: "computer, open notes"
.venv/bin/voicenav listen --input stdin --mute        # type instead of speaking
.venv/bin/voicenav routines candidates                # what could become a shortcut
```

## Settings

| Variable | Default | |
|---|---|---|
| `VOICENAV_PROVIDER` | `claude` | `ollama` for local-only |
| `VOICENAV_LOCAL` | unset | `ollama` to try the local model before Claude |
| `VOICENAV_MODEL` | `claude-opus-5-5` | |
| `VOICENAV_EFFORT` | `high` | `low`/`medium` are faster and cheaper |
| `VOICENAV_FALLBACKS` | `1` | `0` turns off server-side refusal fallbacks |
| `VOICENAV_OLLAMA_MODEL` | `qwen2.5vl:7b` | any Ollama vision model |
| `VOICENAV_WAKE` | `computer` | empty: every utterance is a goal |
| `VOICENAV_WHISPER_MODEL` | `base.en` | faster-whisper model size |
| `VOICENAV_MAX_EDGE` | `1280` | long edge of screenshots sent to the model |
| `VOICENAV_LOG` | `1` | `0` stops the run log (it stores typed text) |
| `VOICENAV_HOME` | `~/.voicenav` | run log, routines |

## Tests

```bash
.venv/bin/python -m pytest                                    # unit tests
xvfb-run -s '-screen 0 1600x1000x24' .venv/bin/python -m pytest -m display   # real mouse + capture (Linux)
VOICENAV_LIVE=1 .venv/bin/python -m pytest -m live           # one real goal against Claude
```

## Not built yet

- Training a local model on the run log (the log is the dataset; see `voicenav/learning.py`).
- Fuzzy matching of requests to routines; today a routine matches only the same words
  after filler ("computer", "please", "for me") is stripped.
- Routines that click. Sequences with screen positions are never saved, because replaying
  a coordinate blind is unsafe; they need a cheap screen check first.
- Dictation mode and direct commands ("click Send", "scroll down") without the agent loop.
- Using the target-speaker VAD from a separate target-speaker VAD project in place of the energy gate.
