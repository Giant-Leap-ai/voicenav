# voicenav reference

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
                                     executor: pyautogui + mss, plus axhelper (macOS accessibility)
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
- **Accessibility helper** (`axhelper/`, macOS): a small Swift program that reads any app's
  accessibility tree. Claude gets four extra tools: `ui_tree` (the front window's controls as
  text, with ids), `ui_press`, `ui_set_value` and `ui_menu` (menu commands by path). For native
  apps that replaces most screenshot-and-click steps: no image round trip, no missed clicks.
  Screenshots stay for web content and anything the tree doesn't show. "Click Save" and
  "press the OK button" go straight to the helper with no model call.
- **Jev fast path** (opt-in, `--jev` or `VOICENAV_JEV=1`): between the fixed phrases and Claude,
  [Jev](https://openrouter.ai/docs/guides/features/decisions) (TypeSafe AI's decision model)
  reads the front window's controls from the accessibility helper, plus your saved shortcuts,
  and picks the one option that does the whole request, with a calibrated confidence, in about a
  tenth of a second. It runs the pick only when it is confident (`VOICENAV_JEV_THRESHOLD`) and
  sure the request is a single step (`VOICENAV_JEV_STEP_THRESHOLD`); otherwise the request goes
  to Claude untouched. Controls labelled with words like send, delete, buy or quit are never
  offered to Jev, so those still get Claude's confirmation question. Each decision is logged to
  `~/.voicenav/jev_decisions.jsonl` under the same run id as the run log, so when Jev passes and
  Claude finishes the job, `voicenav jev export` turns what Claude did into a labelled example.
- **Clarifying questions**: when a request is ambiguous, or before anything that can't be
  undone (sending, buying, deleting, submitting), the backend asks one spoken question
  and waits. Your next utterance is the answer; "cancel" drops it.
- **Getting cheaper over time**: every run is logged locally. When the same request has
  succeeded the same way three times through Claude, using only keys, typing, waits, menu
  commands and clicks on uniquely labelled controls, the app offers to save it as a shortcut.
  Each click is checked against the accessibility tree as it happens: a click on the only
  button labelled "Send" is saved as "press Send in Mail", never as a coordinate, and replay
  fails cleanly (and hands over to Claude) if that button isn't there. Saved shortcuts replay with no model call; one
  that fails is dropped and the request goes to the next backend.
- **Finishing a request**: say the wake word, the request, then **"send"**. Pauses don't end
  the request: every piece heard before "send" is joined into one. "Cancel" (or "stop") while
  you're still speaking drops it, and a request with no new speech for 60 seconds is dropped
  rather than run. Say "send" as its own final word ("email Ana the notes, send").
- **Speed**: after each action the app waits for the front window's accessibility tree to
  change and hold still (usually 100 to 250 ms) instead of sleeping a fixed time, and Claude is
  told not to add its own waits. Screenshots show only the front window when one is focused
  (fewer pixels to process and upload, more detail for the model); `full_screenshot` shows
  everything. An identical screenshot is not uploaded twice. Capture is downscaled with a box
  reduction plus LANCZOS and saved as fast PNG: about 190 ms of processing per 5K screenshot
  becomes about 35 ms. `voicenav speed` measures old against new on your Mac, and `-v` prints
  per-step time for the model, the actions, the settling and the screenshots.
- **Streaming transcription**: Whisper transcribes while you speak. Every second of new
  speech the uncommitted audio is transcribed again with word timestamps; words two passes
  agree on are kept and their audio dropped, so each pass stays short. When you pause for
  0.25 s the rest is transcribed at once, and if it ends in the end word ("send") the request
  goes straight away instead of after the 0.8 s silence gate. Each "heard" line says how
  long after you stopped the text was ready; `--no-stream` (or `VOICENAV_STREAM=0`) gives
  the old one-pass behaviour for comparison.
- **Fewer round trips** (with the accessibility helper): the goal goes to Claude with the
  front window's controls as well as a screenshot, and the last result of every batch of
  actions carries the controls as they are after the screen settled (or "unchanged"). Claude
  acts and checks from those lists instead of spending a call on ui_tree or a screenshot each
  time. When a batch finishes the goal for certain, Claude ends it with `finish` and there is
  no extra call just to say so; if any action in that batch fails, the results go back to
  Claude instead. `VOICENAV_OBSERVE=0` turns the attached lists off.
- **Demo**: `voicenav demo` runs four fixed Calculator goals under each stage of the project,
  all from this checkout: `screens` (Claude with screenshots only, fixed waits, old
  screenshots, like v0.4), `ax` (plus the accessibility helper, v0.5), `fast` (event settling
  and window crops, v0.7), `jev` (phrases, then Jev, then Claude) and `routine` (shortcuts
  saved from the fast stage's own runs). It prints median seconds from send to done, Claude
  calls and cost per goal and stage. `--stages fast routine` picks stages, `--repeat 3` runs
  each goal three times, `--csv demo.csv` writes one row per run with the time split into
  model, actions, settling and screenshots. It uses a temporary folder for its logs and
  routines, so your own are untouched. Jev is skipped without a key.
- **Stop** a running goal at any time by saying "stop" or "cancel"; the runner checks between actions.

## Setup (macOS)

Python 3.10 or newer has to come from Homebrew; the system `/usr/bin/python3` is too old.
The commands below have no inline comments, because interactive zsh treats `#` as part of
the command.

```bash
brew install python@3.12
cd voicenav
python3.12 -m venv .venv
.venv/bin/pip install -e '.[all]'
ant auth login
```

Build the accessibility helper once (needs Xcode or the Command Line Tools,
`xcode-select --install`; nothing is signed or notarized, it runs under your terminal's
Accessibility permission):

```bash
swift build -c release --package-path axhelper
axhelper/.build/release/voicenav-ax ping
```

`ant auth login` stores Claude credentials once. Alternatively, `export ANTHROPIC_API_KEY=...`
in each new Terminal window.

Grant your terminal app **Accessibility**, **Screen Recording** and **Microphone** in
System Settings > Privacy & Security, then quit and reopen it. `voicenav check` reports
whether the first two are on.

| Command | What it does |
|---|---|
| `.venv/bin/voicenav check` | permissions, display scaling, screen capture, credentials |
| `.venv/bin/voicenav speed` | screenshot and post-action wait timings, old vs new (no model calls) |
| `.venv/bin/voicenav demo --csv demo.csv` | the same Calculator goals under every stage of the project, side by side |
| `.venv/bin/voicenav goal --dry-run open the notes app` | sees the screen, clicks and types nothing |
| `.venv/bin/voicenav goal open the notes app` | does it |
| `.venv/bin/voicenav listen` | microphone: "computer, open notes, send"; "stop" halts |
| `.venv/bin/voicenav mics --test` | list microphones and show a 5-second level meter |
| `.venv/bin/voicenav listen --mic shure` | use a specific microphone (index or part of its name) |
| `.venv/bin/voicenav listen --input stdin --mute` | type instead of speaking |
| `.venv/bin/voicenav routines candidates` | what could become a shortcut |
| `.venv/bin/voicenav ui tree --delay 3` | switch to an app; prints its controls as Claude sees them |
| `.venv/bin/voicenav ui menu --app Notes File` | lists the File menu; add `"New Note"` to choose it |
| `.venv/bin/voicenav ui press --app Notes "New Note"` | presses a control by its label |
| `.venv/bin/voicenav listen --jev` | adds the Jev fast path (needs a Jev key, below) |
| `.venv/bin/voicenav jev status` | which Jev backend, model and thresholds are in use |
| `.venv/bin/voicenav jev bench` | Jev against Claude on 57 built-in requests: accuracy, latency, cost |
| `.venv/bin/voicenav jev stats` | your logged Jev decisions: verdicts, latency, agreement with Claude |
| `.venv/bin/voicenav jev export --out jev.jsonl` | logged decisions labelled by what finished the job |

### Jev key

The code reads the key from `TYPESAFE_API_KEY` (TypeSafe's own API,
`https://api.typesafe.ai/v1/systemone`). `OPENROUTER_API_KEY` or `AIMLAPI_API_KEY` work too and
switch to that gateway automatically; `VOICENAV_JEV_BACKEND` forces one. Load it from 1Password
for the current Terminal window, never paste it anywhere:

```bash
export TYPESAFE_API_KEY="$(op read 'op://<vault>/<item>/credential')"
```

If `op` says the item has no `credential` field, list its field names (not values) with
`op item get <item> --vault '<vault>' --format json | jq -r '.fields[].label'` and use
the right one in place of `credential`.

"Open X", "launch X" and "switch to X" skip the model entirely and run `open -a X`. Otherwise apps open through `open_app` (`open -a <name>`), not Spotlight, so it doesn't matter what
cmd+space is bound to. Key combos are posted through Quartz with explicit modifier flags,
because pyautogui's own combos don't reach system shortcuts on macOS.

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
| `VOICENAV_WHISPER_DEVICE` | auto | `mps` (Apple GPU, tried first on Apple Silicon) or `cpu` |
| `VOICENAV_SEND_WORD` | `send` | word that finishes a request; empty: the first pause does |
| `VOICENAV_SEND_TIMEOUT` | `60` | seconds of silence before an unfinished request is dropped |
| `VOICENAV_STREAM` | `1` | `0` transcribes each piece in one pass after the silence gate (old behaviour) |
| `VOICENAV_MIC` | system input | microphone index or part of its name |
| `VOICENAV_MIC_THRESHOLD` | `0.015` | input level that counts as speech |
| `VOICENAV_MAX_EDGE` | `1280` | long edge of screenshots sent to the model |
| `VOICENAV_LOG` | `1` | `0` stops the run log (it stores typed text) |
| `VOICENAV_HOME` | `~/.voicenav` | run log, routines |
| `VOICENAV_AX` | `1` | `0` turns the accessibility helper off (screenshots only) |
| `VOICENAV_AX_HELPER` | `axhelper/.build/release/voicenav-ax` | path to the helper binary |
| `VOICENAV_AX_RECORD` | `1` | `0` stops tying clicks to elements (no click routines) |
| `VOICENAV_SETTLE` | `event` | `fixed` brings back the old fixed waits |
| `VOICENAV_OBSERVE` | `1` | `0` stops attaching the front window's controls to the goal and to each batch's last result |
| `VOICENAV_SHOT_CROP` | `1` | `0` sends the whole screen every time |
| `VOICENAV_SHOT` | | `legacy` uses the v0.5 screenshot pipeline (for timing comparisons) |
| `VOICENAV_JEV` | `0` | `1` adds the Jev fast path before Claude |
| `VOICENAV_JEV_BACKEND` | whichever key is set | `typesafe`, `openrouter` or `aimlapi` |
| `VOICENAV_JEV_MODEL` | `jev-latest` (TypeSafe), `typesafe/jev-1.14` (OpenRouter) | |
| `VOICENAV_JEV_THRESHOLD` | `0.80` | confidence needed to run Jev's pick |
| `VOICENAV_JEV_STEP_THRESHOLD` | `0.3` | probability that one press does the whole request (not applied to saved shortcuts) |
| `VOICENAV_JEV_TIMEOUT` | `4` | seconds before Jev is skipped for that request |
| `VOICENAV_JEV_URL`, `VOICENAV_JEV_API_KEY` | | any other endpoint with the same decisions API |

## Tests

```bash
.venv/bin/python -m pytest                                    # unit tests
xvfb-run -s '-screen 0 1600x1000x24' .venv/bin/python -m pytest -m display   # real mouse + capture (Linux)
VOICENAV_LIVE=1 .venv/bin/python -m pytest -m live           # one real goal against Claude
```

## Not built yet

- Training a local model on the run log (the log is the dataset; see `voicenav/learning.py`).
- Fuzzy matching of requests to routines without Jev; with `--jev`, Jev can pick a saved
  shortcut for a differently worded request.
- A local JEV-9B served on the Mac, tuned on `voicenav jev export` output.
- Jev choosing menu commands and filling text fields (it only presses one control today).
- Clicks the helper can't tie to one labelled element (web content, unlabelled icons,
  several identical buttons) still block a routine from being saved.
- Chrome-based browsers expose web content only partly; Electron apps are asked to turn
  their tree on (`AXManualAccessibility`), which works for most.
- Fuzzy "click X" matching (today the label must be the control's title or description).
- Dictation mode and other direct commands ("scroll down") without the agent loop.
- Using the target-speaker VAD from a separate target-speaker VAD project in place of the energy gate.
