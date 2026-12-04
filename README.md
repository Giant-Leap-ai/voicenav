# voicenav

**Operate an entire Mac by voice, with no mouse or keyboard, and make every repeated request cheaper and faster than the last.**

voicenav turns speech into computer actions through a tiered router: deterministic shortcuts first, a sub-200 ms decision model second, and a frontier computer-use agent (Claude) only when nothing cheaper can do the job. Every tier is measured by an eval harness, and every Claude run is logged as training data so the work it does today can be moved to a cheaper tier tomorrow.

The project's core idea is **downtraining**: use the most capable model to discover how to do a task, then push that behaviour down to progressively smaller, faster, cheaper executors, and prove each step with evals rather than vibes.

---

## Results at a glance

| What was measured | Result |
|---|---|
| Jev decision tier vs Claude, single-decision bench (32 cases, live run) | Jev **30/32 exact, 0 wrong actions, 186 ms median**. Claude 31/32, 1,501 ms median. About **8x faster** at the routing decision. |
| Threshold sweep on that bench | At confidence ≥ 0.80 and single-step ≥ 0.30, **21 of 25** single-step requests run without Claude, **0 wrong** at every sweep setting. |
| End-to-end demo, accessibility path vs screenshots only | **26% less wall time** (29.2 s → 21.6 s) and **36% fewer Claude calls** (11 → 7) on the same four goals. |
| End-to-end demo, learned routines vs screenshots only | **6.2 s, 0 model calls, $0** vs 29.2 s and 11 calls: about **4.7x faster** at zero marginal cost. |
| Test suite | 173 unit, integration and display tests (Xvfb), plus an opt-in live test against the real API. |

All end-to-end numbers come from `voicenav demo` runs on a Mac Studio; the bench numbers come from `voicenav jev bench`. Details and caveats are below.

---

## Architecture

```
 mic ─► streaming Whisper (local) ─► wake word / "send" / "cancel" ─► router (cheapest first)
                                                                         │
     ┌──────────────────────┬────────────────────────┬───────────────────┴──────────────┐
     ▼                      ▼                        ▼                                  ▼
 fixed intents       saved routines            Jev fast decider               Claude computer use
 "open Notes",       replayed with no         picks one control or           screenshots + accessibility
 "click Save"        model call               routine, calibrated            tree, multi-step agent loop,
 (0 ms model)        (learned from Claude)    confidence, ~0.2 s             asks when a request is unclear
     └──────────────────────┴────────────────────────┴──────────────────────────────────┘
                                         │  one shared action vocabulary
                                         ▼
               executor: Quartz input + screen capture + Swift accessibility helper (macOS AX)
                                         │
                      run log + decision log (JSONL, joined by run_id)
                                         │
                ┌────────────────────────┴─────────────────────────┐
                ▼                                                  ▼
     routine promotion (3 identical                     labelled examples for the
     successful Claude runs + spoken yes)               decision tier (`voicenav jev export`)
```

**Tier by tier**

1. **Fixed intents.** "Open X", "click Save", "press the OK button" are parsed and executed directly through `open -a` or an accessibility press. No model call.
2. **Saved routines.** Action sequences learned from Claude's own successful runs (see *Learning from Claude* below). Replay costs nothing and fails safe: if a recorded control is missing, the request falls through to the next tier.
3. **Jev fast decider.** [Jev](https://openrouter.ai/docs/guides/features/decisions), TypeSafe AI's decision model, sees the front window's controls (from the accessibility helper) plus the saved routines, and picks the single option that completes the request, with calibrated probabilities. The pick runs only when confidence and "this is one step" probability both clear tuned thresholds. Destructive controls (send, delete, buy, quit) are never offered to it.
4. **Claude computer use.** The general-purpose fallback: a multi-step agent loop over screenshots and the accessibility tree, with prompt caching, adaptive thinking and a clarifying-question step before anything irreversible.

**Supporting pieces**

- **Swift accessibility helper** (`axhelper/`). A small native program that exposes any app's accessibility tree over JSON lines. Claude gets `ui_tree`, `ui_press`, `ui_set_value` and `ui_menu` tools, so native-app steps become text-in, text-out instead of screenshot-and-click.
- **Pluggable providers.** Every backend implements one `GoalProvider` / `GoalSession` interface and speaks the same action vocabulary, so the executor never knows which model is driving. A local Ollama vision backend ships alongside Claude.
- **Latency engineering.** Event-driven settling (wait for the accessibility tree to change and hold still, typically 100 to 250 ms, instead of fixed sleeps), front-window screenshot crops with coordinate remapping, deduplication of unchanged frames, a faster downscale and encode path (about 190 ms → 35 ms per 5K frame), and streaming transcription that finishes on the end word "send" instead of waiting out a silence gate.

---

## Evals

The project was built eval-first: changes to routing, thresholds, prompting and the executor were judged against fixed harnesses run on real hardware, and kept or reworked based on the numbers. Two harnesses ship with the code.

### 1. `voicenav jev bench`: the decision-tier eval

Measures whether the fast tier can be trusted to act without the frontier model.

- **Cases.** 57 spoken requests over hand-written stand-ins for Notes, Mail, Finder, Safari, Calendar and System Settings, each with a gold answer: the control to press, the routine to run, or `none_of_these` when the request needs more than one step.
- **Hard negatives.** After the first run produced 0 wrong actions out of 32, the bench was expanded rather than the thresholds loosened, since 0/32 still allows a true error rate of up to about 9% at 95% confidence (rule of three). The 25 added cases are adversarial: near-miss labels ("sort by date" when only *Group* exists), toggles that are already on, ambiguous referents ("open it", "move it there"), destructive requests, and multi-step requests phrased like one step.
- **Head to head.** Jev and Claude get the same options for every case (Jev through the decisions API, Claude through one structured-output call). The report gives accuracy, **wrong-action rate** (the metric that matters: a pass is cheap, a wrong click is not), latency and cost.
- **Threshold sweep.** For every confidence and single-step threshold pair, the bench prints how many requests would run locally and how many would go wrong. Picks that are right but below threshold are reported as HELD, so recall lost to caution is visible.
- **Tuning from data.** The sweep showed that the single-step gate, not confidence, was holding back correct routine picks (a routine is multi-step by design). The fix was to skip that gate for routines only and set confidence ≥ 0.80 and single-step ≥ 0.30 for control presses, which ran 21 of 25 single-step requests locally with 0 wrong.

**Live result (32-case version):**

| | Exact | Wrong actions | Median latency |
|---|---|---|---|
| Jev | 30/32 | 0 | 186 ms |
| Claude | 31/32 | not recorded | 1,501 ms |

### 2. `voicenav demo`: the end-to-end system eval

Measures what a user actually feels: time from saying "send" to the task being done, how many frontier-model calls it took, and what it cost.

- The same four Calculator goals (clear, switch to scientific mode, 12 × 7, 15% of 80) run under each **stage** of the project, all from one checkout via configuration flags, so system configurations are compared like for like:

  | Stage | Configuration |
  |---|---|
  | `screens` | Claude with screenshots only and fixed waits (the v0.4 baseline) |
  | `ax` | adds the accessibility helper |
  | `fast` | adds event settling and window-cropped screenshots |
  | `jev` | fixed intents, then Jev, then Claude |
  | `routine` | routines learned from the `fast` stage's own runs |

- Reports median seconds, Claude calls and cost per goal and stage (`--repeat N`), with `--csv` writing one row per run with time split into model, actions, settling and screenshots.
- Runs in a temporary home directory so the user's own logs and routines are untouched.

**What the eval caught.** The first live run showed the accessibility and speed stages were *slower* than the screenshot baseline (33.7 s and 35.6 s vs 31.6 s, with 13 and 15 Claude calls vs 11). Without the harness this regression would have shipped as an "optimisation". The per-stage numbers pointed to extra round trips; reading the code found two causes: the prompt asked Claude to look and to verify in separate calls, and the settle poller was registering about 150 element ids per poll, flushing the helper's id table so Claude's ids went stale mid-goal. The fix attached the current control list to the goal and to each batch's results, added a `finish` action so the last batch ends the goal without an extra call, and made polling read-only.

| Stage | Run 1 total (4 goals) | Run 2 total, after the fix |
|---|---|---|
| `screens` | 31.6 s · 11 calls | 29.2 s · 11 calls |
| `ax` | 33.7 s · 13 calls | **21.6 s · 7 calls** |
| `fast` | 35.6 s · 15 calls | 25.7 s |
| `jev` | 19.8 s · 9 calls | rerun pending |
| `routine` | 6.3 s · 0 calls | **6.2 s · 0 calls · $0** |

Run 2 still shows `fast` behind `ax`; that is the current open item, and the next harness change adds per-run action traces and token counts to the CSV to diagnose it.

---

## Downtraining: learning from Claude

The frontier model is treated as a teacher whose work gets compiled into cheaper tiers.

**Shipped:**

- **Run log as dataset.** Every request is logged locally (`~/.voicenav/runs.jsonl`) with the normalised utterance, the provider that handled it, each action and its result, and per-step timings.
- **Routine promotion (Claude → zero-cost replay).** When the same request has succeeded the same way three times through Claude, and every action is position-free (keys, typing, waits, menu commands, or clicks the accessibility helper tied to exactly one labelled control), voicenav asks out loud whether to save it. A saved click is stored as a locator such as *press "Send" in Mail*, never as a coordinate, and replay fails cleanly if that control is not there.
- **Labelled examples for the decision tier (Claude → small model).** Jev decisions and Claude runs share a `run_id`. When Jev passes and Claude finishes the job, `voicenav jev export` turns what Claude did into a labelled example of what Jev should have picked. `voicenav jev stats` reports agreement between the two over time.

**Designed, not yet done:**

- **Distilling into a local model.** The exported examples are the training set for fine-tuning an open-weights decision model (JEV-9B) or a local vision model to run on the Mac, removing the network hop from the fast tier. No model has been fine-tuned yet; the pipeline that produces the data is in place.
- Fuzzy matching of new phrasings to saved routines without a model call.

---

## Engineering practices

- **Safety rails by construction.** Routines need a spoken yes and must be position-free; the decision tier can never see destructive controls; Claude asks a clarifying question before anything irreversible; "stop" or "cancel" halts a running goal between actions.
- **Backend-agnostic core.** All providers sit behind `voicenav/providers/base.py`; the executor and router never branch on the model.
- **Testable without hardware.** Speech segmentation, streaming transcription and the accessibility helper all have fakes (`tests/fake_axhelper.py`), so the Python suite runs on Linux CI; display tests drive a real mouse and capture under Xvfb.
- **Privacy.** Logs stay on the machine; `VOICENAV_LOG=0` turns them off; with `--provider ollama` nothing leaves the computer.

---

## Quick start (macOS)

```bash
brew install python@3.12
git clone https://github.com/Giant-Leap-ai/voicenav.git
cd voicenav
python3.12 -m venv .venv
.venv/bin/pip install -e '.[all]'
swift build -c release --package-path axhelper
export ANTHROPIC_API_KEY=...
.venv/bin/voicenav check
.venv/bin/voicenav listen
```

Say "computer, open Notes, send". Grant your terminal **Accessibility**, **Screen Recording** and **Microphone** in System Settings first.

Run the evals:

```bash
.venv/bin/voicenav jev bench --no-claude
.venv/bin/voicenav demo --repeat 3 --csv demo.csv
```

`jev bench` needs a Jev key (`TYPESAFE_API_KEY` or `OPENROUTER_API_KEY`). Every command, flag and setting is documented in [docs/REFERENCE.md](docs/REFERENCE.md).

## Tests

```bash
.venv/bin/python -m pytest
xvfb-run -s '-screen 0 1600x1000x24' .venv/bin/python -m pytest -m display
VOICENAV_LIVE=1 .venv/bin/python -m pytest -m live
```

---

## Author

Designed and directed by **Lucas Young** ([@Giant-Leap-ai](https://github.com/Giant-Leap-ai)). Built with [Claude Code](https://claude.com/claude-code) as the pair programmer; commits carry a `Co-Authored-By: Claude` trailer.

## License

MIT. See [LICENSE](LICENSE).
