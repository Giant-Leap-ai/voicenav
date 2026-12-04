"""Goal mode: speak an outcome, the computer works toward it.

The runner tries backends cheapest first (saved routines, then an optional local model,
then Claude). A backend that declines at the start costs nothing. A backend that fails
part way hands the goal to the next one, which is told that a previous attempt may have
changed the screen.
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field, replace
from typing import Callable, Sequence

from .actions import Action, ActionResult
from .executor import Executor
from .learning import OBSERVE_ONLY, Candidate, RunLog, normalize_utterance
from .providers.base import GoalProvider, GoalSession, ProviderError, Turn

log = logging.getLogger(__name__)

# Events the UI can narrate or display: ("backend", name), ("action", Action),
# ("note", text), ("result", ActionResult), ("timing", StepTiming).
EventFn = Callable[[str, object], None]
GuardFn = Callable[[Action], "str | None"]


@dataclass
class StepTiming:
    """One step, in milliseconds: the backend deciding, then the actions running (including
    the wait for the screen to settle, and any screenshots taken as actions)."""

    model_ms: float
    exec_ms: float = 0.0
    settle_ms: float = 0.0
    shot_ms: float = 0.0
    actions: int = 0

    def record(self) -> dict[str, float]:
        return {k: round(v, 1) if isinstance(v, float) else v for k, v in self.__dict__.items()}


@dataclass
class GoalOutcome:
    status: str  # "done" | "needs_input" | "failed" | "stopped" | "step_limit" | "declined"
    message: str
    provider: str = ""
    steps: int = 0
    actions: list[Action] = field(default_factory=list)
    promotion: Candidate | None = None
    timings: list[StepTiming] = field(default_factory=list)

    @property
    def awaiting_reply(self) -> bool:
        return self.status == "needs_input"


def is_question(message: str) -> bool:
    return message.rstrip().endswith("?")


FINISH = "finish"
AFTER_NOTE = "\n\nThe front window's controls now, after the screen settled:\n"


def with_observation(result: ActionResult, obs: str) -> ActionResult:
    """Attach what the screen looks like after a batch to its last result, so the model can
    check the outcome without another round trip."""
    if result.ok:
        return replace(result, text=(result.text or "OK") + AFTER_NOTE + obs)
    return replace(result, error=(result.error or "The action failed.") + AFTER_NOTE + obs)


class GoalRunner:
    def __init__(
        self,
        providers: Sequence[GoalProvider],
        executor: Executor,
        *,
        max_steps: int = 40,
        on_event: EventFn | None = None,
        should_stop: Callable[[], bool] = lambda: False,
        guard: GuardFn | None = None,
        run_log: RunLog | None = None,
        promote_after: int = 3,
    ) -> None:
        if not providers:
            raise ValueError("at least one provider is required")
        self.providers = list(providers)
        self.executor = executor
        self.max_steps = max_steps
        self._emit = on_event or (lambda kind, payload: None)
        self._should_stop = should_stop
        self._guard = guard
        self._log = run_log
        self._promote_after = promote_after
        # One id per spoken request, written to the run log and handed to providers that
        # keep their own records (Jev's decision log), so the two can be joined later.
        self.run_id = ""
        self._timings: list[StepTiming] = []
        # The session that asked the user a question, kept for reply().
        self._open: tuple[GoalSession, GoalProvider, str, list[Action], int] | None = None

    # -- public --------------------------------------------------------------------

    def run(self, goal: str) -> GoalOutcome:
        self._open = None
        self.run_id = uuid.uuid4().hex[:16]
        handoff_note = ""
        last: GoalOutcome | None = None
        errors: list[str] = []
        for provider in self.providers:
            bind = getattr(provider, "bind_run", None)
            if callable(bind):
                bind(self.run_id)
            bind_obs = getattr(provider, "bind_observer", None)
            if callable(bind_obs):
                bind_obs(getattr(self.executor, "observation", None))
            session = provider.new_session(self.executor.screen, self.executor.screenshot)
            goal_text = goal + handoff_note
            t0 = time.perf_counter()
            try:
                turn = session.start(goal_text)
            except ProviderError as exc:
                log.warning("%s unavailable: %s", provider.name, exc)
                self._emit("note", f"{provider.name} unavailable: {exc}")
                errors.append(str(exc))
                continue
            if turn.failed and not turn.actions and not turn.message:
                continue  # declined: e.g. no saved routine for this request
            self._emit("backend", provider.name)
            self._timings = [StepTiming(model_ms=(time.perf_counter() - t0) * 1000)]
            outcome = self._drive(session, provider, goal, turn, [], 0)
            if outcome.status == "declined":
                continue  # looked at the screen, then passed: nothing changed, no handoff note
            last = outcome
            if outcome.status != "failed":
                return outcome
            if outcome.actions:
                handoff_note = (
                    "\n(Note: a previous attempt ran some actions and then failed with: "
                    f"{outcome.message} Check the current screen before continuing.)"
                )
        if last is not None:
            return last
        return GoalOutcome(status="failed", message=" ".join(errors) or "No backend could take this request.")

    def reply(self, text: str) -> GoalOutcome:
        """Continue the goal that ended with a question, using the user's answer."""
        if self._open is None:
            raise RuntimeError("no goal is waiting for a reply")
        session, provider, goal, actions, steps = self._open
        self._open = None
        t0 = time.perf_counter()
        try:
            turn = session.reply(text)
        except ProviderError as exc:
            return GoalOutcome(status="failed", message=str(exc), provider=provider.name)
        self._timings = [StepTiming(model_ms=(time.perf_counter() - t0) * 1000)]
        return self._drive(session, provider, goal, turn, actions, steps)

    @property
    def awaiting_reply(self) -> bool:
        return self._open is not None

    def cancel_reply(self) -> None:
        self._open = None

    # -- loop ----------------------------------------------------------------------

    def _drive(
        self,
        session: GoalSession,
        provider: GoalProvider,
        goal: str,
        turn: Turn,
        actions_so_far: list[Action],
        steps: int,
    ) -> GoalOutcome:
        ran = list(actions_so_far)
        while True:
            if turn.message and turn.actions:
                self._emit("note", turn.message)
            if turn.done or not turn.actions:
                if turn.failed and not turn.message and all(a.name in OBSERVE_ONLY for a in ran):
                    # A backend that only observed (e.g. read the accessibility tree) and then
                    # passed is a decline, not a failure: nothing to log, nothing to hand over.
                    return GoalOutcome("declined", "", provider.name, steps, ran)
                if turn.failed:
                    return self._finish(provider, goal, "failed", turn.message or "Something went wrong.", steps, ran)
                if is_question(turn.message):
                    self._open = (session, provider, goal, ran, steps)
                    return GoalOutcome("needs_input", turn.message, provider.name, steps, ran)
                return self._finish(provider, goal, "done", turn.message or "Done.", steps, ran)

            if steps >= self.max_steps:
                return self._finish(
                    provider, goal, "step_limit",
                    f"I stopped after {steps} steps without finishing.", steps, ran,
                )

            results: list[ActionResult] = []
            step = self._timings[-1] if self._timings else StepTiming(model_ms=0.0)
            t_exec = time.perf_counter()
            batch = list(turn.actions)
            finish = batch.pop() if batch[-1].name == FINISH else None
            for action in batch:
                if self._should_stop():
                    return self._finish(provider, goal, "stopped", "Stopped.", steps, ran)
                reason = self._guard(action) if self._guard else None
                if reason:
                    results.append(ActionResult.failure(action, f"Blocked by a safety rule: {reason}"))
                    continue
                self._emit("action", action)
                result = self.executor.execute(action)
                times = getattr(self.executor, "last_times", None)
                if times is not None:
                    step.settle_ms += times.settle_ms
                    step.shot_ms += times.shot_ms
                step.actions += 1
                self._emit("result", result)
                results.append(result)
                ran.append(replace(action, replay=result.replay) if result.replay else action)
            finished = finish is not None and all(r.ok for r in results)
            if results and not finished and batch[-1].name not in OBSERVE_ONLY:
                observe = getattr(self.executor, "observation", None)
                obs = observe() if callable(observe) else None
                if obs:
                    results[-1] = with_observation(results[-1], obs)
            step.exec_ms = (time.perf_counter() - t_exec) * 1000
            self._emit("timing", step)
            steps += 1
            if finished:
                # The model declared the goal done with this batch and every action worked:
                # no round trip just to say so.
                message = str(finish.input.get("message") or "").strip() or turn.message or "Done."
                return self._finish(provider, goal, "done", message, steps, ran)
            if finish is not None:
                results.append(ActionResult.failure(
                    finish, "Not finished: an action in this batch failed. Check the results and carry on."))
            t0 = time.perf_counter()
            try:
                turn = session.resume(results)
            except ProviderError as exc:
                return self._finish(provider, goal, "failed", str(exc), steps, ran)
            self._timings.append(StepTiming(model_ms=(time.perf_counter() - t0) * 1000))

    def _finish(
        self, provider: GoalProvider, goal: str, status: str, message: str, steps: int, ran: list[Action]
    ) -> GoalOutcome:
        outcome = GoalOutcome(status, message, provider.name, steps, ran, timings=list(self._timings))
        if self._log is not None:
            try:
                self._log.append(
                    utterance=goal, provider=provider.name, status=status, actions=ran, message=message,
                    run_id=self.run_id, timings=[t.record() for t in self._timings],
                )
                if status == "done" and provider.is_cloud:
                    outcome.promotion = self._log.candidate_for(
                        normalize_utterance(goal), self._promote_after, source=provider.name
                    )
            except OSError as exc:
                log.warning("could not write run log: %s", exc)
        return outcome
