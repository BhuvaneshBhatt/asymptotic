"""Cooperative, call-scoped budgets and diagnostics for symbolic operations."""

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from math import isfinite
from numbers import Real
from time import perf_counter


@dataclass(frozen=True)
class EvaluationBudget:
    """Limit instrumented work and elapsed seconds within one call.

    An elapsed deadline is checked at stage boundaries and symbolic
    checkpoints. A backend operation already in progress can overrun it.
    """

    max_steps: int | None = None
    timeout: float | None = None

    def __post_init__(self):
        if self.max_steps is not None and (
            type(self.max_steps) is not int or self.max_steps < 0
        ):
            raise ValueError("max_steps must be a nonnegative integer")
        if self.timeout is not None and (
            isinstance(self.timeout, bool)
            or not isinstance(self.timeout, Real)
            or not isfinite(self.timeout)
            or self.timeout < 0
        ):
            raise ValueError("timeout must be a finite nonnegative number of seconds")


@dataclass(frozen=True)
class EvaluationStage:
    """Timing and outcome of one entered stage, in call order."""

    name: str
    depth: int
    elapsed_seconds: float
    status: str


@dataclass(frozen=True)
class EvaluationResult:
    """A completed operation or an exhausted budget, with its execution trace.

    Completion refers to execution. Inspect the value's own status for a
    mathematical proof or an unresolved result.
    """

    value: object
    status: str
    steps: int
    elapsed_seconds: float
    stages: tuple[EvaluationStage, ...]
    counters: tuple[tuple[str, int], ...]
    reason: str | None = None


@dataclass
class _Evaluation:
    budget: EvaluationBudget
    parent: "_Evaluation | None"
    start: float = field(default_factory=perf_counter)
    depth: int = 0
    steps: int = 0
    stages: list = field(default_factory=list)
    counters: Counter = field(default_factory=Counter)
    exhausted: str | None = None


class _BudgetExhausted(RuntimeError):
    def __init__(self, owner, reason):
        super().__init__(reason)
        self.owner = owner


_ACTIVE = ContextVar("asymptotic_evaluation", default=None)


def checkpoint(name, amount=1):
    """Charge an instrumented operation to this call and all enclosing calls."""
    state = _ACTIVE.get()
    if state is None:
        return
    cursor = state
    now = perf_counter()
    while cursor is not None:
        budget = cursor.budget
        if cursor.exhausted is not None:
            raise _BudgetExhausted(cursor, cursor.exhausted)
        if budget.timeout is not None and now - cursor.start >= budget.timeout:
            cursor.exhausted = f"elapsed deadline reached at {name}"
        elif budget.max_steps is not None and cursor.steps + amount > budget.max_steps:
            cursor.exhausted = f"step budget reached at {name}"
        if cursor.exhausted is not None:
            raise _BudgetExhausted(cursor, cursor.exhausted)
        cursor = cursor.parent
    while state is not None:
        state.steps += amount
        if amount:
            state.counters[name] += amount
        state = state.parent


@contextmanager
def proof_stage(name):
    """Measure an entered proof stage and check its budget on entry and exit."""
    state = _ACTIVE.get()
    if state is None:
        yield
        return
    start = perf_counter()
    slot = len(state.stages)
    state.stages.append(None)
    depth = state.depth
    state.depth += 1
    status = "failed"
    try:
        checkpoint(name)
        yield
        checkpoint(name, 0)
        status = "completed"
    except _BudgetExhausted:
        status = "budget_exhausted"
        raise
    finally:
        state.depth -= 1
        state.stages[slot] = EvaluationStage(
            name, depth, perf_counter() - start, status
        )


def analyze(operation, /, *args, budget=None, **kwargs):
    """Evaluate one operation with an optional budget and a proof-stage trace.

    The result's value is the operation's return value. Budget exhaustion
    returns a report with no value. Other exceptions propagate as usual.
    Nested calls share the enclosing budget as well as their own budget.
    """
    if budget is None:
        budget = EvaluationBudget()
    if not isinstance(budget, EvaluationBudget):
        raise TypeError("budget must be an EvaluationBudget")
    state = _Evaluation(budget, _ACTIVE.get())
    token = _ACTIVE.set(state)
    value, status, reason = None, "completed", None
    try:
        with proof_stage(getattr(operation, "__name__", type(operation).__name__)):
            value = operation(*args, **kwargs)
    except _BudgetExhausted as exc:
        if exc.owner is not state:
            raise
        value, status, reason = None, "budget_exhausted", str(exc)
    finally:
        _ACTIVE.reset(token)
    return EvaluationResult(
        value,
        status,
        state.steps,
        perf_counter() - state.start,
        tuple(state.stages),
        tuple(sorted(state.counters.items())),
        reason,
    )
