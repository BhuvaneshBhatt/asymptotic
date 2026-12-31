"""Bounded reference checks for the hand-derived limit challenges."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import sympy as sp

from asymptotic import complex_limit, limit, one_sided_limit
from asymptotic.limits import LimitStatus
from asymptotic.reference_normalization import scalar_reference_equal

from .additional_limit_challenges import MULTIVARIATE as ADDITIONAL_MULTIVARIATE
from .additional_limit_challenges import UNIVARIATE as ADDITIONAL_UNIVARIATE
from .limit_challenges import CHALLENGES as ORIGINAL_CHALLENGES

CHALLENGES = ORIGINAL_CHALLENGES + ADDITIONAL_UNIVARIATE + ADDITIONAL_MULTIVARIATE

CASE_TIMEOUT = 10
ROOT = Path(__file__).resolve().parents[3]


def test_challenge_inventory():
    assert len(ADDITIONAL_UNIVARIATE) == len(ADDITIONAL_MULTIVARIATE) == 50
    assert len({case.name for case in CHALLENGES}) == len(CHALLENGES) == 150
    assert len(
        {
            (case.expression, case.variables, case.target, case.domain, case.approach)
            for case in CHALLENGES
        }
    ) == len(CHALLENGES)
    assert all(
        not sp.Tuple(
            case.expression,
            case.target,
            case.domain,
            case.expected if case.expected is not None else sp.S.Zero,
        ).has(sp.Float)
        for case in CHALLENGES
    )


def _evaluate(case):
    if case.approach == "complex":
        result = complex_limit(
            case.expression, case.variables[0], case.target[0], return_result=True
        )
    elif case.approach in ("+", "-"):
        result = one_sided_limit(
            case.expression,
            case.variables[0],
            case.target[0],
            direction=case.approach,
            return_result=True,
        )
    else:
        result = limit(
            case.expression,
            case.variables,
            case.target,
            domain=case.domain,
            return_result=True,
        )
    status = getattr(result, "status", LimitStatus.UNKNOWN)
    actual = getattr(result, "value", None)
    if status is LimitStatus.UNKNOWN:
        return "unresolved"
    if case.expected is None and status is LimitStatus.DOES_NOT_EXIST:
        return "pass"
    if (
        case.expected is not None
        and status is LimitStatus.PROVED
        and actual is not None
        and scalar_reference_equal(actual, sp.sympify(case.expected))
    ):
        return "pass"
    return f"wrong value ({status.value}): {actual}"


def _run(case):
    env = os.environ.copy()
    paths = [str(ROOT / "src")]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    try:
        completed = subprocess.run(
            [sys.executable, "-m", __name__, case.name],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=CASE_TIMEOUT,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return "timeout"
    if completed.returncode:
        lines = completed.stderr.strip().splitlines()
        failure = lines[-1] if lines else f"exit code {completed.returncode}"
        return f"worker error: {failure}"
    return json.loads(completed.stdout.splitlines()[-1])


@pytest.mark.reference_corpus
@pytest.mark.parametrize("case", CHALLENGES, ids=[case.name for case in CHALLENGES])
def test_limit_challenge(case):
    outcome = _run(case)
    assert outcome == "pass", f"{outcome}. Exact oracle: {case.justification}"


if __name__ == "__main__":
    (case,) = (case for case in CHALLENGES if case.name == sys.argv[1])
    try:
        outcome = _evaluate(case)
    except (TypeError, sp.PolynomialError) as exc:
        outcome = f"solver error: {type(exc).__name__}: {exc}"
    print(json.dumps(outcome))
