"""Budgets, local coefficients, and ordinary generating-function transfer."""

import pytest
import sympy as sp

from asymptotic import (
    EvaluationBudget,
    analyze,
    coefficient_asymptotic,
    finite_part,
    limit,
    residue,
)
from asymptotic.instrumentation import record_symbolic_event
from asymptotic.limit_models import LimitStatus
from asymptotic.remainder import RemainderKind


def test_limit_diagnostics():
    x = sp.Symbol("x", real=True)
    report = limit(sp.sin(x) / x, x, 0, diagnostics=True)
    assert report.status == "completed"
    assert report.value.status is LimitStatus.PROVED and report.value.value == 1
    assert report.value.evidence[0].value == 1
    assert [(stage.name, stage.depth) for stage in report.stages][:2] == [
        ("limit", 0),
        ("scalar_certificates", 1),
    ]
    assert report.steps == sum(dict(report.counters).values()) > 0


@pytest.mark.parametrize(
    "budget", [EvaluationBudget(max_steps=0), EvaluationBudget(timeout=0)]
)
def test_exhausted_budget(budget):
    x = sp.Symbol("x")
    report = limit(1 / x, x, 0, budget=budget)
    assert report.status == "budget_exhausted"
    assert report.value is None and report.steps == 0
    assert report.reason.endswith("at limit")
    assert report.stages[-1].status == "budget_exhausted"
    assert limit(x, x, 0) == 0


def test_nested_budget():
    def inner():
        record_symbolic_event("limit_calls")

    def outer():
        return analyze(inner, budget=EvaluationBudget(max_steps=30))

    report = analyze(outer, budget=EvaluationBudget(max_steps=2))
    assert report.status == "budget_exhausted"
    assert report.steps == 2
    assert report.reason == "step budget reached at limit_calls"


def test_caught_budget_remains_exhausted():
    def operation():
        try:
            record_symbolic_event("limit_calls")
        except RuntimeError:
            return sp.S.One

    report = analyze(operation, budget=EvaluationBudget(max_steps=1))
    assert report.status == "budget_exhausted" and report.value is None


def test_finite_part_direction():
    x = sp.Symbol("x", real=True)
    jump = sp.Piecewise((2 + 1 / x, x < 0), (3 + 1 / x, True))
    assert finite_part(jump, x, direction="-") == 2
    assert finite_part(jump, x) == 3
    assert finite_part(sp.exp(x) / x + sp.log(x) ** 3 / x + 7 * sp.log(x), x) == 1
    assert finite_part(sp.exp(x - 2) / (x - 2), x, 2) == 1


def test_unknown_local_coefficients():
    x = sp.Symbol("x")
    assert finite_part(sp.sin(1 / x), x).status == "unknown"
    assert residue(sp.log(x) / x, x).status == "unknown"
    assert residue(sp.exp(1 / x), x).status == "unknown"


def test_residue_meromorphic():
    z = sp.Symbol("z")
    assert residue(sp.exp(z) / (z - sp.I) ** 2, z, sp.I) == sp.exp(sp.I)
    assert residue(1 / sp.sin(z), z, sp.pi) == -1
    assert residue(sp.log(1 + z) / z**2, z) == 1
    assert residue(1 / z**20, z) == 0


def test_local_coefficient_precision():
    x = sp.Symbol("x")
    scale = sp.Float("0.125", 35)
    assert finite_part(scale * sp.exp(x) / x, x) == scale
    assert residue(scale / x, x) == scale
    assert residue(1 / (x - scale) ** 2, x, scale).is_Float


def test_rational_generating_function():
    z = sp.Symbol("z")
    n = sp.Symbol("n", positive=True, integer=True)
    result = coefficient_asymptotic(4 * z**3 + 1 / (1 - z**2), z, n, return_result=True)
    assert result.status == "EXACT" and result.valid_from == 4
    assert result.singularities == (-1, 1)
    assert result.expression.subs(n, 10) == 1
    assert result.expression.subs(n, 11) == 0
    expected = 2**n * sp.binomial(n + 2, 2)
    assert (
        sp.simplify(coefficient_asymptotic(1 / (1 - 2 * z) ** 3, z, n) - expected) == 0
    )


def test_algebraic_logarithmic_transfer():
    z = sp.Symbol("z")
    n = sp.Symbol("n", positive=True, integer=True)
    result = coefficient_asymptotic(
        1 / sp.sqrt(1 - 4 * z), z, n, terms=2, return_result=True
    )
    expected = 4**n / sp.sqrt(sp.pi * n) * (1 - 1 / (8 * n))
    assert sp.simplify(result.expression - expected) == 0
    assert result.certified and result.remainder.kind is RemainderKind.BIG_O
    assert coefficient_asymptotic(-sp.log(1 - z) / (1 - z), z, n, terms=2) == (
        sp.log(n) + sp.EulerGamma + 1 / (2 * n)
    )
    assert coefficient_asymptotic(sp.log(1 - z), z, n) == -1 / n


def test_index_lattice_and_removable_prefactor():
    z = sp.Symbol("z")
    n = sp.Symbol("n", positive=True, integer=True)
    lattice = coefficient_asymptotic(1 / sp.sqrt(1 - 4 * z**2), z, n, terms=1)
    assert lattice.subs(n, 11) == 0
    assert lattice.subs(n, 10) == 4**5 / sp.sqrt(5 * sp.pi)
    catalan = coefficient_asymptotic((1 - sp.sqrt(1 - 4 * z)) / (2 * z), z, n, terms=1)
    assert (
        sp.simplify(catalan - 4**n / (sp.sqrt(sp.pi) * (n + 1) ** sp.Rational(3, 2)))
        == 0
    )


def test_coefficient_transfer_boundaries():
    z = sp.Symbol("z")
    n = sp.Symbol("n", positive=True, integer=True)
    value = coefficient_asymptotic(
        sp.Float("1.25") / sp.sqrt(1 - z), z, n, return_result=True
    )
    assert value.expression.has(sp.Float) and value.status == "FORMAL"
    assert coefficient_asymptotic(1 / z, z, n).status == "UNKNOWN"
    unsupported = 1 / sp.sqrt((1 - z) * (1 - 2 * z))
    assert coefficient_asymptotic(unsupported, z, n).status == "UNKNOWN"


def test_coefficient_parameter_fiber():
    z, a = sp.symbols("z a", real=True)
    n = sp.Symbol("n", positive=True, integer=True)
    condition = sp.Eq(a, sp.S.Half)
    result = coefficient_asymptotic(
        (1 - z) ** (-a), z, n, terms=1, assumptions=condition, return_result=True
    )
    assert result.conditions == (condition,)
    assert result.expression == 1 / sp.sqrt(sp.pi * n)
