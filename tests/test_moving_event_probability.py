import importlib
from unittest.mock import patch

import pytest
import sympy as sp
from sympy.stats import Exponential, Normal, Poisson, Uniform

from asymptotic import probability

stats = importlib.import_module("asymptotic.probability")


@pytest.mark.parametrize("method", ["exact", "auto"])
def test_moving_exponential_bounds(method):
    n = sp.Symbol("n", positive=True, integer=True)
    x = Exponential("X", 2)
    cases = [
        (x < 1 / n, 1 - sp.exp(-2 / n)),
        (x <= 1 / n, 1 - sp.exp(-2 / n)),
        (x > 1 / n, sp.exp(-2 / n)),
        (x >= 1 / n, sp.exp(-2 / n)),
        ((x > 1 / n) & (x < 2 / n), sp.exp(-2 / n) - sp.exp(-4 / n)),
        ((x > 2 / n) & (x < 1 / n), 0),
        ((x > -2 / n) & (x < -1 / n), 0),
        (sp.Eq(x, 1 / n), 0),
    ]

    def wrong_probability(*args, **kwargs):
        pytest.fail("the moving scalar event was sent to generic SymPy P")

    with patch.object(stats, "P", side_effect=wrong_probability):
        for event, expected in cases:
            result = probability(
                event, x, parameter=n, method=method, return_result=True
            )
            assert result.status == "EXACT"
            assert sp.simplify(result.expression - expected) == 0
            assert not result.expression.has(sp.Float)


def test_moving_interval_clips_to_support():
    n = sp.Symbol("n", positive=True, integer=True)
    x = Uniform("X", 0, 1)
    result = probability(
        (x > 1 / (2 * n)) & (x < 2 / n), parameter=n, method="exact", return_result=True
    )
    assert result.status == "EXACT"
    assert [result.expression.subs(n, k) for k in (1, 2, 4)] == [
        sp.S.Half,
        sp.Rational(3, 4),
        sp.Rational(3, 8),
    ]


def test_uncertain_interval_order():
    a, b, n = sp.symbols("a b n", positive=True)
    x = Exponential("X", 2)
    event = (x > a / n) & (x < b / n)
    result = probability(event, parameter=n, method="exact", return_result=True)
    assert result.status == "EXACT"
    assert result.expression.subs({a: 2, b: 1}) == 0
    assert result.expression.subs({a: 1, b: 2}) == sp.exp(-2 / n) - sp.exp(-4 / n)
    declined = probability(event, parameter=n, method="laplace", return_result=True)
    assert (
        not declined.certified
        or sp.simplify(declined.expression - result.expression) == 0
    )


def test_overlapping_intervals():
    n = sp.Symbol("n", positive=True)
    x = Exponential("X", 2)
    interval = ((x > 1 / n) & (x < 3 / n)) | ((x > 2 / n) & (x < 4 / n))
    result = probability(interval, parameter=n, method="exact", return_result=True)
    assert result.status == "EXACT"
    assert sp.simplify(result.expression - sp.exp(-2 / n) + sp.exp(-8 / n)) == 0


def test_affine_events_and_declared_sign():
    n = sp.Symbol("n", positive=True)
    a, b = sp.symbols("a b", real=True)
    x = Exponential("X", 2)
    for event in (2 * x - 1 > 0, 1 - 2 * x < 0):
        assert probability(event, parameter=n, method="exact") == sp.exp(-1)
    assert probability(sp.Eq(x, 1 / n), parameter=n, method="exact") == 0
    assert probability(sp.Ne(x, 1 / n), parameter=n, method="exact") == 1
    assert (
        probability(a * x < 1, parameter=n, method="exact", return_result=True).status
        == "UNKNOWN"
    )
    result = probability(
        a * x < 1,
        parameter=n,
        method="exact",
        assumptions=sp.Q.positive(a),
        return_result=True,
    )
    assert result.status == "EXACT"
    assert sp.Q.positive(a) in result.conditions
    assert result.expression == 1 - sp.exp(-2 / a)
    constant = sp.Lt(0 * x + b, 1, evaluate=False)
    result = probability(
        constant,
        x,
        parameter=n,
        method="exact",
        assumptions=sp.Q.negative(b),
        return_result=True,
    )
    assert result.expression == 1


def test_moving_conditioning_interval():
    n = sp.Symbol("n", positive=True)
    x = Exponential("X", 2)
    result = probability(
        x < 1 / n, condition=x < 2 / n, parameter=n, method="exact", return_result=True
    )
    assert result.status == "EXACT"
    assert sp.simplify(result.expression - 1 / (1 + sp.exp(-2 / n))) == 0
    for condition in (x < 0, sp.Eq(x, 1 / n)):
        result = probability(
            x < 1 / n,
            condition=condition,
            parameter=n,
            method="exact",
            return_result=True,
        )
        assert result.status == "UNKNOWN"
        assert not result.certified


def test_count_intervals_and_membership():
    n = sp.Symbol("n", positive=True, integer=True)
    k = Poisson("K", 2)
    for event, expected in [
        ((k > 1) & (k < 3), 2 * sp.exp(-2)),
        ((k >= 1) & (k < 3), 4 * sp.exp(-2)),
        ((k > 1) & (k < sp.Rational(5, 2)), 2 * sp.exp(-2)),
        ((k > 3) & (k < sp.Rational(7, 2)), 0),
        (sp.Eq(k, sp.Rational(3, 2)), 0),
    ]:
        result = probability(event, parameter=n, method="exact", return_result=True)
        assert result.status == "EXACT"
        assert sp.simplify(result.expression - expected) == 0


def test_symbolic_count_interval_can_be_empty():
    a, b = sp.symbols("a b", nonnegative=True, integer=True)
    k = Poisson("K", 2)
    result = probability(
        (k >= a) & (k <= b), parameter=a, method="exact", return_result=True
    )
    assert result.expression.subs({a: 4, b: 1}) == 0
    assert (
        sp.simplify(result.expression.subs({a: 1, b: 2}).doit() - 4 * sp.exp(-2)) == 0
    )


def test_inexact_bounds_and_rare_tail():
    n = sp.Symbol("n", positive=True)
    x = Normal("X", 0, 1)
    result = probability(
        (x > 50.0) & (x < 51.0), parameter=n, method="exact", return_result=True
    )
    assert result.expression.is_Float
    assert abs(result.expression / sp.Float("1.08059794676164e-545") - 1) < 1e-13
    k = Poisson("K", 2)
    mass = probability(sp.Eq(k, 2.0), parameter=n, method="exact", return_result=True)
    assert mass.expression == (2 * sp.exp(-2)).evalf()
    assert mass.truncate() == mass.expression
    u = Uniform("U", 0, 1)
    interval = probability(u < 0.5 / n, parameter=n, method="exact")
    assert interval.has(sp.Float)
    assert interval.subs(n, 2) == sp.Float("0.25")
    y = Exponential("Y", sp.Float("2.5", 30))
    value = probability(y < 1 / n, parameter=n, method="exact")
    assert value.has(sp.Float)
    assert abs(value.subs(n, 2) - (1 - sp.exp(sp.Rational(-5, 4))).evalf(30)) < 1e-29
    impossible = probability(y < -1, parameter=n, method="exact")
    assert impossible.is_Float and impossible.is_zero
    small = probability(y < 1e-40, parameter=n, method="exact")
    assert small.is_Float
    assert abs(small / sp.Float("2.5e-40") - 1) < 1e-14


def test_piecewise_support_preserves_first_matching_clause():
    x = sp.Symbol("x", real=True)
    density = sp.Piecewise((2, x < 1), (1, x <= 2), (0, True))
    selected = stats._restrict_piecewise_to_support(density, sp.Interval(0, 2), x)
    assert selected.subs(x, sp.S.Half) == 2
    assert selected.subs(x, sp.Rational(3, 2)) == 1
