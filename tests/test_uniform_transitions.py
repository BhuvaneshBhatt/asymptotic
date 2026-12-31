"""Exact profiles and finite error envelopes for transition charts."""

import mpmath as mp
import pytest
import sympy as sp

from asymptotic.probability import (
    airy_uniform_saddle_asymptotic,
    coalescing_saddle_asymptotic,
)
from asymptotic.uniform_transitions import (
    cubic_saddle_transition,
    gaussian_endpoint_transition,
    quartic_saddle_transition,
)

X, Q, L = sp.symbols("x q l", real=True)
N = sp.Symbol("n", positive=True, integer=True)


def test_gaussian_endpoint_profile():
    result = gaussian_endpoint_transition(
        1 + X**2, X, 0, parameter=N, center=Q, terms=3
    )
    assert result.status == "EXACT"
    at_boundary = sp.sqrt(sp.pi) * (1 + 1 / (2 * N)) / (2 * sp.sqrt(N))
    assert sp.simplify(result.expression.subs(Q, 0) - at_boundary) == 0
    left = gaussian_endpoint_transition(1, X, 0, parameter=N, center=Q, direction="-")
    assert (
        sp.simplify(
            left.expression
            - sp.sqrt(sp.pi) * sp.erfc(sp.sqrt(N) * Q) / (2 * sp.sqrt(N))
        )
        == 0
    )


def test_gaussian_endpoint_error_box():
    result = gaussian_endpoint_transition(
        1 + X**2, X, 0, parameter=N, center=Q, terms=2
    )
    assert result.status == "CERTIFIED"
    error = result.error_bound.at(64, substitutions={Q: sp.Rational(1, 8)})
    exact = gaussian_endpoint_transition(1 + X**2, X, 0, parameter=N, center=Q, terms=3)
    difference = (exact.expression - result.expression).subs(
        {N: 64, Q: sp.Rational(1, 8)}
    )
    assert 0 < float(difference) <= float(error)
    with pytest.raises(ValueError, match="error-bound domain"):
        result.error_bound.at(64, substitutions={Q: sp.Rational(1, 4)})


def test_quartic_error_box():
    result = quartic_saddle_transition(
        1 + X**2,
        X,
        parameter=N,
        quadratic_control=Q,
        linear_control=L,
        higher_phase=X**6,
        transition_bound=2,
        terms=3,
    )
    assert result.status == "CERTIFIED"
    n = 16
    q, linear = sp.Rational(-1, 4), sp.Rational(1, 8)
    bound = result.error_bound.at(n, substitutions={Q: q, L: linear})
    with mp.workdps(30):
        evaluated = result.expression.subs({N: n, Q: q, L: linear})
        moments = {}
        for moment in evaluated.atoms(sp.Integral):
            coordinate = moment.limits[0][0]
            kernel = sp.lambdify(coordinate, moment.function, "mpmath")
            moments[moment] = sp.Float(str(mp.quad(kernel, [-mp.inf, 0, mp.inf])), 30)
        approximation = mp.mpf(str(evaluated.xreplace(moments).evalf(29)))
        actual = mp.quad(
            lambda u: (1 + u**2) * mp.exp(-n * (u**4 - u**2 / 4 + u / 8 + u**6)),
            [-mp.inf, 0, mp.inf],
        )
        assert abs(actual - approximation) < mp.mpf(str(bound.evalf(29)))
    assert result.expression.has(sp.Integral) and not result.expression.has(sp.Float)


def test_quartic_declines_odd_tail():
    with pytest.raises(NotImplementedError, match="even powers"):
        quartic_saddle_transition(
            1, X, parameter=N, quadratic_control=Q, higher_phase=X**5
        )


def test_transition_inexact_constants():
    result = gaussian_endpoint_transition(
        sp.Float("0.125"), X, 0, parameter=N, center=Q, terms=2
    )
    assert result.status == "FORMAL" and result.expression.has(sp.Float)
    assert result.error_bound is None


def test_cubic_affine_airy_moments():
    phase = X**3 / 3 + Q * X
    result = cubic_saddle_transition(phase, 1 + 2 * X, X, parameter=N)
    z = N ** sp.Rational(2, 3) * Q
    expected = (
        2
        * sp.pi
        / N ** sp.Rational(1, 3)
        * (sp.airyai(z) - 2 * sp.I * sp.airyaiprime(z) / N ** sp.Rational(1, 3))
    )
    assert result.status == "EXACT" and sp.simplify(result.expression - expected) == 0
    negative = cubic_saddle_transition(-phase, 1 + 2 * X, X, parameter=N)
    assert sp.simplify(negative.expression - sp.conjugate(expected)) == 0
    via_saddle = airy_uniform_saddle_asymptotic(
        (1 + 2 * X) * sp.exp(sp.I * N * phase),
        X,
        sp.S.Reals,
        parameter=N,
        control_parameter=Q,
        terms=2,
    )
    assert via_saddle.expression == result.expression


def test_certified_coalescing_saddle():
    integrand = (1 + X**2) * sp.exp(-N * (X**4 + X**6 + Q * X**2 + Q))
    result = coalescing_saddle_asymptotic(
        integrand,
        X,
        (-sp.oo, sp.oo),
        parameter=N,
        control_parameter=Q,
        transition_bound=1,
        terms=2,
    )
    assert result.status == "CERTIFIED"
    explicit = quartic_saddle_transition(
        1 + X**2,
        X,
        parameter=N,
        quadratic_control=Q,
        higher_phase=X**6,
    )
    assert result.expression.dummy_eq(explicit.expression * sp.exp(-N * Q))
    point = {Q: sp.Rational(1, 8)}
    assert sp.simplify(
        result.error_bound.at(64, substitutions=point)
        / explicit.error_bound.at(64, substitutions=point)
    ) == sp.exp(-8)
