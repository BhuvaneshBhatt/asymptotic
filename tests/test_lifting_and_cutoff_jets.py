"""Exact phase jets and cutoff expansions through their public operations."""

from unittest.mock import patch

import pytest
import sympy as sp

from asymptotic import multiseries
from asymptotic.discrete_scale import _phase_ratio_series
from asymptotic.periodic import periodic_decomposition
from tests.test_multiseries_finitepoint_cutoffs import canonical_tangent_cutoff


@pytest.mark.parametrize("amplitude", [sp.sqrt(2), sp.Float("1.25", 35)])
def test_ramified_phase_jet_matches_shifted_exponential(amplitude):
    n, radius = sp.symbols("n radius", positive=True)
    shift, denominator, order = 2, 4, 9
    phase = 2 * sp.sqrt(n) + amplitude * n ** sp.Rational(1, 4)
    delta = (
        2 * radius**-2 * (sp.sqrt(1 + shift * radius**4) - 1)
        + amplitude * (sp.Pow(1 + shift * radius**4, sp.S.One / 4) - 1) / radius
    )
    reference = sp.series(
        sp.exp(sp.series(delta, radius, 0, order).removeO()), radius, 0, order
    ).removeO()
    jet = _phase_ratio_series(phase, n, shift, radius, denominator, order)
    assert sp.expand(jet - reference) == 0
    assert jet.has(sp.Float) == amplitude.has(sp.Float)


def test_polylog_vanishing_argument_has_native_sparse_coefficients():
    x = sp.Symbol("x", positive=True)
    result = multiseries(
        sp.polylog(2, x + x**2),
        x,
        point=0,
        scale=[x],
        terms=3,
        allow_series_fallback=False,
        return_result=True,
    )
    assert sp.expand(result.truncate() - (x + 5 * x**2 / 4 + 11 * x**3 / 18)) == 0


@pytest.mark.parametrize("scale", [sp.Rational(5, 4), sp.Float("1.25", 30)])
def test_cutoff_retains_finite_logarithmic_term(scale):
    x = sp.Symbol("x", positive=True)
    expression = canonical_tangent_cutoff(x, 3, 2).subs(x, scale * x)
    result = multiseries(expression, x, point=0, terms=1, return_result=True)
    prefix = result.truncate()
    polynomial = sp.expand(sp.series(prefix, x, 0, 1).removeO())
    expected = sp.pi**2 / 18 - (sp.log(x) + sp.log(scale / 2)) ** 2 / 6
    if scale.has(sp.Float):
        difference = sp.expand(polynomial - expected).subs(x, sp.Rational(1, 100))
        assert abs(difference.evalf(30)) < sp.Float("1e-26")
    else:
        assert sp.simplify(polynomial - expected) == 0
    assert prefix.has(sp.Float) == scale.has(sp.Float)


def test_nonoscillatory_cutoff_does_not_invoke_symbolic_periodicity():
    x = sp.Symbol("x", positive=True)

    def unexpected(*_):
        raise AssertionError("nonoscillatory cutoff reached periodicity search")

    expression = canonical_tangent_cutoff(x, 3, 2)
    with patch.object(sp.calculus.util, "periodicity", unexpected):
        result = periodic_decomposition(expression, x, point=0)
    assert not result.factors
    assert result.reconstruct() == expression


def test_logarithmic_leading_proof_defers_after_cancellation():
    from asymptotic.attained_ray_germs import nonzero_logarithmic_ray
    from asymptotic.context import AsymptoticContext

    x = sp.Symbol("x", positive=True)
    cancellation = sp.log(2 * x) - sp.log(x) - sp.log(2)
    assert not nonzero_logarithmic_ray(cancellation, x)
    assert AsymptoticContext(x, point=0).is_zero(cancellation) is True
