"""Low-order analytic jets preserve cancellation and denominator geometry."""

import pytest
import sympy as sp

from asymptotic._multivariate_analytic import analytic_equivalence_rewrite_certificate


@pytest.mark.parametrize("cancelled_terms", [0, 1, 2])
def test_exponential_cancellation(cancelled_terms):
    x, y = sp.symbols("x y", real=True)
    scale = x * x + y * y
    numerator = sp.exp(scale) - sum(
        scale**k / sp.factorial(k) for k in range(cancelled_terms + 1)
    )
    expr = numerator / scale ** (cancelled_terms + 1)
    certificate = analytic_equivalence_rewrite_certificate(expr, (x, y), (0, 0))
    assert certificate.certified
    assert certificate.value == 1 / sp.factorial(cancelled_terms + 1)
    # The exact positive scale reduces every real approach to one scalar germ.
    t = sp.Symbol("t", positive=True)
    scalar = (
        sp.exp(t) - sum(t**k / sp.factorial(k) for k in range(cancelled_terms + 1))
    ) / t ** (cancelled_terms + 1)
    assert sp.limit(scalar, t, 0) == certificate.value


def test_angular_ratio_declines():
    x, y = sp.symbols("x y", real=True)
    expr = (sp.exp(x * x + y * y) - 1) / (x * x + 2 * y * y)
    certificate = analytic_equivalence_rewrite_certificate(
        expr, (x, y), (0, 0), order=4
    )
    assert not certificate.certified
    assert sp.limit(expr.subs(y, 0), x, 0) == 1
    assert sp.limit(expr.subs(x, 0), y, 0) == sp.Rational(1, 2)


def test_noncoercive_denominator():
    x, y = sp.symbols("x y", real=True)
    expr = (sp.exp(x * x + y * y) - 1) / (x * x)
    certificate = analytic_equivalence_rewrite_certificate(
        expr, (x, y), (0, 0), order=4
    )
    assert not certificate.certified
    assert sp.limit(expr.subs(y, 0), x, 0) == 1
    assert sp.limit(expr.subs(y, x), x, 0) == 2


def test_tensor_jet_retains_mixed_terms():
    from asymptotic._multivariate_analytic import _tensor_taylor_trunc

    x, y = sp.symbols("x y", real=True)
    expected = y + x + x * y**2 + x**2 * y
    assert _tensor_taylor_trunc(sp.tan(x + y), (x, y), 2) == expected
    expected_exp = (1 + x + x**2 / 2) * (1 + y + y**2 / 2)
    assert _tensor_taylor_trunc(sp.exp(x + y), (x, y), 2) == sp.expand(expected_exp)


def test_polynomial_displacement_cancellation():
    from asymptotic import limit

    x, y = sp.symbols("x y", real=True)
    displacement = x**2 + y**4
    quotient = (sp.tan(displacement) - displacement) / displacement**3
    result = limit(quotient, (x, y), (0, 0), return_result=True)
    assert result.value == sp.Rational(1, 3)
    assert any(
        item.method == "analytic_displacement_quotient" for item in result.evidence
    )


def test_uniform_jet_preserves_cancellation_and_angle():
    from asymptotic import limit

    x, y = sp.symbols("x y", real=True)
    norm = x**2 + y**2
    numerator = sp.exp(x**2 * y) - 1 - x * sp.sin(x * y)
    result = limit(numerator / norm**2, (x, y), (0, 0), return_result=True)
    assert result.value == 0
    assert any(
        item.method == "analytic_equivalence_rewrite" for item in result.evidence
    )
    result = limit(
        (sp.exp(norm) - 1) / (x**2 + 2 * y**2), (x, y), (0, 0), return_result=True
    )
    assert result.status.name == "DOES_NOT_EXIST"


def test_uniform_jet_float_value():
    from asymptotic import limit

    x, y = sp.symbols("x y", real=True)
    e = sp.Float("0.125") * (sp.sin(x) ** 2 + sp.sin(y) ** 2) / (x**2 + y**2)
    value = limit(e, (x, y), (0, 0))
    assert value == sp.Float("0.125")


def test_uniform_jet_with_inverse_trigonometric_denominator():
    from asymptotic import limit

    x, y = sp.symbols("x y", real=True)
    quotient = (x**3 + y**3) / (sp.sin(x) ** 2 + sp.atan(y) ** 2)
    result = limit(quotient, (x, y), (0, 0), return_result=True)
    assert result.value == 0
    assert any(
        item.method == "analytic_equivalence_rewrite" for item in result.evidence
    )
