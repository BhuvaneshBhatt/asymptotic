import pytest
import sympy as sp
from sympy.stats import Exponential, Normal

from asymptotic import probability
from asymptotic.multivariate_laplace import (
    laplace_ratio_asymptotic,
    log_laplace_asymptotic,
)
from asymptotic.remainder import RemainderKind
from asymptotic.statistical_transforms import log_probability


def test_log_probability_has_own_remainder():
    n = sp.Symbol("n", positive=True)
    x = Exponential("X", 2)
    result = log_probability(x < 1 / n, parameter=n, terms=2)
    assert result.expression == sp.log(2) - sp.log(n) - 1 / n
    assert result.status != "EXACT"
    assert (
        result.remainder.exact_expression
        == sp.log(1 - sp.exp(-2 / n)) - result.expression
    )
    assert result.probability.status == "EXACT"
    impossible = log_probability(x < 0, parameter=n)
    assert impossible.expression is -sp.oo
    assert impossible.remainder.is_exact


@pytest.mark.parametrize("denominator", [0, sp.Symbol("x", real=True)])
def test_laplace_ratio_requires_nonzero_denominator(denominator):
    x = sp.Symbol("x", real=True)
    n = sp.Symbol("n", positive=True)
    ratio = laplace_ratio_asymptotic(1, denominator, x**2, (x,), n)
    assert ratio.status == "UNKNOWN"
    assert ratio.remainder.kind is RemainderKind.UNKNOWN
    logged = log_laplace_asymptotic(denominator, x**2, (x,), n)
    assert logged.status == "UNKNOWN"


def test_shorter_tail_prefix_rebases_remainder():
    n = sp.Symbol("n", positive=True)
    z = Normal("Z", 0, 1)
    result = probability(z > sp.sqrt(n), parameter=n, terms=2, return_result=True)
    shorter = result.truncation(1)
    assert shorter.prefix == sp.exp(-n / 2) / sp.sqrt(2 * sp.pi * n)
    assert shorter.remainder.kind is RemainderKind.BIG_O
    assert sp.simplify(
        shorter.remainder.scale / (sp.exp(-n / 2) / n ** sp.Rational(3, 2))
    ).is_positive
    assert shorter.prefix == result.truncate(1)


def test_rare_conditional_tail_is_certified():
    n = sp.Symbol("n", positive=True)
    z = Normal("Z", 0, 1)
    result = probability(
        z > sp.sqrt(n) + 1 / sp.sqrt(n),
        condition=z > sp.sqrt(n),
        parameter=n,
        terms=2,
        return_result=True,
    )
    assert result.status == "CERTIFIED"
    assert sp.simplify(sp.limit(result.expression, n, sp.oo) - 1 / sp.E) == 0
    assert len(result.sources) == 2
    assert result.remainder.is_certified
    at = sp.Integer(20)
    actual = sp.erfc((sp.sqrt(at) + 1 / sp.sqrt(at)) / sp.sqrt(2)) / sp.erfc(
        sp.sqrt(at / 2)
    )
    assert abs(
        sp.N(actual - result.expression.subs(n, at), 45)
    ) <= result.error_bound.at(at)


def test_shrinking_window_has_finite_error_bound():
    n = sp.Symbol("n", positive=True)
    z = Normal("Z", 0, 1)
    result = probability(
        (z > 1 / sp.sqrt(n)) & (z < 2 / sp.sqrt(n)),
        parameter=n,
        terms=2,
        return_result=True,
    )
    expected = (1 - 7 / (6 * n)) / sp.sqrt(2 * sp.pi * n)
    assert result.status == "CERTIFIED"
    assert sp.simplify(result.expression - expected) == 0
    assert (
        sp.simplify(
            result.error_bound.scale
            - 31 / (40 * sp.sqrt(2 * sp.pi) * n ** sp.Rational(5, 2))
        )
        == 0
    )
    for point in (sp.S.One, sp.Integer(32)):
        exact = (sp.erf(sp.sqrt(2 / point)) - sp.erf(1 / sp.sqrt(2 * point))) / 2
        assert abs(
            sp.N(exact - result.expression.subs(n, point), 45)
        ) <= result.error_bound.at(point)
    with pytest.raises(ValueError, match="domain"):
        result.error_bound.at(sp.S.Half)
    prefix = result.truncation(1)
    assert prefix.error_bound.at(4) > result.error_bound.at(4)


def test_shrinking_conditional_expectation():
    from asymptotic import expectation

    n = sp.Symbol("n", positive=True)
    z = Normal("Z", 0, 1)
    result = expectation(
        z,
        parameter=n,
        condition=(z > 1 / sp.sqrt(n)) & (z < 2 / sp.sqrt(n)),
        terms=2,
        method="series",
        return_result=True,
    )
    assert result.status == "CERTIFIED"
    assert (
        sp.simplify(
            sp.limit(sp.sqrt(n) * result.expression, n, sp.oo) - sp.Rational(3, 2)
        )
        == 0
    )
    assert result.error_bound.at(20) > 0


@pytest.mark.parametrize("inclusive", [False, True])
def test_poisson_window_rounds_endpoints(inclusive):
    from sympy.stats import Poisson

    n = sp.Symbol("n", integer=True, positive=True)
    x = Poisson("X", n)
    end = x <= n + 1 if inclusive else x < n + 1
    result = probability(
        (x > n - sp.S.Half) & end,
        parameter=n,
        terms=2,
        method="series",
        return_result=True,
    )
    assert result.status == "CERTIFIED"
    assert result.method == "poisson-window-stirling"
    assert result.reduction.limits[0][1:] == (n, n + int(inclusive))
    value = sp.Integer(20)
    exact = sp.exp(-value) * sum(
        value**k / sp.factorial(k)
        for k in range(int(value), int(value) + 1 + int(inclusive))
    )
    assert abs(
        sp.N(exact - result.expression.subs(n, value), 50)
    ) <= result.error_bound.at(value)


def test_finite_limit_uses_requested_side():
    from sympy.stats import Uniform

    h = sp.Symbol("h", real=True)
    u = Uniform("U", 0, 1)
    left = probability(
        u < 1 + h, parameter=h, point=0, direction="-", return_result=True
    )
    right = probability(
        u < 1 + h, parameter=h, point=0, direction="+", return_result=True
    )
    assert left.direction == "-"
    assert right.direction == "+"
    assert left.expression.subs(h, -sp.Rational(1, 10)) == sp.Rational(9, 10)
    assert right.expression.subs(h, sp.Rational(1, 10)) == 1
    with pytest.raises(ValueError, match="exclude"):
        probability(u < h, parameter=h, point=0, direction="-", assumptions=h > 0)


def test_finite_chart_pulls_back_numerical_and_log_bounds():
    h = sp.Symbol("h", real=True)
    z = Normal("Z", 0, 1)
    result = probability(
        (z > h) & (z < 2 * h),
        parameter=h,
        point=0,
        direction="+",
        assumptions=h < sp.Rational(1, 2),
        terms=2,
        return_result=True,
    )
    assert result.status == "CERTIFIED"
    assert result.remainder.variable == h and result.remainder.point == 0
    assert result.remainder.direction == "+"
    assert result.error_bound.direction == "+"
    assert result.error_bound.at(sp.Rational(1, 4)) > 0
    with pytest.raises(ValueError, match="domain"):
        result.error_bound.at(sp.Rational(3, 4))
    logged = log_probability(
        (z > h) & (z < 2 * h),
        parameter=h,
        point=0,
        direction="+",
        terms=2,
    )
    assert logged.direction == "+"
    assert logged.remainder.variable == h and logged.remainder.point == 0
    assert logged.error_bound.at(sp.Rational(1, 4)) > 0


def test_compact_window_for_a_polynomial_phase_density():
    from sympy.stats import ContinuousRV

    x = sp.Symbol("x", real=True)
    n = sp.Symbol("n", positive=True)
    z = ContinuousRV(
        x, 2 * sp.exp(-(x**4)) / sp.gamma(sp.Rational(1, 4)), set=sp.S.Reals
    )
    result = probability(
        (z > 0) & (z < 1 / n), parameter=n, terms=2, method="series", return_result=True
    )
    assert result.status == "CERTIFIED"
    assert (
        sp.simplify(
            result.expression
            - 2 * (1 / n - 1 / (5 * n**5)) / sp.gamma(sp.Rational(1, 4))
        )
        == 0
    )
    assert (
        sp.simplify(result.error_bound.at(1) - 1 / (9 * sp.gamma(sp.Rational(1, 4))))
        == 0
    )


def test_gaussian_tail_exposes_finite_input_bound():
    n = sp.Symbol("n", positive=True)
    z = Normal("Z", 0, 1)
    result = probability(z > sp.sqrt(n), parameter=n, terms=2, return_result=True)
    value = sp.Integer(10)
    exact = sp.erfc(sp.sqrt(value / 2)) / 2
    assert abs(
        sp.N(exact - result.expression.subs(n, value), 45)
    ) <= result.error_bound.at(value)
    logged = log_probability(z > sp.sqrt(n), parameter=n, terms=2)
    assert logged.status == "CERTIFIED"
    assert abs(
        sp.N(sp.log(exact) - logged.expression.subs(n, value), 45)
    ) <= logged.error_bound.at(value)
