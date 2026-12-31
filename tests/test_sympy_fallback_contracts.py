from unittest.mock import patch

import pytest
import sympy as sp
from sympy.stats import Binomial, ContinuousRV, Exponential, Poisson, Uniform

from asymptotic import expectation, limit, multiseries
from asymptotic import sum as asymptotic_sum
from asymptotic._symbolic_policy import bounded_definite_integral, bounded_limit
from asymptotic.general_ops import inverse_logexp
from asymptotic.limit_models import LimitStatus
from asymptotic.statistical_transforms import StatisticalTransformResult, quantile


def test_moving_conditional_expectation():
    n = sp.Symbol("n", positive=True)
    x = Exponential("X", 2)
    result = expectation(x, condition=x < 2 / n, parameter=n, return_result=True)
    expected = sp.S.Half - 2 / (n * (sp.exp(4 / n) - 1))
    assert result.status == "EXACT"
    assert sp.simplify(result.expression - expected) == 0
    assert result.reduction.has(sp.Integral)
    assert not result.expression.has(sp.Float)
    zero_mass = expectation(x, condition=x < 0, parameter=n, return_result=True)
    assert zero_mass.status == "UNKNOWN"


def test_conditional_count_expectation():
    k, n = sp.symbols("k n", real=True)
    y = Binomial("Y", 2, sp.S.Half)
    result = expectation(
        k, condition=k > 0.0, bindings={k: y}, parameter=n, return_result=True
    )
    assert result.status == "EXACT"
    assert result.expression == sp.Float(4 / 3)
    assert expectation(sp.Integer(2), condition=True, parameter=n, method="exact") == 2


@pytest.mark.parametrize("point", [sp.S.Zero, sp.oo])
def test_parameter_dependent_denominator(point):
    t, a = sp.symbols("t a", real=True)
    expr = t / (a + t) if point == 0 else 1 / (a * t + 1)
    unknown = limit(expr, t, point, return_result=True)
    assert unknown.status is LimitStatus.UNKNOWN
    assert unknown.obligations[0].expression == "Ne(a, 0)"
    assert bounded_limit(expr, t, point) is None
    assert limit(expr, t, point, assumptions=sp.Eq(a, 0)) == 1
    assert limit(expr, t, point, assumptions=sp.Ne(a, 0)) == 0


def test_nested_parameter_pole():
    t, a = sp.symbols("t a", real=True)
    expr = sp.sin(1 / (a + t))
    assert bounded_limit(expr, t, 0) is None
    result = limit(expr, t, 0, return_result=True)
    assert result.status is LimitStatus.UNKNOWN
    assert result.evidence[0].method == "nested_parameter_pole"


def test_piecewise_expansion_at_infinity():
    n = sp.Symbol("n", positive=True)
    expr = sp.Piecewise((0, 1 / n > 1), (1 - 1 / n, True))
    result = multiseries(expr, n, terms=2, return_result=True)
    assert result.truncation().prefix == 1 - 1 / n
    assert result.truncation().remainder.is_exact
    ordered = multiseries(expr, n, order=1, return_result=True)
    assert ordered.complete
    assert ordered.expression == 1 - 1 / n


def test_piecewise_expansion_respects_branch_priority():
    t, a = sp.symbols("t a", real=True)
    expr = sp.Piecewise((2 * t, a > 0), (t, t >= 0), (0, True))
    for options in ({"terms": 2}, {"order": 1}):
        assert multiseries(expr, t, point=0, **options).status == "unknown"
        result = multiseries(
            expr,
            t,
            point=0,
            assumptions=sp.Q.positive(a),
            return_result=True,
            **options,
        )
        assert result.truncate() == 2 * t
        assert result.conditions == (sp.Q.positive(a),)


def test_native_quantiles_have_scalar_values():
    n = sp.Symbol("n", positive=True)
    u = Uniform("U", 0, 1)
    assert quantile(u, sp.S.Half, parameter=n).expression == sp.S.Half
    assert quantile(u, 1, parameter=n).expression == 1
    assert quantile(Exponential("E", 2), 1, parameter=n).expression is sp.oo
    result = quantile(Poisson("K", 2), sp.S.Half, parameter=n)
    assert result.status == "UNKNOWN"
    assert not result.expression.free_symbols


def test_approximate_cdf_cannot_certify_inverse():
    x, n = sp.symbols("x n", real=True)
    rv = ContinuousRV(x, 2 * x, set=sp.Interval(0, 1))

    def approximate_cdf(rv, q, **options):
        return StatisticalTransformResult(q, n, sp.oo, "cdf", "CERTIFIED")

    target = "asymptotic.statistical_transforms"
    with patch(f"{target}.cdf", side_effect=approximate_cdf):
        result = quantile(rv, sp.S.Half, parameter=n)
        assert result.expression == sp.S.Half
        assert result.status == "FORMAL"
        assert result.remainder is None
        with patch(f"{target}.bounded_solve_one", return_value=(sp.Rational(3, 4),)):
            assert quantile(rv, sp.S.Half, parameter=n).status == "UNKNOWN"


def test_definite_integral_rejects_an_unresolved_pole():
    x, a = sp.symbols("x a", real=True)
    b = sp.Symbol("b", positive=True)
    assert bounded_definite_integral(1 / (x - a), x, 0, 1) is None
    assert bounded_definite_integral(1 / (x - 1 / (1 + b)), x, 0, 1) is None
    assert bounded_definite_integral(1 / x, x, -1, 1) is None
    assert bounded_definite_integral(1 / (x + 1), x, 0, 1) == sp.log(2)


def test_undefined_expectation_is_unknown():
    n = sp.Symbol("n", positive=True)
    u = Uniform("U", -1, 1)
    for method in ("exact", "density"):
        result = expectation(1 / u, parameter=n, method=method, return_result=True)
        assert result.status == "UNKNOWN"
    assert expectation(u**-2, parameter=n, method="exact") is sp.oo


def test_exact_sum_with_a_singular_term_is_unknown():
    k = sp.Symbol("k", integer=True)
    n = sp.Symbol("n", positive=True)
    result = asymptotic_sum(
        1 / (k - 1), k, 0, 2, parameter=n, method="exact", return_result=True
    )
    assert result.status == "UNKNOWN"
    assert result.expression == sp.Sum(1 / (k - 1), (k, 0, 2))


def test_logexp_inverse_uses_the_requested_source_tail():
    x, y = sp.symbols("x y", real=True)
    assert inverse_logexp(x**2, x, y, point=sp.oo).truncate().subs(y, 4) == 2
    assert inverse_logexp(x**2, x, y, point=-sp.oo).truncate().subs(y, 4) == -2
    with pytest.raises(NotImplementedError, match="positive infinity"):
        inverse_logexp(x**3, x, y, point=-sp.oo)


@pytest.mark.parametrize("options", [{"terms": 1}, {"order": 1}])
def test_series_parameter_fibers(options):
    x, a, b = sp.symbols("x a b", real=True)
    expr = x / (a + x)
    assert multiseries(expr, x, point=0, **options).status == "unknown"
    for condition, expected in [(sp.Eq(a, 0), 1), (sp.Ne(a, 0), x / a)]:
        result = multiseries(
            expr, x, point=0, assumptions=condition, return_result=True, **options
        )
        assert result.truncate() == expected
        assert result.conditions == (condition,)
    tied = sp.Eq(a + b, 0)
    result = multiseries(
        x / (a + b + x), x, point=0, assumptions=tied, return_result=True, **options
    )
    assert result.truncate() == 1
    assert result.conditions == (tied,)


@pytest.mark.parametrize("options", [{"terms": 2}, {"order": 1}])
def test_series_logarithm_fibers(options):
    x, a = sp.symbols("x a", real=True)
    expr = sp.log(a + x)
    assert multiseries(expr, x, point=0, **options).status == "unknown"
    result = multiseries(
        expr, x, point=0, assumptions=sp.Q.zero(a), return_result=True, **options
    )
    assert result.truncate() == sp.log(x)
    assert result.conditions == (sp.Q.zero(a),)
    positive = multiseries(
        expr, x, point=0, assumptions=a > 0, return_result=True, **options
    )
    assert positive.truncate() == sp.log(a) + x / a
    assert positive.conditions == (a > 0,)


def test_rational_projection_filters_poles():
    x = sp.Symbol("x", real=True)
    b = sp.Symbol("b", positive=True)
    assert bounded_definite_integral(1 / (x**2 - 1 / (b + 1) ** 2), x, 0, 1) is None
    assert bounded_definite_integral(1 / (x**2 - 1), x, 1, 0) is None
    assert bounded_definite_integral(1 / (x**5 - 2), x, 0, 2) is None
    assert bounded_definite_integral(1 / (x**2 + 1), x, 1, 0) == -sp.pi / 4
    cancelled = (x**2 - 1) / ((x - 1) * (x + 2))
    assert (
        sp.simplify(bounded_definite_integral(cancelled, x, 0, 2) - (2 - sp.log(2)))
        == 0
    )


def test_product_keeps_exact_logarithm():
    from asymptotic import product

    n, k = sp.symbols("n k", integer=True, positive=True)
    factor = sp.exp(1 / n + 1 / n**2 + 1 / n**3)
    result = product(factor, k, 1, 1, parameter=n, terms=1, return_result=True)
    assert result.expression == factor
    assert result.certified
    assert result.relative_remainder.is_exact
    assert result.logarithmic_sum.expression == factor.args[0]


@pytest.mark.parametrize("shrinking", [True, False])
def test_product_propagates_logarithmic_error(shrinking):
    from asymptotic import product
    from asymptotic.remainder import Remainder
    from asymptotic.sums import SumResult

    n, k = sp.symbols("n k", integer=True, positive=True)
    scale = 1 / n if shrinking else sp.S.One
    logarithmic_sum = SumResult(
        n,
        k,
        1,
        1,
        n,
        sp.oo,
        "test",
        "CERTIFIED",
        remainder=Remainder.big_o(scale, n, sp.oo),
    )
    with patch("asymptotic.products.sum", return_value=logarithmic_sum):
        result = product(sp.exp(n + scale), k, 1, 1, parameter=n, return_result=True)
    assert result.expression == sp.exp(n)
    assert result.certified is shrinking
    if shrinking:
        assert result.relative_remainder.scale == 1 / n
        assert result.relative_remainder.exact_expression is None
    else:
        assert result.relative_remainder is None


def test_parameter_specialization_keeps_rank_drop():
    from asymptotic.parameter_auto import specialize_expression

    a, b = sp.symbols("a b", real=True)
    assert specialize_expression(a + b, sp.Eq(a * b, 0)) == a + b
    assert specialize_expression(a + b, sp.And(sp.Eq(a * b, 0), sp.Ne(b, 0))) == b


@pytest.mark.parametrize("power, expected", [(1, None), (2, sp.oo), (4, sp.oo)])
@pytest.mark.parametrize("method", ["auto", "exact", "density", "laplace"])
def test_moving_expectation_poles(power, expected, method):
    n = sp.Symbol("n", integer=True, positive=True)
    u = Uniform("U", 0, 1)
    result = expectation(
        (u - 1 / (n + 1)) ** (-power), parameter=n, method=method, return_result=True
    )
    if expected is None:
        assert result.status == "UNKNOWN"
    else:
        assert result.status == "EXACT"
        assert result.expression is expected


def test_improper_integral_consumers():
    from asymptotic.remainder import Remainder

    x = sp.Symbol("x", real=True)
    n, k = sp.symbols("n k", positive=True, integer=True)
    represented = Remainder.unknown(x, sp.oo, exact_expression=1 / (x - 1 / (n + 1)))
    assert represented.integrate(0, 1).exact_expression is None
    regular = Remainder.unknown(x, sp.oo, exact_expression=1 / (1 + x**2))
    assert regular.integrate(0, 1).exact_expression == sp.pi / 4
    invalid = asymptotic_sum(
        1 / (k / n - sp.S.Half),
        k,
        1,
        n,
        parameter=n,
        method="riemann",
        return_result=True,
    )
    assert invalid.status == "UNKNOWN"
    valid = asymptotic_sum(
        1 / (k / n - 2),
        k,
        1,
        n,
        parameter=n,
        method="riemann",
        return_result=True,
    )
    assert valid.expression == -n * sp.log(2)


@pytest.mark.parametrize("point", [sp.S.Zero, sp.oo])
def test_logarithmic_limit_fibers(point):
    x, a = sp.symbols("x a", real=True)
    expression = sp.log(a + x) if point == 0 else sp.log(1 + a * x)
    assert bounded_limit(expression, x, point) is None
    result = limit(expression, x, point, return_result=True)
    assert result.status is LimitStatus.UNKNOWN
    assert result.obligations[0].kind.value == "parameter_order"
    assert limit(expression, x, point, assumptions=sp.Eq(a, 0)) == (
        -sp.oo if point == 0 else 0
    )


def test_local_and_summed_series_fibers():
    from asymptotic.local_expansion import local_series

    x, a = sp.symbols("x a", real=True)
    n, k = sp.symbols("n k", positive=True, integer=True)
    assert local_series(sp.log(a + x), x, 0) is None
    local = local_series(sp.log(a + x), x, 0, assumptions=sp.Eq(a, 0))
    assert local.prefix == sp.log(x)
    assert local.conditions == (sp.Eq(a, 0),)

    def expand_sum(condition):
        return asymptotic_sum(
            1 / (a * n + 1),
            k,
            1,
            1,
            parameter=n,
            terms=3,
            method="series",
            assumptions=condition,
            return_result=True,
        )

    assert expand_sum(sp.true).status == "UNKNOWN"
    assert expand_sum(sp.Eq(a, 0)).expression == 1
    actual = expand_sum(sp.Ne(a, 0))
    assert actual.certified and actual.conditions == (sp.Ne(a, 0),)
    assert actual.expression == 1 / (a * n) - 1 / (a**2 * n**2)


def test_infinite_geometric_sum_convergence():
    a = sp.Symbol("a", real=True)
    n, k = sp.symbols("n k", positive=True, integer=True)
    result = asymptotic_sum(a**k, k, 1, sp.oo, parameter=n, return_result=True)
    assert result.status == "UNKNOWN"
    conditional = asymptotic_sum(
        a**k,
        k,
        1,
        sp.oo,
        parameter=n,
        assumptions=sp.And(a > -1, a < 1),
        return_result=True,
    )
    assert conditional.status == "EXACT"
    assert conditional.expression == a / (1 - a)
    assert conditional.conditions == (sp.And(a > -1, a < 1),)


def test_recurrence_replays_initial_conditions():
    from asymptotic.rsolve import rsolve

    n = sp.Symbol("n", positive=True, integer=True)
    g = sp.Function("g")
    with pytest.raises(NotImplementedError, match="initial values"):
        rsolve(-g(n), g(n), n, initial_conditions={g(1): 1}, method="exact")
    recurrence = g(n + 1) - g(n) - 1 / (n + 1)
    result = rsolve(recurrence, g(n), n, initial_conditions={g(1): 0}, method="exact")
    assert result.exact_solution == sp.harmonic(n) - 1
    a = sp.Symbol("a", real=True)
    parameter_recurrence = a * g(n + 1) - g(n)
    with pytest.raises(NotImplementedError, match="parameter fiber"):
        rsolve(
            parameter_recurrence, g(n), n, initial_conditions={g(1): 1}, method="exact"
        )
    restricted = rsolve(
        parameter_recurrence,
        g(n),
        n,
        initial_conditions={g(1): 1},
        assumptions=sp.Ne(a, 0),
        method="exact",
    )
    assert restricted.conditions == (sp.Ne(a, 0),)
    assert sp.simplify(restricted.exact_solution - a ** (1 - n)) == 0
    assert result.expression.coeff(n, 0).subs(sp.log(n), 0) == sp.EulerGamma - 1


def test_integral_pole_checks_use_parameter_assumptions():
    a, x = sp.symbols("a x", real=True)
    n = sp.Symbol("n", positive=True, integer=True)
    u = Uniform("U", 0, 1)
    assert bounded_definite_integral(1 / (x + a), x, 0, 1) is None
    expected = sp.log(a + 1) - sp.log(a)
    actual = bounded_definite_integral(1 / (x + a), x, 0, 1, assumptions=a > 0)
    assert sp.simplify(actual - expected) == 0
    result = expectation(
        1 / (u + a), parameter=n, assumptions=a > 0, return_result=True
    )
    assert result.status == "EXACT"
    assert sp.simplify(result.expression - expected) == 0
    assert result.conditions == (a > 0,)


@pytest.mark.parametrize("point", [sp.S.Zero, sp.oo])
def test_limit_argument_below_negative_cut(point):
    x = sp.Symbol("x", real=True)
    radius = x if point == 0 else 1 / x
    argument = sp.arg(-1 - sp.I * radius)
    assert bounded_limit(argument, x, point) == -sp.pi
    assert bounded_limit((argument + sp.pi) / radius, x, point) == 1


def test_limit_argument_respects_both_sides():
    x = sp.Symbol("x", real=True)
    argument = sp.arg(-1 + sp.I * x)
    assert bounded_limit(argument, x, 0, direction="-") == -sp.pi
    assert bounded_limit(argument, x, 0, direction="+") == sp.pi
    assert bounded_limit(argument, x, 0, direction="+-") is None
    assert bounded_limit(1 / x, x, 0, direction="+-") is None


def test_limit_float_base_close_to_one():
    x = sp.Symbol("x", real=True)
    base = sp.Float("1.000000000000001", 25)
    assert bounded_limit(base**x, x, sp.oo) is sp.oo
    zero = bounded_limit(base ** (1 / x), x, 0, direction="-")
    assert isinstance(zero, sp.Float) and zero.is_zero
    value = bounded_limit((base**x - 1) / x, x, 0)
    assert isinstance(value, sp.Float)
    assert value == sp.log(sp.Rational(base)).evalf(25)


@pytest.mark.parametrize("weight", [1, -1, 2])
def test_limit_nested_principal_power_envelope(weight):
    x = sp.Symbol("x", positive=True)
    wave = sp.Pow(x**sp.I, sp.I, evaluate=False)
    expression = x**weight * wave
    expected = sp.oo if weight > 0 else sp.S.Zero
    assert bounded_limit(expression, x, sp.oo) == expected
    assert limit(expression, x, sp.oo) == expected
    assert bounded_limit(wave, x, sp.oo) is None


@pytest.mark.parametrize(("branch", "sign"), [(0, 1), (-1, -1)])
def test_limit_lambert_branch_point(branch, sign):
    x = sp.Symbol("x", positive=True)
    expression = (sp.LambertW(-1 / sp.E + x, branch) + 1) / sp.sqrt(x)
    expected = sign * sp.sqrt(2 * sp.E)
    assert bounded_limit(expression, x, 0) == expected
    assert limit(expression, x, 0) == expected


def test_limit_negative_base_principal_power():
    x = sp.Symbol("x", positive=True)
    for base, expected in [(sp.S.NegativeOne, sp.S.One), (-x, sp.oo)]:
        inner = sp.Pow(base, x, evaluate=False)
        expression = sp.Pow(inner, 1 / x, evaluate=False)
        assert bounded_limit(expression, x, sp.oo) == expected
        assert limit(expression, x, sp.oo) == expected


def test_limit_lambert_regular_center():
    x = sp.Symbol("x", positive=True)
    anchor = sp.LambertW(1)
    derivative = anchor / (1 + anchor)
    shifted = sp.LambertW(1 + x)
    assert bounded_limit((shifted - anchor) / x, x, 0) == derivative
    assert limit((shifted - anchor) / x, x, 0) == derivative
    second = (shifted - anchor - derivative * x) / x**2
    expected = -(anchor**2) * (2 + anchor) / (2 * (1 + anchor) ** 3)
    assert sp.simplify(bounded_limit(second, x, 0) - expected) == 0


def test_limit_piecewise_first_branch_on_left():
    x = sp.Symbol("x", real=True)
    expression = sp.Piecewise((1, x < 0), (2, True))
    assert bounded_limit(expression, x, 0, direction="-") == 1
    assert bounded_limit(expression, x, 0) == 2
    assert bounded_limit(expression, x, 0, direction="+-") is None
    undecided = sp.Piecewise((1, sp.sin(1 / x) > 0), (2, True))
    assert bounded_limit(undecided, x, 0) is None


def test_limit_scaled_inverse_cosine_at_cut():
    x = sp.Symbol("x", real=True)
    seam = sp.log(2 + sp.sqrt(3))
    expression = (sp.acos(2 + sp.I * x) + sp.I * seam) / x
    assert sp.simplify(bounded_limit(expression, x, 0) - 1 / sp.sqrt(3)) == 0
    assert bounded_limit(sp.acos(-2 + sp.I * x), x, 0) == sp.pi - sp.I * seam


def test_limit_complex_euler_cancellation():
    x = sp.Symbol("x", real=True)
    expression = sp.exp(sp.I * x) * (sp.cos(x) - sp.I * sp.sin(x))
    assert bounded_limit(expression, x, sp.oo) == 1
    assert limit(expression, x, sp.oo) == 1


@pytest.mark.parametrize(("offset", "expected"), [(2, sp.oo), (-2, sp.S.Zero)])
def test_limit_bounded_oscillatory_exponent(offset, expected):
    x = sp.Symbol("x", positive=True)
    expression = x ** (offset + sp.sin(x))
    assert bounded_limit(expression, x, sp.oo) == expected
    assert limit(expression, x, sp.oo) == expected


def test_limit_inverse_cosine_typed_side():
    x = sp.Symbol("x", positive=True)
    seam = sp.log(2 + sp.sqrt(3))
    assert limit(sp.acos(-2 + sp.I * x), x, 0) == sp.pi - sp.I * seam


def test_limit_moving_elementary_integral():
    x, t = sp.symbols("x t", real=True)
    expression = sp.Integral(sp.sin(t), (t, 0, x)) / x**2
    assert bounded_limit(expression, x, 0, direction="+-") == sp.S.Half
    assert limit(expression, x, 0) == sp.S.Half


def test_limit_eventually_positive_nested_power():
    x = sp.Symbol("x", real=True)
    base = sp.Pow(sp.log(x), -x, evaluate=False)
    for exponent, expected in [
        (1 / x, sp.S.Zero),
        (1 / (x * sp.log(sp.log(x))), sp.exp(-1)),
        (1 / (x * sp.log(x)), sp.S.One),
    ]:
        expression = sp.Pow(base, exponent, evaluate=False)
        assert bounded_limit(expression, x, sp.oo) == expected
        assert limit(expression, x, sp.oo) == expected


def test_limit_inverse_cosine_parameter_pole():
    x, a, b = sp.symbols("x a b", real=True)
    expression = 1 / sp.acos(b + x)
    assert bounded_limit(expression, x, a) is None
    result = limit(expression, x, a, return_result=True)
    assert result.status is LimitStatus.UNKNOWN
    assert result.obligations[0].expression == "Ne(a + b, 1)"
    assert limit(expression.subs(b, -a), x, a) == 2 / sp.pi


def test_limit_exponential_over_cut_log_zero():
    from asymptotic import one_sided_limit

    x = sp.Symbol("x", real=True)
    expression = sp.exp(sp.tan(x) / sp.log(sp.cos(x)))
    assert bounded_limit(expression, x, sp.pi / 2) is sp.zoo
    assert one_sided_limit(expression, x, sp.pi / 2, direction="+") is sp.zoo
    assert one_sided_limit(expression, x, sp.pi / 2, direction="-") == 0
    assert bounded_limit(sp.exp(-1 / (x * sp.log(x))), x, 0) is sp.oo


def test_limit_acosh_scaled_cut_coefficient():
    from asymptotic import one_sided_limit

    x = sp.Symbol("x", real=True)
    center = sp.log(2 + sp.sqrt(3))
    for side in (-1, 1):
        value = sp.acosh(-2 + side * sp.I * x)
        expression = (value - center - side * sp.I * sp.pi) / x
        expected = -side * sp.I / sp.sqrt(3)
        assert sp.simplify(bounded_limit(expression, x, 0) - expected) == 0
        assert (
            sp.simplify(one_sided_limit(expression, x, 0, direction="+") - expected)
            == 0
        )


def test_limit_normalized_bessel_k_second_term_is_inexact():
    x = sp.Symbol("x", real=True)
    expression = x**2 * (
        sp.sqrt(2 * x / sp.pi) * sp.exp(x) * sp.besselk(1, x) - 1 - 3 / (8 * x)
    )
    assert bounded_limit(expression, x, sp.oo) == -sp.Rational(15, 128)
    inexact = sp.Float("1.25", 30) * expression
    assert limit(inexact, x, sp.oo) == sp.Float("-0.146484375", 30)


def test_limit_harmonic_jets_at_different_scales():
    n = sp.Symbol("n", positive=True, integer=True)
    expression = n**2 * (sp.harmonic(3 * n) - sp.harmonic(n) - sp.log(3) + 1 / (3 * n))
    assert bounded_limit(expression, n, sp.oo) == sp.Rational(2, 27)


def test_limit_declared_analytic_radial_pole():
    from asymptotic.fixed_ray_branch_germs import DirectionalInfinity

    x, y = sp.symbols("x y", real=True)
    f, g = sp.Function("f"), sp.Function("g")
    value = f(0) + g(0)
    expression = (f(x) + g(y)) / sp.sqrt(x * x + y * y)
    unknown = limit(expression, (x, y), (0, 0), return_result=True)
    assert unknown.status is LimitStatus.UNKNOWN and unknown.condition is None
    conditional = limit(
        expression,
        (x, y),
        (0, 0),
        analytic_functions=(f, g),
        return_result=True,
    )
    assert conditional.status is LimitStatus.UNKNOWN
    assert conditional.condition == sp.Ne(value, 0)
    assert conditional.conditional_value == DirectionalInfinity(value / sp.Abs(value))
    proved = limit(
        expression,
        (x, y),
        (0, 0),
        analytic_functions=(f, g),
        assumptions=sp.Ne(value, 0),
        return_result=True,
    )
    assert proved.status is LimitStatus.PROVED
    assert proved.value == conditional.conditional_value
