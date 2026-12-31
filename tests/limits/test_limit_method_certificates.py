import pytest
import sympy as sp

from asymptotic import complex_limit, limit, one_sided_limit
from asymptotic.attained_ray_germs import logarithmic_level_conflict
from asymptotic.cluster_limits import Circle, cluster_set
from asymptotic.discontinuous_tail_germs import shrinking_floor_jump_certificate
from asymptotic.fixed_ray_branch_germs import DirectionalInfinity
from asymptotic.function_normalization import RealRoot
from asymptotic.integral_definition_germs import laplace_endpoint_certificate
from asymptotic.limits import LimitStatus
from asymptotic.oscillatory_normal_form import shifted_phase_certificate
from asymptotic.special_function_boundary_germs import symmetric_shi_log_certificate
from asymptotic.special_functions import QPochhammer, QPolyGamma, RiemannSiegelZ


def _paths(result):
    return [item for item in result.evidence if item.substitutions]


def test_shared_phase_harmonics():
    x = sp.Symbol("x", real=True)
    expr = sp.sin(1 / x) ** 2 + (1 + sp.cos(2 / x + x)) / 2
    result = limit(expr, x, 0, return_result=True)
    assert result.status is LimitStatus.PROVED
    assert result.value == 1
    assert result.evidence[0].method == "uniform_shifted_phase"


def test_shared_phase_second_order():
    x = sp.Symbol("x", real=True)
    phase = 1 / x
    expr = (sp.cos(phase + x) - 2 * sp.cos(phase) + sp.cos(phase - x)) / x**2
    result = limit(expr, x, 0, return_result=True)
    assert result.status is LimitStatus.DOES_NOT_EXIST
    paths = _paths(result)
    assert {item.value for item in paths} == {-1, 1}
    for item in paths:
        ((variable, path),) = item.substitutions
        assert variable == x
        assert -sp.cos(1 / path) == item.value


def test_shared_phase_declines_periodic_denominator():
    x = sp.Symbol("x", real=True)
    expr = (sp.sin(1 / x + x) - sp.sin(1 / x)) / (x * sp.cos(1 / x))
    assert shifted_phase_certificate(expr, x, sp.S.Zero, sp.true, sp.true) is None


def test_complex_exponential_quadratic_rays():
    z = sp.Symbol("z")
    expr = (z + 1) * sp.exp(sp.I * z**2) / (z - 2)
    result = complex_limit(expr, z, sp.zoo, return_result=True)
    assert result.status is LimitStatus.DOES_NOT_EXIST
    assert {item.value for item in result.evidence} == {0, sp.zoo}
    for item in result.evidence:
        ((variable, path),) = item.substitutions
        assert variable == z
        (n,) = path.free_symbols
        assert sp.simplify(sp.Abs(path) / n) == 1
        assert sp.simplify(sp.re(sp.I * path**2) / n**2) == (
            1 if item.value is sp.zoo else -1
        )


@pytest.mark.parametrize("direction, sign", [("+", 1), ("-", -1)])
def test_floor_crossing_translated(direction, sign):
    x = sp.Symbol("x", real=True)
    t = x - 3
    expr = sp.floor(2 / t + t / 5) - sp.floor(2 / t)
    result = one_sided_limit(expr, x, 3, direction=direction, return_result=True)
    assert result.status is LimitStatus.DOES_NOT_EXIST
    paths = _paths(result)
    assert {item.value for item in paths} == {0, sign}
    for item in paths:
        ((variable, path),) = item.substitutions
        assert variable == x
        (n,) = path.free_symbols
        point = path.subs(n, 10)
        assert (sign * (point - 3)).is_positive
        assert sp.simplify(expr.subs(x, point)) == item.value


def test_floor_crossing_declines_integer_tail():
    n = sp.Symbol("n", positive=True, integer=True)
    expr = sp.floor(n / 2 + 1 / n) - sp.floor(n / 2)
    assert shrinking_floor_jump_certificate(expr, n, sp.oo, sp.true, sp.true) is None
    x = sp.Symbol("x", real=True)
    real = shrinking_floor_jump_certificate(expr.subs(n, x), x, sp.oo, sp.true, sp.true)
    assert real[0] is LimitStatus.DOES_NOT_EXIST


def test_laplace_rational_rate():
    x, u = sp.symbols("x u", positive=True)
    rate = 2 * x**2
    integral = sp.Integral(sp.exp(-rate * u) * (1 + 2 * u) / (1 + u**2), (u, 0, sp.oo))
    result = limit(
        rate**2 * (rate * integral - 1 - 2 / rate), x, sp.oo, return_result=True
    )
    assert result.status is LimitStatus.PROVED
    assert result.value == -2
    assert result.evidence[0].method == "laplace_endpoint_moments"


def test_laplace_declines_weight_pole():
    x, u = sp.symbols("x u", positive=True)
    integral = sp.Integral(sp.exp(-x * u) / (u - 1), (u, 0, sp.oo))
    assert laplace_endpoint_certificate(integral, x, sp.oo, sp.true, sp.true) is None


def test_logarithmic_levels_translated():
    x, y = sp.symbols("x y", real=True)
    s = 2 * x - y**2
    expr = 3 * (y - 2) ** 2 * sp.log(s) + y
    domain = (y > 2) & (s > 0) & (s <= y - 2)
    result = limit(expr, (x, y), (2, 2), domain=domain, return_result=True)
    assert result.status is LimitStatus.DOES_NOT_EXIST
    paths = _paths(result)
    assert {item.value for item in paths} == {1, 2}
    for item in paths:
        mapping = dict(item.substitutions)
        (n,) = mapping[y].free_symbols
        sample = {v: path.subs(n, 5) for v, path in mapping.items()}
        assert sp.simplify(domain.subs(sample, simultaneous=True)) is sp.true
        attained = sp.simplify(expr.subs(mapping, simultaneous=True))
        assert sp.limit(attained, n, sp.oo) == item.value


def test_logarithmic_levels_respect_polynomial_lower_bound():
    x, y = sp.symbols("x y", real=True)
    s = x - y**2
    domain = (y > 0) & (s >= y**3)
    result = logarithmic_level_conflict(
        y**4 * sp.log(s**2), (x, y), (sp.S.Zero, sp.S.Zero), domain, sp.true
    )
    assert result is None


def test_logarithmic_levels_decline_complex_chart():
    x, y = sp.symbols("x y", real=True)
    # On real paths Abs(I*x-y**2) >= y**2. A complex lift could manufacture
    # exponential cancellation that is impossible in the real approach.
    expr = y**4 * sp.log((sp.I * x - y**2) ** 2)
    result = logarithmic_level_conflict(
        expr, (x, y), (sp.S.Zero, sp.S.Zero), sp.true, sp.true
    )
    assert result is None


def test_logarithmic_ratio_with_complex_scale():
    x, a = sp.symbols("x a")
    expr = sp.log(sp.sin(a * x)) / sp.log(sp.sin(x))
    result = limit(expr, x, 0, assumptions=sp.Ne(a, 0), return_result=True)
    assert result.status is LimitStatus.PROVED
    assert result.value == 1
    assert result.evidence[0].method == "principal_log_valuation"


def test_meromorphic_real_pole_exact_directions():
    x = sp.Symbol("x", real=True)
    result = limit(1 / (sp.exp(3 * sp.I * x) - 1), x, 0, return_result=True)
    assert result.status is LimitStatus.DOES_NOT_EXIST
    directions = {e.value.args[0] for e in _paths(result)}
    assert directions == {sp.I / 3, -sp.I / 3}


def test_affine_exponential_circle():
    x = sp.Symbol("x", real=True)
    result = cluster_set(sp.exp(sp.I * (2 * x + 1)), x, -sp.oo, return_result=True)
    assert result.cluster_set == Circle(0, 1)
    ((variable, path),) = result.evidence[0].substitutions
    assert variable == x
    assert sp.simplify(sp.exp(sp.I * (2 * path + 1))) == result.evidence[0].value


def test_growing_cosine_attains_every_real_value():
    x = sp.Symbol("x", real=True)
    expr = 3 + 2 * sp.exp(x) * sp.cos(2 * x)
    result = cluster_set(expr, x, sp.oo, return_result=True)
    assert result.cluster_set == sp.S.Reals
    witness = result.evidence[0]
    ((_, path),) = witness.substitutions
    assert path.has(witness.value)
    assert witness.method == "attained_growing_cosine_cluster"


def test_q_digamma_reciprocal_base():
    x = sp.Symbol("x", real=True)
    first = limit(QPolyGamma(0, x, sp.S.Half), x, sp.oo, return_result=True)
    second = limit(
        QPolyGamma(0, x + 1, 2) - QPolyGamma(0, x, 2), x, sp.oo, return_result=True
    )
    assert first.value == second.value == sp.log(2)
    assert (
        first.evidence[0].method
        == second.evidence[0].method
        == "q_digamma_right_half_plane"
    )


def test_zeta_dirichlet_ratio():
    x = sp.Symbol("x", real=True)
    result = limit(
        (sp.zeta(x + 2) - 1) / (sp.zeta(x) - 1), x, sp.oo, return_result=True
    )
    assert result.status is LimitStatus.PROVED
    assert result.value == sp.Rational(1, 4)
    assert result.evidence[0].method == "dirichlet_zeta_first_tail"


def test_riemann_siegel_regular_center():
    x = sp.Symbol("x", real=True)
    result = limit(RiemannSiegelZ(x), x, 0, return_result=True)
    assert result.status is LimitStatus.PROVED
    assert result.value == sp.zeta(sp.S.Half)


def test_even_root_empty_tail_is_certified():
    x = sp.Symbol("x", real=True)
    result = limit(RealRoot(-x, 2), x, sp.oo, return_result=True)
    assert result.status is LimitStatus.UNKNOWN
    assert result.evidence[0].method == "empty_even_root_tail"


def test_fixed_zero_denominator_has_empty_domain():
    x, a = sp.symbols("x a", real=True)
    result = limit(
        (1 - sp.exp(a * x)) / a, x, sp.oo, assumptions=sp.Eq(a, 0), return_result=True
    )
    assert result.status is LimitStatus.UNKNOWN
    assert result.evidence[0].method == "empty_fixed_parameter_domain"


def test_laguerre_saddle_at_second_argument():
    n = sp.Symbol("n", positive=True)
    a = sp.Integer(4)
    normalizer = (
        sp.sqrt(2)
        * a ** sp.Rational(1, 4)
        * n ** (-n - sp.Rational(1, 4))
        * sp.exp(n + a / 2 - 2 * sp.sqrt(a * n))
        * sp.factorial(n)
    )
    expr = sp.sqrt(n) * (normalizer * sp.laguerre(n, -a) - 1)
    result = limit(expr, n, sp.oo, return_result=True)
    assert result.value == sp.Rational(163, 96)
    assert result.evidence[0].method == "laguerre_negative_argument_saddle"


def test_elliptic_characteristic_right_boundary():
    x = sp.Symbol("x", real=True)
    m = sp.S.Half
    expr = sp.elliptic_pi(x, m)
    assert one_sided_limit(expr, x, 1, direction="+") == DirectionalInfinity(-sp.I)
    assert one_sided_limit(sp.re(expr), x, 1, direction="+") == sp.elliptic_k(
        m
    ) - 2 * sp.elliptic_e(m)
    assert one_sided_limit(expr, x, 1, direction="-") == sp.oo


def test_q_product_complex_coefficient():
    q = sp.Symbol("q", real=True)
    c = 2 + sp.I
    result = one_sided_limit(
        QPochhammer(c * (1 - q), q), q, 1, direction="-", return_result=True
    )
    assert result.value == sp.exp(-c)
    assert any(e.method == "q_product_exponential_boundary" for e in result.evidence)


def test_symmetric_shi_trace_requires_root_strip():
    x, t = sp.symbols("x t", real=True)
    body = sp.Lambda(t, sp.Shi(t - 1 - x))
    within = sp.log(sp.RootSum(t**2 + 1, body, auto=False))
    outside = sp.log(sp.RootSum(t**2 + 4, body, auto=False))
    result = limit(within, x, 0, return_result=True)
    assert result.value == within.subs(x, 0)
    assert result.evidence[0].method == "symmetric_shi_trace_real_cut"
    assert (
        symmetric_shi_log_certificate(outside, x, sp.S.Zero, sp.true, sp.true) is None
    )


def test_reflected_gamma_resonance_and_near_poles():
    x, a = sp.symbols("x a", real=True)
    expr = sp.sin(x) * sp.gamma(2 - a * x) / x
    resonance = sp.Q.integer(1 / (sp.pi * a))
    assert limit(expr, x, sp.oo, assumptions=(a > 0) & resonance) == 0
    result = limit(expr, x, sp.oo, assumptions=(a > 0) & ~resonance, return_result=True)
    assert result.status is LimitStatus.DOES_NOT_EXIST
    assert {e.value for e in _paths(result)} == {0, sp.zoo}
