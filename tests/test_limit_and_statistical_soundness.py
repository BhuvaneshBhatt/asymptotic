"""Counterexamples for limit certificates and statistical endpoint semantics."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import sympy as sp
from sympy.stats import Bernoulli, Binomial, MultivariateNormal

from asymptotic import cluster_set, limit
from asymptotic._statistical_remainders import divide_expansions
from asymptotic.analytic_limits import analytic_limit
from asymptotic.context import AsymptoticContext
from asymptotic.fixed_ray_branch_germs import DirectionalInfinity
from asymptotic.limits import LimitStatus
from asymptotic.path_limits import one_sided_limit
from asymptotic.probability import expectation
from asymptotic.remainder import Remainder, RemainderKind, Truncation
from asymptotic.statistical_transforms import StatisticalTransformResult, mode, quantile
from asymptotic.sums import sum as asymptotic_sum

x, y = sp.symbols("x y", real=True)
n = sp.Symbol("n", integer=True, positive=True)


def test_analytic_contract_requires_accumulation():
    result = analytic_limit(
        sp.Function("f")(x),
        x,
        0,
        analytic_functions=("f",),
        assumptions=sp.Eq(x, 0),
        return_result=True,
    )
    assert result.status is LimitStatus.UNKNOWN


def test_cosecant_respects_positive_variable():
    u = sp.Symbol("u", positive=True)
    assert analytic_limit(sp.csc(sp.pi * u), u, 0) is sp.oo


def test_lattice_has_no_finite_punctured_limit():
    result = limit(sp.sin(x), x, 0, assumptions=sp.Q.integer(x), return_result=True)
    assert result.status is LimitStatus.UNKNOWN


def test_cluster_target_is_fixed():
    with pytest.raises(ValueError, match="independent"):
        cluster_set(1, x, x)


def test_context_uses_fixed_parameter_equalities():
    a = sp.Symbol("a", real=True)
    context = AsymptoticContext(x, 0, assumptions=sp.Eq(a, 0))
    assert context.limit(a / x) is sp.S.Zero


def test_context_sign_requires_real_germ():
    assert AsymptoticContext(x, 0).eventual_sign(1 + sp.I * x) is None


def test_default_remainder_cannot_replay_on_left():
    error = Remainder.big_o(1, x, 0, exact_expression=sp.Heaviside(-x) / x)
    assert error.check() is True
    with pytest.raises(ValueError, match="direction"):
        error.check(context=AsymptoticContext(x, 0, direction="-"))


def test_unknown_sum_preserves_left_germ():
    first = replace(Remainder.big_o(x, x, 0), direction="-")
    second = replace(Remainder.unknown(x, 0), direction="-")
    assert first.add(second).direction == "-"


def test_exact_remainder_reconstructs_prefix():
    error = Remainder(x, 0, RemainderKind.EXACT)
    assert Truncation(x, error, 1, 1).reconstruct() == x


def test_left_quotient_rejects_vanishing_true_denominator():
    exact = replace(Remainder.exact_zero(x, 0), direction="-")
    error = replace(
        Remainder.big_o(sp.Heaviside(-x), x, 0, exact_expression=-sp.Heaviside(-x)),
        direction="-",
    )
    _, quotient_error = divide_expansions(sp.S.One, sp.S.One, exact, error, sp.true)
    assert quotient_error.kind is RemainderKind.UNKNOWN


def test_degenerate_binomial_mode_stays_in_support():
    for p, value in ((0, 0), (1, 2)):
        result = mode(Binomial("B", 2, p), parameter=n)
        assert result.expression == value and result.lattice_candidates == (value,)


def test_finite_mode_uses_probability_masses():
    result = mode(Bernoulli("B", sp.Rational(3, 4)), parameter=n)
    assert result.status == "EXACT" and result.lattice_candidates == (1,)


def test_quantile_endpoints_skip_zero_atoms():
    assert quantile(Binomial("B", 2, 0), 1, parameter=n).expression == 0
    assert quantile(Binomial("B", 2, 1), 0, parameter=n).expression == 2


def test_binding_collision_is_rejected():
    law = MultivariateNormal("J", [0, 0], sp.eye(2))
    with pytest.raises(ValueError, match="only once"):
        expectation(
            x, parameter=n, bindings={(x, y): law, x: Bernoulli("B", sp.S.Half)}
        )


def test_transform_truncate_uses_requested_prefix():
    result = StatisticalTransformResult(1 + 1 / n + 1 / n**2, n, sp.oo, "test", "EXACT")
    assert result.truncate(1) == 1 + 1 / n


def test_exponential_lattice_tail_is_exact():
    t = sp.Symbol("t", positive=True)
    result = asymptotic_sum(
        sp.exp(-x / t), x, 1, sp.oo, parameter=t, point=0, method="exact"
    )
    assert result.status == "EXACT"
    assert sp.simplify(result.expression - 1 / (sp.exp(1 / t) - 1)) == 0


def test_discrete_sum_rejects_fractional_endpoint():
    with pytest.raises(ValueError, match="integer endpoints"):
        asymptotic_sum(x, x, 0, sp.S.Half, parameter=n, method="exact")


def test_oscillatory_phase_difference_is_lipschitz():
    assert limit(sp.sin(1 / x + x) - sp.sin(1 / x), x, 0) is sp.S.Zero


def test_distinct_frequencies_prevent_tail_limit():
    result = limit(sp.sin(x) + sp.cos(sp.pi * x), x, sp.oo, return_result=True)
    assert result.status is LimitStatus.DOES_NOT_EXIST


def test_principal_inverse_cosecant_poles():
    result = limit(sp.acsc(x), x, 0, return_result=True)
    assert result.status is LimitStatus.DOES_NOT_EXIST
    assert {item.value for item in result.evidence} == {
        DirectionalInfinity(sp.I),
        DirectionalInfinity(-sp.I),
    }


def test_rounded_root_pole_keeps_imaginary_direction():
    result = limit(sp.floor(1 / sp.sqrt(x)), x, 0, return_result=True)
    assert result.status is LimitStatus.DOES_NOT_EXIST
    assert {item.value for item in result.evidence} == {
        sp.oo,
        DirectionalInfinity(-sp.I),
    }


def test_complex_exponential_simple_pole():
    a = sp.Symbol("a")
    result = one_sided_limit(
        sp.exp(x - a) / (x - 3), x, 3, direction="+", return_result=True
    )
    assert result.value == DirectionalInfinity(sp.exp(-sp.I * sp.im(a)))


def test_sinc_cancellation_preserves_radial_pole():
    expr = (y - 1) * sp.cos(2 * x * y - 1) / (2 * x**2 * y * sp.sin(sp.pi * y))
    assert limit(expr, (x, y), (0, 1)) is -sp.oo


def test_log_pole_survives_finite_complex_branch():
    assert limit(sp.log(y) - sp.log(x), (x, y), (-1, 0)) is -sp.oo


def test_coercive_rotated_quadratic_denominator():
    expr = sp.log(sp.exp(y**2 + 2) * sp.sin(x) ** 2) / (x**2 + (x + y) ** 2)
    assert limit(expr, (x, y), (0, 0)) is -sp.oo


def test_vanishing_factor_preserves_norm_bound():
    r = sp.sqrt(x * x + y * y)
    expr = y * (sp.sin(sp.Abs(x - y * y + 1)) / (sp.sqrt(x + 1) - y) - sp.sin(1)) / r
    assert limit(expr, (x, y), (0, 0)) is sp.S.Zero


def test_fractional_part_small_positive_denominator():
    expr = x * y**2 / sp.frac(x * x + y**4)
    result = limit(expr, (x, y), (0, 0), return_result=True)
    assert result.status is LimitStatus.DOES_NOT_EXIST
    assert {item.value for item in result.evidence if item.value in (0, sp.S.Half)} == {
        0,
        sp.S.Half,
    }


def test_logarithmic_narrow_paths_remain_in_domain():
    arg = x - 2 * y
    result = limit(
        3 * x * sp.sin(x) + y * y * sp.log(arg),
        (x, y),
        (0, 0),
        domain=arg > 0,
        return_result=True,
    )
    assert result.status is LimitStatus.DOES_NOT_EXIST
    assert {item.value for item in result.evidence} == {0, -1}


def test_principal_root_polynomial_pole():
    result = limit(sp.sqrt(x - 2) / (x * x - 4), x, 2, return_result=True)
    assert result.status is LimitStatus.DOES_NOT_EXIST
    assert {item.value for item in result.evidence} == {
        sp.oo,
        DirectionalInfinity(-sp.I),
    }


def test_lambert_shift_on_negative_argument_cut():
    result = limit(sp.LambertW(sp.exp(-1 / x) / x) + 1 / x, x, 0, return_result=True)
    assert result.status is LimitStatus.DOES_NOT_EXIST
    assert {item.value for item in result.evidence} == {sp.oo, sp.I * sp.pi}


def test_scalar_limit_accepts_coordinate_mapping():
    assert limit(x, x, {x: 2}) == 2


def test_limit_rejects_self_dependent_target():
    with pytest.raises(ValueError, match="independent"):
        limit(x**2, x, x / 3)


def test_infinite_variance_center_remains_unresolved():
    from sympy.stats import Pareto

    from asymptotic.statistical_transforms import variance

    law = Pareto("P", 1, sp.S.Half)
    result = variance(law, parameter=n)
    assert result.status == "UNKNOWN" and result.expression is sp.nan


def test_derived_replay_requires_an_error_certificate():
    from types import SimpleNamespace

    from asymptotic.certification import replay_certification

    source = SimpleNamespace(status="EXACT")
    result = SimpleNamespace(status="CERTIFIED", sources=(source,))
    assert replay_certification(result) is False
    result.remainder = Remainder.exact_zero(x, 0)
    assert replay_certification(result) is True


def test_integration_specializes_undefined_parameter_fiber():
    from asymptotic._symbolic_policy import bounded_definite_integral

    a = sp.Symbol("a", real=True)
    assert bounded_definite_integral(x / a, x, 0, 1, assumptions=sp.Eq(a, 0)) is None
    assert bounded_definite_integral(
        x / a, x, 0, 1, assumptions=sp.Eq(a, 2)
    ) == sp.Rational(1, 4)


def test_undefined_order_scale_cannot_certify():
    with pytest.raises(ValueError, match="defined nonzero"):
        Remainder.big_o(sp.oo, x, 0)


def test_nested_rational_limit_uses_punctured_outer_germ():
    rational = (2 * x - y) / (x * x + y * y)
    inner = sp.Limit(rational, x, 0, dir="+")
    assert one_sided_limit(inner, y, 0, direction="+") is -sp.oo


def test_order_term_with_vanishing_scale_has_zero_limit():
    result = limit(sp.Order(x**2, (x, 0)), x, 0, return_result=True)
    assert result.status is LimitStatus.PROVED and result.value is sp.S.Zero


def test_theta_nome_left_endpoint():
    from asymptotic.reference_normalization import scalar_reference_namespace

    expr = sp.sympify(
        "EllipticTheta(3, 0, x)", locals={**scalar_reference_namespace(), "x": x}
    )
    assert analytic_limit(expr, x, 1, direction="-") is sp.oo


def test_log_ratio_retains_negative_real_ray():
    a = sp.Symbol("a", real=True, nonzero=True)
    assert limit(sp.log(sp.sin(a * x)) / sp.log(sp.sin(x)), x, 0) == 1


def test_sign_cancels_only_on_cosecant_domain():
    phase = x * x * y
    expr = phase * sp.csc(phase) * (3 + sp.sign(y) - sp.sign(phase))
    assert limit(expr, (x, y), (0, 0)) == 3


def test_isolated_reassignment_does_not_change_symbolic_germ():
    a = sp.Symbol("a", real=True, nonzero=True)
    value = sp.Piecewise((2, sp.Eq(x, 1)), (3, sp.Eq(x, 3)), (x**-2, True))
    assert limit(value, x, a) == a**-2


def test_positive_tangent_pole_over_principal_log():
    result = limit(sp.tan(x) / sp.log(sp.cos(x)), x, sp.pi / 2, return_result=True)
    assert result.status is LimitStatus.DOES_NOT_EXIST
    assert {item.value for item in result.evidence} == {-sp.oo, sp.oo}


def test_dirac_comb_on_punctured_and_constant_charts():
    from asymptotic.special_functions import DiracComb

    assert one_sided_limit(DiracComb(x), x, 1, direction="+") is sp.S.Zero
    constant = limit(DiracComb(1), x, 0, return_result=True)
    assert constant.status is LimitStatus.UNKNOWN


def test_punctured_real_line_has_two_components():
    from asymptotic.domain_cluster_geometry import local_domain_components

    geometry = local_domain_components(sp.true, (x,), (0,))
    assert geometry.certified
    assert {component.condition for component in geometry.components} == {x < 0, x > 0}


def test_complex_radical_cancelled_finite_elliptic_terms():
    from asymptotic.reference_normalization import scalar_reference_namespace

    k = sp.elliptic_k(-1)
    e = sp.elliptic_e(-1)
    rows = json.loads(
        (
            Path(__file__).parent / "data/univariate_limit_reference_cases.json"
        ).read_text()
    )
    expression = sp.sympify(
        rows[199]["expression"], locals=scalar_reference_namespace()
    )
    w = next(iter(expression.free_symbols))
    result = limit(expression, w, 0, return_result=True)
    assert result.status is LimitStatus.DOES_NOT_EXIST
    real = 16 * k / 3 - 4 * e
    imag = 4 * e - 8 * k / 3
    assert {item.value for item in result.evidence} == {
        real + sp.I * imag,
        -real + sp.I * imag,
    }
