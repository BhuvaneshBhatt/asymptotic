"""Adversarial checks of claims made by statistical expansions."""

from dataclasses import replace

import pytest
import sympy as sp
from sympy.stats import Exponential, FiniteRV, Normal, Poisson, Uniform

from asymptotic import expectation, probability
from asymptotic._statistical_remainders import ratio_error_bound, sum_error
from asymptotic.context import AsymptoticContext
from asymptotic.multivariate_laplace import (
    laplace_ratio_asymptotic,
    local_gaussian_form,
    log_laplace_asymptotic,
    multivariate_laplace_integral,
    stationary_point_geometry,
)
from asymptotic.probability import laplace_asymptotic_integral
from asymptotic.remainder import FiniteErrorBound, Remainder, RemainderKind
from asymptotic.statistical_transforms import (
    cdf,
    cgf,
    cumulant,
    cumulative_hazard,
    hazard,
    local_limit,
    log_probability,
    rate_function,
    survival,
)

h, x = sp.symbols("h x", real=True)
n = sp.Symbol("n", positive=True)
z = Normal("Z", 0, 1)


def test_log_bound_retains_finite_assumptions():
    result = log_probability(
        (z > h) & (z < 2 * h),
        parameter=h,
        point=0,
        assumptions=h < sp.Rational(1, 8),
        terms=2,
    )
    with pytest.raises(ValueError, match="domain"):
        result.error_bound.at(sp.Rational(1, 4))


def test_finite_log_can_shorten_left_prefix():
    result = log_probability(
        (z > -h) & (z < -2 * h), parameter=h, point=0, direction="-", terms=3
    )
    prefix = result.truncation(1)
    assert prefix.terms_kept < prefix.total_known_terms
    assert prefix.remainder.direction == "-"
    value = -sp.Rational(1, 8)
    exact = sp.log((sp.erf(-sp.sqrt(2) * h) - sp.erf(-h / sp.sqrt(2))) / 2)
    assert abs(
        (exact - prefix.prefix).subs(h, value).evalf(45)
    ) <= prefix.error_bound.at(value)


def test_remainder_replay_rejects_other_side():
    error = replace(Remainder.big_o(h, h, 0, exact_expression=h**2), direction="-")
    with pytest.raises(ValueError, match="direction"):
        error.check(context=AsymptoticContext(h, 0, direction="+"))


def test_remainder_pullback_checks_side():
    error = replace(Remainder.big_o(x, x, 0), direction="-")
    assert error.substitute(h, h, 0).kind is RemainderKind.UNKNOWN
    assert error.substitute(-h, h, 0).scale == -h


def test_remainder_pullback_records_target_side():
    error = Remainder.big_o(1 / n, n, sp.oo)
    result = error.substitute(
        -1 / h, h, 0, context=AsymptoticContext(h, 0, direction="-")
    )
    assert result.scale == -h
    assert result.direction == "-"


def test_differentiation_replays_left_germ():
    error = replace(
        Remainder.big_o(h**2, h, 0, exact_expression=sp.exp(1 / h)), direction="-"
    )
    derived = error.differentiate()
    assert derived.direction == "-"
    assert derived.check() is True


def test_analytic_composition_at_zero_derivative():
    error = Remainder.big_o(1 / n, n, sp.oo, exact_expression=1 / n)
    squared = error.compose_analytic(lambda value: value**2, 0)
    assert squared.exact_expression == n**-2
    assert not squared.is_exact


def test_finite_bound_checks_lattice_parity():
    even = sp.Symbol("even", even=True)
    bound = FiniteErrorBound(even, sp.oo, 1 / even, 2, 1)
    assert bound.at(4) == sp.S.Half
    with pytest.raises(ValueError):
        bound.at(3)


def test_finite_bound_checks_assumed_auxiliary_sign():
    scale = sp.Symbol("scale", positive=True)
    bound = FiniteErrorBound(n, sp.oo, 1 / n, scale, 1)
    with pytest.raises(ValueError):
        bound.at(2, substitutions={scale: -3})


def test_finite_bound_rejects_nonfinite_envelope():
    bound = FiniteErrorBound(n, sp.oo, 1 / (n - 2), 1, 1)
    with pytest.raises(ValueError):
        bound.at(2)


def test_finite_bound_rejects_negative_constant():
    bound = FiniteErrorBound(n, sp.oo, 1 / n, -1, 1)
    with pytest.raises(ValueError):
        bound.at(2)


def test_finite_limit_rejects_lattice_disjunction():
    with pytest.raises(ValueError, match="lattice"):
        probability(
            z > h,
            parameter=h,
            point=0,
            assumptions=sp.Q.odd(h) | sp.Q.even(h),
            return_result=True,
        )


def test_infinite_limit_rejects_bounded_assumptions():
    with pytest.raises(ValueError, match="exclude"):
        probability(z > h, parameter=h, assumptions=h < 3, return_result=True)


def test_chart_keeps_random_variable_name():
    rv = Normal(h, h, 1)
    result = probability(rv <= h, parameter=h, point=0, return_result=True)
    assert result.expression == sp.S.Half


@pytest.mark.parametrize("event, value", [(sp.true, 1), (sp.false, 0)])
def test_deterministic_conditional_event(event, value):
    result = probability(event, parameter=n, condition=sp.true, return_result=True)
    assert (result.status, result.expression) == ("EXACT", value)


def test_conditional_constant_on_proved_deterministic_event():
    result = expectation(
        3, parameter=h, condition=h > 0, assumptions=h > 1, return_result=True
    )
    assert (result.status, result.expression) == ("EXACT", 3)


def test_deterministic_probability_uses_assumptions():
    result = probability(h > 0, parameter=h, assumptions=h > 0, return_result=True)
    assert (result.status, result.expression) == ("EXACT", 1)


def test_joint_gaussian_threshold_can_move():
    other = Normal("W", 1, 2)
    result = probability(z + other <= n, parameter=n, return_result=True)
    assert result.status == "EXACT"
    assert sp.simplify(result.expression - sp.erfc((1 - n) / sp.sqrt(10)) / 2) == 0


def test_joint_gaussian_atom_is_empty():
    other = Normal("W", 1, 2)
    result = probability(sp.Eq(z + other, n), parameter=n, return_result=True)
    assert (result.status, result.expression) == ("EXACT", 0)


def test_exact_expectation_keeps_fixed_symbolic_parameter():
    mean = sp.Symbol("mean", real=True)
    result = expectation(
        Normal("X", mean, 1), parameter=n, method="exact", return_result=True
    )
    assert (result.status, result.expression) == ("EXACT", mean)


def test_pmf_observable_respects_noninteger_support():
    rv = FiniteRV("F", {sp.S.Half: sp.S.Half, sp.S.One: sp.S.Half})
    result = expectation(sp.floor(rv), parameter=n, method="pmf", return_result=True)
    assert (result.status, result.expression) == ("EXACT", sp.S.Half)


def test_discrete_hazard_includes_current_atom():
    rv = FiniteRV("F", {sp.S.Half: sp.S.Half, sp.S.One: sp.S.Half})
    result = hazard(rv, sp.S.Half, parameter=n)
    assert (result.status, result.expression) == ("EXACT", sp.S.Half)


def test_local_mass_outside_support_is_zero():
    result = local_limit(Poisson("K", n), -1, parameter=n)
    assert (result.status, result.expression) == ("EXACT", 0)


def test_local_density_outside_support_is_zero():
    result = local_limit(Exponential("T", 2), -1, parameter=n)
    assert (result.status, result.expression) == ("EXACT", 0)


def test_exact_hazard_keeps_exact_local_density():
    result = hazard(Normal("X", 0, sp.sqrt(n)), n, parameter=n, method="exact")
    expected = sp.sqrt(2 / (sp.pi * n)) * sp.exp(-n / 2) / sp.erfc(sp.sqrt(n / 2))
    assert result.status == "EXACT"
    assert sp.simplify(result.expression - expected) == 0


@pytest.mark.parametrize(
    "query,expected",
    [(cdf, 1 + h), (survival, -h), (cumulative_hazard, -sp.log(-h)), (hazard, -1 / h)],
)
def test_directed_tail_transforms(query, expected):
    rv = Uniform("U", 0, 1)
    result = query(rv, 1 + h, parameter=h, point=0, direction="-", method="exact")
    assert result.direction == "-"
    value = -sp.Rational(1, 3)
    assert sp.simplify((result.expression - expected).subs(h, value)) == 0


def test_rate_respects_requested_speed():
    result = log_probability(Exponential("X", 2) > n, parameter=n)
    rate = rate_function(result, parameter=n, speed=4 * n)
    assert rate.expression == sp.S.Half


def test_rate_of_impossible_event():
    result = log_probability(z < -sp.oo, parameter=n)
    rate = rate_function(result, parameter=n)
    assert (rate.status, rate.expression) == ("EXACT", sp.oo)


def test_rate_checks_error_relative_to_speed():
    probability_result = probability(z > sp.sqrt(n), parameter=n, return_result=True)
    rate = rate_function(probability_result, parameter=n)
    assert rate.expression == sp.S.Half and rate.certified


def test_cgf_preserves_exact_log():
    rv = Normal("X", 0, sp.sqrt(1 / n + n**-5))
    t = sp.Symbol("t", real=True)
    result = cgf(rv, transform_variable=t, parameter=n, terms=2)
    assert result.status == "EXACT"
    assert sp.expand(result.expression - t**2 * (1 / n + n**-5) / 2) == 0


def test_cumulant_does_not_differentiate_law_parameter():
    with pytest.raises(ValueError, match="fresh"):
        cumulant(Normal("X", n, 1), order=2, parameter=n, transform_variable=n)


def test_ratio_bounds_intersect_negative_infinity_domains():
    bottom = FiniteErrorBound(h, -sp.oo, h**-2, 1, -2)
    top = FiniteErrorBound(h, -sp.oo, h**-2, 1, -4)
    result = ratio_error_bound(1, 1, top, bottom)
    assert result.cutoff == -4
    with pytest.raises(ValueError):
        result.at(-3)


def test_sum_of_two_little_o_errors_stays_little_o():
    result = sum_error(
        Remainder.little_o(1 / n, n, sp.oo), Remainder.little_o(n**-2, n, sp.oo)
    )
    assert result.kind is RemainderKind.LITTLE_O


def test_log_laplace_exposes_exact_bound_and_prefix():
    result = log_laplace_asymptotic(1, x**2, (x,), n)
    assert result.error_bound.at(2) == 0
    assert result.truncation().remainder.is_exact


def test_laplace_rejects_parameter_as_coordinate():
    with pytest.raises(ValueError, match="integration variable"):
        multivariate_laplace_integral(1, n**2, (n,), n)


def test_scalar_laplace_rejects_parameter_as_coordinate():
    with pytest.raises(ValueError, match="integration variable"):
        laplace_asymptotic_integral(sp.exp(-(n**3)), n, (-sp.oo, sp.oo), parameter=n)


def test_laplace_rejects_negative_parameter_ray():
    with pytest.raises(ValueError, match="positive"):
        multivariate_laplace_integral(1, x**2, (x,), sp.Symbol("a", negative=True))


def test_laplace_declines_moving_phase():
    result = multivariate_laplace_integral(1, (1 + n) * x**2 + x**4, (x,), n)
    assert result.status == "UNKNOWN"


def test_laplace_declines_boundary_on_saddle_scale():
    result = multivariate_laplace_integral(
        1, x**2, (x,), n, domain=sp.Interval(0, 1 / sp.sqrt(n))
    )
    assert result.status == "UNKNOWN"


def test_laplace_uses_open_endpoint():
    result = multivariate_laplace_integral(
        1, x, (x,), n, domain=sp.Interval.open(0, sp.oo)
    )
    assert result.certified and result.expression == 1 / n


def test_laplace_counts_each_supplied_saddle_once():
    result = multivariate_laplace_integral(
        1, x**2, (x,), n, stationary_points=((0,), (0,))
    )
    assert result.points == ((0,),)
    assert result.expression == sp.sqrt(sp.pi / n)


def test_laplace_finds_omitted_competing_saddle():
    result = multivariate_laplace_integral(
        1, (x**2 - 1) ** 2, (x,), n, stationary_points=((1,),), terms=1
    )
    assert result.points == ((-1,), (1,))
    assert result.expression == sp.sqrt(sp.pi / n)


def test_laplace_rejects_nonstationary_interior_point():
    y = sp.Symbol("y", real=True)
    phase = (x**2 + y**2) * (1 + x**2 * y**2)
    (geometry,) = stationary_point_geometry(phase, (x, y), stationary_points=((1, 0),))
    assert not geometry.nondegenerate_minimum
    result = multivariate_laplace_integral(
        1, phase, (x, y), n, stationary_points=((1, 0),)
    )
    assert result.status == "UNKNOWN"


def test_laplace_cannot_skip_dominant_degenerate_point():
    phase = x**4 * (x - 1) ** 2
    result = multivariate_laplace_integral(1, phase, (x,), n, terms=1)
    assert result.status == "UNKNOWN"


def test_boundary_laplace_retains_requested_terms():
    result = multivariate_laplace_integral(
        1 + x, x, (x,), n, domain=sp.Interval(0, sp.oo), terms=1
    )
    assert result.expression == 1 / n
    assert result.remainder.scale == n**-2


def test_local_gaussian_rejects_boundary_saddle():
    with pytest.raises(ValueError, match="interior"):
        local_gaussian_form(1, (1 + x) ** 2, (x,), n, domain=sp.Interval(0, sp.oo))


def test_local_gaussian_rejects_zero_mass():
    with pytest.raises(ValueError, match="positive"):
        local_gaussian_form(x, x**2, (x,), n)


def test_exact_laplace_ratio_can_shorten_with_bound():
    ratio = laplace_ratio_asymptotic(1 + x**2, 1, x**2, (x,), n)
    prefix = ratio.truncation(0)
    assert prefix.reconstruct() == ratio.expression
    assert prefix.error_bound.at(2) == sp.Rational(1, 4)


def test_poisson_window_finite_bound_uses_shifted_support_cutoff():
    integer = sp.Symbol("m", positive=True, integer=True)
    k = Poisson("K", integer)
    result = probability(
        (k >= integer - 3) & (k < integer - 1),
        parameter=integer,
        method="series",
        terms=2,
        return_result=True,
    )
    assert result.error_bound.cutoff == 3
    with pytest.raises(ValueError):
        result.error_bound.at(2)
    exact = sp.exp(-3) * (1 + 3)
    assert abs(
        (exact - result.expression.subs(integer, 3)).evalf(45)
    ) <= result.error_bound.at(3)


def test_finite_quantile_reads_atom_masses():
    from asymptotic.statistical_transforms import quantile

    rv = FiniteRV("F", {1: sp.Rational(2, 3), 3: sp.Rational(1, 3)})
    assert quantile(rv, sp.Rational(3, 4), parameter=n).expression == 3
    assert quantile(rv, sp.Rational(2, 3), parameter=n).expression == 1


def test_finite_entropy_weights_every_atom():
    from asymptotic.statistical_transforms import entropy

    rv = FiniteRV("F", {1: sp.Rational(3, 4), 2: sp.Rational(1, 4)})
    result = entropy(rv, parameter=n)
    assert result.status == "EXACT"
    assert sp.simplify(result.expression - (sp.log(4) - 3 * sp.log(3) / 4)) == 0


def test_zero_reference_mass_does_not_force_infinite_kl():
    from asymptotic.statistical_transforms import kl_divergence

    reference = FiniteRV("P", {0: 1, 1: 0})
    target = FiniteRV("Q", {0: 1})
    assert kl_divergence(reference, target, parameter=n).expression == 0


def test_kl_of_disjoint_measure_types():
    from asymptotic.statistical_transforms import kl_divergence

    reference = FiniteRV("F", {0: 1})
    assert kl_divergence(reference, z, parameter=n).expression is sp.oo


def test_degenerate_binomial_kl_has_exact_zero_mass_convention():
    from sympy.stats import Binomial

    from asymptotic.statistical_transforms import kl_divergence

    count = sp.Symbol("m", integer=True, positive=True)
    reference = Binomial("P", count, 0)
    target = Binomial("Q", count, sp.S.Half)
    result = kl_divergence(reference, target, parameter=count)
    assert result.expression == count * sp.log(2)


def test_cubic_saddle_separation_is_exact():
    from asymptotic.saddle_geometry import analyze_saddle_geometry

    a = sp.Symbol("a", positive=True)
    result = analyze_saddle_geometry(x**3 / 3 - a * n ** (-sp.Rational(2, 3)) * x, x, n)
    assert result.hypotheses_verified
    assert result.separation_exponent == -sp.Rational(1, 3)


def test_sparse_exact_series_keeps_later_known_terms():
    exact = 1 + n**-5
    result = expectation(exact, parameter=n, terms=1, return_result=True)
    prefix = result.truncation()
    assert prefix.prefix == exact
    assert prefix.remainder.is_exact
