"""Exact counterexamples for limit and asymptotic certificate contracts."""

from dataclasses import replace

import pytest
import sympy as sp
from funcprops import ParametricContour
from sympy.stats import Binomial, Cauchy, Exponential, Geometric, Poisson

import asymptotic as asym
from asymptotic._symbolic_policy import bounded_limit
from asymptotic.complex_limits import meromorphic_valuation
from asymptotic.limit_models import LimitStatus
from asymptotic.local_expansion import local_series
from asymptotic.mellin import mellin
from asymptotic.puiseux import puiseux_series
from asymptotic.remainder import Remainder
from asymptotic.reversion import inverse
from asymptotic.statistical_transforms import (
    cgf,
    cumulant,
    log_probability,
    mgf,
    rate_function,
)

x, y, t, alpha = sp.symbols("x y t alpha", real=True)
generic = sp.Symbol("generic")
nonreal = sp.Symbol("nonreal", imaginary=True)
positive = sp.Symbol("positive", positive=True)
n = sp.Symbol("n", integer=True)
at_zero = {"return_result": True}


def test_empty_nonreal_approach():
    assert asym.limit(1, nonreal, 0, **at_zero).status is LimitStatus.UNKNOWN


@pytest.mark.parametrize(
    "coordinate,target,assumptions",
    [
        (n, sp.S.Half, sp.true),
        (n, 1, sp.Q.even(n)),
        (sp.Symbol("k", positive=True, integer=True), 0, sp.true),
    ],
    ids=["noninteger-fiber", "wrong-parity-fiber", "wrong-sign-fiber"],
)
def test_empty_joint_lattice(coordinate, target, assumptions):
    result = asym.limit(
        1, (x, coordinate), (0, target), assumptions=assumptions, **at_zero
    )
    assert result.status is LimitStatus.UNKNOWN


def test_joint_lattice_pinning():
    assert asym.limit(sp.floor(n) + x, (x, n), (0, 2)) == 2


def test_lattice_has_no_finite_accumulation():
    assert (
        asym.limit(1, x, 0, assumptions=sp.Q.even(x), **at_zero).status
        is LimitStatus.UNKNOWN
    )


def test_explicit_side_applies_to_witnesses():
    assert asym.limit(sp.sign(x), x, 0, assumptions=x < 0) == -1


def test_bounded_domain_excludes_tail():
    assert (
        asym.limit(1, x, sp.oo, assumptions=x < 1, **at_zero).status
        is LimitStatus.UNKNOWN
    )


def test_reciprocal_domain_chart():
    assert asym.limit(x / (x + 1), x, sp.oo, assumptions=x > 10) == 1


def test_incompatible_fixed_parameter():
    equality = sp.Eq(positive, -1, evaluate=False)
    assert (
        asym.limit(1 / (positive + x), x, 0, assumptions=equality, **at_zero).status
        is LimitStatus.UNKNOWN
    )
    assert local_series(positive + x, x, assumptions=equality) is None


@pytest.mark.parametrize(
    "expression",
    [alpha**x, x / sp.sin(alpha + x), sp.Pow(0, -1, evaluate=False)],
    ids=["zero-power-base", "periodic-pole", "literal-pole"],
)
def test_uncertified_limit_fibers(expression):
    assert asym.limit(expression, x, 0, **at_zero).status is LimitStatus.UNKNOWN


def test_bounded_limit_respects_symbol_type():
    assert bounded_limit(sp.S.One, nonreal, sp.S.Zero) is None


def test_finite_discrete_limit():
    assert asym.discrete_limit(8, x, 0, return_result=True).certified is False


def test_discrete_limit_accepts_stratified_result():
    result = asym.discrete_limit(sp.exp(alpha * x), x, return_result=True)
    assert not result.certified and result.value is None


def test_discrete_parity_chart():
    result = asym.discrete_limit(
        (-1) ** n, n, assumptions=sp.Q.even(n), return_result=True
    )
    assert result.certified and result.value == 1


def test_symbolic_real_ray_target():
    assert (
        asym.one_sided_limit(
            x, x, generic, direction="+", assumptions=sp.Q.real(generic)
        )
        == generic
    )


def test_discontinuous_contour_endpoint():
    body = sp.Piecewise((0, sp.Eq(t, 1)), (2, True))
    with pytest.raises(ValueError, match="terminal germ"):
        asym.path_limit(x, x, 0, path=ParametricContour(body, (t, 0, 1)), **at_zero)


def test_contour_respects_real_coordinate():
    with pytest.raises(ValueError, match="variable domain"):
        asym.path_limit(x, x, 0, path=ParametricContour(sp.I * t, (t, 1, 0)), **at_zero)


@pytest.mark.parametrize("function", [sp.asinh, sp.atan], ids=["asinh", "atan"])
def test_vertical_principal_cut(function):
    result = asym.limit(function(x + 2 * sp.I), x, 0, **at_zero)
    assert result.status is LimitStatus.DOES_NOT_EXIST


def test_fractional_part_integer_contact():
    assert asym.limit(sp.frac(-(x**2)), x, 0) == 1
    assert asym.limit((1 - sp.frac(-(x**2))) / x**2, x, 0) == 1


def test_meromorphy_checked_at_target():
    z = sp.Symbol("z")
    assert meromorphic_valuation(sp.log(1 - 2 * z), z, 1) is None
    assert meromorphic_valuation(sp.log(3 - 2 * z), z, 1) == (1, -2)


def test_mellin_piecewise_support():
    result = mellin(sp.Piecewise((x**2, x < 1), (0, True)), x, t)
    assert result.certified and result.expression == x**2


def test_mellin_right_closure_sign():
    result = mellin(sp.Heaviside(x - 1) / x**2, x, t, toward_zero=False)
    assert result.certified and result.expression == x**-2


def test_mellin_opposite_half_plane():
    result = mellin(sp.Heaviside(x - 1) / x**2, x, t, toward_zero=True)
    assert result.certified and result.expression == 0 and not result.poles


def test_mellin_dominant_pole_first():
    result = mellin(
        (x**-2 + x**-4) * sp.Heaviside(x - 1), x, t, toward_zero=False, max_poles=1
    )
    assert result.certified and result.expression == x**-2 and result.poles == (2,)


def test_inconsistent_boolean_system():
    result = asym.solve(sp.false, y, parameter=x, return_result=True)
    assert result.status == "EXACT" and not result.branches


def test_unequal_solution_filter():
    result = asym.solve(
        [sp.Eq(y**2, 1), sp.Ne(y, 1)], y, parameter=x, return_result=True
    )
    assert tuple(branch.as_dict() for branch in result.branches) == ({y: -1},)


def test_solver_parameter_specialization():
    result = asym.solve(
        y - alpha, y, parameter=x, assumptions=sp.Eq(alpha, 2), return_result=True
    )
    assert tuple(branch.as_dict() for branch in result.branches) == ({y: 2},)


def test_solver_vanishing_content():
    equation = alpha * (y - 1)
    result = asym.solve(
        equation, y, parameter=x, assumptions=sp.Eq(alpha, 0), return_result=True
    )
    assert result.status == "UNKNOWN" and not result.branches
    generic_result = asym.solve(equation, y, parameter=x, return_result=True)
    assert generic_result.status != "EXACT" or generic_result.branches[0].conditions


def test_harmonic_recurrence_family():
    f = sp.Function("f")
    result = asym.rsolve(
        f(n + 1) - f(n) - 1 / (n + 1), f(n), n, method="exact", return_result=True
    )
    constants = result.expression.free_symbols - {n}
    assert len(constants) == 1
    assert result.expression.diff(constants.pop()) == 1


def test_native_recurrence_must_solve_forcing():
    f = sp.Function("f")
    with pytest.raises(NotImplementedError, match="native discrete asymptotic lifting"):
        asym.rsolve(
            f(n + 1) - 2 * f(n) - sp.sin(n),
            f(n),
            n,
            method="native",
            return_result=True,
        )


def test_callable_composition_argument():
    inner = asym.multiseries(1 / x, x, return_result=True)
    assert asym.compose(lambda arg: 1 + arg, inner, argument=y) == 1 + 1 / x


def test_inverse_specializes_assumptions():
    result = inverse(alpha * x, x, y, point=0, assumptions=sp.Eq(alpha, 2), terms=2)
    assert result.truncate() == y / 2


def test_inverse_source_branch():
    assert inverse(x**2, x, y, terms=2).truncate() == sp.sqrt(y)
    assert inverse(x**2, x, y, point=-sp.oo, terms=2).truncate() == -sp.sqrt(y)


def test_inverse_negative_output_branch():
    assert inverse(-(x**2), x, y, terms=2).truncate().subs(y, -9) == 3


def test_inverse_zero_output_branch():
    branch = inverse(-1 / x**2, x, y, terms=2)
    assert branch.truncate().subs(y, -sp.Rational(1, 9)) == 3


def test_inverse_finite_target_displacement():
    result = inverse(x**2 + 1, x, y, point=2, terms=2)
    assert result.truncate().subs(y, 5) == 2
    assert result.truncate().diff(y).subs(y, 5) == sp.Rational(1, 4)


def test_inverse_nonzero_output_at_origin():
    assert inverse(1 + x, x, y, point=0, terms=2).truncate() == y - 1


def test_puiseux_derivative_shifted_center():
    result = puiseux_series(sp.sqrt(x - 1), x, point=1)
    assert result.differentiate().truncate() == 1 / (2 * sp.sqrt(x - 1))


def test_puiseux_tail_order():
    assert puiseux_series(x + 1 + 1 / x, x, point=sp.oo).truncate(1) == x


def test_exact_left_remainder():
    remainder = replace(Remainder.exact_zero(x, 0), direction="-")
    assert remainder.compose_analytic(sp.exp, x).direction == "-"
    assert remainder.differentiate().direction == "-"


def test_primitive_contradictory_assumptions():
    with pytest.raises(ValueError, match="assumptions"):
        asym.integrate(1 / x, x, assumptions=sp.false)


def test_regular_rational_primitive():
    result = asym.integrate(1 / (1 + x**2), x, point=0, terms=4, return_result=True)
    assert result.expression == x - x**3 / 3
    assert result.remainder.scale == x**5


def test_lambert_taylor_at_nonzero_center():
    expr = sp.LambertW(1 + x)
    w = sp.LambertW(1)
    local = local_series(expr, x, depth=3)
    ordered = asym.multiseries(expr, x, point=0, order=3, return_result=True)
    for prefix in (local.prefix, ordered.truncate()):
        assert prefix.subs(x, 0) == w
        assert sp.simplify(prefix.diff(x).subs(x, 0) - w / (1 + w)) == 0


def test_lambert_square_root_at_branch_point():
    expr = sp.LambertW(x - 1 / sp.E)
    expansion = local_series(expr, x, depth=2)
    assert expansion.prefix.subs(x, 0) == -1
    assert sp.expand(expansion.prefix).coeff(sp.sqrt(x)) == sp.sqrt(2 * sp.E)
    ordered = asym.multiseries(expr, x, point=0, order=2, return_result=True)
    assert not ordered.complete or ordered.truncate().has(sp.sqrt(x))


def test_singular_conditional_expectation():
    rv = Exponential("E", 2)
    result = asym.expectation(1 / rv, parameter=n, condition=rv < 1, return_result=True)
    assert result.status == "EXACT" and result.expression is sp.oo


def test_cauchy_even_moment():
    result = asym.expectation(Cauchy("C", 0, 1) ** 2, parameter=n, return_result=True)
    assert result.status == "EXACT" and result.expression is sp.oo


def test_deterministic_expectation_route():
    result = asym.expectation(4, parameter=n, method="density", return_result=True)
    assert result.status == "EXACT" and result.expression == 4


def test_geometric_mgf_at_divergence():
    result = mgf(Geometric("G", sp.S.Half), transform_variable=sp.log(2), parameter=n)
    assert result.status == "EXACT" and result.expression is sp.oo


def test_poisson_cgf_at_real_argument():
    result = cgf(Poisson("P", 2), transform_variable=t, parameter=n)
    assert result.status == "EXACT"
    assert sp.expand(result.expression - 2 * (sp.exp(t) - 1)) == 0


def test_cgf_with_zero_complex_transform():
    result = cgf(
        Binomial("B", 1, sp.S.Half), transform_variable=sp.I * sp.pi, parameter=n
    )
    assert result.status == "UNKNOWN"


def test_cauchy_cumulant_requires_open_neighborhood():
    result = cumulant(Cauchy("C", 0, 1), parameter=n, order=2)
    assert result.status == "UNKNOWN" and result.expression != 0


def test_log_zero_with_inexact_threshold():
    result = log_probability(Exponential("E", 2) < sp.Float(-1), parameter=n)
    assert result.status == "EXACT" and result.expression is -sp.oo


def test_large_deviation_speed_must_diverge():
    result = log_probability(Exponential("E", 2) > n, parameter=n)
    with pytest.raises(ValueError, match="tend to positive infinity"):
        rate_function(result, parameter=n, speed=1)
