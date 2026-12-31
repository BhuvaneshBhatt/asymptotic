"""Exact oracles for difficult scalar and simultaneous limits.

The arguments are built from exact SymPy expressions. The explanations give
analytic identities, bounds, or attained paths independent of the solver.
"""

from dataclasses import dataclass

import sympy as sp

x, y, a, b, c = sp.symbols("x y a b c", real=True)
z = sp.Symbol("z")
n, k = sp.symbols("n k", integer=True, positive=True)
t = sp.Symbol("t", real=True)
r2 = x**2 + y**2


@dataclass(frozen=True)
class LimitChallenge:
    """A germ and its exact answer. A value of None denotes nonexistence."""

    name: str
    expression: sp.Basic
    variables: tuple
    target: tuple
    expected: object
    justification: str
    domain: sp.Basic = sp.true
    approach: str | None = None


def _univariate(
    name, expression, point, expected, justification, *, variable=x, approach=None
):
    return LimitChallenge(
        name,
        expression,
        (variable,),
        (point,),
        expected,
        justification,
        approach=approach,
    )


def _multivariate(
    name,
    expression,
    expected,
    justification,
    *,
    variables=(x, y),
    target=(0, 0),
    domain=sp.true,
):
    return LimitChallenge(
        name, expression, variables, target, expected, justification, domain
    )


UNIVARIATE = (
    _univariate(
        "sine_seventh_order",
        (sp.sin(x) - x + x**3 / 6 - x**5 / 120) / x**7,
        0,
        -sp.Rational(1, 5040),
        "Subtract the first three odd terms of the entire sine series.",
    ),
    _univariate(
        "log_sine_cubic",
        (sp.log(1 + sp.sin(x)) - x + x**2 / 2) / x**3,
        0,
        sp.Rational(1, 6),
        "The cubic coefficient is -1/6 from sine plus 1/3 from log(1+u).",
    ),
    _univariate(
        "radical_sine_cubic",
        (sp.sqrt(1 + sp.sin(x)) - 1 - x / 2 + x**2 / 8) / x**3,
        0,
        -sp.Rational(1, 48),
        "Compose the binomial series with sine. The cubic coefficient is 1/16 - 1/12.",
    ),
    _univariate(
        "log_tail_third_term",
        x**3 * (sp.log(1 + 1 / x) - 1 / x + 1 / (2 * x**2)),
        sp.oo,
        sp.Rational(1, 3),
        "In the positive reciprocal coordinate the first surviving term is cubic.",
    ),
    _univariate(
        "balanced_flat_scales",
        sp.exp(-1 / x**2) * sp.exp(1 / (x**2 + x**4)) * sp.sin(1 / x),
        0,
        None,
        "The combined exponent is -1/(1+x**2). The sine peaks give limits ±exp(-1).",
    ),
    _univariate(
        "dephased_trigonometric_identity",
        sp.sin(1 / x) ** 2 + sp.cos(1 / x + x**2) ** 2,
        0,
        1,
        "Replacing the shifted cosine square by the unshifted one costs at most |x|**2.",
    ),
    _univariate(
        "amplified_phase_shift",
        (sp.sin(1 / x + x**3) - sp.sin(1 / x)) / x**3,
        0,
        None,
        "The difference quotient equals cos(1/x)+O(x**3) uniformly. Its cosine peaks differ.",
    ),
    _univariate(
        "logarithms_on_opposite_cut_sides",
        sp.log(-2 + sp.I * x**3) - sp.log(-2 + sp.I * x**2),
        0,
        None,
        "The right side uses two upper boundaries. On the left the difference tends to -2*pi*i.",
    ),
    _univariate(
        "root_ratio_on_cut",
        sp.sqrt(-1 + sp.I * x) / sp.sqrt(-1 + sp.I * x**2),
        0,
        None,
        "The denominator tends to i on both sides. The numerator tends to ±i.",
    ),
    _univariate(
        "holomorphic_fourth_order_cancellation",
        ((sp.exp(z) - 1) ** 2 - z**2 - z**3) / z**4,
        0,
        sp.Rational(7, 12),
        "The entire exponential series gives the fourth coefficient 1/4 + 1/3.",
        variable=z,
        approach="complex",
    ),
    _univariate(
        "spherical_infinity_competing_rays",
        z**2 * sp.exp(-z),
        sp.zoo,
        None,
        "At z=j the expression tends to zero. At z=-j it diverges positively.",
        variable=z,
        approach="complex",
    ),
    _univariate(
        "principal_root_sign_across_half_planes",
        sp.sqrt(z**2) / z,
        0,
        None,
        "The positive and negative real rays give 1 and -1.",
        variable=z,
        approach="complex",
    ),
    _univariate(
        "gamma_ratio_second_correction",
        x**2 * (sp.gamma(x + sp.S.Half) / (sp.sqrt(x) * sp.gamma(x)) - 1 + 1 / (8 * x)),
        sp.oo,
        sp.Rational(1, 128),
        "Subtracting the Stirling logarithms gives -1/(8*x)+O(x**-3). Exponentiation gives the second coefficient.",
    ),
    _univariate(
        "bessel_k_second_correction",
        x**2
        * (sp.sqrt(2 * x / sp.pi) * sp.exp(x) * sp.besselk(0, x) - 1 + 1 / (8 * x)),
        sp.oo,
        sp.Rational(9, 128),
        "In the K0 integral set u=cosh(t)-1. The factor (1+u/2)**(-1/2) has second coefficient 3/32, multiplied by Gamma(5/2)/Gamma(1/2).",
    ),
    _univariate(
        "gaussian_tail_second_scale",
        x**2 * (sp.sqrt(sp.pi) * x * sp.exp(x**2) * sp.erfc(x) - 1),
        sp.oo,
        -sp.S.Half,
        "Two integrations by parts in the Gaussian tail give the correction -1/(2*x**2).",
    ),
    _univariate(
        "lambert_w_relative_perturbation",
        x * (sp.LambertW(x * sp.exp(x) * (1 + 1 / x)) - x),
        sp.oo,
        1,
        "The positive increment d solves d+log(1+d/x)=log(1+1/x), which squeezes x*d to 1.",
    ),
    _univariate(
        "dilogarithm_logarithmic_endpoint",
        (sp.polylog(2, 1 - x) - sp.pi**2 / 6) / (x * sp.log(x)),
        0,
        1,
        "Integrate d/dx Li2(1-x)=log(x)/(1-x) from zero. The leading integral is x*log(x).",
        approach="+",
    ),
    _univariate(
        "zeta_finite_part_derivative",
        (sp.zeta(1 + x) - 1 / x - sp.EulerGamma) / x,
        0,
        -sp.stieltjes(1),
        "The defining Laurent expansion has linear coefficient minus the first Stieltjes constant.",
        approach="+",
    ),
    _univariate(
        "shrinking_interval_oscillatory_integral",
        sp.Integral(t * sp.sin(t / x), (t, 0, x)) / x**2,
        0,
        sp.sin(1) - sp.cos(1),
        "Set t=x*u. The remaining integral is that of u*sin(u) on [0,1].",
        approach="+",
    ),
    _univariate(
        "laplace_integral_second_correction",
        x**2 * (x * sp.Integral(sp.exp(-x * t) / (1 + t**2), (t, 0, sp.oo)) - 1),
        sp.oo,
        -2,
        "Set u=x*t. The rescaled defect is -u**2*exp(-u)/(1+(u/x)**2); dominated convergence gives -2.",
    ),
    _univariate(
        "exponential_lattice_sum_boundary",
        sp.Sum(sp.exp(k / n), (k, 1, n)) - n * (sp.E - 1),
        sp.oo,
        (sp.E - 1) / 2,
        "The geometric sum is (e-1)/(1-exp(-1/n)). Its first endpoint correction is (e-1)/2.",
        variable=n,
    ),
    _univariate(
        "harmonic_difference_second_term",
        n**2 * (sp.harmonic(2 * n) - sp.harmonic(n) - sp.log(2) + 1 / (4 * n)),
        sp.oo,
        sp.Rational(1, 16),
        "In H_m=log(m)+gamma+1/(2*m)-1/(12*m**2)+O(m**-4), the second terms differ by 1/(16*n**2).",
        variable=n,
    ),
    _univariate(
        "shrinking_floor_jump",
        sp.floor(1 / x + x) - sp.floor(1 / x),
        0,
        None,
        "At x=1/j the difference is zero for j>1. At the small positive root of 1/x+x=j it is one.",
        approach="+",
    ),
    _univariate(
        "negative_tail_logarithmic_difference",
        (-x) ** 3 * (sp.log(1 + 1 / x**2) - sp.log(1 + 1 / (x**2 - x))),
        -sp.oo,
        1,
        "With t=-x the arguments differ by 1/(t**2*(t+1)). The derivative of log tends to one.",
    ),
    _univariate(
        "symbolic_sine_second_derivative",
        (sp.sin(a + x) - sp.sin(a) - x * sp.cos(a)) / x**2,
        0,
        -sp.sin(a) / 2,
        "The ordinary second Taylor coefficient is valid for every fixed real a, including sin(a)=0.",
    ),
)


MULTIVARIATE = (
    _multivariate(
        "quartic_balance_hidden_from_lines",
        x**4 * y / (x**8 + y**2),
        None,
        "Use y=0 and y=x**4 with nonzero x. The values are zero and 1/2.",
    ),
    _multivariate(
        "displaced_cusp_with_eighth_order_tube",
        x**8 * (y - x**3) / ((y - x**3) ** 2 + x**16),
        None,
        "On y=x**3 the value is zero. On y=x**3+x**8 it is 1/2.",
    ),
    _multivariate(
        "mixed_monomial_weighted_squeeze",
        x**9 * y**5 / (x**14 + y**10),
        0,
        "Use 2*|x**7*y**5| <= x**14+y**10, leaving the factor x**2/2.",
    ),
    _multivariate(
        "difference_of_anisotropic_radicals",
        (sp.sqrt(x**4 + y**6 + x**6 * y**2) - sp.sqrt(x**4 + y**6)) / r2,
        0,
        "The numerator is bounded by |x|**3*|y|. The quotient is at most r2.",
    ),
    _multivariate(
        "anisotropic_exponential_second_term",
        (sp.exp(x**2 + y**4) - 1 - x**2 - y**4) / (x**2 + y**4) ** 2,
        sp.S.Half,
        "The scalar argument is nonnegative and vanishes only at the origin. Its normalized exponential defect tends to 1/2.",
    ),
    _multivariate(
        "removable_product_seam",
        r2 * (sp.sin(x * y) - x * y) / (x * y) ** 3,
        0,
        "On xy!=0 the scalar sine defect divided by its cubic power is bounded. The radial factor tends to zero.",
    ),
    _multivariate(
        "exponentially_narrow_logarithmic_tube",
        y**4 * sp.log((x - y**2) ** 2),
        None,
        "Let y=t>0. The choices x=t**2+t and x=t**2+exp(-1/t**4) yield zero and -2.",
        domain=x > y**2,
    ),
    _multivariate(
        "flat_scale_cusp_balance",
        sp.exp(-(x**2) / y**4),
        None,
        "The curves x=0 and x=y**2 for y!=0 give 1 and exp(-1).",
    ),
    _multivariate(
        "algebraic_tube_forces_weighted_ratio",
        (x**2 - y**4) / (x**2 + y**4),
        0,
        "In the tube, |x/y**2-1|<=y**2. Hence x/y**2 tends uniformly to one.",
        domain=(y > 0) & ((x - y**2) ** 2 <= y**8),
    ),
    _multivariate(
        "one_sided_cusp_bounds_denominator",
        x**2 / (sp.Abs(y) + x**2),
        1,
        "For positive x, 0<=y/x**2<=x on the admitted cusp.",
        domain=(x > 0) & (y >= 0) & (y <= x**3),
    ),
    _multivariate(
        "sine_on_algebraic_curve",
        (y**3 + sp.sin(x**5)) / x**5,
        2,
        "On y**3=x**5 with x>0, the two contributions tend to 1 and 1.",
        domain=sp.Eq(y**3, x**5) & (x > 0),
    ),
    _multivariate(
        "radical_at_cone_edge",
        sp.sqrt(x**2 - y**2) / x,
        0,
        "The domain gives 0<=1-y/x<=x. Hence 1-(y/x)**2 tends uniformly to zero.",
        domain=(x > 0) & (y >= 0) & (y <= x) & ((x - y) ** 2 <= x**4),
    ),
    _multivariate(
        "three_way_weighted_balance",
        a**2 * b**3 * c**4 / (a**4 + b**6 + c**8) ** sp.Rational(3, 2),
        None,
        "On (a,b,c)=(t**6,t**4,t**3) the value is 1/(3*sqrt(3)); the a-axis gives zero.",
        variables=(a, b, c),
        target=(0, 0, 0),
    ),
    _multivariate(
        "three_dimensional_uniform_flattening",
        (a * b + b * c + c * a) / sp.sqrt(a**2 + b**2 + c**2),
        0,
        "The absolute numerator is bounded by a**2+b**2+c**2 using the pairwise product inequalities.",
        variables=(a, b, c),
        target=(0, 0, 0),
    ),
    _multivariate(
        "correlated_three_coordinate_domain",
        (a * b - c**2) / (a**2 + b**2 + c**4),
        0,
        "The equality reduces the numerator to a**4. The domain is attained by a=b=t and c=sqrt(t**2-t**4).",
        variables=(a, b, c),
        target=(0, 0, 0),
        domain=sp.Eq(a * b, c**2 + a**4),
    ),
    _multivariate(
        "mixed_endpoint_balanced_path",
        x * y**2 / (1 + x**2 * y**4),
        None,
        "As y tends to positive infinity, x=0 and x=y**-2 give zero and 1/2.",
        target=(0, sp.oo),
    ),
    _multivariate(
        "mixed_endpoint_uniform_bound",
        x**2 * y**2 / (1 + x**2 * y**4),
        0,
        "For y!=0 the quotient is between zero and 1/y**2, uniformly in x.",
        target=(0, -sp.oo),
    ),
    _multivariate(
        "joint_exponential_tails_keep_difference",
        sp.exp(x - y) / (1 + sp.exp(x - y)),
        None,
        "Along y=x and y=x+log(2), the exact values are 1/2 and 1/3.",
        target=(sp.oo, sp.oo),
    ),
    _multivariate(
        "joint_tail_oscillation_with_bounded_prefactor",
        (sp.exp(x) - sp.exp(y)) * sp.sin(1 / x - 1 / y) / (sp.exp(x) + sp.exp(y)),
        0,
        "The exponential ratio has magnitude at most one while the sine argument vanishes.",
        target=(sp.oo, sp.oo),
    ),
    _multivariate(
        "joint_vector_remainder",
        sp.Tuple((sp.exp(r2) - 1) / r2, (sp.sin(x * y) - x * y) / r2**2),
        sp.Tuple(1, 0),
        "The first coordinate is an exponential quotient. The second is O(r2) because |xy|<=r2/2.",
    ),
    _multivariate(
        "principal_cut_with_quadratic_contact",
        sp.sqrt(-1 + sp.I * (x**2 - y**2)),
        None,
        "The x-axis stays above the cut and tends to i. The y-axis stays below and tends to -i.",
    ),
    _multivariate(
        "complex_log_uniform_remainder",
        (sp.log(1 + (x + sp.I * y) ** 2) - (x + sp.I * y) ** 2) / (x + sp.I * y) ** 4,
        -sp.S.Half,
        "The log Taylor series converges uniformly on a small complex disk around its argument 1.",
    ),
    _multivariate(
        "symbolic_parameter_divided_difference",
        (sp.sin(x**2 + a * y**2) - sp.sin(a * y**2)) / x**2,
        1,
        "The quotient is an average of cosine on a segment whose two endpoints tend to zero.",
    ),
    _multivariate(
        "moving_center_removable_line",
        (sp.exp(x + y - a) - 1) / (x + y - a),
        1,
        "At the symbolic center (a,0) the common affine displacement vanishes; its scalar quotient tends to one.",
        target=(a, 0),
    ),
    _multivariate(
        "radial_oscillation_times_angular_factor",
        sp.sin(1 / r2) * (x**2 - y**2) / r2,
        None,
        "The diagonal gives zero. On the x-axis pick x=(2*pi*j+pi/2)**(-1/2) to attain one.",
    ),
)

CHALLENGES = UNIVARIATE + MULTIVARIATE
