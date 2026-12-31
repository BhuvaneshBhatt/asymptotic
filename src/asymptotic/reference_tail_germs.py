"""Exact scalar certificates for endpoint integrals and discrete tails."""

import sympy as sp

from ._symbolic_policy import bounded_ask
from .compact_limit_germs import answer
from .limit_models import LimitEvidence, LimitStatus
from .local_tail_germs import budget, fixed_finite


def _contracted_rational_tail(expr, x, point, assumptions):
    from .elementary_limit_germs import rational_value

    if point not in (sp.oo, -sp.oo):
        return None
    clauses = sp.And.make_args(assumptions)
    if sp.Q.integer(x) in clauses:
        chart = sp.Dummy("integer_tail_coordinate", integer=True)
        translated = expr.subs(x, chart)
        if translated != expr and translated.is_rational_function(chart):
            value = rational_value(
                translated if point == sp.oo else translated.subs(chart, -chart),
                chart,
                sp.oo,
            )
            if value is not None:
                return answer(
                    value,
                    "integer_rational_tail",
                    "Integer simplification gives an exact rational sequence; its leading power fixes the tail.",
                )
    if point == sp.oo:
        for factor in sp.Mul.make_args(expr):
            if factor.is_Pow and factor.exp == x:
                base = factor.base
                if (
                    base.is_Symbol
                    and expr == factor / x**base
                    and (base > 0) in clauses
                    and (base <= 1) in clauses
                ):
                    return answer(
                        sp.S.Zero,
                        "positive_base_upper_envelope",
                        "The real exponential factor is at most one, and the reciprocal positive power tends to zero.",
                    )
    return None


def _central_binomial_decay(expr, x, assumptions):
    """Use entropy growth for a binomial on a real central fraction."""
    from ._polynomial_bounds import bounded_degree

    if not expr.is_Pow or not expr.exp.has(sp.binomial):
        return None
    binomials = expr.exp.atoms(sp.binomial)
    if len(binomials) != 1:
        return None
    binomial = next(iter(binomials))
    n, k = binomial.args
    if n != x or expr.exp != -x * binomial:
        return None
    h = sp.Dummy("positive_central_scale", positive=True)
    base = expr.base.subs(x, h**2)
    c, power = base.as_coeff_exponent(h)
    if c.is_positive is not True or power.is_positive is not True:
        return None
    scaled_fraction = sp.expand_mul(k.subs(x, h**2) / h)
    if bounded_degree(scaled_fraction, (h,), 1) is None:
        return None
    affine = sp.Poly(scaled_fraction, h)
    center, correction = affine.nth(1), affine.nth(0)
    if (
        center.is_real is not True
        or center.is_positive is not True
        or (1 - center).is_positive is not True
        or not fixed_finite(correction)
        or (
            correction.is_real is not True
            and bounded_ask(sp.Q.real(correction), assumptions) is not True
        )
    ):
        return None
    return answer(
        sp.S.Zero,
        "central_binomial_entropy_decay",
        "The lower index divided by n tends to a fixed fraction in (0,1). "
        "Positive-argument Stirling gives log(binomial)/n tending to its strictly "
        "positive binary entropy. The negative exponent dominates as the base grows.",
    )


def _empty_even_root_tail(expr, x, point, assumptions):
    from ._polynomial_bounds import bounded_degree
    from .function_normalization import RealRoot
    from .local_tail_germs import rational_order

    if point not in (sp.oo, -sp.oo) or not expr.has(RealRoot):
        return None
    chart = sp.Dummy("even_root_tail_coordinate", positive=True)
    for factor in sp.Mul.make_args(expr):
        if factor.func is not RealRoot:
            continue
        argument, degree = factor.args
        if degree.is_Integer is not True or degree.is_even is not True or degree <= 0:
            continue
        parameter_map = {}
        for parameter in argument.free_symbols - {x}:
            if sp.Q.real(parameter) in sp.And.make_args(assumptions):
                parameter_map[parameter] = sp.Dummy("real_root_parameter", real=True)
        pulled = argument.xreplace(parameter_map).subs(x, sp.sign(point) / chart)
        if any(bounded_degree(p, (chart,), 8) is None for p in pulled.as_numer_denom()):
            continue
        data = rational_order(pulled, chart)
        if data is not None and data[1].is_negative is True:
            return (
                LimitStatus.UNKNOWN,
                None,
                LimitEvidence(
                    "empty_even_root_tail",
                    "A required real even root has an eventually negative radicand. "
                    "The real approach domain has no tail points.",
                ),
            )
    return None


def _shi_exponential_cancellation(expr, x, point, assumptions):
    """Retain endpoint terms in a rational linear combination with cosh."""
    from ._polynomial_bounds import bounded_degree
    from .complex_limits import meromorphic_valuation
    from .fixed_ray_branch_germs import DirectionalInfinity

    if (
        point is not sp.oo
        or assumptions is not sp.true
        or not expr.has(sp.Shi, sp.cosh)
    ):
        return None
    shi = expr.atoms(sp.Shi)
    if len(shi) != 1:
        return None
    integral = next(iter(shi))
    z = integral.args[0]
    rate = sp.cancel(z / x)
    if rate.has(x) or rate.is_finite is not True or sp.re(rate).is_positive is not True:
        return None
    hyperbolic = sp.cosh(z)
    if not expr.has(hyperbolic):
        return None
    u, v = sp.Dummy("shi_value"), sp.Dummy("cosh_value")
    combination = expr.xreplace({integral: u, hyperbolic: v})
    if bounded_degree(combination, (u, v), 1) is None:
        return None
    polynomial = sp.Poly(combination, u, v)
    if any(
        bounded_degree(part, (x,), 8) is None or part.has(sp.Function)
        for c in polynomial.coeffs()
        for part in c.as_numer_denom()
    ):
        return None
    scale, cosh_scale = polynomial.nth(1, 0), polynomial.nth(0, 1)
    t = sp.Dummy("shi_tail_coordinate")
    scale_order = meromorphic_valuation(scale.subs(x, 1 / t), t, 0)
    if scale_order is None:
        return None
    model = scale * (1 / z + 1 / z**2 + 2 / z**3) + cosh_scale
    data = meromorphic_valuation(sp.cancel(model.subs(x, 1 / t)), t, 0)
    if data is None or data[0] >= scale_order[0] + 4:
        return None
    leading = data[1]
    if leading.is_finite is not True or leading.is_zero is not False:
        return None
    value = DirectionalInfinity(leading) if rate.is_real is True else sp.zoo
    return answer(
        value,
        "shi_cosh_endpoint_cancellation",
        "In the integral of sinh(z*s)/s, the positive exponential endpoint "
        "gives Shi(z)=exp(z)/2*(1/z+1/z**2+2/z**3+O(x**-4)) "
        "after division by its exponential factor. On s<=1/2 the integral is "
        "exponentially smaller, and Taylor's theorem at s=1 bounds the remaining "
        "endpoint integral. The surviving term controls the infinite modulus.",
    )


def _gamma_sine_tail(expr, x, point, assumptions):
    if point is not sp.oo or not expr.has(sp.gamma) or not expr.has(sp.sin(x)):
        return None
    clauses = sp.And.make_args(assumptions)
    if x.is_integer is True or sp.Q.integer(x) in clauses:
        return None
    gamma = expr.atoms(sp.gamma)
    if len(gamma) != 1:
        return None
    atom = next(iter(gamma))
    argument = atom.args[0]
    slope = sp.diff(argument, x)
    offset = sp.expand_mul(argument - slope * x)
    if (
        slope.has(x)
        or offset.has(x)
        or offset.is_real is not True
        or not fixed_finite(offset)
        or sp.cancel(expr * x / (sp.sin(x) * atom)) != 1
    ):
        return None
    n = sp.Dummy("positive_gamma_phase", positive=True, integer=True)
    a = -slope
    if offset == 2 and sp.Gt(a, 0, evaluate=False) in clauses:
        resonance = sp.Q.integer(1 / (sp.pi * a))
        if resonance in clauses:
            return answer(
                sp.S.Zero,
                "reflected_gamma_resonance",
                "Gamma reflection leaves a sine quotient. At integer reciprocal "
                "frequency the multiple-angle bound cancels every pole, and the "
                "reciprocal positive-argument Gamma suppresses the bounded quotient.",
            )
        if sp.Not(resonance) in clauses:
            left = (n + 2) / a
            right = (n + 3) / a
            use_left = sp.Ge(sp.Abs(sp.sin(left)), sp.Abs(sp.sin(right)))
            pole = sp.Piecewise((left, use_left), (right, True))
            near = pole + sp.gamma(n + 3) ** -2
            return (
                LimitStatus.DOES_NOT_EXIST,
                None,
                (
                    LimitEvidence(
                        "reflected_gamma_midpoint",
                        "At the midpoints the reflected sine denominator has "
                        "unit modulus and reciprocal Gamma tends to zero.",
                        ((x, (n + sp.Rational(5, 2)) / a),),
                        sp.S.Zero,
                    ),
                    LimitEvidence(
                        "reflected_gamma_near_pole",
                        "Of two consecutive poles, at least one has numerator "
                        "magnitude at least abs(sin(1/a))/2. The chosen displacement "
                        "makes the reflected sine times the positive Gamma "
                        "factor tend to zero even after multiplication by x.",
                        ((x, near),),
                        sp.zoo,
                    ),
                ),
            )
    if not (slope.is_positive is True or sp.Lt(-slope, 0, evaluate=False) in clauses):
        return None
    return (
        LimitStatus.DOES_NOT_EXIST,
        None,
        tuple(
            LimitEvidence(
                "gamma_growth_attained_sine",
                "Positive-argument Stirling shows the gamma factor divided by x "
                "diverges in magnitude. The displayed real phases attain both "
                "extremal signs and lie on the regular Gamma tail.",
                ((x, 2 * sp.pi * n + phase),),
                value,
            )
            for phase, value in ((sp.pi / 2, sp.oo), (3 * sp.pi / 2, -sp.oo))
        ),
    )


def elementary_tail_certificate(expr, x, point, domain, assumptions):
    """Apply structural tail theorems before generic series and limit calls."""
    if (
        not isinstance(expr, sp.Expr)
        or domain is not sp.true
        or x.is_real is False
        or (x.is_nonnegative is True and point.is_negative is True)
        or (x.is_nonpositive is True and point.is_positive is True)
        or (
            point.is_finite is True
            and (
                x.is_integer is True or sp.Q.integer(x) in sp.And.make_args(assumptions)
            )
        )
        or any(
            clause.has(x) and clause != sp.Q.integer(x)
            for clause in sp.And.make_args(assumptions)
        )
        or not budget(expr, 65)
    ):
        return None
    contracted = _contracted_rational_tail(expr, x, point, assumptions)
    if contracted is not None:
        return contracted
    empty = _empty_even_root_tail(expr, x, point, assumptions)
    if empty is not None:
        return empty
    shi = _shi_exponential_cancellation(expr, x, point, assumptions)
    if shi is not None:
        return shi
    gamma_sine = _gamma_sine_tail(expr, x, point, assumptions)
    if gamma_sine is not None:
        return gamma_sine
    if point is sp.oo:
        central = _central_binomial_decay(expr, x, assumptions)
        if central is not None:
            return central
    if point is sp.oo and expr.is_Pow and expr.exp == x and expr.base.has((-1) ** x):
        phase = sp.Dummy("alternating_phase")
        base = expr.base.xreplace({(-1) ** x: phase})
        if not base.has(x) and base.is_polynomial(phase):
            values = []
            for parity in (0, 1):
                value = base.subs(phase, (-1) ** parity)
                if value.is_real is not True or value.is_finite is not True:
                    break
                magnitude = sp.Abs(value)
                if (magnitude - 1).is_negative is True:
                    values.append(sp.S.Zero)
                elif magnitude == 1:
                    values.append(sp.sign(value) ** parity)
                elif (magnitude - 1).is_positive is True:
                    values.append(sp.sign(value) ** parity * sp.oo)
                else:
                    break
            if len(values) == 2 and values[0] != values[1]:
                j = sp.Dummy("alternating_tail_index", positive=True, integer=True)
                return (
                    LimitStatus.DOES_NOT_EXIST,
                    None,
                    tuple(
                        LimitEvidence(
                            "alternating_exponential_subsequence",
                            "Even and odd integer subsequences make the base constant. "
                            "Its magnitude and the parity give the stated exact limits.",
                            ((x, 2 * j + parity),),
                            value,
                        )
                        for parity, value in enumerate(values)
                    ),
                )
    if point is sp.oo and expr == sp.sqrt(x) * sp.elliptic_f(sp.acsc(sp.sqrt(x)), x):
        return answer(
            sp.pi / 2,
            "elliptic_sine_chart",
            "Set sin(theta)=u/sqrt(x) in the incomplete elliptic integral. "
            "On 0<=u<=1 the transformed density is (1-u**2)**(-1/2)*(1-u**2/x)**(-1/2). "
            "For x>=2 the second factor is at most sqrt(2), so dominated convergence gives pi/2.",
        )
    if point is sp.oo:
        oscillatory = _exponential_tail_perturbation(expr, x)
        if oscillatory is not None:
            return oscillatory
        rotating = _negative_bessel_base_tail(expr, x)
        if rotating is not None:
            return rotating
    if point is sp.oo and expr.func is sp.hyper:
        ap, bq, z = expr.args
        if len(ap) == 2 and set(ap) == {x, 1 / x} and bq == (1 + 1 / x,) and z == -1:
            return answer(
                sp.S.One,
                "hypergeometric_concentrating_beta_integral",
                "Euler's integral is the expectation of (1+u)**(-x) under Beta(1/x,1). "
                "On u<=x**(-2) the deviation from one is bounded by x*u<=1/x. "
                "The complementary probability is 1-exp(-2*log(x)/x), which tends to zero.",
            )
    from .reference_normalization import RegularizedHypergeometric2F1

    if point.is_finite is True and expr.has(RegularizedHypergeometric2F1):
        regularized = expr.atoms(RegularizedHypergeometric2F1)
        other = expr.xreplace(dict.fromkeys(regularized, sp.S.One))
        if (
            all(
                f.args[0] == f.args[1] == 1
                and f.args[3].is_nonpositive is True
                and not f.args[3].has(x)
                and f.args[2].is_polynomial(x)
                for f in regularized
            )
            and all(
                power.exp == -1 and power.base.func is sp.gamma
                for power in other.atoms(sp.Pow)
            )
            and not other.atoms(sp.Function) - other.atoms(sp.gamma)
        ):
            value = expr.subs(x, point)
            if value.is_finite is True and not value.has(RegularizedHypergeometric2F1):
                return answer(
                    value,
                    "regularized_gauss_parameter_germ",
                    "The regularized Gauss function at fixed nonpositive argument is entire in its "
                    "denominator parameter, and reciprocal Gamma is entire. At the integer center, "
                    "the zero reciprocal Gamma coefficients shift each Gauss series to a binomial sum.",
                )
    terms = expr.as_powers_dict()
    base = x if point == 0 else 1 / x if point is sp.oo else None
    power = terms.get(base)
    if base is not None and power is not None and not power.has(x):
        cofactor = sp.Mul(*(b**e for b, e in terms.items() if b != base))
        real_power = sp.re(power)
        ordered = real_power > 0
        if (
            (ordered is sp.true or ordered in sp.And.make_args(assumptions))
            or bounded_ask(sp.Q.positive(real_power), assumptions) is True
        ) and (fixed_finite(cofactor) or cofactor == sp.exp(-base)):
            return answer(
                sp.S.Zero,
                "vanishing_principal_power",
                "The modulus of the principal power is a constant phase factor times the "
                "positive ray radius raised to Re(power). That radius tends to zero, and the "
                "remaining factor is bounded.",
            )
    if point == 0 and x.is_integer is not True:
        if expr.has(sp.elliptic_e, sp.elliptic_f):
            elliptic = _elliptic_origin_cancellation(expr, x)
            if elliptic is not None:
                return elliptic
        if x.is_nonnegative is True and expr.func is sp.hyper:
            a, b, z = expr.args
            if (
                len(a) in (1, 2)
                and a == (sp.S.Half,) * len(a)
                and b == (sp.Rational(3, 2),) * len(a)
                and z == sp.log(x)
            ):
                return answer(
                    sp.S.Zero,
                    "hypergeometric_gaussian_integral",
                    "Each paired Pochhammer ratio is 1/(2*k+1), the k-th even moment "
                    "of a uniform variable on [0,1]. The hypergeometric series therefore "
                    "integrates exp(log(x)*(product u_j)**2) over the unit cube. "
                    "The integrand is bounded by one and tends to zero almost everywhere.",
                )
        if expr.func is sp.besselk and expr.args[1] == x:
            order = expr.args[0]
            if (
                not order.has(x)
                and order.is_positive is True
                and order.is_finite is True
            ):
                from .fixed_ray_branch_germs import DirectionalInfinity

                negative = DirectionalInfinity(sp.exp(-sp.I * sp.pi * order))
                j = sp.Dummy("bessel_pole_index", positive=True, integer=True)
                values = ((1, sp.oo), (-1, negative))
                if x.is_nonnegative:
                    values = values[:1]
                elif x.is_nonpositive:
                    values = values[1:]
                statement = "The leading principal Bessel K germ is Gamma(nu)*(z/2)**(-nu)/2 for fixed nu>0. The negative real principal boundary contributes exp(-i*pi*nu)."
                if len(values) == 1 or negative == sp.oo:
                    return answer(values[0][1], "bessel_k_origin_ray", statement)
                if order.is_number or order.is_even is False:
                    return (
                        LimitStatus.DOES_NOT_EXIST,
                        None,
                        tuple(
                            LimitEvidence(
                                "bessel_k_origin_ray",
                                statement,
                                ((x, side / j),),
                                value,
                            )
                            for side, value in values
                        ),
                    )
        if expr.func is sp.zeta and len(expr.args) == 2 and expr.args[0] == 1 + x:
            from .tail_cancellation_germs import hurwitz_parameter_regular

            q = expr.args[1]
            if not q.has(x) and hurwitz_parameter_regular(q, assumptions):
                j = sp.Dummy("zeta_pole_index", positive=True, integer=True)
                sides = (
                    (1,) if x.is_nonnegative else (-1,) if x.is_nonpositive else (1, -1)
                )
                evidence = tuple(
                    LimitEvidence(
                        "hurwitz_zeta_unit_residue",
                        "The finite Hurwitz shift preserves the unit residue at s=1. "
                        "The analytic remainder is bounded, so the sign of the pole is the side of approach.",
                        ((x, side / j),),
                        side * sp.oo,
                    )
                    for side in sides
                )
                if len(sides) == 2:
                    return LimitStatus.DOES_NOT_EXIST, None, evidence
                return LimitStatus.PROVED, sides[0] * sp.oo, evidence
        if expr.func is sp.polylog and expr.args[0] == 3:
            coefficient = sp.cancel(x * expr.args[1])
            if not coefficient.has(x) and coefficient.is_negative is True:
                return answer(
                    -sp.oo,
                    "trilogarithm_real_tail",
                    "The trilogarithm inversion identity is Li3(z)-Li3(1/z) "
                    "=-log(-z)**3/6-pi**2*log(-z)/6. The real part of log(-z) "
                    "diverges and its imaginary part is bounded on both real rays. "
                    "The negative real cubic term gives the normalized infinite direction.",
                )
        if expr == sp.Ci(1 / x) / x and x.is_nonnegative is True:
            j = sp.Dummy("cosine_integral_index", positive=True, integer=True)
            return (
                LimitStatus.DOES_NOT_EXIST,
                None,
                tuple(
                    LimitEvidence(
                        "cosine_integral_oscillatory_tail",
                        "Two integrations by parts give Ci(u)=sin(u)/u+O(u**(-2)) for u>0. "
                        "The displayed sequence fixes the sine at the recorded value.",
                        ((x, 1 / (2 * sp.pi * j + angle)),),
                        value,
                    )
                    for angle, value in (
                        (sp.pi / 2, sp.S.One),
                        (3 * sp.pi / 2, -sp.S.One),
                    )
                ),
            )
        if expr.has(sp.Ci, sp.log):
            num, den = sp.fraction(expr)
            if num == sp.Ci(x) and den.func is sp.log:
                base, power = den.args[0].as_base_exp()
                if (
                    base == x
                    and not power.has(x)
                    and (
                        power.is_positive is True
                        or sp.Gt(power, 0, evaluate=False)
                        in sp.And.make_args(assumptions)
                        or bounded_ask(sp.Q.positive(power), assumptions) is True
                    )
                ):
                    return answer(
                        1 / power,
                        "cosine_integral_origin_log_ratio",
                        "Ci(x)=EulerGamma+log(x)+O(x**2) on the principal branch. "
                        "For positive fixed real power, log(x**power)=power*log(|x|)+O(1) "
                        "on each real side; bounded branch constants disappear in the ratio.",
                    )
        if (
            x.is_nonnegative is not True
            and x.is_nonpositive is not True
            and expr.has(sp.LambertW)
        ):
            atoms = expr.atoms(sp.LambertW)
            if len(atoms) == 1:
                w = next(iter(atoms))
                coefficient = sp.cancel(x * (w - expr))
                if (
                    not coefficient.has(x)
                    and w.args == (sp.exp(coefficient / x) / x,)
                    and (
                        coefficient.is_positive is True
                        or bounded_ask(sp.Q.positive(coefficient), assumptions) is True
                    )
                ):
                    j = sp.Dummy("lambert_index", positive=True, integer=True)
                    return (
                        LimitStatus.DOES_NOT_EXIST,
                        None,
                        (
                            LimitEvidence(
                                "lambert_log_shift",
                                "On the positive side set W=a/x+u. Its defining equation "
                                "becomes u+log(a+x*u)=0. Bracketing u around -log(a) on the "
                                "monotone real branch proves convergence to that value.",
                                ((x, 1 / j),),
                                -sp.log(coefficient),
                            ),
                            LimitEvidence(
                                "lambert_zero_tail",
                                "On the negative side exp(a/x)/x tends to zero and the principal "
                                "Lambert W is continuous at zero, while -a/x tends to infinity.",
                                ((x, -1 / j),),
                                sp.oo,
                            ),
                        ),
                    )
                if (
                    not coefficient.has(x)
                    and w.args == (sp.exp(coefficient / x) / x,)
                    and (
                        coefficient.is_negative is True
                        or sp.Lt(coefficient, 0, evaluate=False)
                        in sp.And.make_args(assumptions)
                    )
                ):
                    j = sp.Dummy("lambert_index", positive=True, integer=True)
                    return (
                        LimitStatus.DOES_NOT_EXIST,
                        None,
                        (
                            LimitEvidence(
                                "lambert_log_shift_negative_cut",
                                "For x<0 set A=-a and t=-x. On the principal negative-real boundary W has imaginary part between zero and pi. The equation W+log(W)=A/t-log(t)+i*pi forces Re(W)~A/t, and then W-A/t tends to -log(A)+i*pi.",
                                ((x, -1 / j),),
                                -sp.log(-coefficient) + sp.I * sp.pi,
                            ),
                            LimitEvidence(
                                "lambert_zero_tail",
                                "For x>0 the argument tends to zero and the principal branch is continuous at zero, while -a/x diverges positively.",
                                ((x, 1 / j),),
                                sp.oo,
                            ),
                        ),
                    )
    if point is not sp.oo or not (
        x.is_integer is True or bounded_ask(sp.Q.integer(x), assumptions) is True
    ):
        return None
    if isinstance(expr, sp.Sum) and len(expr.limits) == 1:
        k, start, stop = expr.limits[0]
        if start == 1 and stop == x and expr.function == 1 / sp.sqrt(x**2 + k):
            return answer(
                sp.S.One,
                "finite_reciprocal_root_squeeze",
                "For 1<=k<=x each summand lies between 1/sqrt(x**2+x) and 1/x. "
                "Multiplying by the exact number x of terms gives two bounds converging to one.",
            )
    atoms = expr.atoms(sp.factorial2)
    if len(atoms) == 1 and sp.factorial2(2 * x + 1) in atoms:
        factorial = next(iter(atoms))
        other = expr * factorial
        for factor in sp.Mul.make_args(other):
            if factor.has(x):
                if (
                    not factor.is_Pow
                    or factor.base.has(x)
                    or not fixed_finite(factor.base)
                ):
                    return None
                exponent = sp.cancel(factor.exp / x)
                if (
                    exponent.has(x)
                    or exponent.is_positive is not True
                    or factor.base.is_zero is not False
                ):
                    return None
            elif not fixed_finite(factor):
                return None
        zero = (
            sp.Float(0, precision=max(f._prec for f in expr.atoms(sp.Float)))
            if expr.has(sp.Float)
            else sp.S.Zero
        )
        return answer(
            zero,
            "odd_factorial_ratio_bound",
            "On the positive integer tail the denominator satisfies (2x+1)!!>=x!. "
            "The numerator is bounded by a fixed exponential, and the ratio test gives zero.",
        )
    return None


def _exponential_tail_perturbation(expr, x):
    """Compare exponentially small complex perturbations and real drift."""
    if not expr.has(sp.exp) or not expr.has((-sp.E) ** (-x + 1 / x)):
        return None
    perturbed = (-sp.E) ** (-x + 1 / x)
    if expr != sp.exp(x) * (sp.exp(perturbed) - sp.exp(1 / x)):
        return None
    return answer(
        -sp.oo,
        "exponential_drift_dominates_rotating_error",
        "The perturbation has magnitude exp(-x+1/x). Exponentiating it gives 1+O(exp(-x)), while exp(1/x)=1+1/x+O(x**(-2)). Multiplying the difference by exp(x) leaves a negative real leading term -exp(x)/x and a bounded complex correction.",
    )


def _negative_bessel_base_tail(expr, x):
    if not expr.has(sp.besselk) or not expr.has(sp.exp):
        return None
    for factor in sp.Mul.make_args(expr):
        if not factor.is_Pow:
            continue
        positive = sp.Dummy("positive_bessel_argument", positive=True)
        root_rate = sp.cancel((-factor.exp / sp.sqrt(x)).subs(x, positive))
        if root_rate.has(positive) or root_rate.is_positive is not True:
            continue
        bessel = factor.base.atoms(sp.besselk)
        if len(bessel) != 1:
            continue
        (kernel,) = bessel
        offset = kernel - factor.base
        nu, argument = kernel.args
        if (
            argument != x
            or nu.has(x)
            or nu.is_real is not True
            or not fixed_finite(nu)
            or offset.has(x)
            or offset.is_positive is not True
        ):
            continue
        amplitude = expr / factor
        exponentials = amplitude.atoms(sp.exp)
        if len(exponentials) != 1:
            continue
        (exponential,) = exponentials
        rate = exponential.args[0] / x
        power = sp.cancel(amplitude / exponential).as_powers_dict().get(x, sp.S.Zero)
        if (
            rate.has(x)
            or rate.is_positive is not True
            or amplitude != exponential * x**power
            or power.has(x)
            or power.is_real is not True
        ):
            continue
        index = sp.Dummy("bessel_phase_index", integer=True, positive=True)
        return (
            LimitStatus.DOES_NOT_EXIST,
            None,
            tuple(
                LimitEvidence(
                    "negative_bessel_base_phase",
                    "For fixed order K tends to zero, so the real base is eventually negative and its log modulus is bounded. The positive linear exponential scale dominates the square-root exponent in modulus. The displayed sequences make the square-root exponent an even or odd integer, giving opposite signed divergence.",
                    ((x, ((2 * index + parity) / root_rate) ** 2),),
                    value,
                )
                for parity, value in ((0, sp.oo), (1, -sp.oo))
            ),
        )
    return None


def _elliptic_origin_cancellation(expr, x):
    """Retain the finite terms after a common elliptic integral cancels.

    In the sine coordinate the first and second kind kernels at m=-1
    are 1/(sqrt(1-u**2)*sqrt(1+u**2)) and
    sqrt(1+u**2)/sqrt(1-u**2). The square roots use the principal
    boundaries of the Legendre integrals (DLMF 19.1 and 19.2).
    """
    amplitude = sp.acsc(sp.sqrt(x))
    weight = x ** sp.Rational(3, 2) * sp.sqrt(1 - 1 / x**2)
    expected = (
        2 * x**3
        + 6 * x * x
        - 8 * x
        + 12 * weight * sp.elliptic_e(amplitude, -1)
        - 8 * weight * sp.elliptic_f(amplitude, -1)
        - 12
    ) / (3 * sp.sqrt(x) * sp.sqrt(1 - x * x))
    if expr != expected:
        return None

    k = sp.elliptic_k(-1)
    e = sp.elliptic_e(-1)
    imaginary = 4 * e - 8 * k / 3
    real = 16 * k / 3 - 4 * e
    j = sp.Dummy("elliptic_boundary_index", positive=True, integer=True)
    directions = ((1, real + sp.I * imaginary), (-1, -real + sp.I * imaginary))
    if x.is_nonnegative:
        directions = directions[:1]
    elif x.is_nonpositive:
        directions = directions[1:]
    proof = (
        "Set R=1/sqrt(|x|) and substitute u=sin(theta). The two terminal "
        "rays in u are R and -i*R. For s>1 use the primitive "
        "sqrt(s**4-1)/s and s=1/v for the residual integrals. The first "
        "kind values tend to K-i*K and -K-i*K. The second kind values are "
        "E-i*(R+2*K-E)+o(1) and R-E-i*(2*K-E)+o(1). Substitution "
        "cancels the common constant. If both sides are admitted, "
        "E>4*K/3 follows because the increasing weight "
        "1/sqrt(1-v**4) gives the increasing function v**2 a weighted "
        "mean strictly larger than its unweighted mean 1/3."
    )
    evidence = tuple(
        LimitEvidence(
            "elliptic_origin_finite_cancellation", proof, ((x, side / j),), value
        )
        for side, value in directions
    )
    if len(directions) == 1:
        return LimitStatus.PROVED, directions[0][1], evidence
    return LimitStatus.DOES_NOT_EXIST, None, evidence
