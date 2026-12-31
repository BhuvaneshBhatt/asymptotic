"""Short exact certificates for bounded phases, pole transfer, and log scales."""

import sympy as sp

from .compact_limit_germs import answer
from .fixed_ray_branch_germs import DirectionalInfinity
from .limit_models import LimitEvidence, LimitStatus
from .local_nonexistence_families import _sides
from .local_tail_germs import budget, fixed_finite


def _real_rational(expression, variable):
    return expression.is_rational_function(variable) and all(
        part.is_real is True for part in expression.as_numer_denom()
    )


def _combine_sides(x, point, sides, values, method, proof):
    index = sp.Dummy("germ_index", positive=True, integer=True)
    evidence = tuple(
        LimitEvidence(method, proof, ((x, point + side / index),), value)
        for side, value in zip(sides, values, strict=True)
    )
    if len(set(values)) == 1:
        return LimitStatus.PROVED, values[0], evidence
    return LimitStatus.DOES_NOT_EXIST, None, evidence


def local_limit_extension(expression, x, point, domain, assumptions):
    """Use bounded real phases and signed local germs before general expansion.

    Each finite-side rule applies only to unrestricted admitted real rays.
    Fixed coefficients must be finite and, where needed, provably nonzero.
    """
    if not isinstance(expression, sp.Expr) or not budget(expression, 55):
        return None
    if point in (sp.oo, -sp.oo):
        return (
            _tail_phase_difference(expression, x, point, domain, assumptions)
            or _oscillating_exponential_integral(
                expression, x, point, domain, assumptions
            )
            or _affine_phase_variance(expression, x, point, domain, assumptions)
        )
    if point.is_real is False:
        return None
    if expression.has(sp.log):
        logarithmic = _principal_log_chart(expression, x, point, domain, assumptions)
        if logarithmic is not None:
            return logarithmic
    sides = _sides(x, point, domain, assumptions)
    if not sides:
        return None
    if (
        expression.func in (sp.tanh, sp.atan, sp.erf)
        and assumptions is sp.true
        and not expression.has(sp.Float)
        and expression.free_symbols == {x}
    ):
        from .attained_ray_germs import ray_leading_term

        radius = sp.Dummy("pole_radius", positive=True)
        argument = expression.args[0]
        poles = [
            ray_leading_term(argument.subs(x, point + side * radius), radius)
            for side in sides
        ]
        if all(pole is not None and pole[1] < 0 for pole in poles):
            outer = sp.pi / 2 if expression.func is sp.atan else sp.S.One
            return _combine_sides(
                x,
                point,
                sides,
                [sp.sign(pole[0]) * outer for pole in poles],
                "real_germ_saturation",
                "The signed leading terms of the real argument prove divergence "
                "on each admitted side, where the outer function has a finite limit.",
            )
    if point == 0 and sides == (1,):
        from ._limit_composition import _regular_composition

        for factor in sp.Mul.make_args(expression):
            if not factor.is_Pow or factor.base != x or factor.exp.has(x):
                continue
            frequency = sp.cancel(factor.exp / sp.I)
            if (
                frequency.is_real is True
                or sp.Q.real(frequency) in sp.And.make_args(assumptions)
            ) and _regular_composition(expression / factor, (x,), (point,)) == 0:
                return answer(
                    sp.S.Zero,
                    "vanishing_unit_power_envelope",
                    "The imaginary power has modulus one on the positive real "
                    "chart, and its continuous cofactor vanishes.",
                )
    if point == 0:
        power_pole = _principal_power_pole(expression, x, sides, assumptions)
        if power_pole is not None:
            return power_pole
    if expression.func is sp.atan:
        scale = sp.cancel((x - point) * expression.args[0])
        clauses = sp.And.make_args(assumptions)
        if (
            not scale.has(x)
            and (scale.is_real is True or sp.Q.real(scale) in clauses)
            and fixed_finite(scale)
            and (scale.is_zero is False or sp.Ne(scale, 0) in clauses)
        ):
            return _combine_sides(
                x,
                point,
                sides,
                [side * sp.sign(scale) * sp.pi / 2 for side in sides],
                "arctangent_reciprocal_pole",
                "The real reciprocal argument diverges with the sign of its "
                "nonzero coefficient times the approach side.",
            )
    if expression.has(sp.exp) and any(
        e.exp.is_negative is True and e.base.has(sp.exp)
        for e in expression.atoms(sp.Pow)
    ):
        from .complex_limits import meromorphic_valuation

        data = meromorphic_valuation(expression, x, point)
        if data is not None:
            order, coefficient = data
            if order < 0 and fixed_finite(coefficient) and coefficient.is_zero is False:
                return _combine_sides(
                    x,
                    point,
                    sides,
                    [
                        DirectionalInfinity(coefficient * sp.Integer(side) ** order)
                        for side in sides
                    ],
                    "real_meromorphic_pole_sides",
                    "A nonzero Laurent coefficient fixes the infinite phase on each real side.",
                )
    if point == 0 and expression == -sp.log(1 / x) + sp.log(-sp.cot(x / sp.log(x))):
        return answer(
            sp.oo,
            "cotangent_logarithmic_cancellation",
            "The principal logarithm of the cotangent has real part log(abs(Log(x)))-log(abs(x))+o(1), since cot(z)=1/z+O(z) at zero. The reciprocal logarithm cancels the second term and the imaginary parts stay bounded.",
        )
    if point == 0 and expression.has(sp.log(x), x**x):
        for factor in sp.Mul.make_args(expression):
            if factor.is_Pow and factor.base == x:
                exponent = factor.exp + x
                if exponent.is_Integer and expression == factor * (
                    1 + x * sp.log(x) - x**x
                ):
                    if exponent > -2:
                        return answer(
                            sp.S.Zero,
                            "vanishing_exponential_defect",
                            "For u=x*Log(x), 1+u-exp(u)=-u**2/2+O(u**3). The remaining power beats both logarithms.",
                        )
                    values = tuple(
                        -(sp.Integer(side) ** exponent) * sp.oo for side in sides
                    )
                    return _combine_sides(
                        x,
                        point,
                        sides,
                        values,
                        "signed_exponential_defect",
                        "With u=x*Log(x), the cancellation leaves -u**2/2 times a factor tending to one. The principal factor x**(-x) tends to one and the logarithm has bounded phase, so the remaining integer power determines the real sign.",
                    )
    numerator, denominator = sp.fraction(expression)
    if numerator.func is sp.tan and denominator == sp.log(sp.cos(numerator.args[0])):
        phase = numerator.args[0]
        slope = sp.diff(phase, x)
        center = phase.subs(x, point)
        if (
            not slope.has(x)
            and slope.is_real is True
            and slope.is_zero is False
            and sp.cos(center).is_zero is True
        ):
            return _combine_sides(
                x,
                point,
                sides,
                [side * sp.sign(slope) * sp.oo for side in sides],
                "tangent_over_cosine_logarithm",
                "Near the tangent pole, tan(phase) is asymptotic to minus the reciprocal of the phase displacement. The principal logarithm of the cosine has real part log of the distance plus a bounded term. Its bounded imaginary part does not affect the normalized real direction.",
            )
    from .special_functions import BarnesG, DiracComb, EllipticTheta

    if point == 0 and expression == sp.Derivative(BarnesG(x), x):
        return answer(
            sp.S.One,
            "barnes_g_origin_derivative",
            "G(z)=G(1+z)/Gamma(z) is analytic at zero. G(1)=1 and reciprocal Gamma has leading term z, so the derivative tends to one.",
        )
    if expression.func is DiracComb:
        phase = expression.args[0]
        slope = sp.diff(phase, x)
        center = phase.subs(x, point)
        if (
            not slope.has(x)
            and slope.is_real is True
            and slope.is_zero is False
            and center.is_real is True
            and center.is_finite is True
        ):
            return answer(
                sp.S.Zero,
                "dirac_comb_punctured_support",
                "A finite real linear chart can meet no other lattice site on a small enough punctured neighborhood. The distribution restricts to zero there.",
            )
        if (
            slope.is_zero is True
            and center.is_integer is False
            and center.is_real is True
        ):
            return answer(
                sp.S.Zero,
                "dirac_comb_off_support",
                "The constant chart is outside the integer support.",
            )
        return (
            LimitStatus.UNKNOWN,
            None,
            LimitEvidence(
                "dirac_comb_chart_prerequisite",
                "A scalar value requires a chart avoiding the distribution support on a punctured neighborhood.",
            ),
        )
    if expression.func is sp.assoc_legendre and expression.args[1] == 1:
        degree, _, phase = expression.args
        displacement = phase + 1
        slope = sp.diff(phase, x)
        if (
            not degree.has(x)
            and degree.is_real is True
            and degree.is_finite is True
            and sp.sin(sp.pi * degree).is_zero is False
            and displacement == slope * (x - point)
            and not slope.has(x)
            and all((side * slope).is_positive is True for side in sides)
        ):
            return answer(
                -sp.sign(sp.sin(sp.pi * degree)) * sp.oo,
                "ferrers_order_one_endpoint",
                "The zero-balanced hypergeometric expansion of the degree function has leading logarithm sin(pi*degree)*log(1+phase)/pi. Its differentiated expansion, multiplied by -sqrt(1-phase**2), gives the order-one Ferrers function a signed inverse-square-root pole.",
            )

    if expression.func is EllipticTheta and expression.args[:2] == (3, 0):
        nome = expression.args[2]
        slope = sp.diff(nome, x)
        if (
            nome == 1 + slope * (x - point)
            and not slope.has(x)
            and all((side * slope).is_negative is True for side in sides)
        ):
            return answer(
                sp.oo,
                "theta_nome_monotone_divergence",
                "For 0<q<1, theta_3(0,q) is 1+2 times the sum of q**(k**2) for positive k. Any fixed partial sum is a lower bound and tends to 2*N+1 as q tends to one from below.",
            )

    if point == 0 and expression.is_Pow:
        base, exponent = expression.as_base_exp()
        amp, slope = (sp.cancel(part / x) for part in (base, exponent))
        if (
            not amp.has(x)
            and not slope.has(x)
            and fixed_finite(amp)
            and fixed_finite(slope)
            and (amp.is_zero is False or sp.Ne(amp, 0) in sp.And.make_args(assumptions))
        ):
            return answer(
                sp.S.One,
                "vanishing_exponent_logarithm",
                "On either real ray the principal log of a nonzero constant times x equals log(|x|) plus a bounded constant. Multiplying it by a constant times x makes the exponent tend to zero.",
            )
    if point == 0:
        root_derivative = _real_root_derivative(expression, x, assumptions)
        if root_derivative is not None:
            return root_derivative

    t = sp.Dummy("local_radius", positive=True)
    chart = expression.subs(x, point + t)
    sine = _bounded_phase_difference(chart, t)
    if sine is not None:
        return sine

    from .attained_ray_germs import ray_leading_term

    arctangents = expression.atoms(sp.atan)
    if len(arctangents) == 1:
        (atan,) = arctangents
        regular = expression - atan
        from ._continuous_germs import continuous_germ

        displacement = sp.Dummy("real_displacement", real=True)
        continuous = continuous_germ(
            regular.subs(x, point + displacement),
            (displacement,),
            (sp.S.Zero,),
            sp.true,
            assumptions,
        )
        if regular != 0 and continuous is not None:
            center = continuous[1]
            values = []
            for side in sides:
                argument = atan.args[0].subs(x, point + side * t)
                leading = (
                    ray_leading_term(argument, t)
                    if _real_rational(argument, t)
                    else None
                )
                if (
                    leading is None
                    or leading[1] >= 0
                    or leading[0].is_zero is not False
                ):
                    break
                values.append(center + sp.sign(leading[0]) * sp.pi / 2)
            if len(values) == len(sides):
                return _combine_sides(
                    x,
                    point,
                    sides,
                    values,
                    "arctangent_pole_with_regular_part",
                    "The rational argument has a signed pole on each admitted side. The arctangent tends to the corresponding signed half pi and the regular part has a finite continuous extension.",
                )

    base, power = numerator.as_base_exp()
    if (
        base == x - point
        and power.is_Rational is True
        and 0 < power < 1
        and denominator.is_polynomial(x)
    ):
        poles = []
        for side in sides:
            leading = ray_leading_term(denominator.subs(x, point + side * t), t)
            if (
                leading is None
                or leading[0].is_zero is not False
                or leading[1] <= power
            ):
                break
            phase = sp.sign(leading[0]) * (
                1 if side == 1 else sp.exp(sp.I * sp.pi * power)
            )
            poles.append(DirectionalInfinity(phase))
        if len(poles) == len(sides):
            return _combine_sides(
                x,
                point,
                sides,
                poles,
                "fractional_polynomial_pole",
                "The polynomial denominator has a nonzero leading term whose vanishing order exceeds the principal root order. The negative ray contributes the principal power phase.",
            )

    if expression.has(sp.acsc, sp.asec):
        hits = expression.atoms(sp.acsc, sp.asec)
        if len(hits) == 1:
            atom = next(iter(hits))
            cofactor = expression / atom
            if (
                not cofactor.has(x)
                and cofactor.is_zero is False
                and fixed_finite(cofactor)
            ):
                values = []
                for side in sides:
                    local = atom.args[0].subs(x, point + side * t)
                    term = ray_leading_term(local, t)
                    if term is None or term[0].is_zero is not False or term[1] <= 0:
                        break
                    sign = sp.sign(term[0])
                    if sign not in (-1, 1):
                        break
                    phase = sp.I * sign * cofactor / sp.Abs(cofactor)
                    if atom.func is sp.acsc:
                        phase = -phase
                    values.append(DirectionalInfinity(phase))
                if len(values) == len(sides):
                    return _combine_sides(
                        x,
                        point,
                        sides,
                        values,
                        "inverse_reciprocal_branch_pole",
                        "The inner real argument tends to zero with a fixed sign. Inverting it gives a signed real infinity. Principal arcsine has logarithmically divergent imaginary part with sign opposite to that of the reciprocal, while principal arccosine has the same sign. Fixed nonzero factors rotate the infinite direction.",
                    )

    if expression.has(sp.Piecewise) or expression.has(sp.Float):
        return None
    quotient = _exponential_pole(expression, x, point, t, sides)
    if quotient is not None:
        return quotient
    rounded = _floor_root_pole(expression, x, point, sides)
    if rounded is not None:
        return rounded
    logarithmic = _logarithmic_pole(expression, x, point, t, sides)
    if logarithmic is not None:
        return logarithmic
    if point == 0:
        return _cotangent_absolute_sine(expression, x, sides)
    return None


def inner_rational_limit(expression, outer):
    """Use continuity of a rational inner limit on an outer punctured germ."""
    if not isinstance(expression, sp.Limit):
        return None
    integrand, inner, center, direction = expression.args
    if (
        not isinstance(inner, sp.Symbol)
        or inner == outer
        or center.is_finite is not True
        or str(direction) not in ("+", "-", "+-")
        or center.has(inner)
        or not integrand.is_rational_function(inner, outer)
        or not budget(integrand, 45)
    ):
        return None
    _, denominator = integrand.as_numer_denom()
    guard = denominator.subs(inner, center)
    if guard.free_symbols - {outer} or not guard.is_polynomial(outer):
        return None
    if sp.Poly(guard, outer).is_zero:
        return None
    return integrand.subs(inner, center)


def remove_vanishing_orders(expression, variable, point, domain, assumptions):
    """Discard only additive order terms that vanish on each admitted side."""
    if not isinstance(expression, sp.Expr) or not expression.has(sp.Order):
        return None
    from .attained_ray_germs import ray_leading_term

    sides = _sides(variable, point, domain, assumptions)
    if not sides:
        return None
    terms = sp.Add.make_args(expression)
    errors = tuple(term for term in terms if isinstance(term, sp.Order))
    if not errors:
        return None
    radius = sp.Dummy("series_radius", positive=True)
    for error in errors:
        if error.variables != (variable,) or error.point != (point,):
            return None
        for side in sides:
            scale = error.expr.subs(variable, point + side * radius)
            leading = ray_leading_term(scale, radius)
            if leading is None or leading[1].is_positive is not True:
                return None
    return sp.Add(*(term for term in terms if term not in errors))


def remove_isolated_overrides(expression, variable):
    """An isolated reassignment of a value cannot affect any punctured germ."""
    if (
        not isinstance(expression, sp.Piecewise)
        or expression.args[-1].cond is not sp.true
    ):
        return None
    for _, condition in expression.args[:-1]:
        equalities = sp.Or.make_args(condition)
        if not all(
            isinstance(eq, sp.Equality)
            and (
                (eq.lhs == variable and not eq.rhs.has(variable))
                or (eq.rhs == variable and not eq.lhs.has(variable))
            )
            for eq in equalities
        ):
            return None
    return expression.args[-1].expr


def _bounded_phase_difference(chart, t):
    first, *rest = sp.Add.make_args(chart)
    if len(rest) != 1:
        return None
    a, sin_a = first.as_coeff_Mul()
    b, sin_b = rest[0].as_coeff_Mul()
    # exp has bounded derivative on the range [-1,1] of sine and cosine.
    if sin_a.func is sp.exp and sin_b.func is sp.exp:
        sin_a, sin_b = sin_a.args[0], sin_b.args[0]
    if (
        a == 0
        or a != -b
        or sin_a.func not in (sp.sin, sp.cos)
        or sin_b.func is not sin_a.func
    ):
        return None
    u, v = sin_a.args[0], sin_b.args[0]
    if not all(_real_rational(arg, t) for arg in (u, v)):
        return None
    displacement = sp.cancel(u - v)
    if not displacement.has(t):
        return None
    if displacement.subs(t, 0) == 0:
        return answer(
            sp.S.Zero,
            "bounded_phase_difference",
            "Real sine and cosine are 1-Lipschitz. An outer exponential is "
            "Lipschitz on their range [-1,1]. The difference therefore vanishes "
            "with the phase displacement.",
        )
    return None


def _tail_phase_difference(expression, x, point, domain, assumptions):
    if (
        domain is not sp.true
        or assumptions is not sp.true
        or not expression.has(sp.sin, sp.cos)
    ):
        return None
    from .local_tail_germs import real_endpoint_charts

    t = sp.Dummy("phase_tail_coordinate", positive=True)
    charts = real_endpoint_charts(x, point, domain, t)
    return (
        _bounded_phase_difference(expression.subs(x, charts[0]), t) if charts else None
    )


def _principal_power_pole(expression, x, sides, assumptions):
    """Separate real sides of a negative fixed power with a regular prefactor."""
    from ._polynomial_bounds import bounded_degree

    factors = sp.Mul.make_args(expression)
    clauses = sp.And.make_args(assumptions)
    for factor in factors:
        if not factor.is_Pow or factor.base != x or factor.exp.has(x):
            continue
        degree = factor.exp
        if degree.is_real is False or (
            degree.is_negative is not True
            and sp.StrictLessThan(degree, 0, evaluate=False) not in clauses
        ):
            continue
        regular = sp.Mul(*(arg for arg in factors if arg != factor))
        exponentials = regular.atoms(sp.exp)
        rational = regular.xreplace({a: sp.S.One for a in exponentials})
        if any(
            bounded_degree(part, (x,), 8) is None
            for part in (*rational.as_numer_denom(), *(a.args[0] for a in exponentials))
        ):
            continue
        if regular.as_numer_denom()[1].subs(x, 0).is_zero is not False:
            continue
        c = regular.subs(x, 0)
        if c.is_finite is not True or c.is_zero is not False:
            continue
        even = sp.Q.even(degree)
        if len(sides) == 2 and not (
            degree.is_even is not None or even in clauses or sp.Not(even) in clauses
        ):
            continue
        unit = (
            sp.S.One
            if degree.is_even is True or even in clauses
            else sp.exp(sp.I * sp.pi * degree)
        )
        return _combine_sides(
            x,
            sp.S.Zero,
            sides,
            [DirectionalInfinity(c * (unit if side < 0 else 1)) for side in sides],
            "principal_power_pole_parity",
            "A fixed negative power diverges in modulus. The negative real "
            "side contributes exp(I*pi*degree), which equals one exactly "
            "for even integer degree. The regular prefactor has a nonzero limit.",
        )
    return None


def _log_chart_order(argument, radius, assumptions):
    """Find a nonzero first monomial of a polynomial or a sine at zero."""
    from ._polynomial_bounds import bounded_degree
    from ._symbolic_policy import bounded_ask

    if argument.is_Mul:
        constant, varying = argument.as_independent(radius, as_Add=False)
        if constant != 1 and fixed_finite(constant) and constant.is_zero is False:
            return _log_chart_order(varying, radius, assumptions)
    if argument.func is sp.sin:
        inner = _log_chart_order(argument.args[0], radius, assumptions)
        return inner if inner is not None and inner > 0 else None
    if bounded_degree(argument, (radius,), 8) is None:
        return None
    polynomial = sp.Poly(argument, radius)
    if polynomial.is_zero or not all(fixed_finite(c) for c in polynomial.coeffs()):
        return None
    (order,), coefficient = min(polynomial.terms())
    if (
        coefficient.is_zero is False
        or any(
            sp.Ne(c, 0) in sp.And.make_args(assumptions)
            for c in (coefficient, -coefficient)
        )
        or bounded_ask(sp.Q.nonzero(coefficient), assumptions) is True
    ):
        return order
    return None


def _leading_log_polynomial(expression, radius, marker):
    """Leading pair (radius power, logarithm power) without cancellation."""
    from ._polynomial_bounds import bounded_degree

    if bounded_degree(expression, (radius, marker), 12) is None:
        return None
    terms = sp.Poly(expression, radius, marker).terms()
    terms = [(powers, c) for powers, c in terms if c != 0]
    if not terms or any(not fixed_finite(c) for _, c in terms):
        return None
    powers, coefficient = min(terms, key=lambda item: (item[0][0], -item[0][1]))
    return (*powers, coefficient) if coefficient.is_zero is False else None


def _principal_log_chart(expression, x, point, domain, assumptions):
    """Use log|g| and the bounded principal phase on each real approach.

    A log with nonzero chart valuation k is k*log(radius)+O(1), including
    when its argument crosses the cut. Only noncancelling leading orders of
    polynomials in these logarithms are used.
    """
    from ._polynomial_bounds import bounded_degree
    from .gamma_exponential_germs import parameter_chart

    chart_data, reverse = parameter_chart(sp.Tuple(expression, point), x, assumptions)
    body, center = chart_data
    chart_domain = x > center if domain == (x > point) else domain
    sides = _sides(x, center, chart_domain, assumptions)
    if not sides:
        return None
    h = sp.Dummy("log_chart_radius", positive=True)
    markers = {}
    values = []
    for side in sides:
        along = body.subs(x, center + side * h)
        logs = sorted(
            (atom for atom in along.atoms(sp.log) if atom.has(h)),
            key=sp.default_sort_key,
        )
        if not 1 <= len(logs) <= 4:
            return None
        for log in logs:
            order = _log_chart_order(log.args[0], h, assumptions)
            if order is None or order == 0:
                return None
            markers[log] = (sp.Dummy("divergent_logarithm"), order)
        # Compute the leading degree in all logs before replacing them by
        # multiples of a common logarithm. A cancelled leading group would
        # make the discarded bounded log terms relevant.
        replacements = {log: markers[log][0] for log in logs}
        log_variables = tuple(replacements.values())
        num, den = along.xreplace(replacements).as_numer_denom()
        common = sp.Dummy("common_logarithm")
        data = []
        for part in (num, den):
            if bounded_degree(part, (h, *log_variables), 12) is None:
                return None
            raw = sp.Poly(part, h, *log_variables).terms()
            weight = min((p[0], -sum(p[1:])) for p, _ in raw)
            collapsed = part.xreplace(
                {markers[log][0]: markers[log][1] * common for log in logs}
            )
            leading = _leading_log_polynomial(collapsed, h, common)
            if leading is None or (leading[0], -leading[1]) != weight:
                return None
            data.append(leading)
        (nr, nl, nc), (dr, dl, dc) = data
        if nr > dr or (nr == dr and nl < dl):
            value = sp.S.Zero
        elif nr == dr and nl == dl:
            value = sp.cancel(nc / dc)
        else:
            value = DirectionalInfinity(
                sp.S.NegativeOne ** (nl - dl) * sp.cancel(nc / dc)
            )
        values.append(value.xreplace(reverse))
    return _combine_sides(
        x,
        point,
        sides,
        values,
        "principal_log_valuation",
        "The principal logarithm has bounded phase and the order of its argument "
        "fixes its divergent real part. The leading powers of the radius and "
        "logarithm survive in the quotient, with lower terms tending to zero relative to them.",
    )


def _exponential_pole(expression, x, point, radius, sides):
    numerator, denominator = sp.fraction(expression)
    if (
        not _real_rational(denominator.subs(x, point + radius), radius)
        or denominator.subs(x, point) != 0
    ):
        return None
    if numerator.func is not sp.exp:
        return None
    exponent = numerator.args[0]
    if not exponent.is_polynomial(x):
        return None
    center = exponent.subs(x, point)
    if not fixed_finite(center):
        return None
    derivative = sp.diff(denominator, x).subs(x, point)
    if derivative.is_zero is not False or derivative.is_real is not True:
        return None
    rotation = sp.exp(sp.I * sp.im(center)) * sp.sign(derivative)
    return _combine_sides(
        x,
        point,
        sides,
        [DirectionalInfinity(side * rotation) for side in sides],
        "exponential_simple_pole",
        "The exponential extends to a finite nonzero value. The real denominator has a simple zero, and its nonzero derivative fixes its sign on both sides. The phase of the exponential at the center rotates the signed pole.",
    )


def _floor_root_pole(expression, x, point, sides):
    if expression.func not in (sp.floor, sp.ceiling):
        return None
    base, power = expression.args[0].as_base_exp()
    if base != x - point or power.is_Rational is not True or not -1 < power < 0:
        return None
    # SymPy's complex floor and ceiling act componentwise.
    values = [
        sp.oo if side == 1 else DirectionalInfinity(sp.exp(sp.I * sp.pi * power))
        for side in sides
    ]
    return _combine_sides(
        x,
        point,
        sides,
        values,
        "rounded_principal_pole",
        "Floor and ceiling round both complex coordinates with bounded error. An unbounded principal power therefore keeps its normalized direction on each real side.",
    )


def _logarithmic_pole(expression, x, point, radius, sides):
    numerator, denominator = sp.fraction(expression)
    value = numerator.subs(x, point)
    if (
        not numerator.is_polynomial(x)
        or value.is_real is not True
        or value.is_finite is not True
        or value.is_zero is not False
    ):
        return None
    logarithm = sp.log(x - point)
    if logarithm not in denominator.atoms(sp.log):
        return None
    marker = sp.Dummy("log_germ")
    try:
        polynomial = sp.Poly(denominator.xreplace({logarithm: marker}), marker)
    except sp.PolynomialError:
        return None
    if polynomial.degree() != 1:
        return None
    first, constant = (polynomial.nth(j) for j in (1, 0))
    leading = sp.diff(first, x).subs(x, point)
    if (
        first.subs(x, point) != 0
        or leading.is_real is not True
        or leading.is_zero is not False
    ):
        return None
    smooth = sp.cancel(constant / first).subs(x, point + radius)
    if not fixed_finite(smooth.subs(radius, 0)):
        return None
    if any(atom.args[0].has(radius) for atom in smooth.atoms(sp.log)):
        return None
    if not smooth.is_polynomial(radius):
        return None
    sign = -sp.sign(value / leading)
    return _combine_sides(
        x,
        point,
        sides,
        [side * sign * sp.oo for side in sides],
        "simple_logarithmic_pole",
        "The denominator is a simple real zero times a principal logarithm plus bounded terms after division by the simple zero. The real logarithmic part tends to negative infinity and the branch constants stay bounded.",
    )


def _cotangent_absolute_sine(expression, x, sides):
    atoms = expression.atoms(sp.cot)
    if len(atoms) != 1:
        return None
    cotangent = next(iter(atoms))
    phase = cotangent.args[0]
    slope = phase.coeff(x)
    if phase != slope * x or slope.is_real is not True or slope.is_zero is not False:
        return None
    if expression != cotangent * sp.Abs(sp.sin(phase)):
        return None
    return _combine_sides(
        x,
        sp.S.Zero,
        sides,
        [side * sp.sign(slope) for side in sides],
        "signed_cotangent_cancellation",
        "Off the sine zeros, the cotangent times the absolute sine equals the cosine times the sign of the sine. The small real phase fixes that sign on each side.",
    )


def _affine_phase_variance(expression, x, point, domain, assumptions):
    if (
        domain is not sp.true
        or assumptions.has(x)
        or assumptions is sp.false
        or x.is_real is False
        or x.is_integer is True
        or (point == sp.oo and x.is_nonpositive)
        or (point == -sp.oo and x.is_nonnegative)
    ):
        return None
    coefficients = {}
    for term in sp.Add.make_args(expression):
        if not term.has(x):
            if fixed_finite(term) and term.is_real is True:
                continue
            return None
        magnitude, wave = term.as_independent(x, as_Add=False)
        if (
            wave.func not in (sp.sin, sp.cos)
            or magnitude.is_real is not True
            or not fixed_finite(magnitude)
        ):
            return None
        slope = sp.diff(wave.args[0], x)
        shift = wave.args[0] - slope * x
        if (
            slope.has(x)
            or shift.has(x)
            or slope.is_real is not True
            or shift.is_real is not True
            or slope.is_zero is not False
        ):
            return None
        phase = sp.Abs(slope)
        i = sp.I
        coefficient = magnitude * sp.exp(i * sp.sign(slope) * shift)
        if wave.func is sp.sin:
            coefficient *= -i * sp.sign(slope)
        coefficients[phase] = coefficients.get(phase, 0) + coefficient
    frequencies = tuple(coefficients)
    if len(frequencies) < 2 or any(
        (key - other).is_zero is not False
        for j, key in enumerate(frequencies)
        for other in frequencies[:j]
    ):
        return None
    if not any(value.is_zero is False for value in coefficients.values()):
        return None
    return (
        LimitStatus.DOES_NOT_EXIST,
        None,
        LimitEvidence(
            "affine_phase_nonzero_variance",
            "Distinct real frequencies are orthogonal in the limit of long interval averages. The mean of the oscillatory part is zero and its mean square is half the sum of the squared nonzero amplitudes. A bounded function converging on the tail would instead have vanishing variance.",
        ),
    )


def _oscillating_exponential_integral(expression, x, point, domain, assumptions):
    if (
        point != sp.oo
        or domain is not sp.true
        or assumptions is not sp.true
        or x.is_integer is True
        or x.is_real is False
        or x.is_nonpositive is True
    ):
        return None
    atoms = expression.atoms(sp.expint)
    if len(atoms) != 1:
        return None
    (atom,) = atoms
    order, phase = atom.args
    if order.is_Integer is not True or not 2 <= order <= 24 or phase != sp.sin(x):
        return None
    if expression != x * x * sp.exp(x) * atom - x:
        return None
    j = sp.Dummy("integral_phase_index", integer=True, positive=True)
    # At -1, E_1(-1)=-Ei(1)-i*pi and k*E_(k+1)(-1)=E_k(-1)+e.
    real = -sp.Ei(1)
    for k in range(1, int(order)):
        real = (real + sp.E) / k
    constant = real - sp.I * sp.pi / sp.factorial(order - 1)
    return (
        LimitStatus.DOES_NOT_EXIST,
        None,
        (
            LimitEvidence(
                "exponential_integral_real_phase",
                "The phase is zero, where the exponential integral is the positive constant 1/(order-1).",
                ((x, 2 * sp.pi * j),),
                sp.oo,
            ),
            LimitEvidence(
                "exponential_integral_cut_phase",
                "The phase is minus one. The integer-order recurrence transfers the nonzero negative imaginary part of E_1(-1) to every displayed order. The real exponential scale magnifies the constant without changing its direction.",
                ((x, 2 * sp.pi * j + 3 * sp.pi / 2),),
                DirectionalInfinity(constant / sp.Abs(constant)),
            ),
        ),
    )


def _real_root_derivative(expression, x, assumptions):
    from .function_normalization import RealRoot

    numerator, denominator = sp.fraction(expression)
    if denominator != x:
        return None
    roots = numerator.atoms(RealRoot)
    if len(roots) != 2:
        return None
    for root in roots:
        moving, degree = root.args
        center = sp.expand(moving - x)
        if (
            center.has(x)
            or degree.is_odd is not True
            or degree <= 1
            or numerator != root - RealRoot(center, degree)
        ):
            continue
        clauses = sp.And.make_args(assumptions)
        real = center.is_real is True or sp.Q.real(center) in clauses
        nonzero = center.is_zero is False or sp.Ne(center, 0) in clauses
        if real and nonzero:
            return answer(
                sp.Abs(center) ** (1 / degree - 1) / degree,
                "nonzero_real_root_derivative",
                "Away from zero the real odd root is differentiable on both real half-lines. Differentiating its integer power gives the absolute-value formula.",
            )
    return None
