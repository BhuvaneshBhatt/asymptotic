"""Limits from convergent integral definitions, with explicit real domains."""

import sympy as sp

from ._polynomial_bounds import bounded_degree, bounded_expansion_width
from .elementary_limit_germs import answer, rational_value
from .local_tail_germs import rational_order
from .special_function_limit_germs import linear_in
from .special_functions import FresnelF, FresnelG


def _positive_real_rational_tail(argument, x):
    if not argument.is_rational_function(x):
        return False
    try:
        polynomials = tuple(sp.Poly(p, x) for p in sp.fraction(sp.cancel(argument)))
    except sp.PolynomialError:
        return False
    return (
        all(
            coefficient.is_real is True
            for polynomial in polynomials
            for coefficient in polynomial.all_coeffs()
        )
        and rational_value(argument, x, sp.oo) is sp.oo
    )


def laplace_endpoint_certificate(expr, x, point, domain, assumptions):
    """Evaluate rationally scaled endpoint moments with a global error bound.

    Accept one integral on the positive half-line with a positive divergent
    rational rate and a rational weight independent of the rate variable.
    Nonnegative denominator coefficients with a positive constant term give
    a global lower bound for the weight denominator.
    """
    if (
        point is not sp.oo
        or domain is not sp.S.true
        or assumptions is not sp.S.true
        or not expr.has(sp.Integral)
        or expr.has(sp.Float)
        or sp.count_ops(expr) > 65
        or bounded_expansion_width(expr, 80) > 80
    ):
        return None
    integrals = expr.atoms(sp.Integral)
    if len(integrals) != 1:
        return None
    integral = next(iter(integrals))
    if len(integral.limits) != 1 or integral.limits[0][1:] != (0, sp.oo):
        return None
    u = integral.variables[0]
    factors = sp.Mul.make_args(integral.function)
    exponentials = [factor for factor in factors if factor.func is sp.exp]
    if len(exponentials) != 1:
        return None
    kernel = exponentials[0]
    rate = -kernel.args[0] / u
    if rate.has(u) or not rate.has(x):
        return None
    weight = sp.Mul(*(factor for factor in factors if factor != kernel))
    if weight.has(x):
        return None
    numerator, denominator = weight.as_numer_denom()
    rational = all(
        bounded_degree(part, (u,), 12) is not None for part in (numerator, denominator)
    )
    if rational:
        p, q = (sp.Poly(part, u) for part in (numerator, denominator))
        if q.nth(0).is_negative is True:
            p, q = -p, -q
        q0 = q.nth(0)
        if (
            q0.is_positive is not True
            or any(
                c.is_nonnegative is not True or c.is_finite is not True
                for c in q.all_coeffs()
            )
            or any(
                c.is_real is not True or c.is_finite is not True for c in p.all_coeffs()
            )
        ):
            return None
    else:
        # A real trigonometric polynomial in affine phases has globally
        # bounded derivatives of every fixed order.
        waves = weight.atoms(sp.sin, sp.cos)
        if not waves or len(waves) > 4:
            return None
        markers = {atom: sp.Dummy("moment_wave") for atom in waves}
        body = weight.xreplace(markers)
        if body.has(u) or bounded_degree(body, tuple(markers.values()), 4) is None:
            return None
        if any(
            bounded_degree(atom.args[0], (u,), 1) is None
            or any(
                c.is_real is not True or c.is_finite is not True
                for c in sp.Poly(atom.args[0], u).coeffs()
            )
            for atom in waves
        ) or any(
            c.is_finite is not True for c in sp.Poly(body, *markers.values()).coeffs()
        ):
            return None
    parts = linear_in(expr, integral)
    if parts is None:
        return None
    multiplier, offset = parts
    t = sp.Dummy("reciprocal_laplace_rate", positive=True)
    inverse_rate, scale, offset = (
        form.subs(x, 1 / t) for form in (1 / rate, multiplier, offset)
    )
    if any(
        bounded_degree(part, (t,), 12) is None
        for form in (inverse_rate, scale, offset)
        for part in form.as_numer_denom()
    ):
        return None
    decay, scale_order = rational_order(inverse_rate, t), rational_order(scale, t)
    if (
        decay is None
        or decay[0] <= 0
        or decay[1].is_positive is not True
        or scale_order is None
    ):
        return None
    order = max(0, (-scale_order[0]) // decay[0] - 1)
    if order > 6:
        return None
    coefficients = []
    for k in range(order + 1):
        if rational:
            correction = sum(q.nth(j) * coefficients[k - j] for j in range(1, k + 1))
            coefficients.append((p.nth(k) - correction) / q0)
        else:
            coefficients.append(sp.diff(weight, u, k).subs(u, 0) / sp.factorial(k))
    moments = sum(
        coefficient * sp.factorial(k) * inverse_rate ** (k + 1)
        for k, coefficient in enumerate(coefficients)
    )
    value = rational_value(scale * moments + offset, t, 0)
    if value is None:
        return None
    # The rational remainder is controlled by a polynomial via q>=q(0).
    # The wave remainder uses the global bound on the next derivative.
    return answer(
        value,
        "laplace_endpoint_moments",
        f"The degree-{order} Taylor polynomial is integrated by factorial moments. "
        f"A global Taylor bound controls the residual by u**{order + 1} times "
        f"a polynomial in u. Its integrated error is O(rate**(-{order + 2})), "
        "which vanishes after multiplication by the recorded scale.",
    )


def reduce_finite_elementary_integrals(expr, x):
    """Apply exact antiderivatives on finite intervals of analytic integrands."""
    if not expr.has(sp.Integral) or sp.count_ops(expr) > 60:
        return expr
    replacements = {}
    coordinate = sp.Dummy("finite_integral_coordinate", real=True)
    for integral in expr.atoms(sp.Integral):
        if not integral.has(x) or len(integral.limits) != 1:
            continue
        limits = integral.limits[0]
        if len(limits) != 3:
            continue
        u, lower, upper = limits
        if u == x or any(
            end.has(u)
            or end.subs(x, coordinate).is_finite is not True
            or end.subs(x, coordinate).is_real is not True
            for end in (lower, upper)
        ):
            continue
        integrand = integral.function
        if bounded_degree(integrand, (u,), 8) is not None:
            terms = sp.Poly(integrand, u).terms()
            if any(c.subs(x, coordinate).is_finite is not True for _, c in terms):
                continue
            primitive = sum(c * u ** (d + 1) / (d + 1) for (d,), c in terms)
        else:
            coefficient, kernel = integrand.as_independent(u, as_Add=False)
            head = kernel.func
            if (
                head not in (sp.sin, sp.cos, sp.exp)
                or bounded_degree(kernel.args[0], (u,), 1) is None
            ):
                continue
            phase = kernel.args[0]
            slope = sp.diff(phase, u)
            if (
                slope.has(x)
                or slope.is_zero is not False
                or slope.is_finite is not True
                or coefficient.subs(x, coordinate).is_finite is not True
                or phase.subs({x: coordinate, u: coordinate}).is_finite is not True
            ):
                continue
            base = {sp.sin: -sp.cos(phase), sp.cos: sp.sin(phase), sp.exp: kernel}
            primitive = coefficient * base[head] / slope
        replacements[integral] = primitive.subs(u, upper) - primitive.subs(u, lower)
    return expr.xreplace(replacements)


def rescaled_integral_certificate(expr, x, point, domain, assumptions):
    """Use an exact moving-endpoint substitution or a growing Gaussian chart."""
    if (
        not expr.has(sp.Integral)
        or expr.has(sp.Float)
        or assumptions is not sp.true
        or sp.count_ops(expr) > 60
    ):
        return None
    atoms = expr.atoms(sp.Integral)
    if len(atoms) != 1:
        return None
    integral = next(iter(atoms))
    if len(integral.limits) != 1 or len(integral.limits[0]) != 3:
        return None
    u, lower, upper = integral.limits[0]
    parts = linear_in(expr, integral)
    if lower != 0 or parts is None or parts[1] != 0:
        return None
    scale = parts[0]
    t = sp.Dummy("rescaled_integrand", real=True)
    if (
        upper.has(x)
        and not upper.free_symbols - {x}
        and all(
            bounded_degree(part, (x,), 10) is not None
            and all(
                c.is_real is True and c.is_finite is True
                for c in sp.Poly(part, x).all_coeffs()
            )
            for part in upper.as_numer_denom()
        )
    ):
        # Retain the Jacobian and the external weight together. A homogeneous
        # factor in the integrand can cancel more than one power of the endpoint.
        pulled = scale * upper * integral.function.subs(u, t * upper)
        if bounded_expansion_width(pulled, 128) > 128:
            return None
        model = sp.cancel(pulled)
        if model.has(x) or model.has(sp.nan, sp.zoo):
            return None
        from ._symbolic_policy import bounded_definite_integral

        value = bounded_definite_integral(model, t, 0, 1)
        if value is not None:
            return answer(
                value,
                "exact_moving_integral_chart",
                "The substitution u=upper*t exactly cancels the external scale "
                "and maps the integral to the fixed unit interval.",
            )
    if (
        point is not sp.oo
        or domain is not sp.true
        or upper.has(x)
        or upper.is_positive is not True
        or upper.is_finite is not True
        or integral.function.func is not sp.exp
    ):
        return None
    c, power = scale.as_coeff_exponent(x)
    if c.has(x) or c.is_positive is not True or power.is_positive is not True:
        return None
    phase = sp.cancel(-integral.function.args[0].subs(u, t / scale))
    coefficient, degree = phase.as_coeff_exponent(t)
    if (
        phase.has(x)
        or coefficient.has(t)
        or coefficient.is_positive is not True
        or degree.is_Integer is not True
        or degree <= 0
    ):
        return None
    return answer(
        sp.gamma(1 / degree) / (degree * coefficient ** (1 / degree)),
        "growing_integral_dilation",
        "The positive dilation sends the upper endpoint to infinity and exactly "
        "cancels the scale. Monotone convergence gives the full Gamma integral.",
    )


def gaussian_log_moment_certificate(expr, x, point, domain, assumptions):
    """Evaluate the erf/log cancellation as a convergent Gaussian log moment."""
    if (
        (point is not sp.oo and not (point == 0 and x.is_positive is True))
        or domain is not sp.S.true
        or assumptions is sp.S.false
        or assumptions.has(x)
        or x.is_real is False
        or sp.count_ops(expr) > 65
    ):
        return None
    atoms = expr.atoms(sp.hyper)
    if len(atoms) != 1:
        return None
    atom = next(iter(atoms))
    if tuple(map(tuple, atom.args[:2])) != (
        (sp.S.Half, sp.S.Half),
        (sp.Rational(3, 2), sp.Rational(3, 2)),
    ):
        return None
    errors = expr.atoms(sp.erf, sp.erfinv)
    if len(errors) != 1:
        return None
    error = next(iter(errors))
    argument = error if error.func is sp.erfinv else error.args[0]
    inverse = argument.func is sp.erfinv
    exterior = False
    if inverse:
        from .local_tail_germs import budget

        if not budget(expr, 65) or point != 0 or x.is_positive is not True:
            return None
        delta = 1 - argument.args[0]
        if rational_value(delta, x, 0) != 0:
            return None
        leading = rational_order(delta, x)
        if leading is None or leading[0] <= 0:
            return None
        exterior = leading[1].is_negative is True
    elif point is not sp.oo or not _positive_real_rational_tail(argument, x):
        return None
    if sp.cancel(atom.args[2] + argument**2) != 0:
        return None
    data = linear_in(expr, atom)
    if data is None:
        return None
    coefficient, rest = data
    scale = sp.cancel(-coefficient * sp.sqrt(sp.pi) / (2 * argument))
    remainder = sp.expand_mul(
        rest
        - scale * sp.log(argument) * (argument.args[0] if inverse else sp.erf(argument))
    )
    amplitude = rational_value(scale, x, point)
    baseline = rational_value(remainder, x, point)
    if any(
        value is None or value.is_finite is not True for value in (amplitude, baseline)
    ):
        return None
    value = baseline - amplitude * (sp.log(2) + sp.EulerGamma / 2)
    continuation = (
        " For the exterior branch, write L=-log|delta| and theta=arg(delta). "
        "The uniform erfc expansion in the right sector gives a unique local "
        "inverse with u**2=L-log(L)/2-log(pi)/2-i*theta+O(log(L)/L), "
        "uniformly for |theta|<=pi. Indeed the logarithmic equation differs "
        "from its linear part by O(log(L)/L) on a fixed disk about that center, "
        "so Rouche's theorem continues the positive root at theta=0 to either lip. "
        "The Gaussian contour from Re(u) to u has a vanishing integral."
        if exterior
        else " The real argument or positive inverse branch tends to positive infinity."
    )
    return answer(
        value,
        "inverse_gaussian_log_moment"
        if inverse
        else "gaussian_log_moment_cancellation",
        "Termwise integration and integration by parts identify the combination "
        "with the Gaussian integral of log(t) on the principal branch. The "
        "integral along the positive real line is digamma(1/2)/2. Finite "
        "rational coefficient limits preserve this moment." + continuation,
    )


def fresnel_auxiliary_tail_certificate(expr, x, point, domain, assumptions):
    """Transfer the real Fresnel auxiliary tail through finite rational weights."""
    if (
        point is not sp.oo
        or domain is not sp.S.true
        or assumptions is sp.S.false
        or assumptions.has(x)
        or x.is_real is False
        or sp.count_ops(expr) > 50
    ):
        return None
    atoms = expr.atoms(FresnelF, FresnelG)
    if not atoms:
        return None
    transformed = expr
    for atom in atoms:
        if not _positive_real_rational_tail(atom.args[0], x):
            return None
        data = linear_in(transformed, atom)
        if data is None:
            return None
        coefficient, transformed = data
        value = rational_value(coefficient, x, sp.oo)
        if value is None or value.is_finite is not True:
            return None
    value = rational_value(transformed, x, sp.oo)
    if value is None or value.is_finite is not True:
        return None
    return answer(
        value,
        "fresnel_auxiliary_real_tail",
        "DLMF 7.5.3-7.5.4 express each auxiliary function as a bounded real sine/cosine combination of C(y)-1/2 and S(y)-1/2. Both differences tend to zero as real y tends to +infinity (DLMF 7.12). Positive rational argument tails and finite rational weights preserve convergence; their poles are eventually avoided.",
    )


def appell_integral_continuity_certificate(expr, x, point, domain, assumptions):
    """Use Euler's F1 integral on real argument charts strictly below one."""
    point = sp.sympify(point)
    if (
        point.is_finite is not True
        or point.is_real is not True
        or domain is not sp.S.true
        or assumptions is sp.S.false
        or assumptions.has(x)
        or x.is_real is False
        or sp.count_ops(expr) > 60
    ):
        return None
    atoms = expr.atoms(sp.appellf1)
    if len(atoms) != 1:
        return None
    atom = next(iter(atoms))
    a, b1, b2, c, u, v = atom.args
    if (
        any(
            p.has(x) or p.is_real is not True or p.is_finite is not True
            for p in (a, b1, b2, c)
        )
        or a.is_positive is not True
        or (c - a).is_positive is not True
    ):
        return None
    targets = []
    for argument in (u, v):
        if not argument.is_rational_function(x):
            return None
        numerator, denominator = sp.fraction(sp.cancel(argument))
        try:
            polynomials = (sp.Poly(numerator, x), sp.Poly(denominator, x))
        except sp.PolynomialError:
            return None
        if any(
            coefficient.is_real is not True
            for p in polynomials
            for coefficient in p.all_coeffs()
        ):
            return None
        target = argument.subs(x, point)
        if target.is_finite is not True or (1 - target).is_positive is not True:
            return None
        targets.append(target)
    data = linear_in(expr, atom)
    if data is None:
        return None
    coefficient, rest = data
    # Outside F1 only rational expressions and positive-centered radicals are
    # admitted; substituting arbitrary functions could conceal a discontinuity.
    for term in (coefficient, rest):
        for function in term.atoms(sp.Function):
            if function.has(x):
                return None
        for power in term.atoms(sp.Pow):
            if power.exp.is_Integer is not True and power.has(x):
                if (
                    power.exp.has(x)
                    or power.base.subs(x, point).is_positive is not True
                ):
                    return None
        value = term.subs(x, point)
        if value.is_finite is not True:
            return None
    value = coefficient.subs(x, point) * sp.appellf1(
        a, b1, b2, c, *targets
    ) + rest.subs(x, point)
    return answer(
        value,
        "appell_euler_integral_continuity",
        "Euler's F1 integral (DLMF 16.15.1) has weight t^(a-1)*(1-t)^(c-a-1), integrable for c>a>0. Both real arguments stay strictly below one, so their factors are uniformly bounded near the target. Dominated convergence proves continuity. The outside rational and positive-centered radical factors are continuous and finite.",
    )
