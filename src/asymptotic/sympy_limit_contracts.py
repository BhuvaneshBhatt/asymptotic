"""Domain-preserving preparation for the optional SymPy limit fallback."""

import sympy as sp
from mpmath.libmp import prec_to_dps

from ._polynomial_bounds import bounded_degree


def represented_numbers(expr, point):
    """Freeze Float atoms at their represented values before SymPy's nsimplify."""
    floats = expr.atoms(sp.Float) | point.atoms(sp.Float)
    mapping = {value: sp.Rational(value) for value in floats}
    return (
        expr.xreplace(mapping),
        point.xreplace(mapping),
        max((prec_to_dps(value._prec) for value in floats), default=0),
    )


def restore_inexact(value, precision):
    """Return finite numeric fallback values at the supplied Float precision."""
    if (
        precision
        and value.is_number is True
        and value.is_finite is True
        and not value.has(sp.AccumBounds)
    ):
        return (
            sp.Float(0, precision) if value.is_zero is True else value.evalf(precision)
        )
    return value


def principal_power_nodes(expr, variable):
    """Find nested powers for which denesting can change a principal branch."""
    return tuple(
        power
        for power in expr.atoms(sp.Pow)
        if power.base.is_Pow
        and power.base.has(variable)
        and power.exp.is_integer is not True
        and (
            power.base.exp.is_extended_real is not True
            or (
                power.base.exp.has(variable)
                and power.base.exp.is_integer is not True
                and power.base.base.is_positive is not True
            )
        )
    )


def denest_positive_powers(expr, x, point, domain):
    """Combine nested exponents where the inner power has a real logarithm.

    An eventually positive base and real inner exponent give
    log(base**inner) = inner*log(base) on every admitted chart.
    """
    from .local_tail_germs import rational_order, real_endpoint_charts

    powers = principal_power_nodes(expr, x)
    if not powers:
        return expr
    h = sp.Dummy("positive_power_radius", positive=True)
    charts = real_endpoint_charts(x, point, domain, h)
    if not charts:
        return expr

    def order_on_chart(value):
        if any(
            bounded_degree(part, (h,), 10) is None for part in value.as_numer_denom()
        ):
            return None
        return rational_order(value, h)

    def positive(value):
        if value.is_positive is True:
            return True
        if value.func is sp.log:
            data = order_on_chart(value.args[0])
            return data is not None and data[0] < 0 and data[1].is_positive is True
        data = order_on_chart(value)
        return data is not None and data[1].is_positive is True

    replacements = {}
    for power in powers:
        inner = power.base
        if all(
            inner.exp.subs(x, chart).is_real is True
            and positive(inner.base.subs(x, chart))
            for chart in charts
        ):
            replacements[power] = inner.base ** (inner.exp * power.exp)
    return expr.xreplace(replacements)


def principal_power_envelope(expr, x, point, domain, assumptions):
    """Certify nested powers using their principal arguments.

    Imaginary powers of a positive base have bounded outer modulus. For a
    negative real base and real exponents, a vanishing outer exponent
    suppresses the wrapped phase, leaving the positive modulus.
    """
    from .compact_limit_germs import answer
    from .local_tail_germs import rational_order, real_endpoint_charts

    nodes = principal_power_nodes(expr, x)
    if len(nodes) != 1 or assumptions is not sp.true or expr.has(sp.Float):
        return None
    power = nodes[0]
    inner = power.base
    if power not in sp.Mul.make_args(expr):
        return None
    weight = sp.Mul(*(factor for factor in sp.Mul.make_args(expr) if factor != power))
    radius = sp.Dummy("principal_power_radius", positive=True)
    charts = real_endpoint_charts(x, point, domain, radius)
    rates = (inner.exp / sp.I, power.exp / sp.I)
    imaginary_powers = all(
        not rate.has(x) and rate.is_finite is True and rate.is_real is True
        for rate in rates
    )
    combined = sp.cancel(inner.exp * power.exp)
    real_powers = (
        weight == 1
        and inner.exp.is_real is True
        and power.exp.is_real is True
        and combined.is_Rational is True
    )
    values = []
    for chart in charts:
        base = inner.base.subs(x, chart)
        if any(
            bounded_degree(part, (radius,), 10) is None
            for part in base.as_numer_denom()
        ):
            return None
        base_order = rational_order(base, radius)
        if base_order is None:
            return None
        if imaginary_powers and base_order[1].is_positive is True:
            scale = rational_order(weight.subs(x, chart), radius)
            if scale is None or scale[0] == 0:
                return None
            if scale[0] > 0:
                values.append(sp.S.Zero)
            elif scale[1].is_positive is True:
                values.append(sp.oo)
            elif scale[1].is_negative is True:
                values.append(-sp.oo)
            else:
                return None
        elif real_powers and base_order[1].is_negative is True:
            exponent = rational_order(power.exp.subs(x, chart), radius)
            if exponent is None or exponent[0] <= 0:
                return None
            order = base_order[0] * combined
            values.append(
                sp.S.Zero
                if order > 0
                else sp.oo
                if order < 0
                else (-base_order[1]) ** combined
            )
        else:
            return None
    if not values or any(value != values[0] for value in values):
        return None
    statement = (
        "The inner power has unit modulus. Its principal argument is bounded, "
        "so the outer imaginary power is bounded above and away from zero. "
        "The real weight determines the limit on every chart."
        if imaginary_powers
        else "The principal phase of the inner power stays bounded and the "
        "outer exponent tends to zero. The positive modulus has the "
        "combined exponent, so its leading rational order determines the limit."
    )
    return answer(
        values[0],
        "principal_power_envelope",
        statement,
    )


def principal_cut_chart(expr, variable, point, direction, *, require_rewrite=False):
    """Use exact local identities for the approached principal branch.

    The returned coordinate is positive and tends to zero. A moving complex
    argument must have rational real and imaginary coordinates with certified
    signs. In particular, the eventual imaginary sign is tested before taking
    the real-part limit on the negative cut.
    """
    from .local_tail_germs import rational_order

    h = sp.Dummy("argument_chart_radius", positive=True)
    if point in (sp.oo, -sp.oo):
        chart = sp.sign(point) / h
    elif point.is_real is True and point.is_finite is True:
        chart = point + (-h if direction == "-" else h)
    else:
        return None
    along = expr.subs(variable, chart)
    rotations = {}
    for atom in along.atoms(sp.atan, sp.asinh):
        argument = atom.args[0]
        center = sp.I * argument.subs(h, 0)
        if center.is_real is True and (sp.Abs(center) - 1).is_positive is True:
            target = sp.atanh if atom.func is sp.atan else sp.asin
            rotations[atom] = -sp.I * target(sp.I * argument)
    along = along.xreplace(rotations)
    replacements = {}
    for atom in along.atoms(sp.arg, sp.asin, sp.acos, sp.acosh, sp.atanh):
        if not atom.has(h):
            continue
        argument = atom.args[0]
        a, b = map(sp.expand_mul, argument.as_real_imag())
        if atom.func is not sp.arg:
            center = argument.subs(h, 0)
            if (
                center.is_real is not True
                or (sp.Abs(center) - 1).is_positive is not True
                or (b == 0 and atom.func in (sp.asin, sp.acos))
            ):
                continue
        if any(
            bounded_degree(part, (h,), 12) is None
            for coefficient in (a, b)
            for part in coefficient.as_numer_denom()
        ):
            return None
        real = rational_order(a, h)
        imaginary = rational_order(b, h)
        if atom.func is not sp.arg:
            if b == 0:
                side = sp.S.One if atom.func is sp.acosh else -sp.sign(center)
            elif imaginary is not None and imaginary[1].is_zero is False:
                side = sp.sign(imaginary[1])
            else:
                return None
            if side not in (-1, 1):
                return None
            if atom.func is sp.acosh:
                if center.is_positive is True:
                    replacements[atom] = sp.log(argument + sp.sqrt(argument**2 - 1))
                else:
                    replacements[atom] = (
                        sp.log(-argument + sp.sqrt(argument**2 - 1))
                        + side * sp.I * sp.pi
                    )
                continue
            if atom.func is sp.atanh:
                replacements[atom] = (
                    sp.log((1 + argument) / (argument - 1)) + side * sp.I * sp.pi
                ) / 2
                continue
            positive_center_argument = sp.sign(center) * argument
            # The radicand and logarithm argument at the center are positive.
            # Their Taylor germs therefore retain all the scaled cut defects.
            value = (
                -side
                * sp.I
                * sp.log(
                    positive_center_argument + sp.sqrt(positive_center_argument**2 - 1)
                )
            )
            if center.is_negative is True:
                value += sp.pi
            replacements[atom] = value if atom.func is sp.acos else sp.pi / 2 - value
            continue
        if a == 0:
            if imaginary is None or imaginary[1].is_zero is not False:
                return None
            value = sp.sign(imaginary[1]) * sp.pi / 2
        elif real is None:
            return None
        elif real[1].is_positive is True:
            value = sp.atan(b / a)
        elif real[1].is_negative is True:
            if b == 0:
                value = sp.pi
            elif imaginary is None or not (
                imaginary[1].is_positive is True or imaginary[1].is_negative is True
            ):
                return None
            else:
                value = sp.atan(b / a) + sp.sign(imaginary[1]) * sp.pi
        else:
            return None
        replacements[atom] = value
    if require_rewrite and not replacements:
        return None
    return along.xreplace(replacements), h


def inverse_trig_cut_certificate(expr, x, point, domain, assumptions):
    """Resolve admitted real sides of inverse-trig or inverse-hyperbolic cuts."""
    from ._symbolic_policy import bounded_limit
    from .limit_models import LimitEvidence, LimitStatus
    from .local_tail_germs import real_endpoint_charts

    if (
        not expr.has(sp.acos, sp.asin, sp.acosh, sp.atanh, sp.atan, sp.asinh)
        or assumptions is not sp.true
        or point.is_finite is not True
        or expr.has(sp.Float)
        or sp.count_ops(expr) > 48
    ):
        return None
    h = sp.Dummy("inverse_trig_chart", positive=True)
    n = sp.Dummy("inverse_trig_index", positive=True, integer=True)
    evidence = []
    for approach in real_endpoint_charts(x, point, domain, h):
        direction = "-" if approach == point - h else "+"
        chart = principal_cut_chart(expr, x, point, direction, require_rewrite=True)
        if chart is None:
            return None
        model, radius = chart
        value = bounded_limit(model, radius, 0)
        if value is None or value.has(sp.AccumBounds):
            return None
        evidence.append(
            LimitEvidence(
                "principal_inverse_trig_cut",
                "The signed imaginary part selects an exact analytic identity on "
                "the punctured side of the principal cut.",
                ((x, approach.subs(h, 1 / n)),),
                value=value,
            )
        )
    if not evidence:
        return None
    value = evidence[0].value
    if len(evidence) == 2 and evidence[1].value != value:
        if sp.expand_mul(evidence[1].value - value).is_zero is not False:
            return None
        return LimitStatus.DOES_NOT_EXIST, None, tuple(evidence)
    return LimitStatus.PROVED, value, tuple(evidence)


def oscillatory_power_envelope(expr, x, point, domain, assumptions):
    """Use uniform real trigonometric bounds before taking a variable power."""
    from .compact_limit_germs import answer
    from .local_tail_germs import rational_order, real_endpoint_charts

    if (
        not expr.is_Pow
        or not expr.exp.has(sp.sin, sp.cos)
        or assumptions is not sp.true
        or expr.has(sp.Float)
        or sp.count_ops(expr) > 40
    ):
        return None
    exponent = sp.expand_mul(expr.exp)
    center = sp.S.Zero
    amplitude = sp.S.Zero
    for term in sp.Add.make_args(exponent):
        coefficient, wave = term.as_independent(x, as_Add=False)
        if coefficient.is_real is not True or coefficient.is_finite is not True:
            return None
        if wave == 1:
            center += coefficient
        elif wave.func in (sp.sin, sp.cos) and wave.args[0].is_real is True:
            amplitude += sp.Abs(coefficient)
        else:
            return None
    sign = sp.sign(center) if (sp.Abs(center) - amplitude).is_positive else None
    if sign not in (-1, 1):
        return None
    h = sp.Dummy("power_envelope_radius", positive=True)
    charts = real_endpoint_charts(x, point, domain, h)
    values = []
    for chart in charts:
        base = expr.base.subs(x, chart)
        if any(
            bounded_degree(part, (h,), 10) is None for part in base.as_numer_denom()
        ):
            return None
        data = rational_order(base, h)
        if data is None or data[0] == 0 or data[1].is_positive is not True:
            return None
        values.append(sp.S.Zero if sign * data[0] > 0 else sp.oo)
    if not values or any(value != values[0] for value in values):
        return None
    return answer(
        values[0],
        "bounded_oscillatory_exponent",
        "The exponent is uniformly separated from zero with fixed sign, "
        "so the signed logarithm of the positive base determines the limit.",
    )


def cancel_exponential_waves(expr, variable):
    """Expose exact Euler cancellations without expanding arbitrary functions."""
    if not expr.has(sp.exp) or not expr.has(sp.sin, sp.cos):
        return expr
    waves = [wave for wave in expr.atoms(sp.sin, sp.cos) if wave.has(variable)]
    if not waves or len(waves) > 4 or sp.count_ops(expr) > 40:
        return expr
    model = sp.expand_mul(expr.xreplace({wave: wave.rewrite(sp.exp) for wave in waves}))
    return model if sp.count_ops(model) < sp.count_ops(expr) else expr


def affine_inverse_cosine_power(expr, x, point, domain, assumptions):
    """Classify a real affine approach to a negative power of principal acos."""
    if (
        not expr.is_Pow
        or expr.base.func is not sp.acos
        or expr.exp.is_Rational is not True
        or expr.exp >= 0
        or point in (sp.oo, -sp.oo)
        or x.is_real is False
        or x.is_integer is True
        or assumptions.has(x)
        or sp.count_ops(expr) > 35
    ):
        return None

    from ._symbolic_policy import bounded_ask, bounded_assumption_entails
    from .compact_limit_germs import answer
    from .fixed_ray_branch_germs import DirectionalInfinity
    from .limit_models import LimitEvidence, LimitStatus

    def real(value):
        return (
            value.is_real is True or bounded_ask(sp.Q.real(value), assumptions) is True
        )

    if not real(point):
        return None
    argument = expr.base.args[0]
    if bounded_degree(argument, (x,), 1) != 1:
        return None
    slope = sp.diff(argument, x)
    center = argument.subs(x, point)
    if not real(slope) or not real(center):
        return None
    sides = (
        [1, -1]
        if domain is sp.true
        else ([1] if domain == (x > point) else [-1] if domain == (x < point) else [])
    )
    if x.is_nonnegative is True:
        if point == 0:
            sides = [side for side in sides if side > 0]
        elif bounded_ask(sp.Q.positive(point), assumptions) is not True:
            return None
    if x.is_nonpositive is True:
        if point == 0:
            sides = [side for side in sides if side < 0]
        elif bounded_ask(sp.Q.negative(point), assumptions) is not True:
            return None
    if not sides:
        return None
    seam = sp.Eq(center, 1)
    if (
        seam is sp.false
        or bounded_assumption_entails(sp.Not(seam), assumptions) is True
    ):
        return answer(
            sp.acos(center) ** expr.exp,
            "real_inverse_cosine_continuity",
            "The affine argument stays real, and principal acos is continuous "
            "on the real line with a nonzero value at this center.",
        )
    if (
        seam is not sp.true
        and bounded_assumption_entails(seam, assumptions) is not True
    ):
        return None
    sign = sp.sign(slope)
    if sign not in (-1, 1):
        if bounded_ask(sp.Q.positive(slope), assumptions) is True:
            sign = 1
        elif bounded_ask(sp.Q.negative(slope), assumptions) is True:
            sign = -1
        else:
            return None
    count = sp.Dummy("inverse_cosine_endpoint_index", positive=True, integer=True)
    evidence = tuple(
        LimitEvidence(
            "real_inverse_cosine_endpoint_power",
            "Near one, acos has a square-root zero. The real lower side has "
            "positive phase; the principal real upper side has phase pi/2.",
            ((x, point + side / count),),
            DirectionalInfinity(
                sp.exp(sp.I * sp.pi * expr.exp / 2) if side * sign > 0 else 1
            ),
        )
        for side in sides
    )
    if len(evidence) == 2 and evidence[0].value != evidence[1].value:
        return LimitStatus.DOES_NOT_EXIST, None, evidence
    return LimitStatus.PROVED, evidence[0].value, evidence
