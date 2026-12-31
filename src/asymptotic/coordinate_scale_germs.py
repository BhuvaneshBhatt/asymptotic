"""Uniform coordinate-scale bounds and explicit separated paths."""

import sympy as sp

from ._polynomial_bounds import bounded_degree
from .compact_limit_germs import answer
from .limit_models import LimitEvidence, LimitStatus
from .local_tail_germs import rational_order, real_endpoint_charts


def _origin_radius(variables):
    return sum(v**2 for v in variables)


def _all_plain_real(variables):
    return all(
        v.assumptions0 == sp.Symbol(v.name, real=True).assumptions0 for v in variables
    )


def analytic_displacement_quotient(expr, variables, target, domain, assumptions):
    """Prove removability when a Taylor quotient depends on one displacement."""
    if (
        len(variables) < 2
        or not isinstance(expr, sp.Expr)
        or not expr.has(sp.exp, sp.log, sp.sin, sp.cos, sp.tan)
        or domain is not sp.true
        or assumptions is not sp.true
        or not _all_plain_real(variables)
        or any(p.is_finite is not True for p in target)
        or expr.free_symbols - set(variables)
        or sp.count_ops(expr) > 45
    ):
        return None
    _, denominator = expr.as_numer_denom()
    displacement, degree = denominator.as_base_exp()
    if (
        degree.is_Integer is not True
        or not 1 <= degree <= 8
        or bounded_degree(displacement, variables, 8) is None
        or displacement.subs(
            dict(zip(variables, target, strict=True)), simultaneous=True
        )
        != 0
    ):
        return None
    from .complex_limits import meromorphic_valuation

    u = sp.Dummy("analytic_displacement")
    if bounded_degree(displacement, variables, 1) is None:
        if (
            displacement.has(sp.Float)
            or expr.has(sp.Float)
            or not any(
                atom.args == (displacement,)
                for atom in expr.atoms(sp.exp, sp.log, sp.sin, sp.cos, sp.tan)
            )
        ):
            return None
        model = expr.subs(displacement, u)
        if model.has(*variables):
            return None
        # The nonconstant polynomial tends to zero, and any of its zero
        # loci are already excluded by the original power denominator.
        data = meromorphic_valuation(model, u, sp.S.Zero)
        if data is not None and data[0] >= 0:
            return answer(
                sp.S.Zero if data[0] > 0 else data[1],
                "analytic_displacement_quotient",
                "The quotient has a holomorphic removable extension in the "
                "polynomial displacement, which tends uniformly to zero.",
            )
        return None
    for v in variables:
        slope = sp.diff(displacement, v)
        if slope.is_zero is not False:
            continue
        offset = sp.expand_mul(displacement - slope * v)
        if offset.has(v):
            continue
        model = sp.expand_mul(expr.subs(v, (u - offset) / slope))
        if model.has(*variables):
            continue
        data = meromorphic_valuation(model, u, sp.S.Zero)
        if data is not None and data[0] >= 0:
            return answer(
                sp.S.Zero if data[0] > 0 else data[1],
                "analytic_displacement_quotient",
                "The expression is a holomorphic removable quotient in the "
                "single affine displacement. Its Taylor bound holds uniformly "
                "over the whole real chart.",
            )
    return None


def coordinate_power_certificate(expr, variables, target, domain, assumptions):
    """Control variable powers at real zero coordinates."""
    if (
        not expr.is_Pow
        or any(target)
        or not _all_plain_real(variables)
        or domain is not sp.true
        or assumptions is not sp.true
        or expr.free_symbols - set(variables)
        or expr.has(sp.Float)
    ):
        return None
    base, power = expr.as_base_exp()
    radius = _origin_radius(variables)
    if (
        base == radius
        and bounded_degree(power, variables, 8) is not None
        and power.subs(dict.fromkeys(variables, 0)) == 0
    ):
        return answer(
            sp.S.One,
            "radial_power_log_envelope",
            "A vanishing real polynomial has at least linear radial order. "
            "Multiplying its exponent by log of the squared radius gives a "
            "uniformly vanishing exponent.",
        )
    if len(variables) == 2 and base.func is sp.Abs and base.args[0] in variables:
        other = next(v for v in variables if v != base.args[0])
        denominator, degree = power.as_base_exp()
        if (
            denominator == other
            and degree.is_even is True
            and degree.is_negative is True
        ):
            return answer(
                sp.S.Zero,
                "positive_inverse_power_envelope",
                "The exponent is eventually at least one on the original "
                "punctured domain, and the base lies in [0,1] and tends to zero.",
            )
    return None


def reciprocal_absolute_power_certificate(expr, x, point, domain, assumptions):
    """Resolve the two real sides of exp(power*log(abs(base)))."""
    if (
        point.is_finite is not True
        or not expr.is_Pow
        or expr.base.func is not sp.Abs
        or not expr.exp.has(x)
        or assumptions is not sp.true
        or expr.free_symbols - {x}
        or expr.has(sp.Float)
    ):
        return None
    h = sp.Dummy("absolute_power_distance", positive=True)
    n = sp.Dummy("absolute_power_index", positive=True, integer=True)
    values = []
    for chart in real_endpoint_charts(x, point, domain, h):
        base, exponent = (v.subs(x, chart) for v in (expr.base.args[0], expr.exp))
        if any(
            bounded_degree(p, (h,), 10) is None
            for v in (base, exponent)
            for p in v.as_numer_denom()
        ):
            return None
        order, rate = rational_order(base, h), rational_order(exponent, h)
        if (
            order is None
            or order[0] <= 0
            or rate is None
            or rate[0] >= 0
            or rate[1].is_real is not True
        ):
            return None
        if rate[1].is_positive is True:
            value = sp.S.Zero
        elif rate[1].is_negative is True:
            value = sp.oo
        else:
            return None
        values.append(
            LimitEvidence(
                "reciprocal_absolute_power",
                "The power has a signed divergent leading term, and the "
                "logarithm of the nonzero base diverges negatively. Their "
                "product determines the exponential limit on this side.",
                ((x, chart.subs(h, 1 / n)),),
                value,
            )
        )
    if not values:
        return None
    if all(item.value == values[0].value for item in values):
        return LimitStatus.PROVED, values[0].value, tuple(values)
    return LimitStatus.DOES_NOT_EXIST, None, tuple(values)


def radial_radical_defect(expr, variables, target, domain, assumptions):
    """Bound a nonnegative increment of a square root by its own root."""
    if (
        not isinstance(expr, sp.Expr)
        or any(target)
        or domain is not sp.true
        or assumptions is not sp.true
        or not _all_plain_real(variables)
        or expr.free_symbols - set(variables)
        or sp.count_ops(expr) > 40
    ):
        return None
    numerator, denominator = expr.as_numer_denom()
    base, power = denominator.as_base_exp()
    if base != _origin_radius(variables) or power.is_Rational is not True:
        return None
    roots = [p for p in sp.Add.make_args(numerator) if p.is_Pow and p.exp == sp.S.Half]
    if len(roots) != 1:
        return None
    root = roots[0]
    lower_root = root - numerator
    if lower_root.func is sp.Abs:
        baseline = lower_root.args[0] ** 2
    elif lower_root.is_Pow and lower_root.exp == sp.S.Half:
        baseline = lower_root.base
        if bounded_degree(baseline, variables, 14) is None or any(
            coefficient.is_nonnegative is not True or any(k % 2 for k in exponents)
            for exponents, coefficient in sp.Poly(baseline, *variables).terms()
        ):
            return None
    else:
        return None
    difference = sp.expand(root.base - baseline)
    if bounded_degree(difference, variables, 14) is None:
        return None
    terms = sp.Poly(difference, *variables).terms()
    if any(
        c.is_nonnegative is not True
        or any(k % 2 for k in exponents)
        or sum(exponents) <= 4 * power
        for exponents, c in terms
        if c != 0
    ):
        return None
    return answer(
        sp.S.Zero,
        "radical_defect_uniform_bound",
        "The difference is nonnegative and no greater than the square root "
        "of the nonnegative polynomial increment. Its vanishing radial "
        "order exceeds that of the denominator.",
    )


def logarithmic_domain_envelope(expr, variables, target, domain, assumptions):
    """Compare a logarithm to a polynomial lower bound in another coordinate."""
    if (
        len(variables) != 2
        or any(target)
        or not expr.has(sp.log)
        or not _all_plain_real(variables)
        or assumptions is not sp.true
        or expr.free_symbols - set(variables)
    ):
        return None
    logs = expr.atoms(sp.log)
    if len(logs) != 1:
        return None
    log = next(iter(logs))
    x, k = log.args[0].as_base_exp()
    if x not in variables or k.is_Integer is not True or k <= 0:
        return None
    y = next(v for v in variables if v != x)
    coefficient, order = (expr / log).as_coeff_exponent(y)
    if (
        coefficient.is_finite is not True
        or coefficient.has(x, y)
        or order.is_positive is not True
    ):
        return None
    for clause in sp.And.make_args(domain):
        if not clause.is_Relational:
            continue
        if (
            domain != (x > 0) & clause
            or clause.lhs != x
            or clause.rel_op not in (">=", ">")
        ):
            continue
        base, power = clause.rhs.as_base_exp()
        if base == y and power.is_even is True and power.is_positive is True:
            return answer(
                sp.S.Zero,
                "power_log_domain_envelope",
                "The logarithm's magnitude is bounded by a fixed multiple of "
                "|log|y||. A positive power of y suppresses it, and the "
                "domain accumulates on positive x with y=0.",
            )
    return None


def joint_exponential_certificate(expr, variables, target, domain, assumptions):
    """Prove affine exponential conflicts or squeeze a bounded exponential ratio."""
    if (
        len(variables) < 2
        or len(variables) > 3
        or domain is not sp.true
        or assumptions is not sp.true
        or not all(p in (sp.oo, -sp.oo) for p in target)
        or not _all_plain_real(variables)
        or expr.free_symbols - set(variables)
        or not expr.has(sp.exp)
        or expr.has(sp.Float)
        or sp.count_ops(expr) > 65
    ):
        return None
    numerator, denominator = expr.as_numer_denom()
    waves = [factor for factor in sp.Mul.make_args(numerator) if factor.func is sp.sin]
    if len(waves) == 1:
        wave = waves[0]
        reciprocal_phase = wave.args[0].subs(
            {v: 1 / v for v in variables}, simultaneous=True
        )
        polynomial = (
            sp.Poly(reciprocal_phase, *variables)
            if bounded_degree(reciprocal_phase, variables, 10) is not None
            else None
        )
        if polynomial is not None and polynomial.TC() == 0:
            den = _exponential_coefficients(denominator, variables)
            num = _exponential_coefficients(numerator / wave, variables)
            if (
                den
                and num
                and num.keys() <= den.keys()
                and all(value.is_positive is True for value in den.values())
            ):
                return answer(
                    sp.S.Zero,
                    "bounded_exponential_ratio",
                    "The positive denominator bounds the ratio by the maximum "
                    "absolute coefficient ratio. The sine argument is a vanishing "
                    "polynomial in reciprocal coordinates.",
                )

    from ._limit_composition import _exact_equal

    exps = expr.atoms(sp.exp)
    if len(exps) > 6 or any(
        bounded_degree(rate.args[0], variables, 1) is None
        or rate.args[0].is_real is not True
        for rate in exps
    ):
        return None
    markers = {rate: sp.Dummy("positive_exponential_value") for rate in exps}
    generators = (*variables, *markers.values())
    if any(
        bounded_degree(part.xreplace(markers), generators, 12) is None
        for part in (numerator, denominator)
    ):
        return None
    n = sp.Dummy("joint_exponential_path", positive=True, integer=True)
    signs = [sp.sign(p) for p in target]
    for exponent in sorted(exps, key=sp.default_sort_key):
        phase = exponent.args[0]
        if bounded_degree(phase, variables, 1) is None:
            continue
        coefficients = [sp.diff(phase, v) for v in variables]
        rates = [c * s for c, s in zip(coefficients, signs, strict=True)]
        positives = sum(rate for rate in rates if rate.is_positive is True)
        negatives = -sum(rate for rate in rates if rate.is_negative is True)
        if not (
            sp.sympify(positives).is_positive is True
            and sp.sympify(negatives).is_positive is True
        ):
            continue
        if any(
            rate.is_real is not True or rate.is_finite is not True for rate in rates
        ):
            continue
        if any(
            rate.is_zero is None or sp.sign(rate) not in (-1, 0, 1) for rate in rates
        ):
            continue
        direction = [
            sign * (negatives if rate.is_positive else positives)
            for sign, rate in zip(signs, rates, strict=True)
        ]
        active = next(i for i, rate in enumerate(rates) if rate.is_positive is True)
        first = None
        for offset in (sp.S.Zero, sp.log(2)):
            chart = {v: rate * n for v, rate in zip(variables, direction, strict=True)}
            chart[variables[active]] += offset / coefficients[active]
            # Only a finite constant after exact exponential normalization is accepted.
            local_denominator = sp.factor_terms(
                sp.expand_power_exp(denominator.subs(chart, simultaneous=True))
            )
            if local_denominator.is_zero is not False:
                continue
            value = sp.cancel(
                sp.expand_power_exp(numerator.subs(chart, simultaneous=True))
                / local_denominator
            )
            if value.has(n) or value.is_finite is not True:
                continue
            witness = LimitEvidence(
                "attained_affine_exponential_balance",
                "A positive-speed path in the signed infinite corner holds the "
                "balanced affine phase fixed. The original denominator is nonzero "
                "and the normalized quotient gives the attained value.",
                tuple(chart.items()),
                value,
            )
            if first is not None and _exact_equal(first.value, value) is False:
                return LimitStatus.DOES_NOT_EXIST, None, (first, witness)
            first = witness
    return None


def _exponential_coefficients(expression, variables):
    """Read a linear combination of positive real exponentials."""
    coefficients = {}
    for term in sp.Add.make_args(sp.expand_mul(expression)):
        coefficient, factor = term.as_independent(*variables, as_Add=False)
        if coefficient.is_finite is not True or coefficient.is_real is not True:
            return None
        if factor != 1 and (
            factor.func is not sp.exp
            or factor.args[0].is_real is not True
            or bounded_degree(factor.args[0], variables, 1) is None
        ):
            return None
        coefficients[factor] = coefficients.get(factor, 0) + coefficient
    return coefficients


def separated_tail_certificate(expr, variables, target, domain, assumptions):
    """Certify mixed-endpoint separations and a bounded-width infinite strip."""
    if (
        len(variables) != 2
        or all(p.is_finite for p in target)
        or not _all_plain_real(variables)
        or assumptions is not sp.true
        or expr.free_symbols - set(variables)
        or sp.count_ops(expr) + sp.count_ops(domain) > 50
    ):
        return None
    x, y = variables
    if target == (sp.oo, sp.oo):
        numerator, denominator = expr.as_numer_denom()
        bound = (
            domain.rhs
            if isinstance(domain, sp.LessThan) and domain.lhs == sp.Abs(numerator)
            else None
        )
        base, power = denominator.as_base_exp()
        if (
            bound is None
            or bound.is_nonnegative is not True
            or bound.is_finite is not True
        ):
            return None
        if (
            numerator.subs(y, x) != 0
            or power.is_positive is not True
            or bounded_degree(base, variables, 10) is None
        ):
            return None
        poly = sp.Poly(base, *variables)
        if all(c.is_nonnegative is True for c in poly.coeffs()) and any(
            sum(k) > 0 and c.is_positive is True for k, c in poly.terms()
        ):
            return answer(
                sp.S.Zero,
                "infinite_strip_uniform_denominator",
                "The strip bounds the numerator and the nonnegative denominator "
                "polynomial grows on the positive joint tail. The protected "
                "diagonal gives an attained approach.",
            )
        return None
    if domain is not sp.true or sum(p in (sp.oo, -sp.oo) for p in target) != 1:
        return None
    if target[1] == 0:
        x, y = y, x
        target = target[::-1]
    if target[0] != 0 or target[1] not in (sp.oo, -sp.oo):
        return None
    if expr.has(sp.exp):
        for wave in expr.atoms(sp.exp):
            if (
                wave not in sp.Mul.make_args(expr)
                or wave.args[0].is_nonpositive is not True
            ):
                continue
            envelope = expr / wave
            if not envelope.has(y) and envelope.is_rational_function(x):
                from .elementary_limit_germs import rational_value

                if rational_value(envelope, x, 0) == 0:
                    return answer(
                        sp.S.Zero,
                        "mixed_tail_uniform_exponential",
                        "The exponential factor has magnitude at most one "
                        "throughout the tail, so the local rational envelope suffices.",
                    )
    n = sp.Dummy("separated_tail_index", positive=True, integer=True)
    local, outer = expr.as_independent(y, as_Add=False)
    coefficient, degree = local.as_coeff_exponent(x)
    if (
        coefficient.has(x)
        or coefficient.is_finite is not True
        or coefficient.is_zero is not False
        or degree.is_positive is not True
    ):
        return None
    if outer.func is sp.exp:
        rate = sp.expand_mul(outer.args[0])
        if not rate.is_polynomial(y):
            return None
        from .elementary_limit_germs import rational_value

        rate_on_positive_tail = rate if target[1] is sp.oo else rate.subs(y, -y)
        if rational_value(rate_on_positive_tail, y, sp.oo) != sp.oo:
            return None
    elif outer != sp.log(y) or target[1] != sp.oo:
        return None
    tail = sp.sign(target[1]) * n
    growing = outer.subs(y, tail)
    return (
        LimitStatus.DOES_NOT_EXIST,
        None,
        tuple(
            LimitEvidence(
                "separated_mixed_tail_paths",
                "The growing factor is positive eventually. Its inverse positive "
                "power makes a compensating approach, while the zero coordinate "
                "gives a zero approach on the original domain.",
                ((x, path), (y, tail)),
                value,
            )
            for path, value in (
                (sp.S.Zero, sp.S.Zero),
                (growing ** (-1 / degree), coefficient),
            )
        ),
    )
