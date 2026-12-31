"""Uniform first differences of bounded oscillatory compositions."""

import sympy as sp

from .attained_ray_germs import ray_leading_term
from .compact_limit_germs import answer
from .limit_models import LimitEvidence, LimitStatus
from .local_tail_germs import budget, real_endpoint_charts


def _wave_phase(term):
    if term.func in (sp.sin, sp.cos):
        return term.func, term.args[0]
    if term.func is sp.exp and term.args[0].func in (sp.sin, sp.cos):
        head = term.args[0].func
        return sp.Lambda(sp.Symbol("s"), sp.exp(head(sp.Symbol("s")))), term.args[
            0
        ].args[0]
    return None


def _attained_phase_inverse(phase, t, theta, n):
    phase = sp.expand_log(phase)
    c, p = phase.as_coeff_exponent(t)
    if (
        not c.has(t)
        and c.is_real is True
        and c.is_zero is False
        and p.is_negative is True
    ):
        return ((sp.sign(c) * 2 * sp.pi * n + theta) / c) ** (sp.S.One / p)
    log = sp.log(t)
    if phase.has(log):
        c = sp.cancel(phase / log)
        if not c.has(t) and c.is_real is True and c.is_zero is False:
            return sp.exp((-sp.sign(c) * 2 * sp.pi * n + theta) / c)
    return None


def _polynomial_phase_separation(expr, x):
    """Round the faster phase to a peak near an attained slower phase."""
    terms = sp.Add.make_args(expr)
    if len(terms) != 2:
        return None
    a, b = (term.as_coeff_Mul() for term in terms)
    if a[0] != -b[0] or a[1].func is not sp.sin or b[1].func is not sp.sin:
        return None
    for first, second in ((a, b), (b, a)):
        phase = first[1].args[0]
        c, degree = phase.as_coeff_exponent(x)
        if (
            c.has(x)
            or c.is_positive is not True
            or degree.is_Integer is not True
            or not 2 <= degree <= 8
        ):
            continue
        increment = sp.expand_mul(second[1].args[0] - phase)
        slope = sp.diff(increment, x)
        offset = sp.expand_mul(increment - slope * x)
        if (
            slope.has(x)
            or offset.has(x)
            or slope.is_zero is not False
            or any(
                value.is_real is not True or value.is_finite is not True
                for value in (slope, offset)
            )
        ):
            continue
        n = sp.Dummy("phase_rounding_index", positive=True, integer=True)
        unshifted = (sp.sign(slope) * 2 * sp.pi * n - offset) / slope
        shifted = unshifted + sp.pi / slope
        peak = sp.floor((c * shifted**degree - sp.pi / 2) / (2 * sp.pi) + sp.S.Half)
        attained = ((2 * sp.pi * peak + sp.pi / 2) / c) ** (sp.S.One / degree)
        return (
            LimitStatus.DOES_NOT_EXIST,
            None,
            (
                LimitEvidence(
                    "attained_phase_agreement",
                    "The affine phase increment is an exact multiple of 2*pi.",
                    ((x, unshifted),),
                    sp.S.Zero,
                ),
                LimitEvidence(
                    "attained_rounded_phase_peak",
                    "Rounding the faster polynomial phase to a sine maximum "
                    "changes the input by O(x**(1-degree)). The slower affine "
                    "increment still tends to pi modulo 2*pi.",
                    ((x, attained),),
                    2 * first[0],
                ),
            ),
        )
    return None


def _difference_chart(expr, t):
    """Return a first-order periodic model and its bounded remainder scale."""
    for factor in sp.Mul.make_args(expr):
        if not factor.is_Add or len(factor.args) != 2:
            continue
        left, right = (term.as_coeff_Mul() for term in factor.args)
        w1, w2 = _wave_phase(left[1]), _wave_phase(right[1])
        if left[0] != -right[0] or w1 is None or w2 is None or w1[0] != w2[0]:
            continue
        head, phase = w1
        shifted = w2[1]
        delta = sp.expand_log(sp.cancel(shifted - phase))
        if (
            shifted.is_positive is True
            and phase.is_positive is True
            and (
                shifted.has(sp.sqrt(t))
                or phase.has(sp.sqrt(t))
                or shifted.is_Pow
                or phase.is_Pow
            )
        ):
            delta = sp.cancel(shifted**2 - phase**2) / (shifted + phase)
        lead = ray_leading_term(delta, t)
        if lead is None or lead[1] <= 0:
            continue
        residue = sp.Dummy("periodic_residue", real=True)
        scale = sp.Mul(*(a for a in sp.Mul.make_args(expr) if a != factor))
        weight_replacements = {
            v: v.func(residue)
            for v in scale.atoms(sp.sin, sp.cos)
            if v.args[0] == phase
        }
        model_scale = scale.xreplace(weight_replacements)
        coefficient, exponent = model_scale.as_coeff_exponent(t)
        if coefficient.has(t) or not exponent.is_Rational:
            # Select the other common phase if the independent weight
            # uses it directly, reversing the difference consistently.
            weight_replacements = {
                v: v.func(residue)
                for v in scale.atoms(sp.sin, sp.cos)
                if v.args[0] == shifted
            }
            coefficient, exponent = scale.xreplace(
                weight_replacements
            ).as_coeff_exponent(t)
            if coefficient.has(t) or not exponent.is_Rational:
                continue
            phase = shifted
        if any(
            v.func not in (sp.sin, sp.cos, sp.exp)
            for v in coefficient.atoms(sp.Function)
        ):
            continue
        if any(
            v.exp.is_negative is True and v.base.has(residue)
            for v in coefficient.atoms(sp.Pow)
        ):
            continue
        order = exponent + lead[1]
        if order < 0:
            continue
        value = coefficient * (-left[0] * lead[0]) * sp.diff(head(residue), residue)
        return order, value, phase, residue
    return None


def phase_difference_certificate(expr, x, point, domain, assumptions):
    """Use globally bounded derivatives rather than unrelated sine limits."""
    if (
        not expr.has(sp.sin, sp.cos)
        or assumptions is not sp.true
        or expr.free_symbols - {x}
        or expr.has(sp.Float)
        or not budget(expr, 50)
    ):
        return None
    if (
        point is sp.oo
        and domain is sp.true
        and x.is_integer is not True
        and x.is_real is not False
        and x.is_nonpositive is not True
    ):
        conflict = _polynomial_phase_separation(expr, x)
        if conflict is not None:
            return conflict
    t = sp.Dummy("phase_difference_distance", positive=True)
    n = sp.Dummy("phase_difference_index", positive=True, integer=True)
    charts = real_endpoint_charts(x, point, domain, t)
    for chart in charts:
        model = _difference_chart(expr.subs(x, chart), t)
        if model is None:
            return None
        order, value, phase, residue = model
        if order > 0:
            continue
        first = None
        for theta in (sp.S.Zero, sp.pi / 2, sp.pi, 3 * sp.pi / 2):
            inverse = _attained_phase_inverse(phase, t, theta, n)
            if inverse is None:
                return None
            candidate = value.subs(residue, theta)
            if candidate.is_finite is not True:
                continue
            witness = LimitEvidence(
                "attained_first_phase_difference",
                "A global second-derivative bound gives a first-order difference "
                "uniformly in phase. The inverse chart attains a fixed residue.",
                ((x, chart.subs(t, inverse)),),
                candidate,
            )
            if first is None:
                first = witness
            elif (candidate - first.value).is_zero is False:
                return LimitStatus.DOES_NOT_EXIST, None, (first, witness)
        return None
    if charts:
        return answer(
            sp.S.Zero,
            "scaled_periodic_difference_bound",
            "The derivative of the bounded wave composition is globally bounded, "
            "and the product of the scale and phase displacement vanishes.",
        )
    return None
