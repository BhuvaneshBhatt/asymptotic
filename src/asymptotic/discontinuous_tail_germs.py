"""Bounded periodic tails with interior attained subsequences."""

import sympy as sp

from ._polynomial_bounds import bounded_degree
from .analytic_limits import SquareWave
from .attained_ray_germs import ray_leading_term
from .elementary_limit_germs import rational_value
from .limit_models import LimitEvidence, LimitStatus
from .local_tail_germs import rational_order, real_endpoint_charts
from .special_function_limit_germs import linear_in


def _finite_tail(expr, x):
    if not expr.has(x):
        return expr if expr.is_finite is True else None
    if expr.is_rational_function(x):
        value = rational_value(expr, x, sp.oo)
        return value if value is not None and value.is_finite is True else None
    if expr.func is sp.atan and expr.args[0].is_rational_function(x):
        value = rational_value(expr.args[0], x, sp.oo)
        return sp.atan(value) if value is not None else None
    if expr.is_Pow and expr.exp.is_Integer and expr.exp < 0:
        base = expr.base
        if base.func is sp.log and base.args[0].is_rational_function(x):
            if rational_value(base.args[0], x, sp.oo) is sp.oo:
                return sp.S.Zero
    if expr.is_Add or expr.is_Mul:
        values = [_finite_tail(arg, x) for arg in expr.args]
        if all(v is not None for v in values):
            value = expr.func(*values)
            return value if value.is_finite is True else None
    return None


def _positive_inverse_at_integers(phase, t, level, n):
    """Find a linear or quadratic inverse branch tending to zero from above."""
    numerator, denominator = sp.fraction(sp.cancel(phase))
    equation = numerator - level * denominator
    if bounded_degree(equation, (t,), 2) is None:
        return None
    polynomial = sp.Poly(equation, t)
    a, b, c = (polynomial.nth(k) for k in (2, 1, 0))
    if a == 0:
        candidates = (-c / b,) if b != 0 else ()
    else:
        discriminant = b**2 - 4 * a * c
        tail = ray_leading_term(discriminant.subs(n, 1 / t), t)
        if tail is None or (tail[0].is_positive is not True and tail[0] != 0):
            return None
        root = sp.sqrt(discriminant)
        # The reciprocal forms preserve the small root when b and sqrt(D)
        # have the same leading order and direct subtraction would cancel.
        candidates = (
            (-b + root) / (2 * a),
            (-b - root) / (2 * a),
            -2 * c / (b + root),
            -2 * c / (b - root),
        )
    for candidate in candidates:
        data = ray_leading_term(candidate.subs(n, 1 / t), t)
        if data is not None and data[0].is_positive is True and data[1] > 0:
            return candidate
    return None


def shrinking_floor_jump_certificate(expr, x, point, domain, assumptions):
    """Find two attained integer crossings of a vanishing rational shift.

    A monomial phase also permits an explicit nearby point that straddles
    an integer, without solving the inverse equation for the shifted phase.
    """
    if (
        not expr.has(sp.floor)
        or sp.count_ops(expr) > 45
        or assumptions is not sp.S.true
        or expr.free_symbols - {x}
        or expr.has(sp.Float)
    ):
        return None
    t = sp.Dummy("floor_coordinate", positive=True)
    n = sp.Dummy("floor_index", positive=True, integer=True)
    for chart in real_endpoint_charts(x, point, domain, t):
        along = expr.subs(x, chart)
        atoms = sorted(along.atoms(sp.floor), key=sp.default_sort_key)
        if len(atoms) != 2:
            continue
        for lower, upper in (atoms, atoms[::-1]):
            sign = 1 if along == upper - lower else -1 if along == lower - upper else 0
            if sign == 0:
                continue
            phase, shifted = lower.args[0], upper.args[0]
            if not all(
                bounded_degree(part, (t,), 8) is not None
                for form in (phase, shifted)
                for part in form.as_numer_denom()
            ):
                continue
            shift = rational_order(shifted - phase, t)
            base = rational_order(phase, t)
            if shift is None or shift[0] <= 0 or shift[1].is_positive is not True:
                continue
            if base is None or base[0] >= 0:
                continue
            level = sp.sign(base[1]) * n
            sequences = [
                _positive_inverse_at_integers(form, t, level, n)
                for form in (phase, shifted)
            ]
            if any(sequence is None for sequence in sequences):
                order, coefficient = base
                offset = sp.cancel(phase - coefficient * t**order)
                if offset.has(t):
                    continue
                center = ((level - offset) / coefficient) ** (sp.S.One / order)
                delta = shift[1] * center ** shift[0] / 2
                sequences = [
                    center,
                    ((level - offset - delta) / coefficient) ** (sp.S.One / order),
                ]
            return (
                LimitStatus.DOES_NOT_EXIST,
                None,
                tuple(
                    LimitEvidence(
                        "attained_floor_crossing",
                        "The positive inverse branch tends to zero in the chosen chart. "
                        "The shift is strictly between zero and one eventually. "
                        "At the displaced crossing the phase defect is either zero "
                        "at the shifted integer or asymptotic to half the shift.",
                        ((x, chart.subs(t, sequence)),),
                        value,
                    )
                    for sequence, value in zip(
                        sequences, (sp.S.Zero, sp.Integer(sign)), strict=True
                    )
                ),
            )
    return None


def fractional_phase_certificate(expr, x, point, domain, assumptions):
    """Replay integer and fractional residues of a common divergent phase."""
    if (
        not expr.has(sp.frac, sp.ceiling)
        or assumptions is not sp.true
        or expr.free_symbols - {x}
        or expr.has(sp.Float)
        or sp.count_ops(expr) > 36
    ):
        return None
    t = sp.Dummy("fractional_phase_distance", positive=True)
    n = sp.Dummy("fractional_phase_index", positive=True, integer=True)
    for chart in real_endpoint_charts(x, point, domain, t):
        along = expr.subs(x, chart)
        atoms = along.atoms(sp.frac, sp.floor, sp.ceiling)
        phases = {atom.args[0] for atom in atoms}
        if len(phases) != 1:
            continue
        phase = next(iter(phases))
        coefficient, order = phase.as_coeff_exponent(t)
        if (
            coefficient.has(t)
            or coefficient.is_real is not True
            or coefficient.is_zero is not False
            or order.is_negative is not True
        ):
            continue
        if any(
            (w.args[0] / phase / (2 * sp.pi)).is_integer is not True
            for w in along.atoms(sp.sin, sp.cos)
        ):
            continue
        replacing = {
            atom: sp.Dummy("fractional_value")
            for atom in atoms | along.atoms(sp.sin, sp.cos)
        }
        if along.xreplace(replacing).has(t):
            continue
        first = None
        for residue in (sp.S.Zero, sp.Rational(1, 4), sp.S.Half, sp.Rational(3, 4)):
            level = sp.sign(coefficient) * n + residue
            sub = {
                atom: residue
                if atom.func is sp.frac
                else sp.sign(coefficient) * n
                + (1 if atom.func is sp.ceiling and residue else 0)
                for atom in atoms
            }
            for wave in along.atoms(sp.sin, sp.cos):
                sub[wave] = wave.func(sp.expand_mul(wave.args[0] / phase * level))
            value = along.xreplace(sub)
            if value.has(t, n) or value.is_finite is not True:
                continue
            path = chart.subs(t, (level / coefficient) ** (sp.S.One / order))
            item = LimitEvidence(
                "attained_fractional_phase",
                "The inverse real phase attains the displayed lattice residue exactly.",
                ((x, path),),
                value,
            )
            if first is None:
                first = item
            elif (first.value - value).is_zero is False:
                return LimitStatus.DOES_NOT_EXIST, None, (first, item)
    return None


def discontinuous_periodic_tail_certificate(expr, x, point, domain, assumptions):
    """Certify bounded wave decay or distinct limits along affine phase sequences.

    Only interior quarter-period phases are used. Rational coefficients have
    finitely many poles, and reciprocal logarithms are defined on a late tail.
    The coefficient grammar excludes other discontinuities and oscillations.
    """
    if (
        point is not sp.oo
        or domain is not sp.S.true
        or assumptions is sp.S.false
        or assumptions.has(x)
        or x.is_real is False
        or x.is_integer is True
        or sp.count_ops(expr) > 55
    ):
        return None
    waves = list(expr.atoms(SquareWave))
    parities = [
        atom
        for atom in expr.atoms(sp.Pow)
        if atom.base == -1 and atom.exp.func is sp.floor
    ]
    if len(waves) + len(parities) != 1:
        return None
    wave = (waves + parities)[0]
    phase = wave.args[0] if waves else wave.exp.args[0]
    try:
        polynomial = sp.Poly(phase, x)
    except sp.PolynomialError:
        return None
    if polynomial.degree() != 1:
        return None
    slope, offset = polynomial.nth(1), polynomial.nth(0)
    if (
        slope.is_finite is not True
        or offset.is_finite is not True
        or offset.is_real is not True
        or not (slope.is_positive is True or slope.is_negative is True)
    ):
        return None
    coefficients = linear_in(expr, wave)
    if coefficients is None:
        return None
    amplitude, baseline = map(lambda e: _finite_tail(e, x), coefficients)
    if amplitude is None or baseline is None:
        return None
    if amplitude == 0:
        return (
            LimitStatus.PROVED,
            baseline,
            LimitEvidence(
                "bounded_discontinuous_wave_tail",
                "The real wave has modulus at most one. Its coefficient tends to zero and the remaining term has a finite limit. Rational poles and logarithmic zeros are eventually avoided.",
                value=baseline,
            ),
        )
    if amplitude.is_zero is not False:
        return None
    n = sp.Dummy("periodic_tail_n", positive=True, integer=True)
    orientation = 1 if slope.is_positive is True else -1
    period = 1 if waves else 2
    phases = (sp.Rational(1, 4), sp.Rational(3, 4) if waves else sp.Rational(5, 4))
    witnesses = tuple(
        LimitEvidence(
            "attained_discontinuous_periodic_tail",
            "The affine phase equals an integer number of periods plus an interior quarter-period offset. The sequence tends to +infinity, avoids every wave jump, and attains the stated sign exactly. Coefficient limits exist; rational poles and logarithmic zeros are eventually avoided.",
            ((x, (orientation * period * n + theta - offset) / slope),),
            baseline + sign * amplitude,
        )
        for theta, sign in zip(phases, (1, -1))
    )
    return LimitStatus.DOES_NOT_EXIST, None, witnesses


def finite_fractional_part_chart(expr, x, point, direction):
    """Keep the one-sided fractional-part defect at an integer seam."""
    if (
        not expr.has(sp.frac)
        or point.is_real is not True
        or point.is_finite is not True
    ):
        return None

    from .attained_ray_germs import ray_leading_term

    h = sp.Dummy("fractional_part_radius", positive=True)
    chart = point + (-h if direction == "-" else h)
    transformed = expr.subs(x, chart)
    replacements = {}
    for atom in transformed.atoms(sp.frac):
        argument = atom.args[0]
        center = argument.subs(h, 0)
        if not argument.has(h) or center.is_integer is not True:
            continue
        if argument.is_extended_real is not True or sp.count_ops(argument) > 40:
            return None
        defect = argument - center
        leading = ray_leading_term(defect, h)
        if leading is None or leading[1] <= 0:
            return None
        if leading[0].is_negative is True:
            replacements[atom] = 1 + defect
        elif leading[0].is_positive is True:
            replacements[atom] = defect
        else:
            return None
    return (transformed.xreplace(replacements), h) if replacements else None


def finite_fractional_part_certificate(expr, x, point, domain, assumptions):
    """Evaluate a finite fractional-part germ only on its admitted real sides."""
    from ._symbolic_policy import bounded_limit

    if not expr.has(sp.frac) or assumptions is not sp.true or expr.has(sp.Float):
        return None
    radius = sp.Dummy("fractional_part_side", positive=True)
    sides = real_endpoint_charts(x, point, domain, radius)
    evidence = []
    for chart in sides:
        direction = "-" if chart == point - radius else "+"
        rewritten = finite_fractional_part_chart(expr, x, point, direction)
        if rewritten is None:
            return None
        model, h = rewritten
        value = bounded_limit(model, h, 0)
        if value is None or value.has(sp.AccumBounds):
            return None
        evidence.append(
            LimitEvidence(
                "local_fractional_part_seam",
                "A signed leading displacement from an integer fixes the floor "
                "exactly on the admitted side, retaining the vanishing defect.",
                ((x, chart),),
                value,
            )
        )
    if not evidence:
        return None
    value = evidence[0].value
    if any(item.value != value for item in evidence):
        from ._limit_composition import _exact_equal

        if _exact_equal(value, evidence[1].value) is not False:
            return None
        return LimitStatus.DOES_NOT_EXIST, None, tuple(evidence)
    return LimitStatus.PROVED, value, tuple(evidence)
