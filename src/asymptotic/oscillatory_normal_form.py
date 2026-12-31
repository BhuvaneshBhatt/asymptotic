"""Exact normalization of common periodic oscillatory germs and cluster intervals."""

from __future__ import annotations

from dataclasses import dataclass

import sympy as sp

from ._polynomial_bounds import bounded_degree, bounded_expansion_width
from .elementary_limit_germs import answer, rational_value
from .limit_models import LimitEvidence, LimitStatus
from .local_tail_germs import rational_order, real_endpoint_charts


@dataclass(frozen=True)
class OscillatoryClusterInterval:
    lower: sp.Expr
    upper: sp.Expr
    all_intermediate: bool
    phase: sp.Expr
    provider: str = "oscillatory_interval"
    exact_image: sp.Set | None = None

    @property
    def set(self):
        return (
            self.exact_image
            if self.exact_image is not None
            else sp.Interval(self.lower, self.upper)
        )


def real_tail_phase_inverse(phase, x, point, assumptions, theta, n):
    """Attain any residue for a divergent real affine or monomial phase."""
    from ._symbolic_policy import bounded_ask

    if (
        point not in (sp.oo, -sp.oo)
        or x.is_real is False
        or x.is_integer is True
        or (point == sp.oo and x.is_nonpositive is True)
        or (point == -sp.oo and x.is_nonnegative is True)
        or assumptions is sp.false
        or any(c.has(x) and c != sp.Q.real(x) for c in sp.And.make_args(assumptions))
    ):
        return None
    slope = sp.diff(phase, x)
    offset = sp.expand_mul(phase - slope * x)
    if not slope.has(x) and not offset.has(x):
        clauses = sp.And.make_args(assumptions)
        if (
            (slope.is_real is True or sp.Q.real(slope) in clauses)
            and (slope.is_zero is False or sp.Ne(slope, 0) in clauses)
            and offset.is_real is True
            and offset.is_finite is True
        ):
            return (
                sp.sign(point) * sp.sign(slope) * 2 * sp.pi * n + theta - offset
            ) / slope
    coefficient, degree = phase.as_coeff_exponent(x)
    if (
        point == sp.oo
        and not (coefficient.has(x) or degree.has(x))
        and coefficient.is_real is True
        and coefficient.is_zero is False
        and bounded_ask(sp.Q.positive(degree), assumptions) is True
    ):
        return ((sp.sign(coefficient) * 2 * sp.pi * n + theta) / coefficient) ** (
            sp.S.One / degree
        )
    return None


def periodic_tail_conflict(expression, x, point, domain, assumptions):
    """Prove distinct attained limits for periodic real compositions."""
    if (
        domain is not sp.true
        or point not in (sp.oo, -sp.oo)
        or not expression.has(sp.sin, sp.cos)
        or sp.count_ops(expression) > 35
    ):
        return None
    atoms = expression.atoms(sp.sin, sp.cos)
    if not atoms or len({a.args[0] for a in atoms}) != 1:
        return None
    phase = next(iter(atoms)).args[0]
    theta = sp.Dummy("tail_residue", real=True)
    n = sp.Dummy("phase_index", positive=True, integer=True)
    curve = expression.xreplace({a: a.func(theta) for a in atoms})
    if curve.has(x):
        return None
    # Certify that the periodic outer expression is continuous at the
    # actual residues being used, including for a quotient of wave values.
    first = None
    for angle in (sp.S.Zero, sp.pi, sp.pi / 2, 3 * sp.pi / 2):
        value = curve.subs(theta, angle)
        if value.is_finite is not True:
            continue
        if any(
            p.exp.is_negative is True and p.base.subs(theta, angle).is_zero is not False
            for p in curve.atoms(sp.Pow)
        ):
            continue
        path = real_tail_phase_inverse(phase, x, point, assumptions, angle, n)
        if path is None:
            return None
        witness = LimitEvidence(
            "attained_periodic_tail",
            "The inverse of the real divergent phase realizes the residue "
            "exactly. The outer expression is defined there on the original tail.",
            ((x, path),),
            value,
        )
        if first is None:
            first = witness
        elif (value - first.value).is_zero is False:
            return LimitStatus.DOES_NOT_EXIST, None, (first, witness)
    return None


def oscillatory_cluster_interval(expr, variable):
    expr = sp.expand_trig(sp.sympify(expr))
    variable = sp.sympify(variable)
    # Exact affine sin/cos image; shared single phase only.
    a = sp.Wild("a", exclude=[variable])
    b = sp.Wild("b", exclude=[variable])
    q = sp.Wild("q")
    for fn in (sp.sin, sp.cos):
        m = expr.match(a + b * fn(q))
        if (
            m
            and variable in m[q].free_symbols
            and variable not in m[a].free_symbols
            and variable not in m[b].free_symbols
        ):
            amp = sp.Abs(m[b])
            return OscillatoryClusterInterval(
                sp.simplify(m[a] - amp), sp.simplify(m[a] + amp), True, m[q]
            )
    # Exact commensurate trigonometric polynomial.  Keep the compact
    # continuous image symbolically instead of forcing radical expressions for
    # high-degree extrema; this is an exact joint range, not a numeric enclosure.
    atoms = tuple(expr.atoms(sp.sin, sp.cos))
    if atoms:
        phases = [a.args[0] for a in atoms]
        q0 = phases[0]
        ratios = [sp.simplify(q / q0) for q in phases]
        if all(r.is_Integer for r in ratios) and variable in q0.free_symbols:
            theta = sp.Dummy("periodic_phase", real=True)
            # Current certified normalization requires the common phase to be x up to
            # a nonzero integer factor.
            base_ratio = sp.simplify(q0 / variable)
            if base_ratio.is_Integer and base_ratio != 0:
                normalized = expr.xreplace({variable: theta})
                image = sp.ImageSet(
                    sp.Lambda(theta, normalized), sp.Interval(0, 2 * sp.pi)
                )
                lo = sp.Function("PeriodicMinimum")(normalized)
                hi = sp.Function("PeriodicMaximum")(normalized)
                return OscillatoryClusterInterval(
                    lo, hi, True, theta, exact_image=image
                )
    return None


def _phase_polynomial(expr, t):
    """Keep a common phase while transferring small shifts with uniform error."""
    atoms = sorted(expr.atoms(sp.sin, sp.cos), key=sp.default_sort_key)
    if not 2 <= len(atoms) <= 5 or any(
        power.exp.is_negative is True and power.base.has(*atoms)
        for power in expr.atoms(sp.Pow)
    ):
        return None
    parameters = tuple(sp.Dummy("phase_atom") for _ in atoms)
    skeleton = expr.xreplace(dict(zip(atoms, parameters, strict=True)))
    if skeleton.has(sp.Function) or bounded_expansion_width(skeleton, 64) > 64:
        return None
    numerator, denominator = skeleton.as_numer_denom()
    if (
        denominator.has(*parameters)
        or bounded_degree(numerator, (t, *parameters), 24) is None
        or bounded_degree(denominator, (t,), 16) is None
        or any(
            bounded_degree(part, (t,), 12) is None
            for atom in atoms
            for part in atom.args[0].as_numer_denom()
        )
    ):
        return None
    polynomial = sp.Poly(numerator, *parameters)
    if polynomial.total_degree() > 4:
        return None
    orders = [rational_order(c / denominator, t) for c in polynomial.coeffs()]
    phases = [rational_order(atom.args[0], t) for atom in atoms]
    if any(item is None for item in orders + phases):
        return None
    pole = max(0, *(-order for order, _ in orders))
    order, leading = phases[0]
    if pole > 5 or order >= 0 or any(p != order for p, _ in phases):
        return None
    ratios = [sp.cancel(c / leading) for _, c in phases]
    if any(ratio.is_Rational is not True for ratio in ratios):
        return None
    divisor = sp.ilcm(*(ratio.q for ratio in ratios))
    leading /= divisor
    phase = leading * t**order
    sine, cosine = sp.Dummy("phase_sine"), sp.Dummy("phase_cosine")
    replacements = {}
    for marker, atom, ratio in zip(parameters, atoms, ratios, strict=True):
        multiple = ratio * divisor
        if not 1 <= abs(multiple) <= 3:
            return None
        offset = atom.args[0] - multiple * phase
        center = rational_value(offset, t, 0)
        if center is None or center.is_real is not True or center.is_finite is not True:
            return None
        shift = sp.cancel(offset - center)
        delta = rational_order(shift, t) if shift != 0 else None
        if shift != 0 and (delta is None or delta[0] <= 0):
            return None
        # Taylor errors are O(t**(pole + 1)), uniformly in the phase. A fixed
        # polynomial in bounded atoms preserves this order before division.
        even = sum(
            (-1) ** (k // 2) * shift**k / sp.factorial(k) for k in range(0, pole + 1, 2)
        )
        odd = sum(
            (-1) ** (k // 2) * shift**k / sp.factorial(k) for k in range(1, pole + 1, 2)
        )
        cos_m = sp.chebyshevt(abs(multiple), cosine)
        sin_m = sp.sign(multiple) * sine * sp.chebyshevu(abs(multiple) - 1, cosine)
        cos_center = cos_m * sp.cos(center) - sin_m * sp.sin(center)
        sin_center = sin_m * sp.cos(center) + cos_m * sp.sin(center)
        replacements[marker] = (
            sin_center * even + cos_center * odd
            if atom.func is sp.sin
            else cos_center * even - sin_center * odd
        )
    approximation = skeleton.xreplace(replacements)
    if bounded_expansion_width(approximation, 192) > 192:
        return None
    reduced = sp.rem(approximation, sine**2 + cosine**2 - 1, sine)
    periodic = sp.S.Zero
    for (i, j), coefficient in sp.Poly(reduced, sine, cosine).terms():
        value = rational_value(coefficient, t, 0)
        if value is None or value.is_finite is not True:
            return None
        periodic += value * sine**i * cosine**j
    return periodic, sine, cosine, order, leading


def shifted_phase_certificate(expr, x, point, domain, assumptions):
    """Evaluate shared rational phases on real endpoint charts.

    Supported outer forms are polynomials in the phase atoms with rational
    coefficients, including poles of bounded order. Periodic denominators and
    domains with restricted phase residues require separate evidence.
    """
    if (
        not expr.has(sp.sin, sp.cos)
        or len(expr.atoms(sp.sin, sp.cos)) < 2
        or sp.count_ops(expr) > 50
        or expr.has(sp.Float)
        or expr.free_symbols - {x}
        or assumptions is not sp.S.true
        or x.is_integer is True
        or x.is_real is False
    ):
        return None
    t = sp.Dummy("positive_phase_coordinate", positive=True)
    charts = real_endpoint_charts(x, point, domain, t)
    # A finite result needs a uniform certificate on every admitted side.
    # Any two conflicting residues on a single side already refute a limit.
    constants = []
    for chart in charts:
        data = _phase_polynomial(expr.subs(x, chart), t)
        if data is None:
            return None
        periodic, sine, cosine, order, leading = data
        if not periodic.has(sine, cosine):
            constants.append(periodic)
            continue
        degree = sp.Poly(periodic, sine, cosine).total_degree()
        n = sp.Dummy("shifted_phase_index", positive=True, integer=True)
        witnesses = []
        angles = (sp.S.Zero, sp.pi, sp.pi / 2, 3 * sp.pi / 2) + tuple(
            2 * sp.pi * k / (2 * degree + 1) for k in range(1, 2 * degree + 1)
        )
        for angle in angles:
            value = periodic.subs({sine: sp.sin(angle), cosine: sp.cos(angle)})
            phases = sp.sign(leading) * 2 * sp.pi * n + angle
            inverse = (phases / leading) ** (sp.S.One / order)
            witness = LimitEvidence(
                "attained_shifted_phase",
                "Inverting the real monomial phase attains the displayed residue. "
                "The Taylor remainder tends uniformly to zero after the outer "
                "rational coefficients are applied. Original rational poles are "
                "avoided eventually on this real chart.",
                ((x, chart.subs(t, inverse)),),
                value,
            )
            if not witnesses:
                witnesses.append(witness)
            elif (value - witnesses[0].value).is_zero is False:
                return LimitStatus.DOES_NOT_EXIST, None, (witnesses[0], witness)
        return None
    if constants and all(value == constants[0] for value in constants):
        return answer(
            constants[0],
            "uniform_shifted_phase",
            "Uniform Taylor errors vanish after accounting for the outer poles. "
            "The remaining trigonometric polynomial is constant on the unit circle.",
        )
    return None
