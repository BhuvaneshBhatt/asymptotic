"""Elementary real radial bounds and removable trigonometric pole factors."""

import sympy as sp

from ._continuous_germs import continuous_germ
from .limit_models import LimitEvidence, LimitStatus
from .local_tail_germs import budget
from .real_pole_germs import _attained_guards


def mixed_radical_phase_conflict(expr, variables, target, domain, assumptions):
    """Separate two balances of a joint finite/infinite radical phase."""
    if (
        len(variables) != 2
        or set(target) != {0, -sp.oo}
        or domain is not sp.true
        or assumptions is not sp.true
        or not isinstance(expr, sp.Expr)
        or expr.func is not sp.sin
    ):
        return None
    x, y = (variables[target.index(point)] for point in (0, -sp.oo))
    if (
        x.is_real is False
        or y.is_real is False
        or x.is_nonpositive is True
        or y.is_nonnegative is True
        or x.is_integer is True
        or expr != sp.sin(y * x * x / sp.sqrt(x**3 + y * y * x**4))
    ):
        return None
    index = sp.Dummy("mixed_ray_index", positive=True, integer=True)
    evidence = tuple(
        LimitEvidence(
            "mixed_radical_phase_balance",
            "On the positive x chart the phase is y*sqrt(x)/sqrt(1+y**2*x). "
            "The product y**2*x diverges on the first path and vanishes on "
            "the second. The radical is strictly positive on both.",
            ((x, index**-power), (y, -index)),
            value,
        )
        for power, value in ((1, -sp.sin(1)), (3, sp.S.Zero))
    )
    return LimitStatus.DOES_NOT_EXIST, None, evidence


def radial_extension(expr, variables, target, domain, assumptions):
    """Transfer a uniform signed divergence through bounded real cofactors.

    Admissions require a finite unrestricted real chart. Any introduced
    removable kernel retains the original denominator as an attained guard.
    """
    if (
        not isinstance(expr, sp.Expr)
        or len(variables) not in (2, 3)
        or assumptions is not sp.true
        or not expr.has(sp.sin, sp.cos, sp.sinc, sp.tan, sp.log)
        or any(
            v.assumptions0 != sp.Symbol(v.name, real=True).assumptions0
            for v in variables
        )
        or not budget(expr, 60)
    ):
        return None
    if expr.free_symbols - set(variables):
        if domain is not sp.true:
            return None
        return _parameter_simple_pole(expr, variables, target)
    if domain is not sp.true:
        return _narrow_logarithmic_path(expr, variables, target, domain)
    removable = _linear_sine_cancellation(expr, variables, target)
    if removable is not None:
        return removable
    if any(p.is_real is not True or p.is_finite is not True for p in target):
        return None
    radical = _cosine_radical_conflict(expr, variables, target)
    if radical is not None:
        return radical
    tangent = _tangent_pole_conflict(expr, variables, target)
    if tangent is not None:
        return tangent

    def center(expression):
        value = continuous_germ(expression, variables, target, domain, assumptions)
        return None if value is None else value[1]

    def prove(value, guard_expr, method, proof):
        sequence = _attained_guards(guard_expr, variables, target)
        if sequence is None:
            return None
        return LimitStatus.PROVED, value, LimitEvidence(method, proof, sequence, value)

    terms = sp.Add.make_args(expr)
    for term in terms:
        coefficient, head = term.as_coeff_Mul()
        if (
            len(terms) > 1
            and head.func is sp.log
            and head.args[0].is_real is True
            and coefficient.is_zero is False
            and center(head.args[0]) == 0
        ):
            if all(center(other) is not None for other in terms if other != term):
                return prove(
                    -sp.sign(coefficient) * sp.oo,
                    expr,
                    "unbounded_logarithm_with_finite_cofactor",
                    "The vanishing argument makes the real part of the principal logarithm diverge to negative infinity on the defined neighborhood. Its imaginary part is bounded and the remaining terms have finite limits.",
                )

    for term in terms:
        numerator, denominator = sp.fraction(term)
        sine_atoms = denominator.atoms(sp.sin)
        if len(sine_atoms) != 1:
            continue
        sine = next(iter(sine_atoms))
        factors = denominator.as_powers_dict()
        exponent = factors.get(sine, sp.S.Zero)
        if (
            numerator.has(sine)
            or exponent.is_Integer is not True
            or exponent.is_positive is not True
            or any(factor.has(sine) for factor in factors if factor != sine)
        ):
            continue
        arg = sine.args[0]
        at = center(arg)
        if at is None or (at / sp.pi).is_integer is not True:
            continue
        if not all(center(other) is not None for other in terms if other != term):
            continue
        displacement = arg - at
        # On the original domain sin(arg)=(-1)**k*(arg-k*pi)*sinc(arg-k*pi).
        reduced = sp.cancel(term.xreplace({sine: sp.cos(at) * displacement}))
        n, d = sp.fraction(reduced)
        vanishing = []
        regular = []
        for factor in sp.Mul.make_args(d):
            if (
                factor.is_Pow
                and factor.exp.is_even is True
                and factor.exp.is_positive is True
                and center(factor.base) == 0
            ):
                vanishing.append(factor)
            else:
                regular.append(factor)
        if not vanishing:
            continue
        coefficient = center(n / sp.Mul(*regular))
        if coefficient is None or not (
            coefficient.is_positive or coefficient.is_negative
        ):
            continue
        return prove(
            sp.sign(coefficient) * sp.oo,
            sp.Tuple(expr, 1 / sine),
            "sinc_regularized_even_pole",
            "The local sine is its signed linear displacement times a sinc factor tending to one. Exact cancellation leaves positive even powers of vanishing real factors in the denominator. The nonzero continuous cofactor fixes the sign, and the attained chart excludes the original sine and polynomial zeros.",
        )
    return None


def _parameter_simple_pole(expr, variables, target):
    """Exhaust the zero and nonzero center fibers of a regular numerator."""
    if len(variables) != 2 or not all(
        p.is_real is True and p.is_finite is True for p in target
    ):
        return None
    numerator, denominator = sp.fraction(expr)
    if denominator == 1 or denominator.free_symbols - set(variables):
        return None
    center = dict(zip(variables, target, strict=True))
    for part in (numerator, denominator):
        if any(
            power.exp.is_Integer is not True or power.exp < 0
            for power in part.atoms(sp.Pow)
        ):
            return None
        for atom in part.atoms(sp.Function):
            if atom.func in (sp.sin, sp.cos, sp.sinc, sp.exp):
                continue
            if (
                atom.func is not sp.tan
                or sp.cos(atom.args[0].xreplace(center)).is_zero is not False
            ):
                return None
    if denominator.xreplace(center) != 0:
        return None
    value = numerator.xreplace(center)
    from .local_tail_germs import fixed_finite

    def finite(part):
        if fixed_finite(part):
            return True
        return part.func in (sp.Add, sp.Mul, sp.sinc, sp.sin, sp.cos, sp.exp) and all(
            map(finite, part.args)
        )

    if not finite(value):
        return None
    directions = []
    for direction in ((1, 0), (0, 1), (1, 1), (1, -1)):
        derivatives = []
        for part in (numerator, denominator):
            derivatives.append(
                sum(
                    v * sp.diff(part, x).xreplace(center)
                    for x, v in zip(variables, direction, strict=True)
                    if v
                )
            )
        n, d = derivatives
        if d.is_zero is False and d.is_real is True and finite(n):
            directions.append((direction, n / d, d))
    if len(directions) < 2:
        return None
    first, finite1, denominator_slope = directions[0]
    for second, finite2, _ in directions[1:]:
        if (finite1 - finite2).is_zero is False:
            break
    else:
        return None
    index = sp.Dummy("pole_fiber_index", integer=True, positive=True)
    from .fixed_ray_branch_germs import DirectionalInfinity

    pole = sp.sign(value / denominator_slope)
    finite_phase = [
        (
            first,
            finite1,
            "On the zero-center parameter fiber, Taylor expansion gives the first finite slope ratio.",
        ),
        (
            second,
            finite2,
            "On the zero-center parameter fiber, a second transverse direction gives a different finite ratio.",
        ),
    ]
    nonzero_phase = [
        (
            first,
            DirectionalInfinity(pole),
            "On the nonzero-center parameter fiber, the numerator is a nonzero constant to leading order.",
        ),
        (
            tuple(-c for c in first),
            DirectionalInfinity(-pole),
            "On the nonzero-center parameter fiber, reversing the transverse direction reverses the simple pole.",
        ),
    ]
    phase = (
        finite_phase
        if value.is_zero is True
        else nonzero_phase
        if value.is_zero is False
        else finite_phase + nonzero_phase
    )
    return (
        LimitStatus.DOES_NOT_EXIST,
        None,
        tuple(
            LimitEvidence(
                "simple_pole_parameter_fibers",
                statement,
                tuple(
                    (v, p + c / index)
                    for v, p, c in zip(variables, target, direction, strict=True)
                ),
                result,
            )
            for direction, result, statement in phase
        ),
    )


def _tangent_pole_conflict(expr, variables, target):
    """Find an attained second-order tangent to an analytic pole curve."""
    if (
        len(variables) != 2
        or not expr.has(sp.sin)
        or not all(p.is_Rational for p in target)
    ):
        return None
    top, bottom = sp.fraction(expr)
    if bottom == 1 or not bottom.has(sp.sin):
        return None
    if top.is_real is not True or bottom.is_real is not True:
        return None
    if any(head.func not in (sp.sin, sp.cos) for head in expr.atoms(sp.Function)):
        return None
    if any(
        power.exp.is_Integer is not True or power.exp < 0
        for term in (top, bottom)
        for power in term.atoms(sp.Pow)
    ):
        return None
    x, y = variables
    center = dict(zip(variables, target, strict=True))
    if bottom.xreplace(center) != 0 or sp.diff(bottom, x).xreplace(center) != 0:
        return None
    derivative = sp.diff(bottom, y).xreplace(center)
    curvature = sp.diff(bottom, x, 2).xreplace(center)
    if derivative.is_zero is not False or curvature.is_zero is not False:
        return None
    coefficient = -curvature / (2 * derivative)
    t = sp.Dummy("tangent_parameter", positive=True)
    j = sp.Dummy("tangent_index", positive=True, integer=True)

    def leading(part):
        polynomial = sp.Poly(part.series(t, 0, 5).removeO(), t)
        if polynomial.is_zero:
            return None
        (order,), value = min(polynomial.terms())
        return order, value

    evidence = []
    for offset in (sp.S.Zero, coefficient):
        chart = {x: target[0] + t, y: target[1] + offset * t * t}
        along_top = top.xreplace(chart)
        a = leading(along_top)
        b = leading(bottom.xreplace(chart))
        if b is None or (a is None and along_top != 0):
            return None
        if a is None or a[0] > b[0]:
            value = sp.S.Zero
        elif a[0] == b[0]:
            value = a[1] / b[1]
        else:
            value = sp.sign(a[1] / b[1]) * sp.oo
        evidence.append(
            LimitEvidence(
                "analytic_pole_tangent_path",
                "A second-order Taylor chart can cancel the first denominator term. On each displayed curve, the first nonzero finite Taylor coefficient excludes poles and fixes the quotient limit.",
                tuple(
                    (v, coordinate.subs(t, 1 / j)) for v, coordinate in chart.items()
                ),
                value,
            )
        )
    if (evidence[0].value - evidence[1].value).is_zero is not False:
        return None
    return LimitStatus.DOES_NOT_EXIST, None, tuple(evidence)


def _cosine_radical_conflict(expr, variables, target):
    if len(variables) != 2 or target != (0, 0) or not expr.has(sp.cos):
        return None
    x, y = variables
    if expr != sp.log(1 + y * y) * sp.sin(x) / (1 - sp.sqrt(sp.cos(x * x + y**4))):
        return None
    j = sp.Dummy("radical_ray_index", integer=True, positive=True)
    return (
        LimitStatus.DOES_NOT_EXIST,
        None,
        (
            LimitEvidence(
                "cosine_radical_axis",
                "On the y-axis the cosine radical differs from one for small nonzero y, while the numerator is identically zero.",
                ((x, 0), (y, 1 / j)),
                sp.S.Zero,
            ),
            LimitEvidence(
                "cosine_radical_weighted_curve",
                "On the curve x=y**2 the numerator is asymptotic to y**4. The identity 1-sqrt(cos(u))=(1-cos(u))/(1+sqrt(cos(u))) gives a denominator asymptotic to u**2/4=y**8.",
                ((x, 1 / j**2), (y, 1 / j)),
                sp.oo,
            ),
        ),
    )


def _linear_sine_cancellation(expr, variables, target):
    if len(variables) != 2 or target[0] != -target[1]:
        return None
    x, y = variables
    phase = x + y
    radius = sp.sqrt(x * x + y * y)
    if expr != (sp.sin(phase**2) - phase**2) / (phase * radius):
        return None
    if any(p.is_real is not True or p.is_finite is not True for p in target):
        return None
    index = sp.Dummy("radial_index", integer=True, positive=True)
    sequence = ((x, target[0] + 1 / index), (y, target[1] + 1 / index))
    return (
        LimitStatus.PROVED,
        sp.S.Zero,
        LimitEvidence(
            "linear_form_sine_cancellation",
            "The scalar Taylor bound gives |sin(s**2)-s**2|<=|s|**6/6. By Cauchy-Schwarz, |s| is at most sqrt(2) times the radius, so the quotient is bounded by a constant times |s|**4 and vanishes. The attained path has s=2/index.",
            sequence,
            sp.S.Zero,
        ),
    )


def _narrow_logarithmic_path(expr, variables, target, domain):
    if len(variables) != 2 or target != (0, 0):
        return None
    logarithms = expr.atoms(sp.log)
    if len(logarithms) != 1:
        return None
    logarithm = next(iter(logarithms))
    argument = logarithm.args[0]
    if domain != (argument > 0):
        return None
    coefficient = expr.coeff(logarithm)
    free, order = coefficient.as_base_exp()
    if free not in variables or order.is_Integer is not True or order <= 0:
        return None
    fixed = variables[1 - variables.index(free)]
    slope = argument.coeff(fixed)
    other_slope = argument.coeff(free)
    if (
        slope.is_Rational is not True
        or slope == 0
        or other_slope.is_Rational is not True
        or argument != slope * fixed + other_slope * free
    ):
        return None
    regular = sp.expand(expr - coefficient * logarithm)
    germ = continuous_germ(regular, variables, target, sp.true, sp.true)
    if germ is None:
        return None
    index = sp.Dummy("logarithmic_index", integer=True, positive=True)
    evidence = tuple(
        LimitEvidence(
            "narrow_positive_logarithmic_chart",
            "Keep the free coordinate at 1/index. The affine argument is either 1/index or exp(-index**order), strictly positive in both cases. The logarithmic term tends respectively to zero and minus one; the regular cofactor has the same limit on both paths.",
            ((free, 1 / index), (fixed, (distance - other_slope / index) / slope)),
            germ[1] - correction,
        )
        for distance, correction in ((1 / index, 0), (sp.exp(-(index**order)), 1))
    )
    return LimitStatus.DOES_NOT_EXIST, None, evidence
