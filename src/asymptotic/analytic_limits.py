"""Analytic function contracts and periodic discontinuity limits."""

import sympy as sp
from sympy.core.function import AppliedUndef

from .limit_models import LimitEvidence, LimitStatus, SimultaneousLimitResult


def normalize_direction(direction):
    """Normalize named real directions to outward real approach signs."""
    aliases = {"above": "+", "below": "-", "both": None}
    return aliases.get(direction, direction)


def analytic_limit(
    expr,
    x,
    point,
    *,
    direction=None,
    analytic_functions=(),
    assumptions=True,
    return_result=False,
):
    """Evaluate a limit with a call-scoped analytic contract for named functions.

    Finite image points and the variable approach domain must be admissible.
    Unspecified functions receive no continuity assumption. Value mode is the
    default; return_result=True exposes status, hypotheses and evidence."""
    from .limits import limit
    from .path_limits import _value_or_result, one_sided_limit

    expr, x, point = map(sp.sympify, (expr, x, point))
    direction = normalize_direction(direction)
    if direction not in (None, "+", "-"):
        raise ValueError("unsupported direction: " + str(direction))
    if not isinstance(x, sp.Symbol):
        raise TypeError("limit variable must be a symbol")
    if point.has(x):
        raise ValueError("limit target must be independent of the approach variable")
    assumptions = sp.sympify(assumptions)
    clauses = sp.And.make_args(assumptions)
    constrained_chart = assumptions is sp.false or assumptions.has(x)
    sides = (1,) if direction == "+" else (-1,) if direction == "-" else (1, -1)
    if x.is_nonnegative is True:
        sides = tuple(
            side for side in sides if point.is_positive or (point == 0 and side == 1)
        )
    elif x.is_nonpositive is True:
        sides = tuple(
            side for side in sides if point.is_negative or (point == 0 and side == -1)
        )
    if (
        expr.func is sp.tan
        and sides
        and not constrained_chart
        and x.is_integer is not True
        and x.is_real is not False
    ):
        phase = expr.args[0]
        slope = sp.diff(phase, x)
        half_period = sp.expand_mul(phase.subs(x, point) / sp.pi - sp.S.Half)
        if (
            not slope.has(x)
            and slope.is_real is True
            and slope.is_finite is True
            and slope.is_zero is False
            and (half_period.is_integer is True or sp.Q.integer(half_period) in clauses)
        ):
            index = sp.Dummy("tangent_index", integer=True, positive=True)
            evidence = tuple(
                LimitEvidence(
                    "integer_half_period_tangent",
                    "At an odd half-period tangent is minus the cotangent of "
                    "the displacement. Its simple pole has the opposite sign "
                    "from the signed affine displacement.",
                    ((x, point + side / index),),
                    -side * sp.sign(slope) * sp.oo,
                )
                for side in sides
            )
            status = (
                LimitStatus.PROVED if len(sides) == 1 else LimitStatus.DOES_NOT_EXIST
            )
            value = evidence[0].value if len(sides) == 1 else None
            return _value_or_result(
                SimultaneousLimitResult(expr, (x,), (point,), status, value, evidence),
                return_result,
            )
    if (
        expr == sp.csc(sp.pi * x)
        and (point.is_integer is True or sp.Q.integer(point) in clauses)
        and x.is_integer is not True
        and x.is_real is not False
        and sides
        and not constrained_chart
    ):
        from .fixed_ray_branch_germs import DirectionalInfinity

        n = sp.Dummy("integer_pole_index", positive=True, integer=True)
        items = tuple(
            LimitEvidence(
                "integer_lattice_cosecant_pole",
                "The exact identity sin(pi*(k+h))=(-1)^k*sin(pi*h) gives a simple pole at an integer k. At h=+/-1/n, the denominator is nonzero for n>1 and each normalized direction is attained.",
                ((x, point + side / n),),
                DirectionalInfinity(side * (-1) ** point),
            )
            for side in sides
        )
        status = LimitStatus.PROVED if len(sides) == 1 else LimitStatus.DOES_NOT_EXIST
        result = SimultaneousLimitResult(
            expr,
            (x,),
            (point,),
            status,
            items[0].value if len(sides) == 1 else None,
            items,
            (x,),
            sp.S.true,
        )
        return _value_or_result(result, return_result)
    if (
        isinstance(point, sp.Symbol)
        and point.is_integer is not True
        and sp.Q.integer(point) in clauses
    ):
        from dataclasses import replace

        integer = sp.Dummy("integer_center", integer=True)
        inner = analytic_limit(
            expr.xreplace({point: integer}),
            x,
            integer,
            direction=direction,
            analytic_functions=analytic_functions,
            assumptions=sp.sympify(assumptions).xreplace({point: integer}),
            return_result=True,
        )
        back = {integer: point}
        evidence = tuple(
            replace(
                e,
                statement=e.statement.replace(str(integer), str(point)),
                value=e.value.xreplace(back)
                if isinstance(e.value, sp.Basic)
                else e.value,
                substitutions=tuple((v, q.xreplace(back)) for v, q in e.substitutions),
            )
            for e in inner.evidence
        )
        result = replace(
            inner,
            expression=expr,
            target=(point,),
            value=inner.value.xreplace(back)
            if isinstance(inner.value, sp.Basic)
            else inner.value,
            domain=inner.domain.xreplace(back),
            evidence=evidence,
        )
        return _value_or_result(result, return_result)
    chart_ok = x.is_zero is not True and x.is_finite is not False
    chart_ok &= not (x.is_real is True and point.is_real is False)
    if x.is_nonnegative is True:
        chart_ok &= point.is_nonnegative is True and not (
            point.is_zero is True and direction == "-"
        )
    if x.is_nonpositive is True:
        chart_ok &= point.is_nonpositive is True and not (
            point.is_zero is True and direction == "+"
        )
    if (
        chart_ok
        and isinstance(expr, AppliedUndef)
        and expr.func.__name__ in analytic_functions
        and len(expr.args) == 1
    ):
        arg = expr.args[0]
        value = None
        clauses = sp.And.make_args(sp.sympify(assumptions))
        if (
            constrained_chart
            or x.is_integer is True
            or x.is_real is False
            or point.has(x)
            or not (point.is_finite is True or sp.Q.finite(point) in clauses)
        ):
            return limit(
                expr, x, point, assumptions=assumptions, return_result=return_result
            )
        if arg == x:
            value = expr.func(point)
        elif arg == sp.real_root(x, 3) and sp.Q.real(point) in sp.And.make_args(
            sp.sympify(assumptions)
        ):
            value = sp.Piecewise(
                (expr.func(-((-point) ** sp.Rational(1, 3))), point < 0),
                (expr.func(point ** sp.Rational(1, 3)), True),
            )
        if value is not None:
            result = SimultaneousLimitResult(
                expr,
                (x,),
                (point,),
                LimitStatus.PROVED,
                value,
                (
                    LimitEvidence(
                        "analytic_function_contract",
                        "The caller declares this function analytic at the finite image point. The identity or real cube-root inner map is continuous there; the declaration is scoped to this call, and does not give any other undefined function continuity.",
                        value=value,
                    ),
                ),
                (x,),
                sp.S.true,
            )
            return _value_or_result(result, return_result)
    if point in (sp.oo, -sp.oo):
        return limit(
            expr, x, point, assumptions=assumptions, return_result=return_result
        )
    if direction in ("+", "-"):
        return one_sided_limit(
            expr,
            x,
            point,
            direction=direction,
            assumptions=assumptions,
            return_result=return_result,
        )
    if direction is not None:
        raise ValueError("unsupported direction: " + str(direction))
    return limit(expr, x, point, assumptions=assumptions, return_result=return_result)


class SquareWave(sp.Function):
    """Odd period-one wave, with zero values at its jumps."""

    nargs = (1, 2)

    @classmethod
    def eval(cls, *args):
        if len(args) == 2:
            heights, z = args
            if not isinstance(heights, sp.Tuple) or len(heights) != 2:
                return None
            lo, hi = heights
            return (lo + hi) / 2 + (hi - lo) * cls(z) / 2
        z = args[0]
        if z.is_Rational:
            if (2 * z).is_Integer:
                return sp.S.Zero
            return sp.S.One if z % 1 < sp.S.Half else -sp.S.One


def square_wave_certificate(expr, x, point, domain, assumptions):
    """Evaluate attained one-sided wave values on an affine real phase chart."""
    from .local_nonexistence_families import _sides
    from .special_function_limit_germs import linear_in

    if sp.count_ops(expr) > 40:
        return None
    atoms = expr.atoms(SquareWave)
    if len(atoms) != 1:
        return None
    sides = _sides(x, sp.sympify(point), domain, assumptions)
    if not sides:
        return None
    atom = next(iter(atoms))
    arg = atom.args[0]
    slope = sp.diff(arg, x)
    center = arg.subs(x, point)
    if (
        slope.has(x)
        or slope.is_real is not True
        or slope.is_finite is not True
        or slope.is_zero is not False
        or not center.is_Rational
    ):
        return None
    data = linear_in(expr, atom)
    if data is None or any(c.has(x) or c.is_finite is not True for c in data):
        return None
    a, b = data
    n = sp.Dummy("attained_wave_n", integer=True, positive=True)
    items = []
    for side in sides:
        phase = center % 1
        if phase in (0, sp.S.Half):
            above = (side * slope).is_positive
            wave = (1 if above else -1) if phase == 0 else (-1 if above else 1)
        else:
            wave = 1 if phase < sp.S.Half else -1
        value = a * wave + b
        items.append(
            LimitEvidence(
                "attained_square_wave_sides",
                "The exact period-one definition has jumps at integers and half-integers. A nonzero real affine slope determines the side of the jump. x=point+/-1/n eventually stays in the relevant open half-period and avoids every discontinuity.",
                ((x, point + side / n),),
                value,
            )
        )
    if all(i.value == items[0].value for i in items):
        return LimitStatus.PROVED, items[0].value, tuple(items)
    return LimitStatus.DOES_NOT_EXIST, None, tuple(items)


def analytic_radial_pole(expr, variables, target, domain, assumptions, functions):
    """Certify a positive radial pole on the nonzero analytic-center fiber.

    The caller supplies the analytic heads. A centered Euclidean radius to
    a fixed positive power is nonzero off the target. A polynomial numerator
    in analytic values at affine coordinates is continuous. A zero center
    requires derivative data and is outside this certificate.
    """
    from ._polynomial_bounds import bounded_degree
    from ._symbolic_policy import bounded_assumption_entails
    from .fixed_ray_branch_germs import DirectionalInfinity
    from .proof_obligations import ObligationKind, ProofObligation

    if (
        len(variables) < 2
        or len(variables) != len(target)
        or domain is not sp.true
        or assumptions is sp.false
        or assumptions.has(*variables)
        or sp.count_ops(expr) > 60
        or any(
            v.assumptions0
            not in (
                sp.Symbol(v.name).assumptions0,
                sp.Symbol(v.name, real=True).assumptions0,
            )
            for v in variables
        )
        or any(
            p.is_real is not True or p.is_finite is not True or p.has(*variables)
            for p in target
        )
    ):
        return None
    numerator, denominator = expr.as_numer_denom()
    radius = sum((v - p) ** 2 for v, p in zip(variables, target, strict=True))
    base, exponent = denominator.as_base_exp()
    if base != radius or exponent.is_Rational is not True or exponent <= 0:
        return None
    names = {item if isinstance(item, str) else item.__name__ for item in functions}
    calls = numerator.atoms(AppliedUndef)
    if not calls or any(
        call.func.__name__ not in names
        or any(bounded_degree(arg, variables, 1) is None for arg in call.args)
        for call in calls
    ):
        return None
    center = dict(zip(variables, target, strict=True))
    markers = {call: sp.Dummy("declared_analytic_value") for call in calls}
    model = numerator.xreplace(markers)
    generators = (*variables, *markers.values())
    if bounded_degree(model, generators, 8) is None or any(
        coefficient.is_finite is not True
        for coefficient in sp.Poly(model, *generators).coeffs()
    ):
        return None
    images = {call: call.subs(center, simultaneous=True) for call in calls}
    if any(
        arg.is_finite is not True for value in images.values() for arg in value.args
    ):
        return None
    constant = numerator.subs(center, simultaneous=True)
    condition = sp.Ne(constant, 0)
    if (
        condition is sp.false
        or bounded_assumption_entails(sp.Not(condition), assumptions) is True
    ):
        return None
    value = DirectionalInfinity(constant / sp.Abs(constant))
    evidence = LimitEvidence(
        "analytic_radial_pole",
        "The declared analytic calls are continuous at the affine image "
        "centers. A nonzero limiting numerator fixes the divergent quotient's "
        "direction because the punctured radial denominator is positive.",
    )
    known = (
        condition is sp.true
        or bounded_assumption_entails(condition, assumptions) is True
    )
    if known:
        return SimultaneousLimitResult(
            expr,
            variables,
            target,
            LimitStatus.PROVED,
            value,
            (evidence,),
            variables,
            domain,
        )
    return SimultaneousLimitResult(
        expr,
        variables,
        target,
        LimitStatus.UNKNOWN,
        evidence=(evidence,),
        reduced_variables=variables,
        domain=domain,
        conditional_value=value,
        condition=condition,
        obligations=(
            ProofObligation(
                ObligationKind.PARAMETER_ORDER,
                "Resolve the center value. The zero fiber requires angular Taylor data.",
                expression=str(condition),
            ),
        ),
    )
