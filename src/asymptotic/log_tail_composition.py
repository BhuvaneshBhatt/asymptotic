"""Principal logarithms of finite values and real-ray tails."""

from functools import cache

import sympy as sp

from ._symbolic_policy import bounded_ask
from .compact_limit_germs import answer
from .limit_models import LimitEvidence, LimitStatus
from .local_tail_germs import budget, fixed_finite


def logarithmic_tail_certificate(expr, variable, point, domain, assumptions):
    """Compose signed radial divergence and finite limits on real rays.

    A diverging principal logarithm has bounded imaginary part. An outer
    logarithm only needs unbounded magnitude of its input. Exponentiation
    of a diverging value requires a separately established real argument.
    """
    if (
        not isinstance(expr, sp.Expr)
        or not expr.has(sp.log)
        or (point not in (0, sp.oo, -sp.oo))
        or variable.is_real is False
        or (point == 0 and variable.is_integer is True)
        or assumptions.has(variable)
        or not budget(expr, 55)
    ):
        return None
    if point in (sp.oo, -sp.oo):
        if domain is not sp.true:
            return None
        sides = (1,) if point is sp.oo else (-1,)
    elif domain is sp.true:
        sides = (
            (1,)
            if variable.is_nonnegative
            else (-1,)
            if variable.is_nonpositive
            else (1, -1)
        )
    elif domain == (variable > 0):
        sides = (1,)
    elif domain == (variable < 0):
        sides = (-1,)
    else:
        return None
    if (variable.is_nonnegative and -1 in sides) or (
        variable.is_nonpositive and 1 in sides
    ):
        return None
    t = sp.Dummy("log_radius", positive=True)
    at_infinity = point in (sp.oo, -sp.oo)
    clauses = sp.And.make_args(assumptions)

    def nonzero(value):
        return (
            value.is_zero is False
            or sp.Ne(value, 0) in clauses
            or sp.Gt(value, 0, evaluate=False) in clauses
            or sp.Lt(value, 0, evaluate=False) in clauses
            or bounded_ask(sp.Q.nonzero(value), assumptions) is True
        )

    @cache
    def sign(value):
        coefficient, part = value.as_coeff_Mul()
        if sp.Gt(part, 0, evaluate=False) in clauses or sp.Q.positive(part) in clauses:
            return 1 if coefficient > 0 else -1
        if sp.Lt(part, 0, evaluate=False) in clauses or sp.Q.negative(part) in clauses:
            return -1 if coefficient > 0 else 1
        if value.is_positive or bounded_ask(sp.Q.positive(value), assumptions) is True:
            return 1
        if value.is_negative or bounded_ask(sp.Q.negative(value), assumptions) is True:
            return -1
        return None

    @cache
    def evaluate(node):
        if node == t:
            return sp.oo if at_infinity else sp.S.Zero
        if not node.has(t):
            return node if fixed_finite(node) else None
        if node.is_Add:
            parts = tuple(map(evaluate, node.args))
            if None in parts or (sp.oo in parts and -sp.oo in parts):
                return None
            if sp.oo in parts:
                return sp.oo
            if -sp.oo in parts:
                return -sp.oo
            return sp.Add(*parts)
        if node.is_Mul:
            parts = tuple(map(evaluate, node.args))
            if None in parts:
                return None
            divergence = [a for a in parts if a in (sp.oo, -sp.oo)]
            finite = sp.Mul(*(a for a in parts if a not in (sp.oo, -sp.oo)))
            if not divergence:
                return finite
            factor = sign(finite)
            return (
                None
                if factor is None
                else factor
                * sp.prod(-1 if a is -sp.oo else 1 for a in divergence)
                * sp.oo
            )
        if node.is_Pow and node.exp.is_Integer:
            if node.base == t and not at_infinity and node.exp < 0:
                return sp.oo
            base = evaluate(node.base)
            if base in (sp.oo, -sp.oo):
                return (
                    sp.S.Zero
                    if node.exp < 0
                    else (-sp.oo if base is -sp.oo and node.exp.is_odd else sp.oo)
                )
            if base is None or (node.exp < 0 and base.is_zero is not False):
                return None
            return base**node.exp
        if node.func is sp.log:
            argument = node.args[0]
            value = evaluate(argument)
            if value in (sp.oo, -sp.oo):
                return sp.oo
            if value == 0:
                amplitude, scale = argument.as_independent(t, as_Add=False)
                power = scale.as_powers_dict().get(t, 0)
                if scale == t**power and power != 0 and nonzero(amplitude):
                    return -sp.oo
            if value is not None and (value.is_positive or value.is_real is False):
                return sp.log(value)
            if value is not None and nonzero(value) and argument.is_polynomial(t):
                coefficients = sp.Poly(argument, t).all_coeffs()
                if all(
                    c.is_real is True or sp.Q.real(c) in clauses for c in coefficients
                ):
                    # The argument stays real and keeps the sign of its
                    # nonzero center. Negative arguments use the same
                    # principal boundary value throughout this real chart.
                    return sp.log(value)
            if (
                value is not None
                and sign(value) == -1
                and not at_infinity
                and sp.count_ops(argument) <= 8
            ):
                slope = sp.diff(argument, t)
                if not slope.has(t) and fixed_finite(slope):
                    imaginary = sp.im(slope)
                    side = 1 if imaginary.is_zero else sign(imaginary)
                    if side is not None:
                        return sp.log(-value) + side * sp.I * sp.pi
            return None
        if node.func in (sp.exp, sp.atan):
            argument = node.args[0]
            value = evaluate(argument)
            if value in (sp.oo, -sp.oo):
                real = (
                    argument.is_real is True
                    or all(
                        p.is_real is True or sign(p) is not None
                        for p in argument.free_symbols
                    )
                    and _real_exponential_tree(argument)
                )
                if real:
                    return node.func(value)
            elif value is not None and (node.func is sp.exp or value.is_real is True):
                return node.func(value)
        return None

    def real_ray(side):
        ray = expr.subs(variable, side * t)
        if at_infinity:
            logarithms = ray.atoms(sp.log)
            if len(logarithms) == 1:
                log = next(iter(logarithms))
                amp, scale = log.args[0].as_independent(t, as_Add=False)
                if fixed_finite(amp) and nonzero(amp):
                    if scale == t and ray in (log, -t * log):
                        return sp.oo if ray == log else -sp.oo
                    if scale == sp.exp(t):
                        outer = ray + log
                        if outer.func is sp.exp:
                            rate = outer.args[0] / scale
                            if (
                                not rate.has(t)
                                and fixed_finite(rate)
                                and sign(rate) == 1
                            ):
                                return sp.oo
        else:
            numerator, denominator = sp.fraction(ray)
            if numerator.func is sp.log:
                argument = numerator.args[0]

                def order(node):
                    amplitude, varying = node.as_independent(t, as_Add=False)
                    if varying.func is sp.sin:
                        multiplier, varying = varying.args[0].as_independent(
                            t, as_Add=False
                        )
                        amplitude *= multiplier
                    power = varying.as_powers_dict().get(t, sp.S.Zero)
                    if (
                        varying == t**power
                        and power.is_positive is True
                        and fixed_finite(amplitude)
                        and nonzero(amplitude)
                    ):
                        return power
                    return None

                top = order(argument)
                if top is not None:
                    if denominator.func is sp.log:
                        bottom = order(denominator.args[0])
                        if bottom is not None:
                            return top / bottom
                    value = evaluate(denominator)
                    if value is not None and value.is_finite is True:
                        polarity = sign(value)
                        if polarity is not None:
                            return -polarity * sp.oo
        value = evaluate(ray)
        if value is not None or not at_infinity:
            return value
        top, bottom = ray.as_numer_denom()
        if top.func is sp.log and top.args[0].is_polynomial(t):
            coefficients = sp.Poly(top.args[0], t).all_coeffs()
            if not all(map(fixed_finite, coefficients)) or not any(
                a.is_zero is False for a in coefficients
            ):
                return None
            for log in bottom.atoms(sp.log):
                arg = log.args[0]
                if (
                    arg.is_polynomial(t)
                    and arg.coeff(t).is_positive is True
                    and not (arg - arg.coeff(t) * t).has(t)
                ):
                    poly = bottom.as_poly(log)
                    if (
                        poly is not None
                        and poly.degree() >= 2
                        and fixed_finite(poly.as_expr().subs(log, 0))
                        and poly.LC().is_zero is False
                        and not any(c.has(t) for c in poly.all_coeffs())
                    ):
                        return sp.S.Zero
        return None

    values = tuple(map(real_ray, sides))
    if None in values:
        return None
    statement = "The principal logarithm has real part log of the modulus and bounded imaginary part. Its growth and the outer arithmetic are controlled on each admitted real ray."
    if len(values) == 1 or values[0] == values[1]:
        return answer(values[0], "logarithmic_tail_composition", statement)
    from ._limit_composition import _exact_equal

    if not at_infinity and _exact_equal(*values) is False:
        j = sp.Dummy("log_ray_index", positive=True, integer=True)
        return (
            LimitStatus.DOES_NOT_EXIST,
            None,
            tuple(
                LimitEvidence(
                    "logarithmic_tail_ray", statement, ((variable, side / j),), value
                )
                for side, value in zip(sides, values, strict=True)
            ),
        )
    return None


def _real_exponential_tree(node):
    return (
        node.is_Number
        or node.is_Symbol
        or (
            node.func in (sp.Add, sp.Mul, sp.exp)
            and all(map(_real_exponential_tree, node.args))
        )
    )


def exponential_over_log_zero(expr, x, point, domain, assumptions):
    """Classify exp(f/log(g)) from a real pole of f and a real zero of g.

    Real elementary Puiseux germs establish the signs on each admitted side.
    A negative g keeps the principal i*pi term. If the modulus grows, the
    continuously divergent imaginary exponent rules out a fixed direction.
    """
    if (
        expr.func is not sp.exp
        or point.is_finite is not True
        or assumptions is not sp.true
        or expr.free_symbols - {x}
        or expr.has(sp.Float, sp.I)
        or not budget(expr, 45)
    ):
        return None
    numerator, denominator = expr.args[0].as_numer_denom()
    if denominator.func is not sp.log:
        return None
    argument = denominator.args[0]
    heads = (sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc, sp.sinh, sp.cosh, sp.exp)
    if any(
        atom.func not in heads
        for part in (numerator, argument)
        for atom in part.atoms(sp.Function)
    ):
        return None

    from .attained_ray_germs import ray_leading_term
    from .local_tail_germs import real_endpoint_charts

    radius = sp.Dummy("logarithmic_zero_distance", positive=True)
    values = []
    for chart in real_endpoint_charts(x, point, domain, radius):
        pole = ray_leading_term(numerator.subs(x, chart), radius)
        zero = ray_leading_term(argument.subs(x, chart), radius)
        if pole is None or zero is None or pole[1] >= 0 or zero[1] <= 0:
            return None
        if pole[0].is_positive is True:
            values.append(sp.S.Zero)
        elif pole[0].is_negative is True and zero[0].is_negative is True:
            values.append(sp.zoo)
        elif pole[0].is_negative is True and zero[0].is_positive is True:
            values.append(sp.oo)
        else:
            return None
    if not values or any(value != values[0] for value in values):
        return None
    return answer(
        values[0],
        "exponential_over_logarithmic_zero",
        "The real part of the exponent has leading scale f/log(abs(g)). "
        "For negative g the imaginary part has leading scale "
        "-pi*f/log(abs(g))**2, which diverges continuously. Its phase winds "
        "while the modulus is controlled by the real part.",
    )
