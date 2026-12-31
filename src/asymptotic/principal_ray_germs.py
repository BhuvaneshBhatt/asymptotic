"""Attained complex directions on real rays approaching a finite point."""

from functools import cache

import sympy as sp

from ._limit_composition import _exact_equal
from .fixed_ray_branch_germs import DirectionalInfinity
from .limit_models import LimitEvidence, LimitStatus


def _ray_value(expr, t):
    """Use a certified leading term c*t**p*(-log(t))**q on a real ray."""

    @cache
    def leading(node):
        if not node.has(t):
            return (0, 0, node) if node.is_finite is True else None
        if node == t:
            return 1, 0, sp.S.One
        if node.is_Add or node.is_Mul:
            terms = [leading(a) for a in node.args]
            if None in terms:
                return None
            if node.is_Mul:
                return (
                    sum(a for a, _, _ in terms),
                    sum(b for _, b, _ in terms),
                    sp.prod(c for _, _, c in terms),
                )
            terms = [term for term in terms if term[2] != 0]
            if not terms:
                return 0, 0, sp.S.Zero
            p, q, _ = min(terms, key=lambda term: (term[0], -term[1]))
            c = sp.Add(*(c for a, b, c in terms if (a, b) == (p, q)))
            return (p, q, c) if c.is_zero is False else None
        if node.is_Pow:
            base = leading(node.base)
            power = node.exp
            if base is None or power.is_Rational is not True or abs(power) > 12:
                return None
            p, q, c = base
            if c.is_zero is not False:
                return None
            if power.is_Integer is not True and not (
                c.is_positive is True or c.is_real is False or node.base.is_real is True
            ):
                return None
            return p * power, q * power, c**power
        if node.func is sp.Abs:
            first = leading(node.args[0])
            return None if first is None else (first[0], first[1], sp.Abs(first[2]))
        if node.func in (sp.log, sp.exp, sp.sin, sp.cos, sp.asin, sp.acos):
            argument = node.args[0]
            first = leading(argument)
            if first is None:
                return None
            p, q, c = first
            if node.func is sp.log and p != 0 and c.is_zero is False:
                return 0, 1, -sp.sympify(p)
            if p > 0 or (p == 0 and q < 0):
                if node.func is sp.log:
                    return None
                center = node.func(0)
                if center == 0:
                    return p, q, c
                return 0, 0, center
            if p != 0 or q != 0:
                return None
            if node.func in (sp.log, sp.asin, sp.acos) and not (
                argument.is_real is True
                or c.is_real is False
                or (node.func is sp.log and c.is_positive is True)
            ):
                return None
            center = node.func(c)
            if node.func is sp.log and c == 1:
                # log(1+s) has the same leading order as s. Keeping this
                # term lets a second logarithm dominate without a series.
                return leading(argument - 1)
            if node.func is sp.asin and c.is_real is True:
                if (c - 1).is_positive is True:
                    center = sp.pi / 2 - sp.I * sp.acosh(c)
                elif (c + 1).is_negative is True:
                    center = -sp.pi / 2 + sp.I * sp.acosh(-c)
            return (
                (0, 0, center)
                if center.is_finite is True and center.is_zero is False
                else None
            )
        return None

    data = leading(expr)
    if data is None:
        return None
    p, q, c = data
    if c == 0 or p > 0 or (p == 0 and q < 0):
        return sp.S.Zero
    if p == 0 and q == 0:
        return c
    if c.is_zero is False and c.is_finite is True:
        return DirectionalInfinity(sp.cancel(c / sp.Abs(c)))
    return None


def _directions_disagree(left, right):
    def phase(value):
        if value in (sp.oo, -sp.oo):
            return sp.S.One if value is sp.oo else -sp.S.One
        return value.args[0] if value.func is DirectionalInfinity else None

    a, b = phase(left), phase(right)
    if a is None and b is None:
        return _exact_equal(left, right) is False
    if a is None or b is None:
        return (left if a is None else right).is_finite is True
    return _exact_equal(a, b) is False


def principal_ray_conflict(expr, variables, target, domain, assumptions):
    """Prove a conflict on two attained real rays with principal branch values."""
    if (
        not isinstance(expr, sp.Expr)
        or domain is not sp.true
        or assumptions is not sp.true
        or not 1 <= len(variables) <= 3
        or expr.free_symbols - set(variables)
        or any(p.is_finite is not True or p.is_real is not True for p in target)
        or any(
            v.is_real is False
            or v.is_integer is True
            or v.is_nonpositive is True
            or v.is_nonnegative is True
            for v in variables
        )
        or sp.count_ops(expr) > 38
        or not (
            expr.has(sp.log, sp.asin, sp.acos)
            or any(
                p.exp.is_Rational and not p.exp.is_Integer for p in expr.atoms(sp.Pow)
            )
        )
    ):
        return None
    t = sp.Dummy("principal_ray_radius", positive=True)
    j = sp.Dummy("principal_ray_index", positive=True, integer=True)
    n = len(variables)
    directions = [(1,) * n, (-1,) * n]
    if n > 1:
        directions += [tuple(range(1, n + 1)), tuple(range(n, 0, -1))]
        directions += [tuple(-int(i == index) for i in range(n)) for index in range(n)]
    evidence = []
    for slopes in directions:
        chart = {
            v: p + c * t for v, p, c in zip(variables, target, slopes, strict=True)
        }
        value = _ray_value(expr.xreplace(chart), t)
        if value is None:
            continue
        item = LimitEvidence(
            "attained_principal_ray_germ",
            "Along the displayed real ray, nonzero leading factors select the principal powers and logarithms. The leading power and logarithmic order give the recorded value or normalized infinite direction.",
            tuple((v, chart[v].xreplace({t: 1 / j})) for v in variables),
            value,
        )
        for previous in evidence:
            if _directions_disagree(previous.value, value):
                return LimitStatus.DOES_NOT_EXIST, None, (previous, item)
        evidence.append(item)
    return None
