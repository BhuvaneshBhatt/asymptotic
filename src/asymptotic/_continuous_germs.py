"""Finite continuity on real coordinate neighborhoods."""

from functools import cache

import sympy as sp
from sympy.core.relational import Relational

from .limit_models import LimitEvidence, LimitStatus

_ENTIRE = frozenset(
    (
        sp.sin,
        sp.cos,
        sp.sinh,
        sp.cosh,
        sp.exp,
        sp.erf,
        sp.erfi,
        sp.erfc,
        sp.sinc,
    )
)
_REAL_MEROMORPHIC = frozenset((sp.tan, sp.cot, sp.sec, sp.csc, sp.tanh))


def continuous_germ(expr, variables, target, domain, assumptions):
    """Evaluate a finite composition of continuous heads on an ambient real germ.

    Principal powers and logarithms on the cut require a real argument
    throughout the local chart. At an undecidable Piecewise boundary every
    possible branch must have the same extension.
    """
    if (
        not isinstance(expr, sp.Expr)
        or domain is not sp.true
        or assumptions is sp.false
        or (assumptions is not sp.true and assumptions.has(*variables))
        or any(
            v.assumptions0 != sp.Symbol(v.name, real=True).assumptions0
            for v in variables
        )
        or any(
            point.is_finite is not True or point.is_real is not True for point in target
        )
        or sp.count_ops(expr) > 50
        or expr.has(sp.Float)
    ):
        return None
    centers = dict(zip(variables, target, strict=True))

    @cache
    def real_near(node):
        if node.is_real is True:
            return True
        if node.is_Symbol and assumptions is not sp.true:
            from ._symbolic_policy import bounded_ask

            return bounded_ask(sp.Q.real(node), assumptions) is True
        if node.func in (sp.Add, sp.Mul):
            return all(map(real_near, node.args))
        if node.func is sp.log or node.is_Pow:
            base = node.args[0]
            center = evaluate(base)
            return (
                center is not None
                and center.is_positive is True
                and real_near(base)
                and (node.func is sp.log or real_near(node.exp))
            )
        if node.func in _REAL_MEROMORPHIC:
            return real_near(node.args[0]) and evaluate(node) is not None
        return node.func in _ENTIRE and all(map(real_near, node.args))

    def condition_at(condition):
        if condition in (sp.true, sp.false):
            return condition
        if isinstance(condition, (sp.And, sp.Or, sp.Not)):
            signs = tuple(map(condition_at, condition.args))
            if None not in signs:
                return condition.func(*signs)
            return None
        if not isinstance(condition, Relational):
            return None
        delta = evaluate(condition.lhs - condition.rhs)
        if delta is not None and delta.is_real and delta.is_zero is False:
            return condition.func(delta, 0)
        return None

    @cache
    def evaluate(node):
        if node in centers:
            return centers[node]
        if node.is_Atom:
            return node if node.is_finite is True or real_near(node) else None
        if isinstance(node, sp.Piecewise):
            if node.args[-1].cond is not sp.true:
                return None
            candidates = []
            for branch, condition in node.args:
                truth = condition_at(condition)
                if truth is not sp.false:
                    candidates.append(evaluate(branch))
                if truth is sp.true:
                    break
            first = candidates[0]
            return first if all(value == first for value in candidates) else None
        head = node.func
        if head not in _ENTIRE and head not in (
            sp.Add,
            sp.Mul,
            sp.Pow,
            sp.Abs,
            sp.re,
            sp.im,
            sp.conjugate,
            sp.log,
            sp.sin,
            sp.cos,
            sp.atan,
            sp.tan,
            sp.cot,
            sp.sec,
            sp.csc,
            sp.tanh,
            sp.asin,
            sp.acos,
        ):
            return None
        values = tuple(map(evaluate, node.args))
        if None in values:
            return None
        if head in (sp.Pow, sp.log):
            base = values[0]
            integer_power = head is sp.Pow and node.exp.is_Integer
            if base.is_zero is True:
                if not (head is sp.Pow and node.exp.is_Rational and node.exp > 0):
                    return None
            elif not (
                (integer_power and (node.exp >= 0 or base.is_zero is False))
                or base.is_positive is True
                or (base.is_negative is True and real_near(node.args[0]))
                or base.is_real is False
            ):
                return None
        elif head in (sp.tan, sp.sec) and sp.cos(values[0]).is_zero is not False:
            return None
        elif head in (sp.cot, sp.csc) and sp.sin(values[0]).is_zero is not False:
            return None
        elif head is sp.tanh and sp.cosh(values[0]).is_zero is not False:
            return None
        elif head is sp.atan and (1 + values[0] ** 2).is_positive is not True:
            return None
        elif head in (sp.asin, sp.acos) and (
            values[0].is_real is not True
            or (1 - values[0] ** 2).is_nonnegative is not True
        ):
            return None
        value = (
            sp.I * sp.erf(values[0] / sp.I)
            if head is sp.erfi and values[0].is_imaginary is True
            else head(*values)
        )
        return value if value.is_finite is True else None

    value = evaluate(expr)
    if value is None:
        return None
    return (
        LimitStatus.PROVED,
        value,
        LimitEvidence(
            "continuous_real_chart",
            "Each expression head has a finite continuous extension on this real neighborhood.",
            value=value,
        ),
    )
