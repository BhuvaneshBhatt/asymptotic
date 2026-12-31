"""Select Piecewise branches on a directed real expansion germ."""

import sympy as sp
from sympy.core.relational import Relational

from ._symbolic_errors import SYMBOLIC_ERRORS
from ._symbolic_policy import (
    bounded_ask,
    bounded_assumption_entails,
    polynomial_initial_term,
)


def _eventual_condition(condition, local, assumptions):
    if condition in (sp.S.true, sp.S.false):
        return condition
    if isinstance(condition, (sp.And, sp.Or, sp.Not)):
        return condition.func(
            *(_eventual_condition(arg, local, assumptions) for arg in condition.args)
        )
    if not condition.has(local):
        if assumptions is not sp.S.true:
            answer = bounded_assumption_entails(condition, assumptions)
            if answer is not None:
                return sp.sympify(answer)
        return condition
    if not isinstance(condition, Relational) or sp.count_ops(condition) > 80:
        return condition
    diff = condition.lhs - condition.rhs
    if (
        isinstance(condition, (sp.StrictGreaterThan, sp.StrictLessThan))
        and all(
            side.func is sp.exp or not side.has(local)
            for side in diff.atoms(sp.Function)
        )
        and not diff.has(sp.Piecewise, sp.Sum, sp.Integral)
        and diff.is_finite is True
        and all(
            atom.exp.is_nonnegative is True and atom.exp.is_integer is True
            for atom in diff.atoms(sp.Pow)
            if atom.base.has(local)
        )
    ):
        center = diff.xreplace({local: sp.S.Zero})
        if center.is_finite is True and center.is_zero is False:
            return condition.func(center, 0)
    if diff.is_rational_function(local):
        num, den = sp.together(diff).as_numer_denom()
        denominator = polynomial_initial_term(sp.Poly(den, local), assumptions)
        if denominator is not None:
            numerator = sp.Poly(num, local)
            if numerator.is_zero:
                return condition.func(0, 0)
            initial = polynomial_initial_term(numerator, assumptions)
            if initial is not None:
                coefficient = initial[1] / denominator[1]
                decision = condition.func(coefficient, 0)
                if assumptions is not sp.S.true and decision not in (
                    sp.S.true,
                    sp.S.false,
                ):
                    if isinstance(condition, (sp.Equality, sp.Unequality)):
                        return condition.func(1, 0)
                    for sign, predicate in ((1, sp.Q.positive), (-1, sp.Q.negative)):
                        if bounded_ask(predicate(coefficient), assumptions) is True:
                            return condition.func(sign, 0)
                return decision
    return condition


def select_piecewise_germ(expr, variable, point, assumptions, *, direction="+"):
    """Return the first eventual branch on a directed real germ.

    Earlier undecided clauses block selection. A later true clause does not
    establish that it is the first match. Unsupported comparisons decline.
    """
    if not expr.has(sp.Piecewise):
        return expr
    local = sp.Dummy("piecewise_distance", positive=True)
    if point is sp.oo:
        chart = 1 / local
    elif point is -sp.oo:
        chart = -1 / local
    elif point.is_real and point.is_finite:
        chart = point - local if direction == "-" else point + local
    else:
        return None
    replacement = {variable: chart}
    local_assumptions = assumptions.xreplace(replacement)
    if local_assumptions is sp.S.false:
        return None

    def select(node):
        if isinstance(node, sp.Piecewise):
            for value, condition in node.args:
                decision = _eventual_condition(
                    condition.xreplace(replacement), local, local_assumptions
                )
                if decision is sp.S.true:
                    return select(value)
                if decision is not sp.S.false:
                    return None
            return None
        updates = {}
        for arg in node.args:
            if arg.has(sp.Piecewise):
                branch = select(arg)
                if branch is None:
                    return None
                updates[arg] = branch
        return node.xreplace(updates)

    try:
        return select(expr)
    except SYMBOLIC_ERRORS:
        return None
