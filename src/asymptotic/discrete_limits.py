"""Limits of integer-indexed sequences with certified discrete reductions."""

from __future__ import annotations

from dataclasses import dataclass

import sympy as sp

from ._symbolic_policy import bounded_ask
from .limit_primitives import (
    real_coordinate_excluded,
    split_coordinate_assumptions,
    tail_domain,
)
from .limits import limit


@dataclass(frozen=True)
class DiscreteLimitResult:
    """Certified result of an integer-sequence limit proof."""

    value: sp.Expr | None
    method: str
    certified: bool


def _finite_difference(expr: sp.Expr, n: sp.Symbol) -> sp.Expr:
    return sp.cancel(expr.xreplace({n: n + 1}) - expr)


def _stolz_quotient(expr: sp.Expr, n: sp.Symbol):
    num, den = sp.fraction(sp.cancel(expr))
    if den == 1 or not num.has(n) or not den.has(n):
        return None
    dnum = _finite_difference(num, n)
    dden = _finite_difference(den, n)
    if dden == 0:
        return None
    return sp.cancel(dnum / dden), num, den


def discrete_limit(
    expr: sp.Expr,
    variable: sp.Symbol,
    point: sp.Expr = sp.oo,
    *,
    assumptions=sp.S.true,
    return_result: bool = False,
):
    """Compute a limit along an integer lattice at positive or negative infinity.

    A parity assumption restricts the integer chart to even or odd indices.
    At positive infinity, the Stolz–Cesaro reduction requires an eventually
    increasing, unbounded denominator on the admitted lattice. Finite points
    and unresolved hypotheses return an uncertified result.
    """
    expr = sp.sympify(expr)
    variable = sp.sympify(variable)
    point = sp.sympify(point)
    if not isinstance(variable, sp.Symbol):
        raise TypeError("sequence index must be a symbol")
    unknown = DiscreteLimitResult(None, "unknown", False)
    if point not in (sp.oo, -sp.oo) or variable.is_integer is False:
        return unknown if return_result else None
    assumptions = sp.sympify(assumptions)
    if assumptions is sp.false:
        return unknown if return_result else None
    domain, fixed = split_coordinate_assumptions(assumptions, (variable,), sp.true)
    if real_coordinate_excluded(variable, point, domain) or any(
        clause == sp.Q.zero(variable)
        or (
            isinstance(clause, sp.Equality)
            and any(
                coordinate == variable
                and bound.is_finite is True
                and not bound.has(variable)
                for coordinate, bound in (clause.args, clause.args[::-1])
            )
        )
        for clause in sp.And.make_args(fixed)
    ):
        return unknown if return_result else None
    assumptions = sp.And(fixed, tail_domain(domain, (variable,), (point,)))
    # A real but untyped input symbol still denotes integer samples here.
    replacement = (
        variable
        if variable.is_integer
        else sp.Dummy(variable.name, **{**variable.assumptions0, "integer": True})
    )
    if replacement != variable:
        expr = expr.xreplace({variable: replacement})
        assumptions = sp.sympify(assumptions).xreplace({variable: replacement})
        variable = replacement
    clauses = set(sp.And.make_args(assumptions))
    clauses.difference_update(
        (sp.Q.integer(variable), sp.Q.real(variable), sp.Q.finite(variable))
    )
    assumptions = sp.And(*clauses)
    even = sp.Q.even(variable) in clauses or variable.is_even is True
    odd = sp.Q.odd(variable) in clauses or variable.is_odd is True
    if even and odd:
        return unknown if return_result else None
    if even or odd:
        # The parity chart is cofinal, and a unit step in the chart stays
        # on the admitted lattice when applying Stolz--Cesaro.
        index = sp.Dummy(variable.name, integer=True)
        image = 2 * index + int(odd)
        clauses.difference_update((sp.Q.even(variable), sp.Q.odd(variable)))
        expr = expr.xreplace({variable: image})
        assumptions = sp.And(*clauses).xreplace({variable: image})
        variable = index
    direct = limit(expr, variable, point, return_result=True, assumptions=assumptions)
    if getattr(getattr(direct, "status", None), "name", "") in {"EXISTS", "PROVED"}:
        out = DiscreteLimitResult(direct.value, "continuous-restriction", True)
        return out if return_result else out.value
    # Unit-step differences require a whole eventual lattice tail.
    if point != sp.oo or assumptions.has(variable):
        return unknown if return_result else None

    reduced = _stolz_quotient(expr, variable)
    if reduced is None:
        return unknown if return_result else None
    quotient, _, den = reduced

    delta_den = _finite_difference(den, variable)
    positive = bounded_ask(
        sp.Q.positive(delta_den),
        sp.Q.integer(variable) & sp.Q.positive(variable) & sp.sympify(assumptions),
    )
    den_limit = limit(den, variable, sp.oo, return_result=True, assumptions=assumptions)
    if positive is not True or getattr(den_limit, "value", None) != sp.oo:
        return unknown if return_result else None

    qlimit = limit(
        quotient, variable, sp.oo, return_result=True, assumptions=assumptions
    )
    if getattr(getattr(qlimit, "status", None), "name", "") not in {"EXISTS", "PROVED"}:
        return unknown if return_result else None
    out = DiscreteLimitResult(qlimit.value, "stolz-cesaro", True)
    return out if return_result else out.value
