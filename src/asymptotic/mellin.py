"""Mellin-transform asymptotics from certified meromorphic pole data."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cmp_to_key

import sympy as sp

from ._symbolic_policy import bounded_polynomial_roots


@dataclass(frozen=True)
class MellinResult:
    """Finite inverse-Mellin residue expansion."""

    expression: sp.Expr | None
    transform: sp.Expr | None
    poles: tuple[sp.Expr, ...]
    certified: bool
    obligations: tuple[str, ...] = ()


def mellin(
    expr: sp.Expr,
    variable: sp.Symbol,
    transform_variable: sp.Symbol,
    *,
    toward_zero: bool = True,
    max_poles: int = 4,
) -> MellinResult:
    """Extract inverse-Mellin asymptotic terms from explicit transform poles.

    The transform must be proper rational with a valid fundamental strip
    and an enumerable, ordered real pole set. The residues on the left give
    the near-zero expansion, while the residues on the right enter the tail
    expansion with reversed orientation. The pole budget keeps the dominant
    terms. Unresolved strips, poles and contour conditions carry obligations.
    """
    expr = sp.sympify(expr)
    variable = sp.sympify(variable)
    s = sp.sympify(transform_variable)
    if (
        not isinstance(variable, sp.Symbol)
        or not isinstance(s, sp.Symbol)
        or variable == s
        or expr.has(s)
    ):
        raise ValueError(
            "Mellin coordinates must be distinct and the spectral variable fresh"
        )
    if (
        isinstance(max_poles, bool)
        or not isinstance(max_poles, (int, sp.Integer))
        or max_poles < 1
    ):
        raise ValueError("max_poles must be a positive integer")

    # The test at a single positive breakpoint can be converted to steps
    # without changing either positive-axis germ or the defining integral.
    if (
        isinstance(expr, sp.Piecewise)
        and len(expr.args) == 2
        and expr.args[1].cond is sp.true
    ):
        first, second = expr.args
        cond = first.cond
        if isinstance(
            cond, (sp.StrictLessThan, sp.LessThan, sp.StrictGreaterThan, sp.GreaterThan)
        ):
            if (
                cond.lhs == variable
                and not cond.rhs.has(variable)
                and cond.rhs.is_positive is True
            ):
                below = isinstance(cond, (sp.LessThan, sp.StrictLessThan))
                step = cond.rhs - variable if below else variable - cond.rhs
                expr = first.expr * sp.Heaviside(step) + second.expr * sp.Heaviside(
                    -step
                )
    try:
        transformed, strip, condition = sp.mellin_transform(expr, variable, s)
    except (TypeError, ValueError, NotImplementedError):
        return MellinResult(None, None, (), False, ("explicit Mellin transform",))
    if condition is not sp.true or (strip[0] < strip[1]) is not sp.true:
        return MellinResult(
            None, transformed, (), False, ("nonempty valid fundamental strip",)
        )
    if transformed.is_rational_function(s) is not True:
        return MellinResult(
            None, transformed, (), False, ("complete rational meromorphic transform",)
        )
    numerator, denominator = sp.fraction(sp.cancel(transformed))
    if numerator == 0:
        return MellinResult(sp.S.Zero, transformed, (), True)
    try:
        num, den = sp.Poly(numerator, s), sp.Poly(denominator, s)
        if num.degree() >= den.degree():
            return MellinResult(
                None, transformed, (), False, ("proper rational transform",)
            )
        roots = bounded_polynomial_roots(den.as_expr(), s)
    except (sp.PolynomialError, NotImplementedError):
        return MellinResult(
            None, transformed, (), False, ("finite meromorphic pole set",)
        )
    if not roots:
        return MellinResult(
            None, transformed, (), False, ("complete finite pole enumeration",)
        )
    if not all(r.is_real is True for r in roots):
        return MellinResult(None, transformed, roots, False, ("real pole ordering",))
    left, right = strip
    if any((r <= left) is not sp.true and (r >= right) is not sp.true for r in roots):
        return MellinResult(
            None, transformed, roots, False, ("pole sides of fundamental strip",)
        )
    selected = [
        r for r in roots if (r <= left if toward_zero else r >= right) is sp.true
    ]

    def compare(a, b):
        sign = sp.sign(a - b)
        if sign not in (-1, 0, 1):
            raise ValueError("symbolic pole order")
        return int(sign)

    try:
        ordered = sorted(selected, key=cmp_to_key(compare), reverse=toward_zero)[
            :max_poles
        ]
        terms = [
            sp.residue(transformed * variable ** (-s), s, pole) for pole in ordered
        ]
    except (NotImplementedError, ValueError):
        return MellinResult(
            None, transformed, tuple(selected), False, ("ordered residue evaluation",)
        )
    # A proper rational transform has a finite partial fraction expansion.
    # Each pole is inverted on its side of the strip using the one-sided
    # power-log kernel. Closing the contour to the right reverses orientation.
    expression = sp.Add(*terms) * (1 if toward_zero else -1)
    return MellinResult(sp.simplify(expression), transformed, tuple(ordered), True)
