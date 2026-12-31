"""Parameter specialization and exceptional fibers of real series germs."""

import sympy as sp
from sympy.assumptions.assume import AppliedPredicate

from ._piecewise_germ import select_piecewise_germ
from ._polynomial_bounds import bounded_expansion_width
from ._symbolic_errors import SYMBOLIC_ERRORS
from ._symbolic_policy import (
    bounded_ask,
    bounded_assumption_entails,
    bounded_refine,
)


def specialize_germ_parameters(expr, variable, point, assumptions, *, protected=()):
    """Apply explicit parameter equalities while holding the germ variable fixed."""
    updates = {}
    fixed_coordinates = {variable, *protected}
    parameters = (
        expr.free_symbols | point.free_symbols | assumptions.free_symbols
    ) - fixed_coordinates
    for clause in sp.And.make_args(assumptions):
        if isinstance(clause, AppliedPredicate) and clause.function == sp.Q.zero:
            sides = (clause.arguments[0], sp.S.Zero)
        elif isinstance(clause, sp.Equality):
            sides = clause.args
        else:
            continue
        for symbol, value in (sides, sides[::-1]):
            if symbol in parameters and not value.has(symbol, *fixed_coordinates):
                updates[symbol] = value
                break
    # Exact affine conditions with a constant slope also
    # specialize the expression sent to SymPy, e.g. a+b=0.
    for clause in sp.And.make_args(assumptions):
        if not isinstance(clause, sp.Equality) or sp.count_ops(clause) > 20:
            continue
        equation = (clause.lhs - clause.rhs).xreplace(updates)
        if equation.has(*fixed_coordinates):
            continue
        for parameter in sorted(
            parameters & equation.free_symbols, key=sp.default_sort_key
        ):
            slope = equation.diff(parameter)
            if not slope.is_number or slope.is_zero is not False:
                continue
            updates[parameter] = -equation.xreplace({parameter: sp.S.Zero}) / slope
            break
    for symbol, value in updates.items():
        if value.is_number and any(
            getattr(value, f"is_{name}", None) is (not required)
            for name, required in symbol.assumptions0.items()
        ):
            return expr, point, sp.false
    # Replay each equality so dependent substitutions, such as a=b and b=0,
    # apply to the expression and the point on the same parameter fiber.
    for _ in updates:
        expr, point, assumptions = (
            item.xreplace(updates) for item in (expr, point, assumptions)
        )
    return expr, point, assumptions


def _nonzero(value, assumptions):
    return (
        value.is_zero is False
        or bounded_ask(sp.Q.nonzero(value), assumptions) is True
        or bounded_assumption_entails(sp.Ne(value, 0), assumptions) is True
    )


def _local_coefficient(base, local, assumptions):
    if not base.has(local):
        return base if _nonzero(base, assumptions) else None
    at_zero = base.xreplace({local: sp.S.Zero})
    if at_zero.is_finite is True and _nonzero(at_zero, assumptions):
        return at_zero
    if not base.is_rational_function(local):
        return None
    if bounded_expansion_width(base, 4096) > 4096:
        return None
    numerator, denominator = base.as_numer_denom()
    coefficients = []
    for expression in (numerator, denominator):
        coefficient = sp.Poly(expression, local).terms()[-1][1]
        # If assumptions say this coefficient vanishes without rewriting it
        # to zero, a generic series engine can still use the wrong order.
        if not _nonzero(coefficient, assumptions):
            return None
        coefficients.append(coefficient)
    return coefficients[0] / coefficients[1]


def _exceptional_fiber(
    expr, variable, point, assumptions, *, direction="+", logarithmic_limit=False
):
    local = sp.Dummy("distance", positive=True)
    if point is sp.oo:
        chart = 1 / local
    elif point is -sp.oo:
        chart = -1 / local
    elif point.is_real is True and point.is_finite is True:
        chart = point + local if direction == "+" else point - local
    else:
        return None
    replacement = {variable: chart}
    local_assumptions = assumptions.xreplace(replacement)
    for node in sp.preorder_traversal(expr):
        if node.func is sp.log:
            base, needs_branch = node.args[0], True
        elif node.is_Pow and not logarithmic_limit:
            base, exponent = node.args
            needs_branch = exponent.is_integer is not True
            if not needs_branch and exponent.is_nonnegative is True:
                continue
        else:
            continue
        if not base.has(variable) or not (
            (base.free_symbols - {variable}) or point.free_symbols
        ):
            continue
        local_base = base.xreplace(replacement)
        coefficient = _local_coefficient(local_base, local, local_assumptions)
        if coefficient is None:
            return "the leading order can change on a parameter fiber"
        if (
            needs_branch
            and not logarithmic_limit
            and not (
                bounded_ask(sp.Q.positive(coefficient), local_assumptions) is True
                or (
                    local_base.is_real is True
                    and bounded_ask(sp.Q.negative(coefficient), local_assumptions)
                    is True
                )
            )
        ):
            return "the logarithm or power branch was not proved on the germ"
    return None


def unresolved_logarithmic_fiber(expr, variable, point, assumptions, direction="+"):
    """Detect parameter-dependent vanishing or growth in logarithmic arguments."""
    if not expr.has(sp.log) or not (
        (expr.free_symbols - {variable}) or point.free_symbols
    ):
        return None
    expr, point, assumptions = specialize_germ_parameters(
        expr, variable, point, assumptions
    )
    try:
        return _exceptional_fiber(
            expr,
            variable,
            point,
            assumptions,
            direction=direction,
            logarithmic_limit=True,
        )
    except SYMBOLIC_ERRORS:
        return "the logarithmic parameter fiber could not be validated"


def prepare_series_germ(expr, variable, point, assumptions):
    """Select and validate the germ used by both series interfaces.

    Specialize fixed parameters by supplied equalities. A reciprocal needs a
    stable leading order, and logarithms and noninteger powers also need a
    proven approach to their branch. Return a reason when these checks fail.
    """
    original_expr, original_point, original_assumptions = expr, point, assumptions
    expr, point, assumptions = specialize_germ_parameters(
        expr, variable, point, assumptions
    )
    branch = select_piecewise_germ(expr, variable, point, assumptions)
    if branch is None:
        return (
            None,
            point,
            (),
            "the first matching Piecewise branch was not proved on the expansion germ",
        )
    branch = bounded_refine(branch, assumptions)
    if (
        branch.has(sp.zoo, sp.nan)
        or branch in (sp.oo, -sp.oo)
        or assumptions is sp.S.false
    ):
        return (
            None,
            point,
            (),
            "the specialized expression has no finite values on the germ",
        )
    if (branch.free_symbols - {variable}) or point.free_symbols:
        try:
            reason = _exceptional_fiber(branch, variable, point, assumptions)
        except SYMBOLIC_ERRORS:
            reason = "the parameter-dependent germ could not be validated"
        if reason is not None:
            return None, point, (), reason
    conditions = (
        (original_assumptions,)
        if original_assumptions is not sp.S.true
        and (
            original_expr.has(sp.Piecewise)
            or branch != original_expr
            or point != original_point
            or branch.free_symbols - {variable}
        )
        else ()
    )
    return branch, point, conditions, None
