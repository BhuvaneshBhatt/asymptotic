"""Dependency-light normalization primitives for limit solvers."""

from __future__ import annotations

from collections.abc import Mapping

import sympy as sp


def _normalize_variables(variables) -> tuple[sp.Symbol, ...]:
    if isinstance(variables, sp.Symbol):
        result = (variables,)
    else:
        try:
            result = tuple(sp.sympify(v) for v in variables)
        except TypeError as exc:
            raise TypeError(
                "variables must be a Symbol or a sequence of Symbols"
            ) from exc
    if not result or any(not isinstance(v, sp.Symbol) for v in result):
        raise TypeError("variables must contain one or more SymPy Symbols")
    if len(set(result)) != len(result):
        raise ValueError("variables must be distinct")
    return result


def normalize_limit_target(variables, target) -> tuple[sp.Expr, ...]:
    """Normalize scalar, sequence, or mapping limit targets to variable order."""
    variables = _normalize_variables(variables)
    if isinstance(target, Mapping):
        missing = [v for v in variables if v not in target]
        extra = [v for v in target if v not in variables]
        if missing or extra:
            raise ValueError("target mapping must contain exactly the limit variables")
        values = tuple(sp.sympify(target[v]) for v in variables)
    elif len(variables) == 1 and not isinstance(target, (tuple, list, sp.Tuple)):
        values = (sp.sympify(target),)
    else:
        if isinstance(target, (str, bytes)):
            raise TypeError("target must be a scalar, sequence, or variable mapping")
        try:
            values = tuple(sp.sympify(v) for v in target)
        except TypeError as exc:
            raise TypeError(
                "target must be a scalar, sequence, or variable mapping"
            ) from exc
        if len(values) != len(variables):
            raise ValueError("target length must match variables")
    if any(v in (sp.oo, -sp.oo, sp.zoo, sp.nan) for v in values):
        raise NotImplementedError(
            "simultaneous limits currently support finite real target points only"
        )
    return values


def lattice_coordinate(variable, assumptions=sp.true):
    """Whether a real approach coordinate is confined to a discrete lattice."""
    if variable.is_integer is True:
        return True
    predicates = (sp.Q.integer(variable), sp.Q.even(variable), sp.Q.odd(variable))
    if assumptions in predicates:
        return True
    if isinstance(assumptions, sp.And):
        return any(lattice_coordinate(variable, item) for item in assumptions.args)
    if isinstance(assumptions, sp.Or):
        return all(lattice_coordinate(variable, item) for item in assumptions.args)
    return False


def split_coordinate_assumptions(assumptions, variables, domain):
    """Make explicit real-coordinate restrictions part of the approach domain."""
    fixed, active = [], []
    for clause in sp.And.make_args(assumptions):
        if clause.has(*variables) and isinstance(
            clause,
            (sp.GreaterThan, sp.LessThan, sp.StrictGreaterThan, sp.StrictLessThan),
        ):
            active.append(clause)
        elif (
            isinstance(clause, sp.assumptions.assume.AppliedPredicate)
            and len(clause.arguments) == 1
            and clause.arguments[0] in variables
            and clause.function
            in (sp.Q.positive, sp.Q.negative, sp.Q.nonnegative, sp.Q.nonpositive)
        ):
            coordinate = clause.arguments[0]
            if coordinate.is_real is False:
                active.append(sp.false)
                continue
            relation = {
                sp.Q.positive: sp.Gt,
                sp.Q.negative: sp.Lt,
                sp.Q.nonnegative: sp.Ge,
                sp.Q.nonpositive: sp.Le,
            }
            active.append(relation[clause.function](coordinate, 0))
        else:
            fixed.append(clause)
    return sp.And(domain, *active), sp.And(*fixed)


def tail_domain(domain, variables, target):
    """Remove constant-cutoff inequalities that hold throughout a tail."""
    fixed = dict(zip(variables, target, strict=True))
    allowed = []
    for clause in sp.And.make_args(domain):
        if isinstance(clause, (sp.Gt, sp.Ge, sp.Lt, sp.Le)):
            side = fixed.get(clause.lhs)
            other = clause.rhs
            if side is None:
                side = fixed.get(clause.rhs)
                other = clause.lhs
                comparison = clause.reversed.func
            else:
                comparison = clause.func
            if side in (sp.oo, -sp.oo) and other.is_real and not other.has(*variables):
                if comparison(side, other) is sp.true:
                    continue
        allowed.append(clause)
    return sp.And(*allowed)


def real_coordinate_excluded(variable, point, domain=sp.true):
    """Cheap necessary approach checks before evaluating local proof providers."""
    if (
        variable.is_zero is True
        or (point.is_extended_real is True and variable.is_real is False)
        or (variable.is_nonnegative is True and point.is_extended_negative is True)
        or (variable.is_nonpositive is True and point.is_extended_positive is True)
        or (
            variable.is_real is True
            and point.is_real is False
            and point.is_finite is True
        )
    ):
        return True
    for clause in sp.And.make_args(domain):
        if not isinstance(
            clause,
            (sp.GreaterThan, sp.LessThan, sp.StrictGreaterThan, sp.StrictLessThan),
        ):
            continue
        for axis, bound, relation in (
            (clause.lhs, clause.rhs, clause.rel_op),
            (
                clause.rhs,
                clause.lhs,
                clause.rel_op.translate(str.maketrans("<>", "><")),
            ),
        ):
            if axis != variable or bound.is_real is not True:
                continue
            if relation.startswith("<") and (
                point is sp.oo or (point - bound).is_positive is True
            ):
                return True
            if relation.startswith(">") and (
                point is -sp.oo or (point - bound).is_negative is True
            ):
                return True
    return False


def invalid_fixed_value(expression):
    """Detect a literal undefined value, including an unevaluated zero divisor."""
    if expression is sp.nan:
        return True
    if expression.has(sp.Piecewise, sp.Integral, sp.Sum, sp.Product):
        return False
    return any(
        node.exp.is_negative is True and node.base.is_zero is True
        for node in expression.atoms(sp.Pow)
    )
