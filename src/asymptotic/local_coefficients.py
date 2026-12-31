"""Finite parts of directed real germs and residues of meromorphic germs."""

from dataclasses import dataclass

import sympy as sp

from ._polynomial_bounds import bounded_expansion_width
from ._series_germ import specialize_germ_parameters
from ._symbolic_errors import SYMBOLIC_ERRORS
from ._symbolic_policy import bounded_assumption_entails
from .complex_limits import _regular_germ
from .evaluation import proof_stage
from .local_tail_germs import real_endpoint_charts
from .order_expansion import _normalize_laurent_log, expand_to_order
from .probability import _probability_precision


@dataclass(frozen=True)
class LocalCoefficientResult:
    """A local coefficient with its method, conditions, and any reason to decline."""

    value: sp.Expr | None
    status: str
    method: str
    conditions: tuple = ()
    reason: str | None = None


def _output(result, return_result):
    return result if return_result or result.status == "unknown" else result.value


def _validate(expr, variable, point, assumptions):
    if not isinstance(variable, sp.Symbol):
        raise TypeError("variable must be a SymPy Symbol")
    expr, point, assumptions = map(sp.sympify, (expr, point, assumptions))
    if not isinstance(expr, sp.Expr):
        raise TypeError("expression must be scalar")
    if point.has(variable) or point.is_finite is False:
        raise ValueError("point must be finite and independent of the variable")
    if assumptions.has(variable):
        raise ValueError("assumptions must concern fixed parameters")
    return expr, point, assumptions


def finite_part(
    expr,
    variable,
    point=0,
    *,
    direction="+",
    assumptions=sp.S.true,
    return_result=False,
):
    """Return the constant in the directed real Laurent–log expansion.

    The distance is abs(variable - point). The finite part is the
    coefficient of distance**0 * log(distance)**0. Diverging algebraic or
    logarithmic terms are discarded only after order zero is complete.
    """
    expr, point, assumptions = _validate(expr, variable, point, assumptions)
    if direction not in ("+", "-"):
        raise ValueError("direction must be '+' or '-'")
    if point.is_real is False:
        raise ValueError("finite_part requires a real point")
    floats = sp.Tuple(expr, point, assumptions).atoms(sp.Float)
    original_assumptions = assumptions
    expr, point, assumptions = specialize_germ_parameters(
        expr, variable, point, assumptions
    )
    distance = sp.Dummy("distance", positive=True)
    chart = point + distance if direction == "+" else point - distance
    if chart not in real_endpoint_charts(
        variable, point, sp.false if assumptions is sp.false else sp.true, distance
    ):
        result = LocalCoefficientResult(
            None,
            "unknown",
            "Laurent-log finite part",
            reason="no supported real approach on this side",
        )
    else:
        with proof_stage("finite_part_series"):
            expansion = expand_to_order(
                expr.xreplace({variable: chart}),
                distance,
                point=sp.S.Zero,
                order=0,
                assumptions=assumptions,
            )
        if expansion.complete:
            # The jet has already been checked to contain only rational
            # distance powers and polynomial logarithmic coefficients.
            log_distance = sp.Dummy("log_distance")
            terms = sp.Add.make_args(
                expansion.expression.xreplace({sp.log(distance): log_distance})
            )
            value = sp.Add(
                *(term for term in terms if not term.has(distance, log_distance))
            )
            result = LocalCoefficientResult(
                _probability_precision(value, floats),
                "complete",
                expansion.method,
                () if original_assumptions is sp.true else (original_assumptions,),
            )
        else:
            result = LocalCoefficientResult(
                None, "unknown", expansion.method, reason=expansion.reason
            )
    return _output(result, return_result)


def _meromorphic_residue(expr, variable, point, assumptions):
    """Extract the Laurent coefficient only from a verified analytic quotient."""
    if bounded_expansion_width(expr, 4096) > 4096 or sp.count_ops(expr) > 120:
        return None
    z = sp.Dummy("complex_displacement")
    local = expr.xreplace({variable: point + z})
    if local.has(sp.tan, sp.cot):
        local = local.rewrite(sp.sin)
    numerator, denominator = sp.fraction(sp.together(local))
    if not (
        (numerator.is_polynomial(z) or _regular_germ(numerator, z))
        and (denominator.is_polynomial(z) or _regular_germ(denominator, z))
    ):
        return None
    if any(
        c.is_finite is False
        for polynomial in (numerator, denominator)
        if polynomial.is_polynomial(z)
        for c in sp.Poly(polynomial, z).all_coeffs()
    ):
        return None
    denominator_at_zero = denominator.xreplace({z: sp.S.Zero})
    if denominator_at_zero.is_zero is False:
        return sp.S.Zero
    if denominator.is_polynomial(z):
        djet = sp.Poly(denominator, z)
    else:
        djet = sp.Poly(sp.series(denominator, z, 0, 17).removeO(), z)
    if djet.is_zero:
        return None
    (order,), leading = djet.terms()[-1]
    if order > 32 or not (
        leading.is_zero is False
        or bounded_assumption_entails(sp.Ne(leading, 0), assumptions) is True
    ):
        return None
    if order == 0:
        return sp.S.Zero
    expanded = sp.series(local, z, 0, 0)
    prefix = expanded.removeO()
    verified = _normalize_laurent_log(prefix, z, -1)
    if verified is None or verified[0].has(sp.log(z)):
        return None
    remainder = expanded.getO()
    if remainder is None:
        if sp.simplify(prefix - local) != 0:
            return None
    elif remainder.expr.as_powers_dict().get(z, sp.S.Zero).is_nonnegative is not True:
        return None
    return verified[0].coeff(z, -1)


def residue(expr, variable, point=0, *, assumptions=sp.S.true, return_result=False):
    """Return the coefficient of (variable - point)**-1 at a meromorphic point.

    The local quotient must have single-valued analytic numerator and
    denominator germs with a stable denominator order. Branch points and
    essential singularities return an unresolved coefficient record.
    """
    expr, point, assumptions = _validate(expr, variable, point, assumptions)
    floats = sp.Tuple(expr, point, assumptions).atoms(sp.Float)
    original_assumptions = assumptions
    expr, point, assumptions = specialize_germ_parameters(
        expr, variable, point, assumptions
    )
    value = None
    if point.is_finite is True and assumptions is not sp.false:
        try:
            with proof_stage("meromorphic_residue"):
                value = _meromorphic_residue(expr, variable, point, assumptions)
        except SYMBOLIC_ERRORS:
            pass
    method = "meromorphic Laurent coefficient"
    if value is None:
        result = LocalCoefficientResult(
            None,
            "unknown",
            method,
            reason="a meromorphic germ with stable pole order could not be established",
        )
    else:
        result = LocalCoefficientResult(
            _probability_precision(value, floats),
            "complete",
            method,
            () if original_assumptions is sp.true else (original_assumptions,),
        )
    return _output(result, return_result)
