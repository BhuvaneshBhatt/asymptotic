"""Error propagation for statistical expressions and their finite prefixes."""

from dataclasses import replace

import sympy as sp

from ._series_germ import prepare_series_germ
from ._symbolic_errors import SYMBOLIC_ERRORS
from ._symbolic_policy import bounded_ask, bounded_limit
from .remainder import FiniteErrorBound, Remainder, RemainderKind


def sum_error(first, second):
    """Add errors without requiring their scales to have comparable growth."""
    first._check_compatible(second)
    if first.is_exact or second.is_exact:
        return first.add(second)
    exact = (
        first.exact_expression + second.exact_expression
        if first.exact_expression is not None and second.exact_expression is not None
        else None
    )
    if first.is_certified and second.is_certified:
        return Remainder(
            first.variable,
            first.point,
            RemainderKind.LITTLE_O
            if first.kind is second.kind is RemainderKind.LITTLE_O
            else RemainderKind.BIG_O,
            sp.Abs(first.scale) + sp.Abs(second.scale),
            exact_expression=exact,
            direction=first.direction,
        ).with_provenance("sum of statistical error bounds")
    return replace(
        Remainder.unknown(first.variable, first.point, exact_expression=exact),
        direction=first.direction,
    )


def exact_defect(expression, prefix, scale, parameter, point, assumptions=sp.true):
    """Verify a proposed scale against the actual omitted expression."""
    defect = sp.expand_log(expression - prefix)
    if sp.count_ops(defect) <= 70:
        defect = sp.expand(defect)
    if defect == 0 or defect.is_zero is True:
        return Remainder.exact_zero(parameter, point)
    if scale is not None and scale.is_zero is not True:
        ratio, center, _, reason = prepare_series_germ(
            sp.Abs(defect / scale), parameter, point, assumptions
        )
        if reason is None:
            limit = bounded_limit(ratio, parameter, center)
            if limit is not None and limit.is_finite is True:
                return Remainder.big_o(
                    scale,
                    parameter,
                    point,
                    exact_expression=defect,
                    source="verified omitted statistical terms",
                )
    return Remainder.unknown(parameter, point, exact_expression=defect)


def expansion_candidate(expression, parameter, point, terms, assumptions=sp.true):
    """Propose a finite series and separately verify its omitted terms."""
    branch, center, _, reason = prepare_series_germ(
        expression, parameter, point, assumptions
    )
    if reason is None:
        try:
            series = sp.series(branch, parameter, center, terms)
            prefix, order = sp.expand_log(series.removeO()), series.getO()
            if not prefix.has(sp.nan, sp.zoo, sp.oo, -sp.oo) and (
                prefix != 0 or expression == 0
            ):
                return prefix, exact_defect(
                    expression,
                    prefix,
                    None if order is None else order.expr,
                    parameter,
                    point,
                    assumptions,
                )
        except SYMBOLIC_ERRORS:
            pass
    return expression, Remainder.exact_zero(parameter, point)


def _scaled_ratio(numerator, denominator):
    """Cancel common exponential scales before invoking power-series tools."""

    def components(expression):
        factors = sp.Mul.make_args(sp.factor_terms(expression))
        exponent = sp.Add(
            *(factor.args[0] for factor in factors if factor.func is sp.exp)
        )
        amplitude = sp.Mul(*(factor for factor in factors if factor.func is not sp.exp))
        return exponent, amplitude

    nx, na = components(numerator)
    dx, da = components(denominator)
    return sp.exp(sp.expand(nx - dx)) * (na / da)


def _relative_error_is_small(expression, error, assumptions):
    if error.is_exact:
        return True
    if not error.is_certified:
        return False
    quotient = sp.Abs(_scaled_ratio(error.scale, expression))
    parameter, target = error.variable, error.point
    if error.direction == "-" and target not in (sp.oo, -sp.oo):
        from ._statistical_limit import StatisticalLimit

        chart = StatisticalLimit.from_query(parameter, target, "-", assumptions)
        quotient = chart.normalize(quotient)
        assumptions = chart.hypotheses(assumptions)
        parameter, target = chart.scale, sp.oo
    ratio, point, _, reason = prepare_series_germ(
        quotient, parameter, target, assumptions
    )
    if reason is not None:
        return False
    limit = bounded_limit(ratio, parameter, point)
    return limit == 0 or (
        error.kind is RemainderKind.LITTLE_O
        and limit is not None
        and limit.is_finite is True
    )


def eventual_sign(expression, parameter, point, assumptions, *, direction=None):
    """Prove an eventual sign on an admissible real germ."""
    if expression.has(sp.erfc):
        # erfc(x) is strictly positive for every finite real x. SymPy does
        # not infer this sign for a symbolic real argument.
        factors = sp.Mul.make_args(expression)
        known_positive = tuple(
            factor
            for factor in factors
            if factor.func is sp.erfc
            and factor.args[0].is_real is True
            and factor.args[0].is_finite is True
        )
        if known_positive:
            expression = sp.Mul(
                *(factor for factor in factors if factor not in known_positive)
            )
    for sign, predicate in ((1, sp.Q.positive), (-1, sp.Q.negative)):
        if bounded_ask(predicate(expression), assumptions) is True:
            return sign
    if direction == "-" and point not in (sp.oo, -sp.oo):
        from ._statistical_limit import StatisticalLimit

        chart = StatisticalLimit.from_query(parameter, point, "-", assumptions)
        expression = chart.normalize(expression)
        assumptions = chart.hypotheses(assumptions)
        parameter, point = chart.scale, sp.oo
    sign, center, _, reason = prepare_series_germ(
        sp.sign(expression), parameter, point, assumptions
    )
    if reason is None:
        value = bounded_limit(sign, parameter, center)
        if value in (-1, 1):
            return value
    return None


def divide_expansions(
    numerator, denominator, numerator_error, denominator_error, assumptions
):
    """Use an eventually nonzero denominator to bound quotient error.

    If D = d + e with e/d tending to zero, eventually |D| >= |d|/2.
    The quotient error is (numerator error - (n/d)*e) / D.
    """
    parameter, point = denominator_error.variable, denominator_error.point
    numerator_error._check_compatible(denominator_error)
    if denominator == 0 or denominator.has(sp.nan, sp.zoo, sp.oo, -sp.oo):
        return sp.S.NaN, Remainder.unknown(parameter, point)
    quotient = _scaled_ratio(numerator, denominator)
    error = sum_error(numerator_error, denominator_error.scale_by(-quotient))
    nonzero = (
        denominator.is_zero is False
        or bounded_ask(sp.Q.nonzero(denominator), assumptions) is True
        or eventual_sign(
            denominator,
            parameter,
            point,
            assumptions,
            direction=denominator_error.direction,
        )
        in (-1, 1)
    )
    if not nonzero or not _relative_error_is_small(
        denominator, denominator_error, assumptions
    ):
        return quotient, Remainder.unknown(parameter, point)
    if denominator_error.is_exact:
        return quotient, error.scale_by(1 / denominator)
    if not error.is_certified:
        return quotient, Remainder.unknown(parameter, point)
    relative = error.scale_by(1 / denominator)
    if relative.is_exact:
        return quotient, relative
    return quotient, replace(relative, exact_expression=None)


def logarithm_error(expression, error, assumptions, *, positive=False):
    """Bound log error by twice the relative error on the positive germ."""
    parameter, point = error.variable, error.point
    if (
        not positive
        and eventual_sign(
            expression, parameter, point, assumptions, direction=error.direction
        )
        != 1
    ) or not _relative_error_is_small(expression, error, assumptions):
        return replace(
            Remainder.unknown(parameter, point, source="unproved positive log germ"),
            direction=error.direction,
        )
    relative = error.scale_by(1 / expression)
    if relative.is_exact:
        return relative
    return Remainder(
        parameter,
        point,
        relative.kind,
        sp.Abs(_scaled_ratio(error.scale, expression)),
        direction=error.direction,
    ).with_provenance("logarithm on an eventually positive germ")


def ratio_error_bound(
    denominator,
    quotient,
    top_bound,
    bottom_bound,
    *,
    exact_top=False,
    exact_bottom=False,
):
    """Quantify quotient error where the denominator error is at most half its prefix."""
    template = top_bound or bottom_bound
    if template is None:
        return None
    if top_bound is None and exact_top:
        top_bound = FiniteErrorBound(
            template.parameter,
            template.point,
            sp.S.Zero,
            sp.S.One,
            template.cutoff,
            template.direction,
        )
    if bottom_bound is None and exact_bottom:
        bottom_bound = FiniteErrorBound(
            template.parameter,
            template.point,
            sp.S.Zero,
            sp.S.One,
            template.cutoff,
            template.direction,
        )
    if top_bound is None or bottom_bound is None:
        return None
    if (top_bound.parameter, top_bound.point, top_bound.direction) != (
        bottom_bound.parameter,
        bottom_bound.point,
        bottom_bound.direction,
    ):
        return None
    top = top_bound.constant * sp.Abs(top_bound.scale)
    bottom = bottom_bound.constant * sp.Abs(bottom_bound.scale)
    cutoff = (
        sp.Max(top_bound.cutoff, bottom_bound.cutoff)
        if template.point == sp.oo
        else sp.Min(top_bound.cutoff, bottom_bound.cutoff)
    )
    conditions = tuple(
        dict.fromkeys(
            (
                *top_bound.conditions,
                *bottom_bound.conditions,
                sp.Ne(denominator, 0),
                2 * bottom <= sp.Abs(denominator),
            )
        )
    )
    return FiniteErrorBound(
        template.parameter,
        template.point,
        (top + sp.Abs(quotient) * bottom) / sp.Abs(denominator),
        sp.Integer(2),
        cutoff,
        template.direction,
        conditions,
    )


def log_error_bound(expression, bound):
    """Quantify log error where the prefix is positive and absorbs half the error."""
    if bound is None:
        return None
    error = bound.constant * sp.Abs(bound.scale)
    return FiniteErrorBound(
        bound.parameter,
        bound.point,
        error / expression,
        sp.Integer(2),
        bound.cutoff,
        bound.direction,
        (*bound.conditions, expression > 0, 2 * error <= expression),
    )


def statistical_truncation(result, terms=None):
    """Return a transformed prefix with the matching error and validity conditions."""
    from .remainder import Truncation
    from .transseries import transseries_from_expression

    if terms is not None and terms < 0:
        raise ValueError("terms must be nonnegative")
    expression, parameter, point = result.expression, result.parameter, result.point
    direction = result.direction
    remainder = result.remainder or (
        Remainder.exact_zero(parameter, point)
        if result.status == "EXACT"
        else Remainder.unknown(parameter, point)
    )
    bound = result.error_bound
    if terms is not None and result.status != "UNKNOWN":
        if direction == "-":
            from ._statistical_limit import StatisticalLimit

            chart = StatisticalLimit.from_query(parameter, point, direction, sp.true)
            remainder = replace(
                remainder,
                variable=chart.scale,
                point=sp.oo,
                direction=None,
                scale=chart.normalize(remainder.scale),
                exact_expression=chart.normalize(remainder.exact_expression),
            )
            expression, parameter, point = (
                chart.normalize(expression),
                chart.scale,
                sp.oo,
            )
        else:
            chart = None
        try:
            series = transseries_from_expression(
                expression,
                parameter,
                point=point,
                complete=remainder.is_exact,
                remainder=remainder,
            )
        except SYMBOLIC_ERRORS:
            pass
        else:
            prefix = series.truncation(terms)
            if chart is not None:
                prefix = chart.restore_truncation(prefix)
            if bound is not None:
                bound = bound.include_defect(result.expression - prefix.prefix)
            return replace(
                prefix,
                error_bound=bound,
                conditions=result.conditions,
                direction=direction,
            )
        if chart is not None:
            expression, remainder = (
                result.expression,
                chart.restore_remainder(remainder),
            )
    return Truncation(expression, remainder, 0, 0, bound, result.conditions, direction)
