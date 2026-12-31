"""Asymptotic products reduced to certified asymptotic sums of logarithms."""

from __future__ import annotations

from dataclasses import dataclass

import sympy as sp

from ._symbolic_policy import bounded_ask, bounded_limit
from .remainder import Remainder, RemainderKind
from .sums import SumMethod, SumResult, sum


@dataclass(frozen=True)
class ProductResult:
    """Asymptotic description of a parameter-dependent discrete product.

    A certified relative remainder describes the product divided by
    `expression` minus one.
    """

    expression: sp.Expr
    method: str
    certified: bool
    logarithmic_sum: SumResult | None = None
    relative_remainder: Remainder | None = None
    conditions: tuple[sp.Basic, ...] = ()


def product(
    factor: sp.Expr,
    variable: sp.Symbol,
    lower: sp.Expr,
    upper: sp.Expr,
    *,
    parameter: sp.Symbol,
    point: sp.Expr = sp.oo,
    terms: int = 4,
    method: SumMethod = "auto",
    assumptions: sp.Expr = sp.S.true,
) -> ProductResult:
    """Expand a positive real product through ``exp(sum(log(factor)))``.

    A certified logarithmic error that tends to zero yields a relative
    product error of the same asymptotic order. Products with unresolved
    positivity or a logarithmic error that may persist are uncertified.
    """
    factor = sp.sympify(factor)
    positive = bounded_ask(sp.Q.positive(factor), assumptions)
    if positive is not True:
        return ProductResult(
            sp.Product(factor, (variable, lower, upper)), "unknown", False
        )
    summed = sum(
        sp.log(factor),
        variable,
        lower,
        upper,
        parameter=parameter,
        point=point,
        terms=terms,
        method=method,
        assumptions=assumptions,
    )
    if summed.status == "UNKNOWN":
        return ProductResult(
            sp.Product(factor, (variable, lower, upper)), "unknown", False, summed
        )

    expression = sp.exp(summed.expression)
    relative = None
    if summed.status == "EXACT":
        # An infinite product may have the exact value zero or infinity.
        # Neither value can serve as the denominator of a relative error.
        if expression not in (sp.S.Zero, sp.oo, sp.zoo, sp.nan):
            relative = Remainder.exact_zero(
                parameter, point, source="exact logarithmic sum"
            )
    elif summed.certified and summed.remainder is not None:
        remainder = summed.remainder
        if remainder.is_exact:
            relative = remainder
        elif remainder.is_certified and remainder.scale is not None:
            scale_limit = bounded_limit(
                remainder.scale, parameter, sp.sympify(point), direction="+"
            )
            if scale_limit == 0 or (
                remainder.kind is RemainderKind.LITTLE_O
                and scale_limit is not None
                and scale_limit.is_finite is True
            ):
                relative = Remainder(
                    parameter,
                    point,
                    remainder.kind,
                    remainder.scale,
                    provenance=remainder.provenance,
                )
    return ProductResult(
        expression,
        "logarithmic-sum",
        relative is not None or summed.status == "EXACT",
        summed,
        relative,
        summed.conditions,
    )
