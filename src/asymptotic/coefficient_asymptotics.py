"""Coefficient asymptotics for ordinary generating functions."""

from dataclasses import dataclass, replace

import sympy as sp

from ._polynomial_bounds import bounded_expansion_width
from ._series_germ import specialize_germ_parameters
from ._symbolic_errors import SYMBOLIC_ERRORS
from ._symbolic_policy import bounded_ask, bounded_assumption_entails, bounded_refine
from .evaluation import checkpoint, proof_stage
from .probability import _probability_precision
from .remainder import Remainder


@dataclass(frozen=True)
class CoefficientAsymptotic:
    """An eventual coefficient formula or prefix as the integer index grows."""

    expression: sp.Expr | None
    index: sp.Symbol
    status: str
    method: str
    remainder: Remainder | None = None
    singularities: tuple = ()
    valid_from: int | None = None
    reason: str | None = None
    conditions: tuple = ()

    @property
    def certified(self):
        """Whether the expression has an exact identity or a proved remainder."""
        return self.status in ("EXACT", "CERTIFIED")


def _principal_parts(expr, z, index):
    """Enumerate every pole of a small exact rational function."""
    numerator, denominator = sp.fraction(sp.cancel(expr))
    num, den = sp.Poly(numerator, z), sp.Poly(denominator, z)
    if den.is_zero or den.degree() > 12 or den.TC().is_zero is not False:
        return None
    polynomial, remainder = num.div(den)
    cutoff = max(0, int(polynomial.degree()) + 1) if not polynomial.is_zero else 0
    if remainder.is_zero:
        return sp.S.Zero, (), cutoff
    roots = sp.roots(den)
    if (
        sum(roots.values()) != den.degree()
        or any(
            root.is_finite is not True or root.is_zero is not False for root in roots
        )
        or any(
            sp.simplify(left - right).is_zero is not False
            for i, left in enumerate(roots)
            for right in tuple(roots)[i + 1 :]
        )
    ):
        return None
    reconstructed = sp.Poly(
        sp.expand(den.LC() * sp.prod((z - r) ** m for r, m in roots.items())), z
    )
    if any(sp.simplify(c) != 0 for c in (den - reconstructed).all_coeffs()):
        return None

    t = sp.Dummy("pole_displacement")
    expression = sp.S.Zero
    for root, multiplicity in roots.items():
        checkpoint("rational_pole")
        njet = sp.Poly(remainder.as_expr().xreplace({z: root + t}), t)
        djet = sp.Poly(den.as_expr().xreplace({z: root + t}), t)
        if any(sp.simplify(djet.nth(k)) != 0 for k in range(multiplicity)):
            return None
        lead = sp.simplify(djet.nth(multiplicity))
        if lead.is_zero is not False:
            return None
        coefficients = []
        for k in range(multiplicity):
            coefficients.append(
                sp.simplify(
                    (
                        njet.nth(k)
                        - sum(
                            djet.nth(multiplicity + j) * coefficients[k - j]
                            for j in range(1, k + 1)
                        )
                    )
                    / lead
                )
            )
            pole_order = multiplicity - k
            expression += (
                coefficients[k]
                * (-root) ** (-pole_order)
                * sp.binomial(index + pole_order - 1, pole_order - 1)
                * root ** (-index)
            )
    return expression, tuple(sorted(roots, key=sp.default_sort_key)), cutoff


def _linear_scale(base, z, assumptions):
    if not base.is_polynomial(z):
        return None
    p = sp.Poly(base, z)
    if p.degree() == 1 and (p.TC() - 1).is_zero is True:
        rho = -1 / p.LC()
        if (
            rho.is_finite is True or bounded_ask(sp.Q.finite(rho), assumptions) is True
        ) and (
            rho.is_zero is False
            or bounded_assumption_entails(sp.Ne(rho, 0), assumptions) is True
        ):
            return rho
    return None


def _transfer_summands(expr, z, assumptions):
    """Decompose a complete generating function, including every singularity.

    Each term must have one normalized nonconstant linear base, a finite
    fixed exponent, and a bounded power of its logarithm. Polynomial factors
    are expanded at that term's singularity and absorbed into the exponent.
    """
    result = {}
    cutoff = 0
    u = sp.Dummy("singularity_displacement")
    for term in sp.Add.make_args(sp.expand_mul(expr)):
        if term.is_polynomial(z):
            degree = sp.Poly(term, z).degree()
            if degree != -sp.oo:
                cutoff = max(cutoff, int(degree) + 1)
            continue
        rho = None
        exponent, log_power = sp.S.Zero, 0
        analytic = sp.S.One
        for factor in sp.Mul.make_args(term):
            if factor.is_polynomial(z):
                analytic *= factor
                continue
            base, power = factor.as_base_exp()
            if base.func is sp.log:
                if not power.is_Integer or not 0 <= power <= 4:
                    return None
                log_power += int(power)
                base = base.args[0]
            else:
                if power.has(z) or (
                    power.is_finite is not True
                    and bounded_ask(sp.Q.finite(power), assumptions) is not True
                ):
                    return None
                exponent -= power
            scale = _linear_scale(base, z, assumptions)
            if scale is None or (rho is not None and scale != rho):
                return None
            rho = scale
        if rho is None or log_power > 4:
            return None
        poly = sp.Poly(analytic.xreplace({z: rho * (1 - u)}), u)
        if poly.degree() > 32:
            return None
        for (k,), coefficient in poly.terms():
            key = (rho, exponent - k, log_power)
            result[key] = result.get(key, sp.S.Zero) + coefficient
    return {key: c for key, c in result.items() if c.is_zero is not True}, cutoff


def _transfer_term(index, alpha, log_power, terms, assumptions):
    """Expand the gamma ratio and differentiate in its fixed exponent."""
    a = sp.Dummy("transfer_exponent")
    log_ratio = [
        (-1) ** (k + 1)
        * (sp.bernoulli(k + 1, a) - sp.bernoulli(k + 1, 1))
        / (k * (k + 1))
        for k in range(1, terms)
    ]
    jet = [sp.S.One]
    for k in range(1, terms):
        checkpoint("coefficient_gamma_jet")
        jet.append(
            sp.expand(
                sum(j * log_ratio[j - 1] * jet[k - j] for j in range(1, k + 1)) / k
            )
        )
    reciprocal_gamma = 1 / sp.gamma(a)
    if (
        log_power
        and alpha.is_positive is not True
        and alpha.is_integer is not False
        and bounded_ask(sp.Q.positive(alpha), assumptions) is not True
    ):
        order = sp.floor(alpha) if alpha.is_number and alpha.is_real is True else alpha
        if (alpha - order).is_zero is not True or not order.is_Integer or order > 0:
            return None
        if order < -32:
            return None
        # Continue the reciprocal gamma through its zero before differentiating.
        shift = 1 - int(order)
        reciprocal_gamma = sp.prod(a + k for k in range(shift)) / sp.gamma(a + shift)
    model = (
        index ** (a - 1)
        * reciprocal_gamma
        * sp.Add(*(c / index**k for k, c in enumerate(jet)))
    )
    return (-1) ** log_power * sp.diff(model, a, log_power).subs(a, alpha)


def _lattice_transfer(expr, variable, index, terms, assumptions):
    powers = {
        power
        for power in expr.atoms(sp.Pow)
        if power.base == variable and power.exp.is_Integer and 2 <= power.exp <= 12
    }
    for power in sorted(powers, key=sp.default_sort_key):
        auxiliary = sp.Dummy("generating_coordinate")
        model = expr.xreplace({power: auxiliary})
        if model.has(variable):
            continue
        step = int(power.exp)
        k = sp.Dummy("lattice_index", positive=True, integer=True)
        inner = coefficient_asymptotic(
            model,
            auxiliary,
            k,
            terms=terms,
            assumptions=assumptions,
            return_result=True,
        )
        if inner.expression is None:
            continue
        chart = {k: index / step}
        expression = sp.Piecewise(
            (inner.expression.xreplace(chart), sp.Eq(sp.Mod(index, step), 0)),
            (_probability_precision(sp.S.Zero, expr.atoms(sp.Float)), True),
        )
        remainder = inner.remainder
        if remainder is not None:
            remainder = (
                Remainder.exact_zero(index, sp.oo)
                if remainder.scale is None
                else Remainder.big_o(
                    remainder.scale.xreplace(chart),
                    index,
                    sp.oo,
                    source="coefficient transfer on an exact index lattice",
                )
            )
        singularities = tuple(
            rho ** sp.Rational(1, step) * sp.exp(2 * sp.pi * sp.I * j / step)
            for rho in inner.singularities
            for j in range(step)
        )
        return replace(
            inner,
            expression=expression,
            index=index,
            remainder=remainder,
            singularities=singularities,
            valid_from=step * inner.valid_from,
            method="coefficient transfer on an index lattice",
        )
    return None


def coefficient_asymptotic(
    generating_function,
    variable,
    index,
    *,
    terms=3,
    assumptions=sp.S.true,
    return_result=False,
):
    """Expand [variable**index] of a supported ordinary generating function.

    Exact rational functions use all verified poles. Algebraic and
    logarithmic powers of normalized linear factors use singularity transfer
    and retain each singularity's exponential phase. Unsupported functions
    return an unresolved record. The index tends to infinity through the
    nonnegative integers. Assumptions may specialize fixed parameters.
    """
    if not isinstance(variable, sp.Symbol) or not isinstance(index, sp.Symbol):
        raise TypeError("variable and index must be SymPy symbols")
    if variable == index or index.is_integer is False or index.is_positive is False:
        raise ValueError("index must admit arbitrarily large positive integers")
    if type(terms) is not int or not 1 <= terms <= 12:
        raise ValueError("terms must be an integer from 1 to 12")
    expr = sp.sympify(generating_function)
    if not isinstance(expr, sp.Expr) or expr.has(index):
        raise ValueError(
            "generating function must be scalar and independent of the index"
        )
    assumptions = sp.sympify(assumptions)
    if assumptions.has(variable, index):
        raise ValueError(
            "assumptions must concern fixed generating-function parameters"
        )
    conditions = () if assumptions is sp.true else (assumptions,)
    floats = sp.Tuple(expr, assumptions).atoms(sp.Float)

    def unknown(reason):
        return CoefficientAsymptotic(
            None,
            index,
            "UNKNOWN",
            "singularity transfer",
            reason=reason,
            conditions=conditions,
        )

    if assumptions is not sp.true:
        expr, _, assumptions = specialize_germ_parameters(
            expr, variable, sp.S.Zero, assumptions, protected=(index,)
        )
        if assumptions is sp.false:
            return unknown("the parameter assumptions have no admissible values")
        expr = bounded_refine(expr, assumptions)
    if (
        expr.has(sp.nan, sp.zoo, sp.oo, -sp.oo)
        or bounded_expansion_width(expr, 4096) > 4096
    ):
        return unknown(
            "the generating function is undefined or exceeds the expansion budget"
        )
    with proof_stage("generating_function_structure"):
        exact = None
        if not floats and expr.is_rational_function(variable):
            try:
                exact = _principal_parts(expr, variable, index)
            except SYMBOLIC_ERRORS:
                pass
        if exact is not None:
            value, poles, cutoff = exact
            result = CoefficientAsymptotic(
                value,
                index,
                "EXACT",
                "rational principal parts",
                Remainder.exact_zero(index, sp.oo),
                poles,
                cutoff,
                conditions=conditions,
            )
            return result if return_result else value
        lattice = _lattice_transfer(expr, variable, index, terms, assumptions)
        if lattice is not None:
            return (
                replace(lattice, conditions=conditions)
                if return_result
                else lattice.expression
            )

        shift = max(
            (
                -int(p.exp)
                for p in expr.atoms(sp.Pow)
                if p.base == variable and p.exp.is_Integer and p.exp < 0
            ),
            default=0,
        )
        if shift > 16:
            return unknown("the Laurent prefactor exceeds the supported index shift")
        try:
            model = sp.expand_mul(expr) * variable**shift if shift else expr
            parsed = _transfer_summands(model, variable, assumptions)
            if parsed is not None and shift:
                origin = sp.series(model, variable, 0, shift).removeO()
                if sp.simplify(origin) != 0:
                    return unknown("the generating function has a pole at the origin")
        except SYMBOLIC_ERRORS:
            parsed = None
    if parsed is None:
        return unknown(
            "a complete decomposition into supported singular factors was not proved"
        )

    summands, cutoff = parsed
    coefficient_index = index + shift
    cutoff = max(0, cutoff - shift)
    expression = sp.S.Zero
    envelope = sp.S.Zero
    poles = set()
    with proof_stage("singularity_transfer"):
        for (rho, alpha, log_power), coefficient in summands.items():
            checkpoint("singularity")
            local = _transfer_term(
                coefficient_index, alpha, log_power, terms, assumptions
            )
            if local is None or local.has(sp.nan, sp.zoo):
                return unknown(
                    "the logarithmic exponent could not be specialized safely"
                )
            expression += coefficient * rho ** (-coefficient_index) * local
            envelope += (
                sp.Abs(rho) ** (-coefficient_index)
                * coefficient_index ** (sp.re(alpha) - 1 - terms)
                * (1 + sp.log(coefficient_index)) ** log_power
            )
            poles.add(rho)
    value = _probability_precision(expression, floats)
    result = CoefficientAsymptotic(
        value,
        index,
        "FORMAL" if floats else "CERTIFIED",
        "algebraic-logarithmic transfer",
        None
        if floats
        else Remainder.big_o(
            envelope,
            index,
            sp.oo,
            source="uniform gamma-ratio transfer at fixed exponents",
        ),
        tuple(sorted(poles, key=sp.default_sort_key)),
        cutoff,
        conditions=conditions,
    )
    return result if return_result else value
