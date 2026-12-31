"""Scale-aware composition, inversion, and integration for finite transseries.

The algorithms follow Shackell's multiseries strategy: composition is reduced
through analytic/meromorphic local expansions; inverse functions are reduced by
leading-scale normalization and the Ecalle ``(I+K)^-1`` iteration from
Chapter 7; integration chooses the leading integral scale and then performs
recursive integration by parts when no exact primitive remains in the current
field.
"""

from __future__ import annotations

from dataclasses import dataclass

import sympy as sp
from funcprops import normalize_assumptions

from ._power_simplify import analytic_powsimp
from ._property_support import (
    PropertyDecision,
    PropertyKnowledge,
    PropertyProvenance,
    analytic_at_decision,
    decide,
    require_decision,
)
from ._symbolic_errors import SYMBOLIC_ERRORS
from ._symbolic_policy import (
    bounded_ask,
    bounded_limit,
    bounded_primitive,
    bounded_simplify,
    bounded_solve_one,
)
from .context import AsymptoticContext
from .remainder import Remainder, RemainderKind
from .remainder_theorems import (
    certify_antiderivative_remainder,
    certify_finite_sum_remainder,
    certify_inverse_remainder,
)
from .transseries import (
    TransseriesExpansion,
    transseries_from_expression,
)

_COMPOSITION_ERRORS = SYMBOLIC_ERRORS + (NotImplementedError, RecursionError)


def _trim(series: TransseriesExpansion, terms: int) -> TransseriesExpansion:
    """Trim without discarding the omitted-tail semantics."""

    return series.normalized().prefix(max(0, int(terms)))


def _constant_series(
    value: sp.Expr, inner: TransseriesExpansion
) -> TransseriesExpansion:
    return TransseriesExpansion.from_terms(
        inner.variable, inner.point, (), center=sp.sympify(value), complete=True
    )


def compose_transseries(
    outer: sp.Expr | TransseriesExpansion,
    inner: object,
    *,
    argument: sp.Symbol | None = None,
    terms: int = 6,
    assumptions: sp.Expr | bool = sp.S.true,
    allow_unknown_properties: bool = False,
) -> TransseriesExpansion:
    """Compose a finite LE expression/transseries with an asymptotic argument.

    Protocol-compatible representations are converted to their finite
    transseries view. Arithmetic, exp, log and constant powers are evaluated recursively in the
    native transseries algebra. Other functions are admitted only through a
    certified finite-center analytic expansion.
    """

    if terms < 1:
        raise ValueError("terms must be positive")
    if not isinstance(inner, TransseriesExpansion):
        from .algebra import as_element

        inner = as_element(inner).to_transseries(terms)
    outer_series = outer if isinstance(outer, TransseriesExpansion) else None
    if outer_series is not None:
        z = outer_series.variable
        expr = outer_series.truncate()
        try:
            inner_target = bounded_limit(
                inner.truncate(), inner.variable, inner.point, direction="+"
            )
        except SYMBOLIC_ERRORS + (NotImplementedError, RecursionError):
            inner_target = None
        if inner_target != outer_series.point:
            raise ValueError(
                "series composition requires the inner representation to tend "
                "to the outer representation's expansion point"
            )
    else:
        expr = sp.sympify(outer)
        z = argument
        if z is None:
            symbols = tuple(
                sorted(expr.free_symbols - {inner.variable}, key=sp.default_sort_key)
            )
            if len(symbols) != 1:
                raise ValueError("composition requires an explicit argument symbol")
            z = symbols[0]
    if z == inner.variable:
        # This is allowed, but the outer expression must be interpreted before
        # substituting the inner series.
        z = sp.Dummy("composition_argument")
        expr = expr.xreplace({inner.variable: z})

    def evaluate(node: sp.Expr) -> TransseriesExpansion:
        """Evaluate one algebraic operation through native methods before transseries fallback."""
        if node == z:
            return inner
        if z not in node.free_symbols:
            return _constant_series(node, inner)
        if node.is_Add:
            result = _constant_series(0, inner)
            for arg in node.args:
                result = _trim(result + evaluate(arg), terms)
            return result
        if node.is_Mul:
            result = _constant_series(1, inner)
            for arg in node.args:
                result = _trim(result * evaluate(arg), terms)
            return result
        if node.is_Pow:
            base, exponent = node.as_base_exp()
            if z in exponent.free_symbols:
                # a(x)^b(x) = exp(b log a), provided both pieces are supported.
                return _trim(
                    (
                        evaluate(exponent)
                        * evaluate(base).log(
                            terms=terms,
                            assumptions=assumptions,
                            allow_unknown_properties=allow_unknown_properties,
                        )
                    ).exp(terms=terms),
                    terms,
                )
            return _trim(
                evaluate(base).constant_power(
                    exponent,
                    terms=terms,
                    assumptions=assumptions,
                    allow_unknown_properties=allow_unknown_properties,
                ),
                terms,
            )
        if node.func is sp.exp:
            return _trim(evaluate(node.args[0]).exp(terms=terms), terms)
        if node.func is sp.log:
            return _trim(
                evaluate(node.args[0]).log(
                    terms=terms,
                    assumptions=assumptions,
                    allow_unknown_properties=allow_unknown_properties,
                ),
                terms,
            )

        # Specialist providers can handle functions with fixed parameters and
        # one asymptotically varying argument, as well as uniform expressions
        # where the same composition variable occurs in several argument slots.
        try:
            composition_center = bounded_limit(
                inner.truncate(), inner.variable, inner.point, direction="+"
            )
        except _COMPOSITION_ERRORS:
            composition_center = None
        if composition_center is not None and composition_center is not sp.zoo:
            from .local_expansion import local_series

            provider_expansion = local_series(node, z, composition_center, depth=terms)
            if (
                provider_expansion is not None
                and provider_expansion.provider != "series"
                and (
                    provider_expansion.certificate is None
                    or provider_expansion.certificate.hypotheses_verified
                )
            ):
                provider_result = _trim(evaluate(provider_expansion.prefix), terms)
                provider_remainder = provider_result.remainder
                if provider_expansion.order is not None:
                    transformed_scale = sp.simplify(
                        provider_expansion.order.subs(z, inner.truncate())
                    )
                    provider_remainder = provider_remainder.add(
                        Remainder.big_o(
                            transformed_scale,
                            inner.variable,
                            inner.point,
                            source=(
                                "local/special/uniform composition provider "
                                f"{provider_expansion.provider}"
                            ),
                        )
                    )
                else:
                    provider_remainder = provider_remainder.add(
                        Remainder.unknown(
                            inner.variable,
                            inner.point,
                            source=(
                                "composition provider supplied no remainder order: "
                                f"{provider_expansion.provider}"
                            ),
                        )
                    )
                metadata = dict(provider_result.metadata)
                metadata.setdefault("composition_providers", []).append(
                    provider_expansion.provider
                )
                if provider_expansion.certificate is not None:
                    metadata.setdefault("expansion_certificates", []).append(
                        provider_expansion.certificate
                    )
                return TransseriesExpansion.from_terms(
                    provider_result.variable,
                    provider_result.point,
                    provider_result.terms,
                    center=provider_result.center,
                    complete=provider_remainder.is_exact,
                    metadata=metadata,
                    remainder=provider_remainder,
                )

        # General unary composition.  Ask the package's local/special/uniform
        # provider layer first; it knows nonanalytic finite germs, infinity
        # expansions, and certified uniform regimes.  Analytic Taylor
        # composition remains the fallback when no specialist provider applies.
        arg_series = evaluate(node.args[0]) if len(node.args) == 1 else None
        if arg_series is None:
            raise NotImplementedError(
                f"unsupported multivariate composition node {node.func}"
            )

        arg_prefix = arg_series.truncate()
        try:
            center = bounded_limit(
                arg_prefix, arg_series.variable, arg_series.point, direction="+"
            )
        except _COMPOSITION_ERRORS:
            center = None

        if center in (None, sp.oo, -sp.oo, sp.zoo):
            raise NotImplementedError(
                f"{node.func} has no certified composition provider for this asymptotic regime"
            )
        decision = analytic_at_decision(
            node.func(z), z, center, assumptions=assumptions
        )
        require_decision(
            decision,
            operation=f"composition with {node.func}",
            allow_unknown=allow_unknown_properties,
        )
        result = _trim(
            arg_series._compose_analytic_taylor(
                node.func(z),
                argument=z,
                terms=terms,
                assumptions=assumptions,
                allow_unknown_properties=allow_unknown_properties,
            ),
            terms,
        )
        metadata = dict(result.metadata)
        metadata.setdefault("property_decisions", []).append(decision)
        return TransseriesExpansion.from_terms(
            result.variable,
            result.point,
            result.terms,
            center=result.center,
            complete=result.complete,
            metadata=metadata,
            remainder=result.remainder,
        )

    result = _trim(evaluate(expr), terms)
    output_remainder = result.remainder
    if outer_series is not None and not outer_series.remainder.is_exact:
        outer_remainder = outer_series.remainder
        if outer_remainder.scale is None:
            composed_outer_remainder = Remainder.unknown(
                inner.variable,
                inner.point,
                source="outer series has an unknown remainder after composition",
            )
        else:
            scale_series = _trim(evaluate(outer_remainder.scale), terms)
            scale = sp.simplify(scale_series.truncate())
            if outer_remainder.kind is RemainderKind.LITTLE_O:
                composed_outer_remainder = Remainder.little_o(
                    scale,
                    inner.variable,
                    inner.point,
                    source="composed outer-series little-o remainder",
                )
            else:
                composed_outer_remainder = Remainder.big_o(
                    scale,
                    inner.variable,
                    inner.point,
                    source="composed outer-series big-O remainder",
                )
        output_remainder = output_remainder.add(composed_outer_remainder)

    metadata = dict(result.metadata)
    metadata.setdefault("operation_provenance", []).append(
        PropertyProvenance("asymptotic.compose_transseries", reference="Shackell §5.3")
    )
    if outer_series is not None:
        metadata.setdefault("composition_providers", []).append("series-on-series")
    return TransseriesExpansion.from_terms(
        result.variable,
        result.point,
        result.terms,
        center=result.center,
        complete=output_remainder.is_exact,
        metadata=metadata,
        remainder=output_remainder,
    )


@dataclass(frozen=True)
class LogExpInverseResult:
    """Finite multiseries approximation to a functional inverse."""

    expression: sp.Expr
    variable: sp.Symbol
    inverse_variable: sp.Symbol
    point: sp.Expr
    seed: sp.Expr
    iterations: int
    series: TransseriesExpansion
    transformed_by_log: int = 0

    def truncate(self, n: int | None = None) -> sp.Expr:
        return self.series.truncate(n)


def _dominant_additive_term(expr: sp.Expr, x: sp.Symbol, point: sp.Expr) -> sp.Expr:
    series = transseries_from_expression(expr, x, point=point)
    leading = series.normalized().leading_term
    if leading is None:
        if series.center != 0:
            return series.center
        raise ValueError("zero expression has no invertible leading term")
    return sp.simplify(leading.expression)


def _solve_leading_inverse(f0, x, y, point, assumptions):
    """Replay an inverse candidate on the requested real tail."""
    if f0 == x:
        return y if point is sp.oo else None
    tail = sp.Dummy("inverse_tail", positive=True)
    sols = bounded_solve_one(sp.Eq(f0, y), x, allow_general=True) or ()
    verified = []
    for candidate in sols:
        along = candidate.xreplace({y: tail})
        if (
            bounded_ask(sp.Q.real(along), assumptions.xreplace({y: tail})) is True
            and bounded_limit(along, tail, sp.oo) == point
            and bounded_simplify(f0.xreplace({x: along}) - tail).is_zero is True
        ):
            verified.append(candidate)
    return verified[0] if len(verified) == 1 else None


def inverse_logexp(
    expr: sp.Expr | TransseriesExpansion,
    variable: sp.Symbol,
    inverse_variable: sp.Symbol | None = None,
    *,
    point: sp.Expr = sp.oo,
    terms: int = 6,
    iterations: int | None = None,
    assumptions: sp.Expr | bool = sp.S.true,
    allow_unknown_properties: bool = False,
    _log_depth: int = 0,
) -> LogExpInverseResult:
    """Invert a finite-height exp-log function along a tail with output tending to +oo.

    This implements the Chapter-7 normalization/iteration pattern. When the
    dominant multiplicative scale is exponential, ``log(f)`` is inverted first
    and the result is composed with ``log(y)``. Otherwise a leading inverse
    ``y0`` is found and Ecalle's operator

        K(h) = h(x + g(y0(x))) - h(x)

    is iterated, returning ``sum (-1)^i K^i y0``.
    """

    if point not in (sp.oo, -sp.oo):
        raise NotImplementedError("general log-exp inverse targets directed infinity")
    if terms < 1:
        raise ValueError("terms must be positive")
    y = inverse_variable or sp.Symbol("y", positive=True)
    f = expr.truncate() if isinstance(expr, TransseriesExpansion) else sp.sympify(expr)
    ctx = AsymptoticContext(variable, point=point)
    lim = ctx.limit(f)
    if lim is not sp.oo:
        raise NotImplementedError(
            "log-exp inverse requires the output to tend to positive infinity"
        )

    derivative = sp.diff(f, variable)
    sign = ctx.eventual_sign(derivative)
    monotone_predicate = sp.Symbol(f"eventually_monotone({sp.sstr(f)})")
    monotone_decision = PropertyDecision(
        monotone_predicate,
        sign in (-1, 1) if sign is not None else None,
        normalize_assumptions(assumptions),
        PropertyKnowledge.SUFFICIENT,
        (
            PropertyProvenance(
                "asymptotic.inverse_logexp",
                reference="Shackell Theorem 22",
                note="eventual nonzero derivative",
            ),
        ),
        (f"eventual derivative sign: {sign}",),
    )
    require_decision(
        monotone_decision,
        operation="functional inversion",
        allow_unknown=allow_unknown_properties,
    )

    # If the largest scale occurs as an exponential factor,
    # lower the height by taking logs and restore the target with log(y).
    if _log_depth < 8:
        try:
            leading = _dominant_additive_term(f, variable, point)
        except ValueError:
            leading = f
        if leading.has(sp.exp):
            reduced = inverse_logexp(
                sp.expand_log(sp.log(f), force=False),
                variable,
                y,
                point=point,
                terms=terms,
                iterations=iterations,
                assumptions=assumptions,
                allow_unknown_properties=allow_unknown_properties,
                _log_depth=_log_depth + 1,
            )
            mapped = sp.expand(reduced.truncate().xreplace({y: sp.log(y)}))
            series = _trim(
                transseries_from_expression(mapped, y, point=sp.oo, complete=False),
                terms,
            )
            md = dict(series.metadata)
            md.setdefault("property_decisions", []).append(monotone_decision)
            md.setdefault("operation_provenance", []).append(
                PropertyProvenance(
                    "asymptotic.inverse_logexp",
                    reference="Shackell §7.2 / Ecalle iteration",
                )
            )
            certificate = certify_inverse_remainder(
                f,
                variable,
                y,
                series.truncate(),
                source_point=point,
                target_point=sp.oo,
            )
            md.setdefault("remainder_certificates", []).append(certificate)
            remainder = (
                certificate.conclusion
                if certificate.conclusion.is_certified
                else series.remainder
            )
            series = TransseriesExpansion.from_terms(
                series.variable,
                series.point,
                series.terms,
                center=series.center,
                complete=remainder.is_exact,
                metadata=md,
                remainder=remainder,
            )
            return LogExpInverseResult(
                f,
                variable,
                y,
                point,
                reduced.seed,
                reduced.iterations,
                series,
                reduced.transformed_by_log + 1,
            )

    f0 = _dominant_additive_term(f, variable, point)
    y0 = _solve_leading_inverse(
        f0, variable, y, point, normalize_assumptions(assumptions)
    )
    if y0 is None:
        raise NotImplementedError(f"could not invert leading asymptotic term {f0}")

    g = sp.simplify(f - f0)
    # Since f0(y0(x))=x, Shackell's G is simply g(y0(x)).
    G = sp.simplify(g.xreplace({variable: y0}))
    count = int(iterations if iterations is not None else max(terms, 2))
    phi = y0
    total = y0
    for i in range(1, count):
        shifted = sp.sympify(phi).xreplace({y: y + G})
        next_phi = sp.expand(shifted - phi)
        if sp.simplify(next_phi) == 0:
            break
        total = sp.expand(total + (-1) ** i * next_phi)
        phi = next_phi
        try:
            ts = transseries_from_expression(total, y, point=sp.oo, complete=False)
            total = _trim(ts, terms).truncate()
        except SYMBOLIC_ERRORS:
            total = sp.expand(total)

    # A final asymptotic expansion lets SymPy simplify expressions such as
    # log(y+log(y)) while the native parser retains the resulting LE terms.
    try:
        total = sp.series(total, y, sp.oo, max(terms + 2, 5)).removeO()
    except SYMBOLIC_ERRORS:
        total = sp.expand(total)
    series = _trim(
        transseries_from_expression(total, y, point=sp.oo, complete=False), terms
    )
    md = dict(series.metadata)
    md.setdefault("property_decisions", []).append(monotone_decision)
    md.setdefault("operation_provenance", []).append(
        PropertyProvenance(
            "asymptotic.inverse_logexp", reference="Shackell §7.2 / Ecalle iteration"
        )
    )
    certificate = certify_inverse_remainder(
        f, variable, y, series.truncate(), source_point=point, target_point=sp.oo
    )
    md.setdefault("remainder_certificates", []).append(certificate)
    remainder = (
        certificate.conclusion
        if certificate.conclusion.is_certified
        else series.remainder
    )
    series = TransseriesExpansion.from_terms(
        series.variable,
        series.point,
        series.terms,
        center=series.center,
        complete=remainder.is_exact,
        metadata=md,
        remainder=remainder,
    )
    return LogExpInverseResult(f, variable, y, point, y0, count, series, 0)


def _ibp_exponential_term(term: sp.Expr, x: sp.Symbol, terms: int) -> sp.Expr | None:
    """Formal integral of ``a*exp(Q)`` by repeated integration by parts."""

    q = sp.S.Zero
    amplitude = sp.S.One
    found = False
    for factor in sp.Mul.make_args(analytic_powsimp(term)):
        if factor.func is sp.exp:
            q += factor.args[0]
            found = True
        else:
            amplitude *= factor
    if not found:
        return None
    qp = sp.simplify(sp.diff(q, x))
    if qp == 0:
        return None
    piece = sp.simplify(amplitude / qp)
    total = sp.S.Zero
    for _ in range(max(1, terms)):
        total += piece
        piece = sp.simplify(-sp.diff(piece, x) / qp)
    return analytic_powsimp(sp.exp(q) * total)


def _power_log_integral(
    term: sp.Expr,
    x: sp.Symbol,
    terms: int,
    assumptions: sp.Expr | bool = sp.S.true,
    allow_unknown: bool = False,
) -> sp.Expr | None:
    """Asymptotic primitive for ``c*x**a*log(x)**b`` at +infinity."""

    expr = analytic_powsimp(sp.expand_log(term, force=False))
    pd = expr.as_powers_dict()
    a = sp.sympify(pd.get(x, 0))
    b = sp.sympify(pd.get(sp.log(x), 0))
    base = x**a * sp.log(x) ** b
    c = sp.simplify(expr / base)
    if x in c.free_symbols:
        return None

    power_resonance = decide(
        sp.Eq(a + 1, 0),
        assumptions,
        provenance=(
            PropertyProvenance(
                "asymptotic.integrate",
                reference="Shackell Theorem 14 case 2/3",
            ),
        ),
    )
    if power_resonance.verdict is True:
        log_resonance = decide(
            sp.Eq(b + 1, 0),
            assumptions,
            provenance=(
                PropertyProvenance(
                    "asymptotic.integrate",
                    reference="Shackell Theorem 14 case 3",
                ),
            ),
        )
        if log_resonance.verdict is True:
            return sp.simplify(c * sp.log(sp.log(x)))
        if log_resonance.verdict is None:
            require_decision(
                PropertyDecision(
                    sp.Ne(b + 1, 0),
                    None,
                    normalize_assumptions(assumptions),
                    PropertyKnowledge.EXACT,
                    log_resonance.provenance,
                ),
                operation="logarithmic integration resonance",
                allow_unknown=allow_unknown,
            )
        return sp.simplify(c * sp.log(x) ** (b + 1) / (b + 1))
    if power_resonance.verdict is None:
        require_decision(
            PropertyDecision(
                sp.Ne(a + 1, 0),
                None,
                normalize_assumptions(assumptions),
                PropertyKnowledge.EXACT,
                power_resonance.provenance,
            ),
            operation="power integration resonance",
            allow_unknown=allow_unknown,
        )

    total = sp.S.Zero
    coeff = sp.S.One
    current_b = b
    denom = a + 1
    for _ in range(max(1, terms)):
        total += coeff * x ** (a + 1) * sp.log(x) ** current_b / denom
        coeff = sp.simplify(-coeff * current_b / denom)
        current_b = sp.simplify(current_b - 1)
    return analytic_powsimp(c * total)


def _integrate_regular_rational(expr, variable, point, constant, terms):
    """Integrate an analytic rational jet and its Taylor remainder."""
    from ._polynomial_bounds import bounded_degree
    from .monomial import canonical_asymptotic_monomial
    from .transseries import TransseriesTerm

    if point.is_finite is not True or not expr.is_rational_function(variable):
        return None
    numerator, denominator = expr.as_numer_denom()
    if (
        any(
            bounded_degree(part, (variable,), 16) is None
            for part in (numerator, denominator)
        )
        or denominator.subs(variable, point).is_zero is not False
    ):
        return None
    radius = sp.Dummy("primitive_distance", positive=True)
    local = expr.subs(variable, point + radius)
    coefficients = sp.Poly(sp.series(local, radius, 0, terms).removeO(), radius)
    expansion_terms = []
    for (power,), coefficient in coefficients.terms():
        if coefficient == 0:
            continue
        _, monomial = canonical_asymptotic_monomial(
            (variable - point) ** (power + 1), variable, point=point
        )
        expansion_terms.append(TransseriesTerm(coefficient / (power + 1), monomial))
    remainder = Remainder.big_o(
        (variable - point) ** (terms + 1),
        variable,
        point,
        source="termwise integration of an analytic Taylor jet",
    )
    return TransseriesExpansion.from_terms(
        variable,
        point,
        expansion_terms,
        center=sp.sympify(constant),
        remainder=remainder,
    )


def _integrate_expression(
    obj: object,
    variable: sp.Symbol | None = None,
    *,
    point: sp.Expr = sp.oo,
    constant: sp.Expr = 0,
    terms: int = 6,
    assumptions: sp.Expr | bool = sp.S.true,
    allow_unknown_properties: bool = False,
) -> TransseriesExpansion:
    """Compute a scale-aware finite asymptotic primitive.

    Any common-protocol representation may be supplied directly. Exact primitives are preferred. Otherwise exponential scales use repeated
    integration by parts, and power/log scales use the Hardy/Shackell leading
    integral forms with recursive lower-log corrections.
    """

    assumptions = normalize_assumptions(assumptions)
    if assumptions is sp.false:
        raise ValueError("integration assumptions must admit an approach")
    if terms < 1:
        raise ValueError("terms must be positive")
    if isinstance(obj, TransseriesExpansion):
        x = obj.variable
        point = obj.point
        source = obj.normalized()
    elif variable is None and not isinstance(obj, sp.Expr):
        from .algebra import as_element

        adapted = as_element(obj)
        x = adapted.variable
        point = adapted.point
        source = adapted.to_transseries(terms).normalized()
    else:
        if variable is None:
            raise ValueError("variable is required when integrating an expression")
        x = variable
        expression, point = sp.sympify(obj), sp.sympify(point)
        try:
            source = transseries_from_expression(expression, x, point=point)
        except ValueError:
            result = _integrate_regular_rational(expression, x, point, constant, terms)
            if result is None:
                raise
            return result

    primitive = sp.sympify(constant)
    integration_remainder = Remainder.exact_zero(
        x, point, source="exactly integrated finite prefix"
    )
    if source.center != 0:
        primitive += source.center * x
    for item in source.terms:
        term = item.expression
        # Use the explicit power/log rule first at +infinity. Besides exposing
        # the scale transition x^-1 -> log(x), this avoids branch-dependent
        # antiderivative normal forms such as log(-log(x)).
        approx = (
            _power_log_integral(term, x, terms, assumptions, allow_unknown_properties)
            if point is sp.oo
            else None
        )
        if approx is not None:
            primitive += approx
            more = (
                _power_log_integral(
                    term, x, terms + 1, assumptions, allow_unknown_properties
                )
                if point is sp.oo
                else None
            )
            if more is not None:
                next_piece = analytic_powsimp(sp.expand(more - approx))
                if next_piece != 0:
                    integration_remainder = integration_remainder.add(
                        Remainder.big_o(
                            next_piece,
                            x,
                            point,
                            source="next integration-by-parts/logarithmic term",
                        )
                    )
            continue
        exact = bounded_primitive(term, x, allow_general=True, risch=True)
        if exact is not None:
            primitive += exact
            continue
        approx = _ibp_exponential_term(term, x, terms)
        if approx is None:
            raise NotImplementedError(
                f"no certified asymptotic integration rule for {term}"
            )
        primitive += approx
        more = _ibp_exponential_term(term, x, terms + 1)
        if more is not None:
            next_piece = analytic_powsimp(sp.expand(more - approx))
            if next_piece != 0:
                integration_remainder = integration_remainder.add(
                    Remainder.big_o(
                        next_piece,
                        x,
                        point,
                        source="next exponential integration-by-parts term",
                    )
                )

    source_remainder = source.remainder
    if source_remainder is None:
        raise RuntimeError("source transseries is missing its remainder")
    source_certificate = certify_antiderivative_remainder(source_remainder)
    combined_certificate = certify_finite_sum_remainder(
        (integration_remainder, source_certificate.conclusion)
    )
    integration_remainder = combined_certificate.conclusion

    result = _trim(
        transseries_from_expression(
            sp.expand(primitive),
            x,
            point=point,
            complete=integration_remainder.is_exact,
            remainder=integration_remainder,
        ),
        max(terms * max(1, len(source.terms)), terms),
    )
    md = dict(result.metadata)
    md.setdefault("operation_provenance", []).append(
        PropertyProvenance(
            "asymptotic.integrate", reference="Shackell §5.2.2 / Theorem 14"
        )
    )
    md.setdefault("remainder_certificates", []).extend(
        (source_certificate, combined_certificate)
    )
    return TransseriesExpansion.from_terms(
        result.variable,
        result.point,
        result.terms,
        center=result.center,
        complete=result.remainder.is_exact,
        metadata=md,
        remainder=result.remainder,
    )
