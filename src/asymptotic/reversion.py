from __future__ import annotations

from dataclasses import dataclass
from functools import reduce

import sympy as sp
from funcprops import normalize_assumptions

from ._integer_utils import integer_lcm as _lcm
from ._property_support import PropertyDecision, nested_branch_safety_decisions
from ._symbolic_errors import SYMBOLIC_ERRORS
from ._symbolic_policy import bounded_limit, bounded_solve_one
from .context import AsymptoticContext, context_for
from .puiseux import BranchChoice, PuiseuxSeries, PuiseuxTerm, _extract_puiseux_terms


@dataclass(frozen=True)
class ReversionBranch:
    original: sp.Expr
    variable: sp.Symbol
    inverse_variable: sp.Symbol
    point: sp.Expr
    target_point: sp.Expr
    leading_exponent: sp.Rational
    leading_coefficient: sp.Expr
    series: PuiseuxSeries
    choice: BranchChoice
    branch_decisions: tuple[PropertyDecision, ...] = ()

    def truncate(self, n: int | None = None) -> sp.Expr:
        return self.series.truncate(n)


def _extract_terms(expr: sp.Expr, x: sp.Symbol) -> tuple[PuiseuxTerm, ...]:
    return _extract_puiseux_terms(expr, x, error_context="reversion")


def _leading_zero_series(expr: sp.Expr, x: sp.Symbol) -> tuple[sp.Rational, sp.Expr]:
    lead = sp.expand(expr).as_leading_term(x)
    exponent = sp.sympify(lead.as_powers_dict().get(x, 0))
    if not exponent.is_Rational:
        raise NotImplementedError(
            "series reversion requires a rational leading exponent"
        )
    exponent = sp.Rational(exponent)
    if exponent <= 0:
        raise ValueError(
            "local reversion requires f(x)-f(0) to vanish with positive order"
        )
    coefficient = sp.simplify(lead / x**exponent)
    return exponent, coefficient


def _series_coefficients_in_t(
    expr: sp.Expr, t: sp.Symbol
) -> dict[sp.Rational, sp.Expr]:
    expanded = sp.expand(expr)
    grouped = {}
    for term in sp.Add.make_args(expanded):
        power = sp.sympify(term.as_powers_dict().get(t, 0))
        if not power.is_Rational:
            continue
        power = sp.Rational(power)
        coeff = sp.simplify(term / t**power)
        grouped[power] = sp.expand(grouped.get(power, 0) + coeff)
    return grouped


def _lift_inverse_branch(
    local_f: sp.Expr,
    x: sp.Symbol,
    y: sp.Symbol,
    exponent: sp.Rational,
    leading_coefficient: sp.Expr,
    root: sp.Expr,
    *,
    terms: int,
    context: AsymptoticContext,
) -> sp.Expr:
    # f(x) ~ a*x**(p/q). Put x=t**q*u, y=t**p.  The inverse has
    # x ~ root*t**q, where a*root**(p/q)=1.
    """Lift one inverse branch coefficient by coefficient and track its residual order."""
    p, q = int(exponent.p), int(exponent.q)
    t = sp.Dummy("t", positive=True)
    u = sp.sympify(root)
    emitted = 1
    k = 1
    solved = None

    while emitted < terms and k <= 256:
        # For a terminating inverse there is no next nonzero coefficient.
        # Check after a coefficient change to avoid scanning the entire depth.
        if k == 1 or solved is not None:
            residual = local_f.xreplace({x: t**q * u}) - t**p
            if residual.is_zero is True:
                break
        a_k = sp.Dummy(f"a{k}")
        trial = t**q * (u + a_k * t**k)
        # We only need enough local terms to identify the first coefficient
        # containing a_k. SymPy is used as a local Taylor/Puiseux expander here;
        # the coefficient-solving loop itself is demand-driven and has no fixed
        # oversampling ratio.
        residual = sp.series(
            local_f.xreplace({x: trial}) - t**p, t, 0, p + q + k + 4
        ).removeO()
        grouped = _series_coefficients_in_t(residual, t)
        solved = None
        for power in sorted(grouped):
            coeff = sp.expand(grouped[power])
            if not coeff.has(a_k):
                continue
            roots = bounded_solve_one(coeff, a_k) or ()
            if roots:
                solved = sp.simplify(roots[0])
            break
        if solved is not None:
            if context.is_zero(solved) is not True:
                u = sp.expand(u + solved * t**k)
            mapped = sp.expand((t**q * u).xreplace({t: y ** sp.Rational(1, p)}))
            try:
                emitted = len(_extract_terms(mapped, y))
            except SYMBOLIC_ERRORS:
                pass
        k += 1
    return sp.expand((t**q * u).xreplace({t: y ** sp.Rational(1, p)}))


def series_reversion(
    expr: sp.Expr,
    variable: sp.Symbol,
    inverse_variable: sp.Symbol | None = None,
    *,
    point: sp.Expr = 0,
    terms: int = 6,
    branch: int | None = None,
    context: AsymptoticContext | None = None,
    assumptions: sp.Expr = sp.S.true,
) -> tuple[ReversionBranch, ...] | ReversionBranch:
    """Revert a local (possibly Puiseux) series ``y=f(x)``.

    The algorithm ramifies the source and target coordinates so a rational
    leading exponent becomes integral, chooses every algebraic leading inverse
    coefficient unless ``branch`` is supplied, and then lifts coefficients
    recursively. Exact zero decisions are delegated to ``AsymptoticContext``.
    """

    from ._series_germ import specialize_germ_parameters

    assumptions = normalize_assumptions(assumptions)
    expr, point, assumptions = specialize_germ_parameters(
        sp.sympify(expr), variable, sp.sympify(point), assumptions
    )
    expr = sp.refine(expr, assumptions)
    y = inverse_variable or sp.Symbol("y", positive=True)
    if assumptions is sp.false:
        raise ValueError("reversion assumptions must admit an approach")
    ctx = (
        AsymptoticContext(variable, point, assumptions=assumptions)
        if context is None
        else context_for(variable, point, context)
    )
    branch_decisions = nested_branch_safety_decisions(expr, variable, point)
    if point != 0:
        u = sp.Dummy("u")
        base = sp.simplify(expr.subs(variable, point))
        local = sp.expand(expr.xreplace({variable: point + u}) - base)
        z = sp.Dummy("shifted_output", positive=True)
        shifted = series_reversion(
            local,
            u,
            z,
            point=0,
            terms=terms,
            branch=branch,
            context=AsymptoticContext(u, point=0, assumptions=assumptions),
            assumptions=assumptions,
        )
        seq = (shifted,) if isinstance(shifted, ReversionBranch) else shifted
        out = []
        for item in seq:
            terms2 = (PuiseuxTerm(sp.S.Zero, point), *item.series.terms)
            series = PuiseuxSeries(
                point + item.series.truncate().subs(z, y - base),
                y,
                base,
                terms2,
                item.series.ramification_index,
                item.choice,
            )
            out.append(
                ReversionBranch(
                    expr,
                    variable,
                    y,
                    point,
                    base,
                    item.leading_exponent,
                    item.leading_coefficient,
                    series,
                    item.choice,
                    branch_decisions + item.branch_decisions,
                )
            )
        if branch is not None:
            return out[0]
        return tuple(out)

    f0 = sp.simplify(expr.subs(variable, 0))
    if f0.has(sp.nan, sp.zoo, sp.oo, -sp.oo) or f0 is sp.nan:
        limit = bounded_limit(expr, variable, 0, direction="+", allow_general=True)
        if limit is not None:
            f0 = sp.simplify(limit)
    local_f = sp.expand(expr - f0)
    r, a = _leading_zero_series(local_f, variable)
    c = sp.Dummy("c")
    leading_eq = sp.together(a * c**r - 1)
    roots = bounded_solve_one(leading_eq, c) or ()
    if not roots:
        # For rational powers SymPy can occasionally leave the equation unsolved.
        roots = (sp.simplify(a ** (-1 / r)),)

    selected = list(enumerate(roots))
    if branch is not None:
        if branch < 0 or branch >= len(selected):
            raise IndexError("reversion branch index out of range")
        selected = [selected[branch]]

    result = []
    for index, root in selected:
        choice = BranchChoice(index=index, label=f"inverse-branch-{index}")
        formal = _lift_inverse_branch(
            local_f, variable, y, r, a, root, terms=terms, context=ctx
        )
        pterms = _extract_terms(formal, y)[:terms]
        ram = reduce(_lcm, (int(t.exponent.q) for t in pterms), 1)
        ps = PuiseuxSeries(formal.subs(y, y - f0), y, f0, pterms, ram, choice)
        result.append(
            ReversionBranch(
                expr,
                variable,
                y,
                point,
                f0,
                sp.Rational(1, 1) / r,
                sp.simplify(root),
                ps,
                choice,
                branch_decisions,
            )
        )
    if branch is not None:
        return result[0]
    return tuple(result)


def inverse(
    expr,
    variable: sp.Symbol | None = None,
    inverse_variable: sp.Symbol | None = None,
    *,
    point: sp.Expr = sp.oo,
    terms: int = 6,
    branch: int | None = 0,
    context: AsymptoticContext | None = None,
    assumptions: sp.Expr | bool = sp.S.true,
    allow_unknown_properties: bool = False,
) -> ReversionBranch | tuple[ReversionBranch, ...]:
    """Asymptotically invert ``y=f(x)`` at a finite point or infinity.

    A real source tail uses the positive reciprocal distance to the source.
    A directed infinite output uses its reciprocal magnitude. A vanishing
    output uses its magnitude. Only inverse branches with positive source
    distance are admissible, and the final series uses the signed output
    variable. An unresolved output side or source branch is declined.
    """

    if variable is None:
        if isinstance(expr, sp.Expr):
            raise TypeError("variable is required when inverting a symbolic expression")
        from .algebra import as_element

        wrapped = as_element(expr)
        result = wrapped.inverse(inverse_variable, terms=terms, branch=branch)
        return result

    y = inverse_variable or sp.Symbol("y", positive=True)
    if point not in (sp.oo, -sp.oo):
        return series_reversion(
            expr,
            variable,
            y,
            point=point,
            terms=terms,
            branch=branch,
            context=context,
            assumptions=assumptions,
        )

    from ._series_germ import specialize_germ_parameters

    assumptions = normalize_assumptions(assumptions)
    expr, point, assumptions = specialize_germ_parameters(
        sp.sympify(expr), variable, sp.sympify(point), assumptions
    )
    ctx = (
        AsymptoticContext(variable, point, assumptions=assumptions)
        if context is None
        else context_for(variable, point, context)
    )
    lim = ctx.limit(expr)
    # Exponential-height inverses are not Puiseux after reciprocal
    # localization. Route them through the Chapter-7 log-height reduction and
    # Ecalle iteration instead of forcing a power-series reversion.
    if lim in (sp.oo, -sp.oo) and sp.sympify(expr).has(sp.exp):
        from .general_ops import inverse_logexp

        return inverse_logexp(
            expr,
            variable,
            y,
            point=point,
            terms=terms,
            assumptions=assumptions,
            allow_unknown_properties=allow_unknown_properties,
        )
    u = sp.Dummy("u", positive=True)
    sign = 1 if point is sp.oo else -1
    transformed = sp.simplify(expr.xreplace({variable: sign / u}))

    if lim not in (sp.oo, -sp.oo, 0):
        raise NotImplementedError(
            "inverse asymptotics requires f to tend to 0 or directed infinity"
        )
    at_infinity = lim != 0
    output_sign = ctx.eventual_sign(expr) if lim == 0 else int(sp.sign(lim))
    if output_sign not in (-1, 1):
        raise NotImplementedError(
            "the inverse output must approach on a directed real side"
        )
    if inverse_variable is None and output_sign == -1:
        y = sp.Symbol("y", negative=True)

    z = sp.Dummy("positive_output_coordinate", positive=True)
    local = sp.simplify(
        output_sign / transformed if at_infinity else output_sign * transformed
    )
    candidates = series_reversion(
        local,
        u,
        z,
        terms=terms,
        assumptions=assumptions,
        context=AsymptoticContext(u, point=0, assumptions=assumptions),
    )
    # u is the positive reciprocal distance to the chosen source tail.
    selected = tuple(
        item for item in candidates if ctx.eventual_sign(item.leading_coefficient) == 1
    )
    if not selected:
        raise NotImplementedError("no positive reciprocal inverse branch was certified")
    if branch is not None:
        if branch < 0 or branch >= len(selected):
            raise IndexError("reversion branch index out of range")
        selected = (selected[branch],)

    magnitude = sp.Dummy("inverse_output_magnitude", positive=True)
    output_point = sp.oo if at_infinity else sp.S.Zero
    chart = 1 / magnitude if at_infinity else magnitude
    out = []
    for item in selected:
        tail = sp.series(
            sign / item.truncate().subs(z, chart), magnitude, output_point, terms
        ).removeO()
        mapped = tail.subs(magnitude, output_sign * y)
        formatted = _extract_terms(tail, magnitude)
        # On y<0, principal y**r = exp(i*pi*r)*(-y)**r.
        if output_sign == -1:
            formatted = tuple(
                PuiseuxTerm(
                    term.exponent,
                    sp.simplify(
                        term.coefficient * sp.exp(-sp.I * sp.pi * term.exponent)
                    ),
                )
                for term in formatted
            )
        pterms = formatted[::-1] if at_infinity else formatted
        ram = reduce(_lcm, (int(term.exponent.q) for term in pterms), 1)
        series = PuiseuxSeries(mapped, y, lim, pterms, ram, item.choice)
        out.append(
            ReversionBranch(
                expr,
                variable,
                y,
                point,
                lim,
                pterms[0].exponent,
                pterms[0].coefficient,
                series,
                item.choice,
                item.branch_decisions,
            )
        )
    return out[0] if branch is not None else tuple(out)
