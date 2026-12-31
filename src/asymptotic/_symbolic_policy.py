"""Bounded symbolic operations for internal asymptotic algorithms.

This module centralizes the package's policy for potentially expensive SymPy
operations.  Internal certification and search code should prefer the cheap,
verified routines here and return ``None`` when they cannot decide.  General
SymPy fallbacks are opt-in and guarded by a small expression-complexity budget.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import sympy as sp
from funcprops import normalize_assumptions

from ._polynomial_bounds import bounded_degree, bounded_expansion_width
from ._symbolic_errors import SYMBOLIC_ERRORS
from ._symbolic_primitives import certification_primitive
from .instrumentation import record_symbolic_event


@dataclass(frozen=True)
class SymbolicPolicy:
    """Complexity budgets for optional general SymPy fallbacks."""

    simplify_ops: int = 160
    limit_ops: int = 120
    solve_ops: int = 100
    integrate_ops: int = 80
    assumption_ops: int = 80
    satisfiable_ops: int = 40
    polynomial_degree: int = 4
    expansion_terms: int = 4096


DEFAULT_SYMBOLIC_POLICY = SymbolicPolicy()


def _within(expr: sp.Expr, budget: int) -> bool:
    try:
        return int(sp.count_ops(expr, visual=False)) <= budget
    except SYMBOLIC_ERRORS:
        return False


def bounded_simplify(
    expr: sp.Expr,
    *,
    policy: SymbolicPolicy = DEFAULT_SYMBOLIC_POLICY,
    general: bool = True,
) -> sp.Expr:
    """Simplify *expr* without forcing a large expression through ``simplify``.

    Rational expressions first use ``cancel``.  The general simplifier is used
    only below the configured operation budget.  This is an optimization
    helper, not a zero oracle: callers requiring proof must replay an identity.
    """

    record_symbolic_event("simplify_calls")
    expr = sp.sympify(expr)
    if expr.is_Atom:
        return expr
    if bounded_expansion_width(expr, policy.expansion_terms) > policy.expansion_terms:
        record_symbolic_event("declined_by_budget")
        return expr
    if isinstance(expr, sp.Expr):
        try:
            if expr.is_rational_function(*tuple(expr.free_symbols)):
                expr = sp.cancel(expr)
        except SYMBOLIC_ERRORS:
            pass
    if general and _within(expr, policy.simplify_ops):
        record_symbolic_event("general_simplify_calls")
        try:
            return sp.simplify(expr)
        except (NotImplementedError, TypeError, ValueError, RecursionError):
            pass
    return expr


def bounded_refine(expr, assumptions=sp.S.true, *, policy=DEFAULT_SYMBOLIC_POLICY):
    """Refine explicit assumptions without expanding nested complex projections.

    Construction already applies intrinsic symbol assumptions. With no extra
    assumptions, refinement can launch an unrelated complex expansion and SAT
    search. Large re/im/arg nodes are left intact; later branch certificates
    establish their local behavior.
    """
    expr, assumptions = sp.sympify(expr), sp.sympify(assumptions)
    if assumptions is sp.S.true or not _within(expr, policy.assumption_ops):
        return expr
    protected = {
        node: sp.Dummy("complex_projection")
        for node in expr.atoms(sp.re, sp.im, sp.arg)
        if sp.count_ops(node.args[0]) > 8
    }
    reduced = expr.xreplace(protected)
    try:
        refined = sp.refine(reduced, assumptions)
    except (NotImplementedError, TypeError, ValueError, RecursionError):
        return expr
    return refined.xreplace({value: key for key, value in protected.items()})


def polynomial_initial_term(polynomial, assumptions=sp.S.true):
    """Return the lowest-order nonzero term, or decline if its order can change."""
    nonzero = tuple(
        clause.lhs - clause.rhs
        for clause in sp.And.make_args(assumptions)
        if isinstance(clause, sp.Unequality)
    )
    for (power,), coefficient in reversed(polynomial.terms()):
        zero = coefficient.is_zero
        if zero is None and nonzero and sp.count_ops(coefficient) <= 24:
            # The polynomial expansion may spell a guarded denominator as
            # a power or product of the same nonzero factors.
            factors = sp.Mul.make_args(sp.factor(coefficient))
            if all(
                part.is_zero is False
                or any(
                    base in (fact, -fact)
                    for fact in nonzero
                    for base in (
                        part.base if part.is_Pow and part.exp.is_Integer else part,
                    )
                )
                for part in factors
            ):
                zero = False
        if zero is None and assumptions is not sp.S.true:
            zero = bounded_ask(sp.Q.zero(coefficient), assumptions)
            if zero is None:
                zero = bounded_assumption_entails(sp.Eq(coefficient, 0), assumptions)
        if zero is False:
            return power, coefficient
        if zero is not True:
            return None
    return None


def parameter_rational_limit(
    expr,
    variable,
    point,
    direction,
    assumptions=sp.S.true,
    *,
    policy=DEFAULT_SYMBOLIC_POLICY,
):
    """Handle rational germs whose denominator order depends on fixed parameters.

    Return ``None`` if this guard does not apply, or ``(value, obligation)``
    where an absent value means the specialization or signed pole is unresolved.
    Keep the original denominator until its first surviving term is known.
    """
    if not (expr.free_symbols - {variable} or point.free_symbols):
        return None
    if not _within(expr, policy.limit_ops) or not expr.is_rational_function(variable):
        return None
    if bounded_expansion_width(expr, policy.expansion_terms) > policy.expansion_terms:
        return None
    original_denominator = expr.as_numer_denom()[1]
    if not (original_denominator.free_symbols - {variable} or point.free_symbols):
        return None
    if (
        point not in (sp.oo, -sp.oo)
        and original_denominator.subs(variable, point).is_zero is False
    ):
        return None
    local = sp.Dummy("rational_distance", positive=True)
    if point in (sp.oo, -sp.oo):
        chart = (1 if point is sp.oo else -1) / local
    else:
        chart = point + (local if direction == "+" else -local)
    try:
        num, den = expr.xreplace({variable: chart}).as_numer_denom()
        denominator = sp.Poly(den, local)
        if denominator.is_zero:
            return None, sp.S.false
        (_,), generic = denominator.terms()[-1]
        if not generic.free_symbols or generic.is_zero is False:
            return None
        required = sp.Ne(generic, 0)
        initial = polynomial_initial_term(denominator, assumptions)
        numerator = sp.Poly(num, local)
        if initial is None:
            if (
                numerator.is_zero or numerator.terms()[-1][0][0] > denominator.degree()
            ) and any(
                coefficient.is_zero is False for coefficient in denominator.all_coeffs()
            ):
                return sp.S.Zero, required
            return None, required
        order, coefficient = initial
        for (power,), value in reversed(numerator.terms()):
            if power > order:
                break
            if power == order:
                return sp.cancel(value / coefficient), required
            term = polynomial_initial_term(sp.Poly(value, local), assumptions)
            if term is None:
                zero = bounded_assumption_entails(sp.Eq(value, 0), assumptions)
                if zero is True:
                    continue
                return None, required
            ratio = value / coefficient
            for sign, predicate in ((1, sp.Q.positive), (-1, sp.Q.negative)):
                if bounded_ask(predicate(ratio), assumptions) is True:
                    return sign * sp.oo, required
            return None, required
        return sp.S.Zero, required
    except SYMBOLIC_ERRORS:
        return None


def unresolved_parameter_pole(
    expr,
    variable,
    point,
    direction,
    *,
    assumptions=sp.S.true,
    policy=DEFAULT_SYMBOLIC_POLICY,
):
    """Detect a fixed parameter that can move a nested reciprocal onto a pole."""
    if not (expr.free_symbols - {variable} or point.free_symbols):
        return None
    finite = point not in (sp.oo, -sp.oo)
    for inverse in sorted(expr.atoms(sp.Pow), key=sp.default_sort_key):
        base, exponent = inverse.args
        if (
            finite
            and not base.has(variable)
            and base.free_symbols
            and base.is_zero is None
            and exponent.has(variable)
            and exponent.subs(variable, point).is_zero is True
        ):
            condition = sp.Ne(base, 0)
            if (
                bounded_assumption_entails(condition, assumptions, policy=policy)
                is not True
            ):
                return condition
        if exponent.is_negative is not True or not base.has(variable):
            continue
        guarded = parameter_rational_limit(
            inverse, variable, point, direction, assumptions=assumptions, policy=policy
        )
        if guarded is not None and guarded[0] is None:
            return guarded[1]
        if not finite or base.func not in (sp.acos, sp.sin, sp.cos, sp.sinh, sp.log):
            continue
        argument = base.args[0]
        if bounded_degree(argument, (variable,), 6) is None:
            continue
        center = argument.subs(variable, point)
        if not center.free_symbols:
            continue
        zero_test = center - 1 if base.func in (sp.acos, sp.log) else base.func(center)
        if zero_test.is_zero is None:
            condition = sp.Ne(zero_test, 0)
            if base.func in (sp.acos, sp.log):
                condition = sp.Ne(center, 1)
            if (
                bounded_assumption_entails(condition, assumptions, policy=policy)
                is not True
            ):
                return condition
    return None


def bounded_limit(
    expr: sp.Expr,
    variable: sp.Symbol,
    point: sp.Expr,
    *,
    direction: str = "+",
    policy: SymbolicPolicy = DEFAULT_SYMBOLIC_POLICY,
    allow_general: bool = True,
) -> sp.Expr | None:
    """Return a limit when a cheap exact route or a bounded fallback succeeds.

    The rational fast path is gated by ``is_rational_function``;
    attempting ``cancel``/``Poly`` on arbitrary nested exp-log expressions is
    itself expensive and defeats the purpose of this policy layer.
    """

    if direction not in ("+", "-", "+-"):
        raise ValueError("direction must be '+', '-' or '+-'")
    from .limit_primitives import invalid_fixed_value, real_coordinate_excluded

    expr, point = sp.sympify(expr), sp.sympify(point)
    if real_coordinate_excluded(variable, point) or invalid_fixed_value(expr):
        return None
    if (
        (variable.is_nonnegative is True and point.is_negative is True)
        or (variable.is_nonpositive is True and point.is_positive is True)
        or (
            point == 0
            and (
                (direction == "-" and variable.is_nonnegative is True)
                or (direction == "+" and variable.is_nonpositive is True)
            )
        )
    ):
        return None
    if direction == "+-" and point not in (sp.oo, -sp.oo):
        left = bounded_limit(
            expr,
            variable,
            point,
            direction="-",
            policy=policy,
            allow_general=allow_general,
        )
        if left is None:
            return None
        right = bounded_limit(
            expr,
            variable,
            point,
            direction="+",
            policy=policy,
            allow_general=allow_general,
        )
        return left if left == right and not left.has(sp.AccumBounds) else None

    record_symbolic_event("limit_calls")
    if variable not in expr.free_symbols:
        return expr
    guarded = parameter_rational_limit(expr, variable, point, direction, policy=policy)
    if guarded is not None:
        return guarded[0]

    if expr.has(sp.log):
        from ._series_germ import unresolved_logarithmic_fiber

        if unresolved_logarithmic_fiber(expr, variable, point, sp.S.true, direction):
            return None

    is_rational = False
    try:
        is_rational = bool(expr.is_rational_function(variable))
    except SYMBOLIC_ERRORS:
        is_rational = False

    # Direct substitution is a limit proof only on a class whose continuity
    # is already structural.  Restrict this fast path to rational functions;
    # principal branches such as acos/log/powers can have finite target values
    # while their one-sided complex germs disagree across a cut.
    if is_rational and point not in (sp.oo, -sp.oo):
        try:
            direct = sp.cancel(expr.subs(variable, point))
            if direct not in (sp.nan, sp.zoo, sp.oo, -sp.oo) and not direct.has(
                sp.nan, sp.zoo
            ):
                return direct
        except SYMBOLIC_ERRORS:
            direct = None

    if bounded_expansion_width(expr, policy.expansion_terms) > policy.expansion_terms:
        record_symbolic_event("declined_by_budget")
        return None

    if is_rational:
        try:
            local = sp.Dummy("_h", positive=True)
            if point is sp.oo:
                transformed = sp.cancel(expr.subs(variable, 1 / local))
            elif point is -sp.oo:
                transformed = sp.cancel(expr.subs(variable, -1 / local))
            else:
                sign = -1 if direction == "-" else 1
                transformed = sp.cancel(expr.subs(variable, point + sign * local))
            num, den = sp.fraction(transformed)
            pnum = sp.Poly(num, local)
            pden = sp.Poly(den, local)
            if pden.is_zero:
                return None

            def lowest(poly: sp.Poly) -> tuple[int, sp.Expr] | None:
                terms = sorted(poly.terms(), key=lambda item: item[0][0])
                if not terms:
                    return None
                (power,), coeff = terms[0]
                return int(power), coeff

            nlead = lowest(pnum)
            dlead = lowest(pden)
            if nlead is not None and dlead is not None:
                npow, nc = nlead
                dpow, dc = dlead
                power = npow - dpow
                ratio = sp.cancel(nc / dc)
                if power > 0:
                    return sp.S.Zero
                if power == 0:
                    return ratio
                if ratio.is_positive is True:
                    return sp.oo
                if ratio.is_negative is True:
                    return -sp.oo
        except (sp.PolynomialError, TypeError, ValueError, ZeroDivisionError):
            pass

    # Undefined source/user functions have no theorem available to Gruntz.
    # Returning an invented series or spending the fallback budget cannot
    # supply the missing definition. Registered translations run upstream.
    from sympy.core.function import AppliedUndef

    if allow_general and expr.has(AppliedUndef):
        record_symbolic_event("undefined_limit_skips")
        return None
    if (
        allow_general
        and unresolved_parameter_pole(expr, variable, point, direction, policy=policy)
        is not None
    ):
        return None

    if allow_general and _within(expr, policy.limit_ops):
        from .sympy_limit_contracts import (
            affine_inverse_cosine_power,
            cancel_exponential_waves,
            denest_positive_powers,
            oscillatory_power_envelope,
            principal_cut_chart,
            principal_power_envelope,
            principal_power_nodes,
            represented_numbers,
            restore_inexact,
        )

        original = variable
        expr, point, precision = represented_numbers(expr, point)
        domain = (
            sp.S.true
            if point.is_real is not True or variable.is_extended_real is False
            else variable < point
            if direction == "-"
            else variable > point
        )
        if expr.func is sp.exp and expr.has(sp.log):
            from .log_tail_composition import exponential_over_log_zero

            certificate = exponential_over_log_zero(
                expr, variable, point, domain, sp.true
            )
            if certificate is not None:
                return restore_inexact(certificate[1], precision)
        if expr.has(sp.besselk, sp.harmonic, sp.LambertW, sp.polylog):
            from .special_function_tail_corrections import (
                matched_special_function_correction,
            )

            tail_domain = sp.true if point is sp.oo else domain
            certificate = matched_special_function_correction(
                expr, variable, point, tail_domain, sp.true
            )
            if certificate is not None:
                return restore_inexact(certificate[1], precision)
        if expr.has(sp.frac):
            from .discontinuous_tail_germs import finite_fractional_part_chart

            fractional = finite_fractional_part_chart(expr, variable, point, direction)
            if fractional is not None:
                model, radius = fractional
                value = bounded_limit(model, radius, 0, policy=policy)
                return None if value is None else restore_inexact(value, precision)
        if expr.is_Pow and expr.base.func is sp.acos:
            certificate = affine_inverse_cosine_power(
                expr, variable, point, domain, sp.true
            )
            if certificate is not None:
                return restore_inexact(certificate[1], precision)
        if expr.has(sp.Piecewise):
            from ._piecewise_germ import select_piecewise_germ

            expr = select_piecewise_germ(
                expr, variable, point, sp.true, direction=direction
            )
            if expr is None:
                return None
        if expr.has(sp.Integral):
            from .integral_definition_germs import (
                reduce_finite_elementary_integrals,
                rescaled_integral_certificate,
            )

            reduction = rescaled_integral_certificate(
                expr, variable, point, domain, sp.true
            )
            if reduction is not None:
                return restore_inexact(reduction[1], precision)
            expr = reduce_finite_elementary_integrals(expr, variable)
        expr = cancel_exponential_waves(expr, variable)
        expr = denest_positive_powers(expr, variable, point, domain)
        if principal_power_nodes(expr, variable):
            envelope = principal_power_envelope(expr, variable, point, domain, sp.true)
            if envelope is None:
                return None
            return restore_inexact(envelope[1], precision)
        if expr.is_Pow and expr.exp.has(sp.sin, sp.cos):
            envelope = oscillatory_power_envelope(
                expr, variable, point, domain, sp.true
            )
            if envelope is not None:
                return restore_inexact(envelope[1], precision)
        if point.is_finite is True and expr.has(sp.LambertW):
            from .special_function_tail_corrections import (
                lambert_branch_correction,
                lambert_regular_correction,
            )

            for correction_for in (
                lambert_branch_correction,
                lambert_regular_correction,
            ):
                correction = correction_for(expr, variable, point, domain, sp.true)
                if correction is not None:
                    return restore_inexact(correction[1], precision)
            for atom in expr.atoms(sp.LambertW):
                if not atom.has(variable):
                    continue
                center = atom.args[0].subs(variable, point)
                if center == -1 / sp.E or (
                    center.is_finite is True
                    and center.is_zero is False
                    and expr.as_numer_denom()[1].subs(variable, point).is_zero is True
                ):
                    # The upstream Maclaurin hook cannot expand about a
                    # nonzero center or resolve the quadratic branch seam.
                    return None
        cut_sensitive = any(
            atom.has(variable)
            for atom in expr.atoms(sp.arg, sp.acos, sp.asin, sp.acosh, sp.atanh)
        )
        if not cut_sensitive and point.is_real is True and point.is_finite is True:
            for atom in expr.atoms(sp.atan, sp.asinh):
                center = sp.I * atom.args[0].subs(variable, point)
                if (
                    atom.has(variable)
                    and center.is_real is True
                    and (sp.Abs(center) - 1).is_positive is True
                ):
                    cut_sensitive = True
                    break
        # SymPy's power heuristic recurses with the default right direction.
        # A positive distance coordinate keeps the requested left germ in view.
        left_power = (
            direction == "-"
            and point.is_finite is True
            and any(atom.exp.has(variable) for atom in expr.atoms(sp.Pow))
        )
        if cut_sensitive or left_power:
            chart = principal_cut_chart(expr, variable, point, direction)
            if chart is None:
                return None
            expr, variable = chart
            point, direction = sp.S.Zero, "+"
        if any(
            variable in atom.free_symbols for atom in expr.atoms(sp.Sum, sp.Integral)
        ):
            # Changing endpoints require a limit theorem for the whole sum
            # or integral. Termwise substitution can lose the count or width.
            return None
        record_symbolic_event("general_limit_calls")
        # Gruntz can incorrectly strip re(s)/im(s) from a constant parameter
        # during its real-tail transformations. Abstract these real constants
        # before the fallback and restore their exact expressions afterwards.
        constants = {
            a: sp.Dummy("real_limit_parameter", real=True)
            for a in expr.atoms(sp.re, sp.im)
            if a.free_symbols and not a.has(variable)
        }
        inverse = {v: k for k, v in constants.items()}
        try:
            value = sp.limit(expr.xreplace(constants), variable, point, dir=direction)
            value = value.xreplace(inverse)
        except (
            NotImplementedError,
            TypeError,
            ValueError,
            RecursionError,
            sp.PolynomialError,
        ):
            return None
        except AttributeError as error:
            # SymPy's generic hypergeometric Taylor fallback can call a
            # nonexistent _eval_nseries hook on the internal TupleArg.
            if error.name == "_eval_nseries" and type(error.obj).__name__ == "TupleArg":
                return None
            raise
        if value.has(sp.Limit, sp.nan) or {variable, original} & value.free_symbols:
            return None
        return restore_inexact(value, precision)
    if allow_general:
        record_symbolic_event("declined_by_budget")
    return None


def real_rational_poles(
    expr,
    variable,
    lower,
    upper,
    *,
    assumptions=sp.S.true,
    policy=DEFAULT_SYMBOLIC_POLICY,
):
    """Decide presence of a nonremovable finite pole on a real interval.

    Return None if real root isolation or location is inconclusive. Nonrational
    integrands and explicitly complex paths are outside this rational check.
    """
    expr, lower, upper = map(sp.sympify, (expr, lower, upper))
    if (
        not expr.is_rational_function(variable)
        or lower.is_extended_real is False
        or upper.is_extended_real is False
        or expr.is_polynomial(variable)
    ):
        return False
    if any(
        bound.is_extended_real is not True
        and bounded_ask(sp.Q.extended_real(bound), assumptions) is not True
        for bound in (lower, upper)
    ):
        return None

    def proved(relation):
        return relation is sp.S.true or (
            assumptions is not sp.S.true
            and bounded_assumption_entails(relation, assumptions, policy=policy) is True
        )

    floats = expr.atoms(sp.Float) | lower.atoms(sp.Float) | upper.atoms(sp.Float)
    exact_values = {value: sp.Rational(value) for value in floats}
    expr, lower, upper = (
        value.xreplace(exact_values) for value in (expr, lower, upper)
    )
    if bounded_expansion_width(expr, policy.expansion_terms) > policy.expansion_terms:
        return None
    try:
        if any(
            bounded_degree(part, (variable,), 32) is None
            for part in expr.as_numer_denom()
        ):
            return None
        denominator = sp.cancel(expr).as_numer_denom()[1]
        polynomial = sp.Poly(denominator, variable)
        if polynomial.is_zero:
            return None
        if polynomial.degree() == 0:
            return False
        left, right = sp.Min(lower, upper), sp.Max(lower, upper)
        if (polynomial.domain.is_ZZ or polynomial.domain.is_QQ) and all(
            bound.is_Rational or bound in (sp.oo, -sp.oo) for bound in (left, right)
        ):
            return polynomial.count_roots(left, right) != 0
        coefficient, factors = polynomial.factor_list()
        if coefficient.is_zero is not False and not proved(sp.Ne(coefficient, 0)):
            return None
        undecided = False
        for factor, _ in factors:
            if factor.degree() > policy.polynomial_degree or (
                factor.LC().is_zero is not False and not proved(sp.Ne(factor.LC(), 0))
            ):
                undecided = True
                continue
            roots = sp.roots(factor)
            undecided |= sum(roots.values()) != factor.degree()
            for root in roots:
                if root.is_real is False:
                    continue
                if root.is_extended_real is not True:
                    undecided = True
                    continue
                if proved(root < left) or proved(root > right):
                    continue
                if proved(left <= root) and proved(root <= right):
                    return True
                undecided = True
        return None if undecided else False
    except SYMBOLIC_ERRORS:
        return None


def bounded_definite_integral(
    expr: sp.Expr,
    variable: sp.Symbol,
    lower: sp.Expr,
    upper: sp.Expr,
    *,
    assumptions: sp.Basic = sp.S.true,
    policy: SymbolicPolicy = DEFAULT_SYMBOLIC_POLICY,
) -> sp.Expr | None:
    """Evaluate a small exact definite integral within the symbolic budget.

    This helper is intended for finite-dimensional projection and
    certification steps such as periodic solvability conditions.  It declines
    expressions above the configured integration budget instead of invoking a
    general integrator unconditionally.
    """
    expr = sp.sympify(expr)
    if not _within(expr, policy.integrate_ops):
        record_symbolic_event("declined_by_budget")
        return None
    lower, upper = sp.sympify(lower), sp.sympify(upper)
    if assumptions is not sp.true:
        from ._series_germ import specialize_germ_parameters

        packed, _, assumptions = specialize_germ_parameters(
            sp.Tuple(expr, lower, upper), variable, sp.S.Zero, assumptions
        )
        expr, lower, upper = packed
        if assumptions is sp.false or packed.has(sp.nan, sp.zoo):
            return None
    if lower == upper:
        return sp.S.Zero
    if (
        real_rational_poles(
            expr, variable, lower, upper, assumptions=assumptions, policy=policy
        )
        is not False
    ):
        return None
    record_symbolic_event("integrate_calls")
    try:
        value = sp.integrate(expr, (variable, lower, upper))
    except (NotImplementedError, TypeError, ValueError, RecursionError):
        return None
    if value.has(sp.Integral, sp.nan, sp.zoo, sp.oo, -sp.oo):
        return None
    return bounded_simplify(value, policy=policy)


def bounded_assumption_sign(
    expr: sp.Expr,
    *,
    policy: SymbolicPolicy = DEFAULT_SYMBOLIC_POLICY,
) -> int | None:
    """Return a sign from SymPy assumptions only for a small expression.

    This helper does not try to prove a sign by limits or root
    isolation.  Those belong to the caller's asymptotic logic.
    """

    record_symbolic_event("assumption_sign_calls")
    expr = sp.sympify(expr)
    if not (expr.is_Atom or _within(expr, policy.assumption_ops)):
        return None
    try:
        if expr.is_positive is True:
            return 1
        if expr.is_negative is True:
            return -1
        if expr.is_zero is True:
            return 0
    except (TypeError, ValueError, RecursionError):
        return None
    return None


def bounded_assumption_entails(
    condition: sp.Expr,
    assumptions: sp.Expr = sp.S.true,
    *,
    policy: SymbolicPolicy = DEFAULT_SYMBOLIC_POLICY,
) -> bool | None:
    """Use SymPy's assumptions/SAT engines only inside explicit budgets.

    Structural Boolean implication should be handled by the caller first.
    This routine is the bounded expensive fallback.
    """

    record_symbolic_event("assumption_entails_calls")
    condition = sp.sympify(condition)
    assumptions = normalize_assumptions(assumptions)
    total_ops = int(sp.count_ops(condition, visual=False)) + int(
        sp.count_ops(assumptions, visual=False)
    )
    if total_ops > policy.assumption_ops:
        record_symbolic_event("declined_by_budget")
        return None
    condition = bounded_simplify(condition, policy=policy)
    assumptions = bounded_simplify(assumptions, policy=policy)
    record_symbolic_event("ask_calls")
    try:
        asked = sp.ask(sp.Q.is_true(condition), assumptions)
    except (TypeError, ValueError, IndexError, NotImplementedError, RecursionError):
        asked = None
    if asked is not None:
        return bool(asked)

    if total_ops <= policy.satisfiable_ops:
        record_symbolic_event("satisfiable_calls", 2)
        try:
            counterexample = sp.satisfiable(sp.And(assumptions, sp.Not(condition)))
            if counterexample is False:
                return True
            witness = sp.satisfiable(sp.And(assumptions, condition))
            if witness is False:
                return False
        except (TypeError, ValueError, IndexError, NotImplementedError, RecursionError):
            pass

    implication = bounded_simplify(sp.Implies(assumptions, condition), policy=policy)
    if implication is sp.S.true:
        return True
    if implication is sp.S.false:
        return False
    return None


def _equation_expression(equation):
    equation = sp.sympify(equation)
    if equation is sp.S.true:
        return sp.S.Zero
    if equation is sp.S.false:
        return sp.S.One
    if isinstance(equation, sp.Equality):
        return equation.lhs - equation.rhs
    return equation


def bounded_polynomial_roots(
    equation: sp.Expr,
    variable: sp.Symbol,
    *,
    policy: SymbolicPolicy = DEFAULT_SYMBOLIC_POLICY,
) -> tuple[sp.Expr, ...] | None:
    """Solve a univariate polynomial exactly up to the configured degree.

    Multiplicities are collapsed because all current asymptotic
    callers use candidate roots rather than a factored polynomial basis.
    ``None`` means unresolved, including an identically zero equation whose
    solution set cannot be represented by a finite tuple; ``()`` means no roots.
    """

    expr = _equation_expression(equation)
    if (
        not _within(expr, 4 * policy.solve_ops)
        or bounded_expansion_width(expr, policy.expansion_terms)
        > policy.expansion_terms
    ):
        return None
    try:
        poly = sp.Poly(expr, variable)
    except sp.PolynomialError:
        return None
    if poly.is_zero:
        return None
    degree = poly.degree()
    if degree < 1:
        return ()
    if degree > policy.polynomial_degree:
        return None
    if degree == 1:
        a, b = poly.all_coeffs()
        if a == 0:
            return None
        return (sp.cancel(-b / a),)
    if not _within(poly.as_expr(), policy.solve_ops):
        return None
    try:
        roots = sp.roots(poly.as_expr(), variable)
    except (NotImplementedError, TypeError, ValueError, RecursionError):
        return None
    if sum(int(m) for m in roots.values()) != degree:
        return None
    return tuple(roots)


def bounded_solve_one(
    equation: sp.Expr,
    variable: sp.Symbol,
    *,
    policy: SymbolicPolicy = DEFAULT_SYMBOLIC_POLICY,
    allow_general: bool = False,
) -> tuple[sp.Expr, ...] | None:
    """Bounded solver for one unknown, preferring exact polynomial methods."""

    record_symbolic_event("solve_one_calls")
    roots = bounded_polynomial_roots(equation, variable, policy=policy)
    if roots is not None:
        return roots
    expr = _equation_expression(equation)
    if expr == 0:
        return None
    if (
        allow_general
        and _within(expr, policy.solve_ops)
        and bounded_expansion_width(expr, policy.expansion_terms)
        <= policy.expansion_terms
    ):
        record_symbolic_event("general_solve_calls")
        try:
            return tuple(sp.solve(equation, variable))
        except (NotImplementedError, TypeError, ValueError, RecursionError):
            return None
    if allow_general:
        record_symbolic_event("declined_by_budget")
    return None


def bounded_solve_system(
    equations: Sequence[sp.Expr],
    variables: Sequence[sp.Symbol],
    *,
    policy: SymbolicPolicy = DEFAULT_SYMBOLIC_POLICY,
    allow_general: bool = False,
) -> tuple[dict[sp.Symbol, sp.Expr], ...] | None:
    """Solve a small polynomial/linear system with bounded general fallback."""

    record_symbolic_event("solve_system_calls")
    equations = tuple(_equation_expression(eq) for eq in equations)
    variables = tuple(variables)
    if any(
        bounded_expansion_width(eq, policy.expansion_terms) > policy.expansion_terms
        for eq in equations
    ):
        record_symbolic_event("declined_by_budget")
        return None
    try:
        polys = [sp.Poly(eq, *variables) for eq in equations]
        if all(poly.total_degree() <= 1 for poly in polys):
            solution_set = sp.linsolve(equations, variables)
            if solution_set is sp.EmptySet:
                return ()
            out = []
            for row in solution_set:
                if any(value.free_symbols & set(variables) for value in row):
                    return None
                out.append(dict(zip(variables, row)))
            return tuple(out)
    except (sp.PolynomialError, ValueError, TypeError):
        pass

    total_ops = sum(int(sp.count_ops(eq, visual=False)) for eq in equations)
    if allow_general and total_ops <= policy.solve_ops:
        record_symbolic_event("general_solve_calls")
        try:
            solved = sp.solve(equations, variables, dict=True)
        except (NotImplementedError, TypeError, ValueError, RecursionError):
            return None
        return tuple(dict(sol) for sol in solved)
    if allow_general:
        record_symbolic_event("declined_by_budget")
    return None


def bounded_primitive(
    expr: sp.Expr,
    variable: sp.Symbol,
    *,
    policy: SymbolicPolicy = DEFAULT_SYMBOLIC_POLICY,
    allow_general: bool = False,
    risch: bool = False,
) -> sp.Expr | None:
    """Find a verified primitive with an explicit policy for general integration."""

    record_symbolic_event("primitive_calls")
    expr = sp.sympify(expr)
    primitive = certification_primitive(expr, variable)
    if primitive is not None:
        return primitive
    if not allow_general or not _within(expr, policy.integrate_ops):
        if allow_general:
            record_symbolic_event("declined_by_budget")
        return None
    record_symbolic_event("general_integrate_calls")
    try:
        candidate = (
            sp.integrate(expr, variable, risch=risch)
            if risch
            else sp.integrate(expr, variable)
        )
    except (NotImplementedError, TypeError, ValueError, RecursionError):
        return None
    if candidate.has(sp.Integral):
        return None
    defect = bounded_simplify(sp.diff(candidate, variable) - expr, policy=policy)
    return candidate if defect == 0 else None


def bounded_rsolve(
    recurrence: sp.Expr | sp.Equality,
    sequence: sp.Expr,
    *,
    initial_conditions: dict | None = None,
    policy: SymbolicPolicy = DEFAULT_SYMBOLIC_POLICY,
    allow_general: bool = False,
) -> sp.Expr | None:
    """Run SymPy's general recurrence solver only inside the symbolic budget."""

    record_symbolic_event("rsolve_calls")
    expr = (
        recurrence.lhs - recurrence.rhs
        if isinstance(recurrence, sp.Equality)
        else sp.sympify(recurrence)
    )
    if not allow_general or not _within(expr, policy.solve_ops):
        if allow_general:
            record_symbolic_event("declined_by_budget")
        return None
    record_symbolic_event("general_rsolve_calls")
    try:
        return sp.rsolve(recurrence, sequence, init=initial_conditions)
    except (
        NotImplementedError,
        TypeError,
        ValueError,
        RecursionError,
        sp.PolynomialError,
    ):
        return None


def bounded_ask(
    predicate: sp.Expr,
    assumptions: sp.Expr = sp.S.true,
    *,
    policy: SymbolicPolicy = DEFAULT_SYMBOLIC_POLICY,
) -> bool | None:
    """Evaluate one SymPy assumption predicate inside the configured budget."""

    predicate = sp.sympify(predicate)
    assumptions = normalize_assumptions(assumptions)
    total_ops = int(sp.count_ops(predicate, visual=False)) + int(
        sp.count_ops(assumptions, visual=False)
    )
    if total_ops > policy.assumption_ops:
        record_symbolic_event("declined_by_budget")
        return None
    record_symbolic_event("ask_calls")
    try:
        answer = sp.ask(predicate, assumptions)
    except (TypeError, ValueError, IndexError, NotImplementedError, RecursionError):
        return None
    return bool(answer) if answer in (True, False) else None
