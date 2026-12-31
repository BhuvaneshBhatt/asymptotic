"""High-level asymptotic solving for scalar recurrences."""

from __future__ import annotations

from dataclasses import dataclass

import sympy as sp
from funcprops import normalize_assumptions

from ._series_germ import specialize_germ_parameters
from ._symbolic_policy import bounded_assumption_entails, bounded_rsolve
from .discrete_scale import (
    DiscreteAsymptoticBranch,
    birkhoff_trjitzinsky_branches,
    inhomogeneous_particular_solution,
    linear_recurrence_data,
)
from .transseries import TransseriesExpansion, transseries_from_expression


@dataclass(frozen=True)
class RSolveResult:
    """Result of asymptotically solving a scalar recurrence.

    Exact recurrence solving is preferred when available. Otherwise polynomial-
    coefficient linear recurrences can be analyzed by discrete Newton polygons
    and factorial-scale Birkhoff–Trjitzinsky lifting.
    """

    expression: sp.Expr
    sequence: sp.Expr
    index: sp.Symbol
    point: sp.Expr
    status: str
    method: str
    series: TransseriesExpansion | None = None
    limitation: str | None = None
    branches: tuple[DiscreteAsymptoticBranch, ...] = ()
    particular_expression: sp.Expr | None = None
    particular_residual: sp.Expr | None = None
    exact_solution: sp.Expr | None = None
    conditions: tuple[sp.Basic, ...] = ()

    def residual(self, recurrence: sp.Expr | sp.Equality) -> sp.Expr:
        """Return the recurrence residual of the reported finite expression."""

        recurrence = sp.sympify(recurrence)
        if isinstance(recurrence, sp.Equality):
            recurrence = recurrence.lhs - recurrence.rhs
        function = self.sequence.func

        def replace_shift(node: sp.Basic) -> sp.Basic:
            if getattr(node, "func", None) == function and len(node.args) == 1:
                return self.expression.subs(self.index, node.args[0])
            return node

        substituted = recurrence.replace(
            lambda node: (
                getattr(node, "func", None) == function and len(node.args) == 1
            ),
            replace_shift,
        )
        return sp.expand(substituted)


def _recurrence_replays(
    expression, recurrence, sequence, index, initial_conditions, assumptions
):
    """Validate the original equation and every supplied initial value."""
    substitutions = {
        term: expression.subs(index, term.args[0])
        for term in recurrence.atoms(sp.Function)
        if term.func == sequence.func
    }

    def zero(defect):
        defect = sp.refine(defect, assumptions)
        return defect == 0 or sp.simplify(sp.expand_func(defect)) == 0

    if not zero(recurrence.xreplace(substitutions)):
        return False
    for key, value in (initial_conditions or {}).items():
        if isinstance(key, sp.Basic) and getattr(key, "func", None) == sequence.func:
            key = key.args[0]
        if not zero(expression.subs(index, key) - sp.sympify(value)):
            return False
    return True


def _stable_recurrence_order(recurrence, sequence, index, assumptions):
    shifts = [
        term
        for term in recurrence.atoms(sp.Function)
        if term.func == sequence.func and (term.args[0] - index).is_Integer
    ]
    if not shifts:
        return True
    top = max(shifts, key=lambda term: int(term.args[0] - index))
    coefficient = sp.expand(recurrence).coeff(top)
    if not coefficient.free_symbols - {index}:
        return True
    try:
        coefficients = sp.Poly(coefficient, index).coeffs()
    except sp.PolynomialError:
        return False
    return any(
        c.is_zero is False
        or bounded_assumption_entails(sp.Ne(c, 0), assumptions) is True
        for c in coefficients
    )


def rsolve(
    recurrence: sp.Expr | sp.Equality,
    sequence: sp.Expr,
    index: sp.Symbol,
    *,
    point: sp.Expr = sp.oo,
    terms: int = 6,
    initial_conditions: dict | None = None,
    method: str = "auto",
    assumptions: sp.Expr = sp.S.true,
) -> RSolveResult:
    """Solve a scalar recurrence and expand the resulting solution asymptotically.

    ``auto`` prefers an exact recurrence solution and otherwise applies native
    discrete Newton analysis. Simple roots use ordinary Birkhoff–Trjitzinsky
    lifting, repeated constant-coefficient roots use exact polynomial Jordan
    chains, and supported repeated variable-coefficient roots use secondary
    Newton phases with ramified inverse-power lattices.
    """

    assumptions = normalize_assumptions(assumptions)
    if not isinstance(index, sp.Symbol):
        raise TypeError("index must be a Symbol")
    if terms < 1:
        raise ValueError("terms must be positive")
    recurrence = sp.sympify(recurrence)
    if isinstance(recurrence, sp.Equality):
        recurrence = sp.expand(recurrence.lhs - recurrence.rhs)
    sequence = sp.sympify(sequence)
    point = sp.sympify(point)
    conditions = () if assumptions is sp.S.true else (assumptions,)
    if initial_conditions:
        data = sp.Tuple(
            *(sp.Tuple(key, value) for key, value in initial_conditions.items())
        )
        combined, point, assumptions = specialize_germ_parameters(
            sp.Tuple(recurrence, data), index, point, assumptions
        )
        recurrence, data = combined
        initial_conditions = dict(data)
    else:
        recurrence, point, assumptions = specialize_germ_parameters(
            recurrence, index, point, assumptions
        )
    if assumptions is sp.S.false or not _stable_recurrence_order(
        recurrence, sequence, index, assumptions
    ):
        raise NotImplementedError("recurrence order is unresolved on a parameter fiber")

    if method not in {"auto", "exact", "native"}:
        raise ValueError("method must be one of: auto, exact, native")

    if point is not sp.oo and method == "native":
        raise NotImplementedError(
            "native discrete asymptotic lifting is defined at +oo"
        )

    # Exact first-order antidifferences are common in partial-sum recurrences.
    # Recognize the harmonic increment before invoking the general recurrence
    # solver or the logarithmic Birkhoff ansatz.
    if (
        method in {"auto", "exact"}
        and sequence.func.is_Function
        and sequence.args == (index,)
    ):
        forward = sequence.func(index + 1)
        backward = sequence.func(index)
        harmonic_residual = sp.expand(
            recurrence - (forward - backward - 1 / (index + 1))
        )
        if harmonic_residual == 0:
            constant = sp.Dummy("C0")
            if initial_conditions:
                location, value = next(iter(initial_conditions.items()))
                if getattr(location, "func", None) == sequence.func:
                    location = location.args[0]
                constant = sp.sympify(value) - sp.harmonic(location)
            exact = sp.harmonic(index) + constant
        else:
            exact = None
    else:
        exact = None
    if exact is None and method in {"auto", "exact"}:
        exact = bounded_rsolve(
            recurrence,
            sequence,
            initial_conditions=initial_conditions,
            allow_general=True,
        )
    if exact is not None and not _recurrence_replays(
        exact, recurrence, sequence, index, initial_conditions, assumptions
    ):
        exact = None
    if method == "exact" and exact is None:
        raise NotImplementedError(
            "exact recurrence solving did not produce a solution satisfying the recurrence and initial values"
        )

    if exact is None and method in {"auto", "native"}:
        if initial_conditions:
            raise NotImplementedError(
                "native asymptotic branches do not determine connection constants from initial data"
            )
        try:
            data = linear_recurrence_data(recurrence, sequence, index)
            branches = birkhoff_trjitzinsky_branches(data, terms=terms)
            particular_data = inhomogeneous_particular_solution(data, terms=terms)
            if data.forcing != 0 and particular_data is None:
                raise NotImplementedError(
                    "the inhomogeneous forcing has no verified particular solution"
                )
        except (ValueError, NotImplementedError, sp.PolynomialError) as exc:
            if method == "native":
                raise NotImplementedError(
                    "native discrete asymptotic lifting did not resolve the recurrence"
                ) from exc
            branches = ()
            particular_data = None
        if branches or particular_data is not None:
            constants = sp.symbols(f"C1:{len(branches) + 1}")
            homogeneous = sum(c * b.expression for c, b in zip(constants, branches))
            particular = sp.S.Zero if particular_data is None else particular_data[0]
            particular_residual = (
                None if particular_data is None else particular_data[1]
            )
            expression = sp.expand(homogeneous + particular)
            return RSolveResult(
                expression=expression,
                sequence=sequence,
                index=index,
                point=sp.sympify(point),
                status="FORMAL",
                method="discrete-newton-birkhoff-trjitzinsky",
                series=None,
                limitation=(
                    None
                    if len(branches) == data.order
                    else "the native Newton hierarchy did not resolve a complete fundamental set"
                ),
                branches=branches,
                particular_expression=None if particular_data is None else particular,
                particular_residual=particular_residual,
                conditions=conditions,
            )

    if exact is None:
        raise NotImplementedError(
            "recurrence was not resolved by exact or native discrete asymptotic solving"
        )
    exact = sp.sympify(exact)

    harmonic = sp.harmonic(index)
    offset = exact - harmonic
    if point is sp.oo and not offset.has(index):
        # Euler--Maclaurin expansion of H_n. SymPy does not currently provide
        # an infinity series for harmonic(n), so avoid falling through to the
        # generic series engine.
        expression = offset + sp.log(index) + sp.EulerGamma + sp.Rational(1, 2) / index
        if terms >= 3:
            expression -= sp.Rational(1, 12) / index**2
        if terms >= 5:
            expression += sp.Rational(1, 120) / index**4
        return RSolveResult(
            expression=expression,
            sequence=sequence,
            index=index,
            point=sp.oo,
            status="FORMAL",
            method="exact-rsolve-then-asymptotic",
            series=None,
            limitation=None,
            branches=(),
            exact_solution=exact,
            conditions=conditions,
        )

    try:
        series = transseries_from_expression(exact, index, point=point, complete=True)
        expression = series.truncate(terms)
        status = "FORMAL" if index in exact.free_symbols else "EXACT"
    except (TypeError, ValueError, NotImplementedError):
        try:
            expression = sp.series(exact, index, point, terms).removeO()
        except (TypeError, ValueError, NotImplementedError):
            expression = exact
        series = None
        status = "FORMAL" if index in exact.free_symbols else "EXACT"

    return RSolveResult(
        expression=sp.sympify(expression),
        sequence=sequence,
        index=index,
        point=sp.sympify(point),
        status=status,
        method="exact-rsolve-then-asymptotic",
        series=series,
        limitation=None,
        branches=(),
        exact_solution=exact,
        conditions=conditions,
    )
