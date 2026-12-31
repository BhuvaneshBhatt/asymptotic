"""Asymptotic expectation and probability by structural statistical reduction.

Single-observation probabilities are reduced on the original support before
exact evaluation or asymptotic analysis. Expectation can also use SymPy's
statistics reductions. Moving domains and Laplace routes operate on the
resulting density or PMF.

Laplace results are marked formal unless an exact reduction was
used.  Local saddle calculations alone do not prove global dominance or a
uniform tail bound, so the package does not manufacture a certified remainder.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import combinations, islice
from typing import Literal

import sympy as sp
from funcprops import normalize_assumptions
from sympy.core.evalf import prec_to_dps
from sympy.core.relational import Relational
from sympy.stats import E, P, density
from sympy.stats.crv import ContinuousDistribution, SingleContinuousPSpace
from sympy.stats.crv_types import ExponentialDistribution, NormalDistribution
from sympy.stats.drv import DiscreteDistribution, SingleDiscretePSpace
from sympy.stats.frv import SingleFiniteDistribution, SingleFinitePSpace
from sympy.stats.joint_rv import JointDistribution, JointPSpace, JointRandomSymbol
from sympy.stats.rv import RandomSymbol

from ._power_simplify import analytic_powsimp, power_expand_exact
from ._statistical_limit import StatisticalLimit
from ._statistical_remainders import (
    divide_expansions,
    expansion_candidate,
    ratio_error_bound,
    statistical_truncation,
    sum_error,
)
from ._statistical_windows import poisson_window, shrinking_window
from ._symbolic_errors import SYMBOLIC_ERRORS
from ._symbolic_policy import (
    bounded_ask,
    bounded_assumption_entails,
    bounded_assumption_sign,
    bounded_limit,
    bounded_solve_one,
    real_rational_poles,
)
from .context import AsymptoticContext
from .instrumentation import record_symbolic_event
from .remainder import FiniteErrorBound, Remainder, Truncation
from .sums import DISCRETE_STAT_METHODS, SUM_METHODS
from .theorem_registry import CertificationStrength, Theorem, TheoremRegistry
from .transseries import TransseriesExpansion, transseries_from_expression

StatisticalStatus = Literal["EXACT", "CERTIFIED", "FORMAL", "UNKNOWN"]

_CONTINUOUS_STAT_METHODS = frozenset({"auto", "exact", "density", "laplace"})
_STATISTICAL_METHODS = _CONTINUOUS_STAT_METHODS | DISCRETE_STAT_METHODS


def _apply_random_bindings(
    expression: sp.Expr,
    bindings: dict[object, object] | None,
) -> sp.Expr:
    """Replace ordinary symbols by random symbols or raw SymPy distributions."""

    expression = sp.sympify(expression)
    if bindings is None:
        return expression
    if not isinstance(bindings, dict):
        raise TypeError("bindings must be a dict mapping Symbols to RandomSymbols")
    replacements: dict[sp.Expr, sp.Expr] = {}
    for symbol, prob_spec in bindings.items():
        if isinstance(symbol, (tuple, list, sp.Tuple)):
            symbols = tuple(symbol)
            if not symbols or not all(isinstance(item, sp.Symbol) for item in symbols):
                raise TypeError(
                    "multivariate binding keys must contain only SymPy Symbols"
                )
            if len(set(symbols)) != len(symbols) or any(
                item in replacements for item in symbols
            ):
                raise ValueError("each symbol may be bound only once")
            if isinstance(prob_spec, JointRandomSymbol):
                joint = prob_spec
            elif isinstance(prob_spec, JointDistribution):
                joint = JointPSpace(sp.Dummy("_joint_binding"), prob_spec).value
            else:
                raise TypeError(
                    "a multivariate binding must map a symbol tuple to a JointRandomSymbol "
                    "or JointDistribution"
                )
            support = getattr(joint.pspace.distribution, "set", None)
            if isinstance(support, sp.ProductSet) and len(support.args) != len(symbols):
                raise ValueError(
                    "multivariate binding dimension does not match the number of symbols"
                )
            # Indexed access is the stable public representation of joint RV
            # components.  Dimension mismatches are detected when components
            # are materialized by the distribution/pspace.
            replacements.update(
                {item: joint[index] for index, item in enumerate(symbols)}
            )
            continue
        if not isinstance(symbol, sp.Symbol):
            raise TypeError("bindings must use SymPy Symbols or symbol tuples as keys")
        if symbol in replacements:
            raise ValueError("each symbol may be bound only once")
        if isinstance(prob_spec, RandomSymbol):
            replacements[symbol] = prob_spec
            continue
        if isinstance(prob_spec, ContinuousDistribution):
            replacements[symbol] = SingleContinuousPSpace(symbol, prob_spec).value
            continue
        if isinstance(prob_spec, DiscreteDistribution):
            replacements[symbol] = SingleDiscretePSpace(symbol, prob_spec).value
            continue
        if isinstance(prob_spec, SingleFiniteDistribution):
            replacements[symbol] = SingleFinitePSpace(symbol, prob_spec).value
            continue
        raise TypeError(
            "bindings must map SymPy Symbols to RandomSymbols or SymPy distributions"
        )
    return expression.xreplace(replacements)


@dataclass(frozen=True)
class LaplaceRemainderCertificate:
    """Replayable evidence for a globally valid real Laplace expansion.

    Certification is narrow: the phase must be a real polynomial
    on a real interval, all relevant critical points must be exactly enumerable,
    every dominant interior point must be an even-order strict minimum, and
    infinite tails must be coercive.  Within that class the standard real
    Laplace theorem gives a complete local expansion with a remainder of the
    scale recorded in ``remainder``.
    """

    certified: bool
    phase: sp.Expr
    variable: sp.Symbol
    domain: sp.Interval
    stationary_points: tuple[sp.Expr, ...]
    dominant_points: tuple[sp.Expr, ...]
    local_orders: tuple[int, ...]
    minimum_value: sp.Expr | None
    coercive_tails: bool
    remainder: Remainder | None
    reason: str

    def replay(self) -> bool | None:
        """Replay the structural conditions recorded by the Laplace theorem."""
        if not self.certified:
            return None
        try:
            sp.Poly(self.phase, self.variable)
        except sp.PolynomialError:
            return False
        if self.remainder is None or not self.remainder.is_certified:
            return False
        for point in self.stationary_points:
            if (
                sp.simplify(
                    sp.diff(self.phase, self.variable).subs(self.variable, point)
                )
                != 0
            ):
                return False
            if self.domain.contains(point) is sp.S.false:
                return False
        if len(self.local_orders) != len(self.dominant_points):
            return False
        for point, order in zip(self.dominant_points, self.local_orders):
            if order < 1:
                return False
            if order > 1:
                for derivative_order in range(1, order):
                    value = sp.simplify(
                        sp.diff(self.phase, self.variable, derivative_order).subs(
                            self.variable, point
                        )
                    )
                    if value != 0:
                        return False
                lead = sp.simplify(
                    sp.diff(self.phase, self.variable, order).subs(self.variable, point)
                )
                if order % 2 == 0 and bounded_assumption_sign(lead) != 1:
                    return False
        return self.coercive_tails


@dataclass(frozen=True)
class StatisticalResult:
    """Result of an asymptotic probability or expectation computation.

    ``expression`` is the finite asymptotic expression returned by the chosen
    route.  ``series`` is present when that expression belongs to the package's
    finite transseries algebra.  ``reduction`` records the exact density/PMF
    problem, while ``transformation`` records a moving-domain substitution.
    """

    expression: sp.Expr
    parameter: sp.Symbol
    point: sp.Expr
    method: str
    status: StatisticalStatus
    series: TransseriesExpansion | None = None
    reduction: sp.Expr | None = None
    integration_variable: sp.Symbol | None = None
    domain: sp.Set | None = None
    transformation: tuple[sp.Symbol, sp.Expr] | None = None
    conditions: tuple[sp.Expr, ...] = ()
    remainder: Remainder | None = None
    certificate: object | None = None
    normalization: object | None = None
    sources: tuple[StatisticalResult, ...] = ()
    direction: str | None = None
    error_bound: FiniteErrorBound | None = None
    _chart: StatisticalLimit | None = field(default=None, repr=False, compare=False)
    _chart_series: TransseriesExpansion | None = field(
        default=None, repr=False, compare=False
    )

    def __post_init__(self):
        if sp.S.true in self.conditions:
            object.__setattr__(
                self,
                "conditions",
                tuple(
                    condition
                    for condition in self.conditions
                    if condition is not sp.S.true
                ),
            )
        if self.remainder is None and self.status == "EXACT":
            object.__setattr__(
                self, "remainder", Remainder.exact_zero(self.parameter, self.point)
            )

    @property
    def certified(self) -> bool:
        return self.status in ("EXACT", "CERTIFIED")

    def truncation(self, terms: int | None = None) -> Truncation:
        """Return a prefix together with the error for that specific prefix."""
        if self._chart is not None and self._chart_series is not None:
            truncation = self._chart.restore_truncation(
                self._chart_series.truncation(terms)
            )
        elif self.series is not None:
            truncation = self.series.truncation(terms)
        else:
            truncation = None
        if truncation is not None:
            bound = self.error_bound
            if bound is not None:
                bound = bound.include_defect(self.expression - truncation.prefix)
            return replace(
                truncation,
                error_bound=bound,
                conditions=self.conditions,
                direction=self.direction,
            )
        return statistical_truncation(self, terms)

    def truncate(self, terms: int | None = None) -> sp.Expr:
        """Return the selected prefix. Use truncation to retain its error."""
        return self.truncation(terms).prefix


def _prepare_statistical_query(
    expression: sp.Expr,
    *,
    bindings: dict[object, object] | None,
    random_symbol: RandomSymbol | None,
    method: str,
    label: str,
) -> sp.Expr:
    """Normalize bindings and validate common query options."""

    expression = _apply_random_bindings(expression, bindings)
    if random_symbol is not None and not isinstance(random_symbol, RandomSymbol):
        raise TypeError("random_symbol must be a SymPy RandomSymbol")
    if method not in _STATISTICAL_METHODS:
        raise ValueError(f"unknown {label} method {method!r}")
    return expression


def _probability_space_kind(rv: RandomSymbol) -> str:
    """Return the structural route kind for a one-dimensional probability space."""

    if isinstance(rv.pspace, SingleContinuousPSpace):
        return "continuous"
    if isinstance(rv.pspace, (SingleDiscretePSpace, SingleFinitePSpace)):
        return "discrete"
    raise NotImplementedError(
        "only single continuous, discrete, or finite probability spaces are supported"
    )


def _validate_route_method(method: str, kind: str) -> None:
    """Reject statistical methods that are incompatible with the probability space."""

    if kind == "continuous" and method in DISCRETE_STAT_METHODS - {
        "auto",
        "exact",
        "series",
    }:
        raise TypeError(f"{method} method requires a discrete random variable")
    if kind == "discrete" and method in {"density", "laplace"}:
        raise TypeError(f"{method} method requires a continuous random variable")


def _random_symbols(expr: sp.Expr) -> tuple[RandomSymbol, ...]:
    return tuple(sorted(expr.atoms(RandomSymbol), key=sp.default_sort_key))


def _resolve_random_symbol(
    expr: sp.Expr, random_symbol: RandomSymbol | None
) -> RandomSymbol:
    if random_symbol is not None:
        if not isinstance(random_symbol, RandomSymbol):
            raise TypeError("random_symbol must be a SymPy RandomSymbol")
        return random_symbol
    symbols = _random_symbols(expr)
    if len(symbols) != 1:
        raise ValueError("exactly one random symbol must be supplied or inferable")
    return symbols[0]


def _finite_asymptotic_series(
    expr: sp.Expr,
    parameter: sp.Symbol,
    point: sp.Expr,
    terms: int,
    *,
    complete: bool,
    remainder: Remainder | None = None,
) -> TransseriesExpansion | None:
    """Convert a usable exact/formal expression into a finite transseries."""

    expr = analytic_powsimp(sp.sympify(expr))
    if expr.has(sp.Piecewise):
        return None
    underlying = remainder or (
        Remainder.exact_zero(parameter, point)
        if complete
        else Remainder.unknown(parameter, point)
    )
    if point is sp.oo and all(
        dependent == parameter ** dependent.as_powers_dict().get(parameter, 0)
        for term in sp.Add.make_args(sp.expand_mul(expr))
        for _, dependent in (term.as_independent(parameter, as_Add=False),)
    ):
        # A sparse Laurent or Puiseux polynomial already lists every
        # monomial. An ordinary degree cutoff can erase later known terms.
        candidate = expr
        defect = Remainder.exact_zero(parameter, point)
    else:
        candidate, defect = expansion_candidate(expr, parameter, point, max(2, terms))
    # A zero ordinary power series can hide the entire exponential scale.
    if (candidate == 0 and expr != 0) or (
        underlying.is_certified and not defect.is_certified and not complete
    ):
        candidate, defect = expr, Remainder.exact_zero(parameter, point)
    remainder = sum_error(underlying, defect)
    try:
        return transseries_from_expression(
            candidate,
            parameter,
            point=point,
            complete=remainder.is_exact,
            remainder=remainder,
        ).prefix(terms)
    except (TypeError, ValueError, NotImplementedError):
        return None


def _result_from_expression(
    expr: sp.Expr,
    parameter: sp.Symbol,
    point: sp.Expr,
    terms: int,
    *,
    method: str,
    status: StatisticalStatus,
    reduction: sp.Expr | None = None,
    integration_variable: sp.Symbol | None = None,
    domain: sp.Set | None = None,
    transformation: tuple[sp.Symbol, sp.Expr] | None = None,
    conditions: tuple[sp.Expr, ...] = (),
    remainder: Remainder | None = None,
    certificate: LaplaceRemainderCertificate | None = None,
) -> StatisticalResult:
    series = _finite_asymptotic_series(
        expr, parameter, point, terms, complete=status == "EXACT", remainder=remainder
    )
    finite = (
        sp.sympify(expr)
        if status == "EXACT"
        else series.truncate()
        if series is not None
        else sp.sympify(expr)
    )
    return StatisticalResult(
        finite,
        parameter,
        point,
        method,
        status,
        series,
        reduction,
        integration_variable,
        domain,
        transformation,
        conditions,
        series.remainder if series is not None and status != "EXACT" else remainder,
        certificate,
    )


def _usable_exact(expr: sp.Expr) -> bool:
    if expr.has(sp.Integral, sp.Sum, sp.nan, sp.zoo, RandomSymbol):
        return False
    # Unevaluated statistics objects are function applications whose names are
    # stable enough to reject without depending on private SymPy classes.
    names = {getattr(node.func, "__name__", "") for node in sp.preorder_traversal(expr)}
    if {"Expectation", "Probability"} & names:
        return False
    return True


def _try_exact_expectation(expr: sp.Expr, assumptions: sp.Basic) -> sp.Expr | None:
    if sp.count_ops(expr) > 100:
        return None
    try:
        symbols = _random_symbols(expr)
        if len(symbols) == 1:
            rv = symbols[0]
            if isinstance(rv.pspace, SingleContinuousPSpace):
                support = _support(rv)
                if isinstance(support, sp.Interval):
                    integrand, variable = _continuous_reduction(expr, rv, support)
                    reduction = _set_integral(integrand, variable, support)
                    if integrand.is_rational_function(variable):
                        value = _evaluate_reduction(reduction, assumptions=assumptions)
                        return (
                            value
                            if value is not None and _usable_exact(value)
                            else None
                        )
                    obstructed, value = _weighted_real_pole(reduction, assumptions)
                    if obstructed:
                        return value
        value = sp.sympify(E(expr))
        if sp.count_ops(value) <= 160:
            value = sp.simplify(value.rewrite(sp.erfc))
    except SYMBOLIC_ERRORS:
        return None
    if _usable_exact(value):
        record_symbolic_event("stat_exact_reductions")
        return value
    return None


def _try_exact_probability(event: sp.Expr, assumptions: sp.Basic) -> sp.Expr | None:
    """Reduce an affine comparison of independent Gaussian variables to one CDF."""
    symbols = _random_symbols(event)
    if (
        len(symbols) < 2
        or not isinstance(event, Relational)
        or len({rv.pspace for rv in symbols}) != len(symbols)
        or not all(
            isinstance(rv.pspace, SingleContinuousPSpace)
            and isinstance(rv.pspace.distribution, NormalDistribution)
            for rv in symbols
        )
        or sp.count_ops(event) > 100
    ):
        return None
    polynomial = (event.lhs - event.rhs).as_poly(*symbols)
    if polynomial is None or polynomial.total_degree() > 1:
        return None
    mean, variance = polynomial.TC(), sp.S.Zero
    for rv in symbols:
        coefficient = polynomial.coeff_monomial(rv)
        location, scale = rv.pspace.distribution.args
        if _decide(scale > 0, assumptions) is not True:
            return None
        if (
            coefficient.is_real is not True
            and bounded_ask(sp.Q.real(coefficient), assumptions) is not True
        ):
            return None
        mean += coefficient * location
        variance += (coefficient * scale) ** 2
    if variance == 0:
        return sp.Piecewise((1, event.func(mean, 0)), (0, True))
    if isinstance(event, sp.Equality):
        value = sp.S.Zero
    elif isinstance(event, sp.Unequality):
        value = sp.S.One
    else:
        sign = -1 if isinstance(event, (sp.StrictGreaterThan, sp.GreaterThan)) else 1
        value = sp.erfc(sign * mean / sp.sqrt(2 * variance)) / 2
    if variance.is_positive is not True:
        value = sp.Piecewise((value, variance > 0), (1, event.func(mean, 0)), (0, True))
    return value


def _decide(condition, assumptions):
    if condition in (sp.S.true, sp.S.false):
        return condition is sp.S.true
    if assumptions is not sp.S.true and isinstance(condition, Relational):
        difference = condition.lhs - condition.rhs
        predicate = {
            sp.StrictGreaterThan: sp.Q.positive,
            sp.StrictLessThan: sp.Q.negative,
            sp.GreaterThan: sp.Q.nonnegative,
            sp.LessThan: sp.Q.nonpositive,
            sp.Equality: sp.Q.zero,
            sp.Unequality: sp.Q.nonzero,
        }.get(type(condition))
        if predicate is not None:
            decision = bounded_ask(predicate(difference), assumptions)
            if decision is not None:
                return decision
    return bounded_assumption_entails(condition, assumptions)


def _event_domain(event, rv, assumptions):
    """Pull affine Boolean comparisons back to sets in the observation coordinate."""
    if event in (sp.S.true, sp.S.false):
        return sp.S.Reals if event is sp.S.true else sp.S.EmptySet
    if isinstance(event, (sp.And, sp.Or)):
        parts = tuple(_event_domain(arg, rv, assumptions) for arg in event.args)
        if any(part is None for part in parts):
            return None
        combine = sp.Intersection if isinstance(event, sp.And) else sp.Union
        return combine(*parts, evaluate=False)
    if isinstance(event, sp.Not):
        negated = event.to_nnf()
        return None if negated == event else _event_domain(negated, rv, assumptions)
    if not isinstance(event, Relational):
        return None
    polynomial = (event.lhs - event.rhs).as_poly(rv)
    if polynomial is None or polynomial.degree() > 1:
        return None
    slope, intercept = polynomial.nth(1), polynomial.nth(0)
    if slope.is_extended_real is False:
        return None
    if _decide(sp.Eq(slope, 0), assumptions) is True:
        holds = _decide(event.func(intercept, 0), assumptions)
        if holds is None:
            return None
        return sp.S.Reals if holds else sp.S.EmptySet
    positive = _decide(slope > 0, assumptions)
    negative = False if positive is True else _decide(slope < 0, assumptions)
    if positive is not True and negative is not True:
        return None
    bound = -intercept / slope
    if isinstance(event, sp.Equality):
        return sp.FiniteSet(bound)
    if bound.is_extended_real is False:
        return None
    if isinstance(event, sp.Unequality):
        return sp.Union(sp.Interval.open(-sp.oo, bound), sp.Interval.open(bound, sp.oo))
    relation = event.reversed if negative is True else event
    if isinstance(relation, (sp.StrictGreaterThan, sp.GreaterThan)):
        return sp.Interval(
            bound, sp.oo, left_open=isinstance(relation, sp.StrictGreaterThan)
        )
    return sp.Interval(
        -sp.oo, bound, right_open=isinstance(relation, sp.StrictLessThan)
    )


def _support(rv: RandomSymbol) -> sp.Set:
    support = getattr(rv.pspace.domain, "set", None)
    if support is None:
        support = getattr(rv.pspace.distribution, "set", None)
    if not isinstance(support, sp.Set):
        raise NotImplementedError(
            "distribution support is not available as a SymPy set"
        )
    return support


def _continuous_reduction(
    integrand: sp.Expr,
    rv: RandomSymbol,
    domain: sp.Set,
) -> tuple[sp.Expr, sp.Symbol]:
    z = sp.Dummy(str(rv.symbol), real=True)
    pdf = _restrict_piecewise_to_support(density(rv)(z), _support(rv), z)
    observed = sp.sympify(integrand).xreplace({rv: z})
    record_symbolic_event("stat_density_routes")
    return analytic_powsimp(observed * pdf), z


def _discrete_components(
    integrand: sp.Expr,
    rv: RandomSymbol,
) -> tuple[sp.Expr, sp.Expr, sp.Symbol]:
    """Return observable, PMF, and lattice variable without losing positivity."""

    options = (
        {"real": True}
        if isinstance(rv.pspace, SingleFinitePSpace)
        and _support(rv).is_subset(sp.S.Integers) is not True
        else {"integer": True}
    )
    k = sp.Dummy(str(rv.symbol), **options)
    pmf = _density_value(rv, k)
    observed = sp.sympify(integrand).xreplace({rv: k})
    record_symbolic_event("stat_pmf_routes")
    return observed, pmf, k


def _density_value(rv, value):
    """Evaluate both formula-backed and dictionary-backed SymPy densities."""
    formula = sp.sympify(density(rv)(value))
    return formula(value) if isinstance(formula, sp.Lambda) else formula


def _support_assumptions(domain: sp.Set, variable: sp.Symbol) -> sp.Expr:
    """Translate a supported integer domain into positivity predicates."""

    if domain == sp.S.Naturals0:
        return sp.Q.nonnegative(variable)
    if domain == sp.S.Naturals:
        return sp.Q.positive(variable)
    if domain == sp.S.Integers:
        return sp.S.true
    if isinstance(domain, sp.Range) and domain.step == 1:
        pieces: list[sp.Expr] = []
        if domain.start is not -sp.oo:
            pieces.append(sp.Q.nonnegative(variable - domain.start))
        if domain.stop is not sp.oo:
            pieces.append(sp.Q.nonnegative((domain.stop - 1) - variable))
        return sp.And(*pieces) if pieces else sp.S.true
    if isinstance(domain, sp.Interval):
        pieces = []
        if domain.start is not -sp.oo:
            predicate = sp.Q.positive if domain.left_open else sp.Q.nonnegative
            pieces.append(predicate(variable - domain.start))
        if domain.end is not sp.oo:
            predicate = sp.Q.positive if domain.right_open else sp.Q.nonnegative
            pieces.append(predicate(domain.end - variable))
        return sp.And(*pieces) if pieces else sp.S.true
    if isinstance(domain, sp.Intersection):
        pieces = tuple(_support_assumptions(part, variable) for part in domain.args)
        return sp.And(*pieces) if pieces else sp.S.true
    return sp.S.true


def _restrict_piecewise_to_support(
    expression: sp.Expr,
    domain: sp.Set,
    variable: sp.Symbol,
) -> sp.Expr:
    """Select a Piecewise branch whose condition is certified on the support."""

    expression = sp.sympify(expression)
    if not isinstance(expression, sp.Piecewise):
        return expression
    assumptions = _support_assumptions(domain, variable)
    for value, condition in expression.args:
        try:
            refined = sp.refine(condition, assumptions)
        except (TypeError, ValueError, NotImplementedError):
            refined = condition
        if refined is sp.S.true:
            return sp.sympify(value)
        if refined is not sp.S.false:
            # A later true clause has lower priority than an unresolved clause.
            return expression
    return expression


def _set_integral(expr: sp.Expr, variable: sp.Symbol, domain: sp.Set) -> sp.Expr:
    if isinstance(domain, sp.Interval):
        return sp.Integral(expr, (variable, domain.start, domain.end))
    if domain is sp.S.EmptySet or isinstance(domain, sp.FiniteSet):
        return sp.S.Zero
    raise NotImplementedError(f"continuous domain {domain} is not an interval")


def _discrete_bounds(domain: sp.Set) -> tuple[sp.Expr, sp.Expr] | None:
    """Return inclusive integer bounds for supported interval intersections."""

    lower: sp.Expr = -sp.oo
    upper: sp.Expr = sp.oo
    parts = domain.args if isinstance(domain, sp.Intersection) else (domain,)
    seen = False
    for part in parts:
        if part == sp.S.Integers:
            seen = True
            continue
        if part in (sp.S.Naturals, sp.S.Naturals0):
            lower = sp.Max(lower, int(part is sp.S.Naturals))
            seen = True
            continue
        if isinstance(part, sp.Range) and part.step == 1:
            lower = sp.Max(lower, part.start)
            upper = sp.Min(upper, part.stop - 1)
            seen = True
            continue
        if isinstance(part, sp.Interval):
            lo = (
                (sp.floor(part.start) + 1) if part.left_open else sp.ceiling(part.start)
            )
            hi = (sp.ceiling(part.end) - 1) if part.right_open else sp.floor(part.end)
            if part.start is -sp.oo:
                lo = -sp.oo
            if part.end is sp.oo:
                hi = sp.oo
            lower = sp.Max(lower, lo)
            upper = sp.Min(upper, hi)
            seen = True
            continue
        if isinstance(part, sp.FiniteSet):
            return None
        return None
    return (analytic_powsimp(lower), analytic_powsimp(upper)) if seen else None


def _set_sum(expr: sp.Expr, variable: sp.Symbol, domain: sp.Set) -> sp.Expr:
    if domain is sp.S.EmptySet:
        return sp.S.Zero
    if isinstance(domain, sp.FiniteSet):
        return sp.Add(*(expr.xreplace({variable: value}) for value in domain))
    bounds = _discrete_bounds(domain)
    if bounds is not None:
        lo, hi = bounds
        # SymPy assigns a signed value to a reversed sum. An empty event has mass zero.
        return sp.Piecewise(
            (sp.S.Zero, hi < lo), (sp.Sum(expr, (variable, lo, hi)), True)
        )
    raise NotImplementedError(
        f"discrete domain {domain} is not a supported integer range"
    )


def _intersection_parts(domain):
    if not isinstance(domain, sp.Intersection):
        return (domain,)
    return tuple(part for arg in domain.args for part in _intersection_parts(arg))


def _event_cells(parts):
    """Expand unions by inclusion-exclusion so overlapping parts count once."""
    for index, part in enumerate(parts):
        if isinstance(part, sp.Union):
            remaining = parts[:index] + parts[index + 1 :]
            for size in range(1, len(part.args) + 1):
                sign = 1 if size % 2 else -1
                for combination in combinations(part.args, size):
                    selected = tuple(
                        cell for arg in combination for cell in _intersection_parts(arg)
                    )
                    for coefficient, cell in _event_cells(remaining + selected):
                        yield sign * coefficient, cell
            return
    yield 1, parts


def _interval_reduction(density_expr, variable, parts, assumptions):
    """Clip intervals and guard the integral when endpoint order is unknown."""
    if not all(isinstance(part, sp.Interval) for part in parts):
        raise NotImplementedError("continuous event does not reduce to intervals")
    lower = sp.Max(*(part.start for part in parts))
    upper = sp.Min(*(part.end for part in parts))
    nonempty = lower < upper
    decision = _decide(nonempty, assumptions)
    if decision is False:
        return sp.S.Zero, sp.S.EmptySet
    reduction = sp.Integral(density_expr, (variable, lower, upper))
    if decision is None:
        return sp.Piecewise((reduction, nonempty), (0, True)), None
    # Preserve endpoint membership when an original bound supplies the endpoint.
    # For unordered Max/Min bounds retain the original domain as metadata.
    left = tuple(part.left_open for part in parts if part.start == lower)
    right = tuple(part.right_open for part in parts if part.end == upper)
    domain = None
    if left and right:
        domain = sp.Interval(lower, upper, left_open=any(left), right_open=any(right))
    return reduction, domain


def _event_cell_reduction(density_expr, variable, parts, assumptions, kind):
    if sp.S.EmptySet in parts:
        return sp.S.Zero, sp.S.EmptySet
    if kind == "continuous":
        if any(isinstance(part, sp.FiniteSet) for part in parts):
            return sp.S.Zero, None
        return _interval_reduction(density_expr, variable, parts, assumptions)

    domain = sp.Intersection(*parts, evaluate=False)
    candidates = min(
        (part for part in parts if isinstance(part, sp.FiniteSet)),
        key=len,
        default=None,
    )
    if candidates is not None:
        masses = []
        for value in candidates:
            membership = domain.contains(value)
            if membership is not sp.S.false:
                mass = density_expr.xreplace({variable: value})
                masses.append(sp.Piecewise((mass, membership), (0, True)))
        return sp.Add(*masses), domain
    return _set_sum(density_expr, variable, domain), domain


def _event_measure_reduction(event_set, rv, kind, assumptions, *, observable=sp.S.One):
    """Integrate an observable on an event in the original probability space."""
    support = _support(rv)
    if event_set is sp.S.EmptySet:
        return sp.S.Zero, None, event_set
    if observable == 1 and event_set in (sp.S.Reals, support):
        return sp.S.One, None, support
    # SymPy's integer/interval intersection can compare symbolic endpoints
    # with Python's max(). Keep the intersection symbolic until clipping.
    domain = sp.Intersection(support, event_set, evaluate=False)
    if kind == "continuous":
        density_expr, variable = _continuous_reduction(observable, rv, support)
    else:
        observed, density_expr, variable = _discrete_components(observable, rv)
        density_expr = _restrict_piecewise_to_support(density_expr, support, variable)
        density_expr *= observed
    parts = _intersection_parts(domain)
    # Keep symbolic Boolean expansion bounded before doing any integrations.
    cells = list(islice(_event_cells(parts), 17))
    if len(cells) > 16:
        raise NotImplementedError("Boolean event has too many overlapping regions")
    reductions = []
    for coefficient, cell in cells:
        reduction, cell_domain = _event_cell_reduction(
            density_expr, variable, cell, assumptions, kind
        )
        reductions.append(coefficient * reduction)
    if len(cells) == 1 and cell_domain is not None:
        domain = cell_domain
    return sp.Add(*reductions), variable, domain


def _rational_integral_obstruction(integral, assumptions):
    """Return unresolved or signed divergence when a real rational pole is possible."""
    if len(integral.limits) != 1 or len(integral.limits[0]) != 3:
        return False, None
    variable, lower, upper = integral.limits[0]
    if lower == upper:
        return True, sp.S.Zero
    poles = real_rational_poles(
        integral.function, variable, lower, upper, assumptions=assumptions
    )
    if poles is False:
        if not integral.function.is_rational_function(variable):
            return _weighted_real_pole(integral, assumptions)
        return False, None
    if poles is not True or _decide(upper > lower, assumptions) is not True:
        return True, None
    # At any nonremovable rational pole, a fixed sign gives a divergent
    # one-sided integral of that sign. A signed principal value is irrelevant.
    local = sp.Dummy("real_integration_variable", real=True)
    integrand = integral.function.xreplace({variable: local})
    if integrand.is_nonnegative is True:
        return True, sp.oo
    if integrand.is_nonpositive is True:
        return True, -sp.oo
    try:
        factors = sp.Mul.make_args(sp.factor(integrand))
    except SYMBOLIC_ERRORS:
        return True, None
    sign = 1
    for factor in factors:
        base, exponent = factor.as_base_exp()
        if factor.is_nonnegative is True or (
            base.is_real is True and exponent.is_even is True
        ):
            continue
        if factor.is_nonpositive is True:
            sign = -sign
        else:
            return True, None
    return True, sign * sp.oo


def _weighted_real_pole(integral, assumptions):
    """Inspect low-degree real poles multiplied by smooth positive weights."""
    from ._polynomial_bounds import bounded_degree
    from .attained_ray_germs import ray_leading_term

    variable, lower, upper = integral.limits[0]
    body = integral.function
    if sp.count_ops(body) > 55 or _decide(upper > lower, assumptions) is not True:
        return False, None
    h = sp.Dummy("statistical_pole_distance", positive=True)
    roots = set()
    for factor in body.atoms(sp.Pow):
        if (
            not factor.base.has(variable)
            or factor.exp.is_Rational is not True
            or factor.exp > -1
            or bounded_degree(factor.base, (variable,), 2) is None
        ):
            continue
        roots.update(
            root for root in sp.roots(factor.base, variable) if root.is_real is True
        )
    for root in roots:
        if _decide(sp.And(lower <= root, root <= upper), assumptions) is not True:
            continue
        signs = set()
        for side, admitted in ((-1, lower < root), (1, root < upper)):
            if _decide(admitted, assumptions) is True:
                lead = ray_leading_term(body.subs(variable, root + side * h), h)
                if lead is not None and lead[1] <= -1:
                    signs.add(sp.sign(lead[0]))
        if not signs:
            continue
        support = sp.And(
            assumptions,
            _support_assumptions(sp.Interval.open(lower, upper), variable),
        )
        if len(signs) == 1 and signs <= {-1, 1}:
            sign = next(iter(signs))
            signed_body = sign * body
            if (
                all(
                    factor.is_nonnegative is True
                    or bounded_ask(sp.Q.nonnegative(factor), support) is True
                    or (
                        factor.is_Pow
                        and factor.exp.is_real is True
                        and bounded_ask(sp.Q.positive(factor.base), support) is True
                    )
                    for factor in sp.Mul.make_args(signed_body)
                )
                or bounded_ask(sp.Q.nonnegative(signed_body), support) is True
            ):
                return True, sign * sp.oo
        # A pole of uncertain sign or opposing one-sided poles cannot use a
        # principal-value cancellation from the general integrator.
        return True, None
    return False, None


def _defined_extended_value(value):
    """Keep only well-defined infinities, including explicit branch values."""
    if value.has(sp.nan, sp.zoo):
        return False
    if isinstance(value, sp.Piecewise):
        return all(_defined_extended_value(branch.expr) for branch in value.args)
    return value in (sp.oo, -sp.oo) or not value.has(sp.oo, -sp.oo)


def _evaluate_reduction(
    reduction: sp.Expr, *, assumptions: sp.Basic = sp.S.true
) -> sp.Expr | None:
    if not reduction.has(sp.Integral, sp.Sum):
        return sp.sympify(reduction) if _defined_extended_value(reduction) else None
    replacements = {}
    for integral in reduction.atoms(sp.Integral):
        obstructed, value = _rational_integral_obstruction(integral, assumptions)
        if obstructed:
            if value is None:
                return None
            replacements[integral] = value
    reduction = reduction.xreplace(replacements)
    if not reduction.has(sp.Integral, sp.Sum):
        return reduction if _defined_extended_value(reduction) else None
    try:
        value = reduction.doit()
    except SYMBOLIC_ERRORS:
        return None
    if (
        value == reduction
        or value.has(sp.Integral, sp.Sum)
        or not _defined_extended_value(value)
    ):
        return None
    return sp.sympify(value)


def _evaluate_probability(reduction, rv, assumptions):
    distribution = rv.pspace.distribution
    has_integral = reduction.has(sp.Integral)
    if has_integral and isinstance(distribution, NormalDistribution):
        mean, sigma = distribution.args

        def normal_mass(integrand, limits):
            _, lower, upper = limits
            a = (lower - mean) / (sp.sqrt(2) * sigma)
            b = (upper - mean) / (sp.sqrt(2) * sigma)
            # Select the side whose erfc values are small to avoid cancellation.
            if upper is sp.oo or _decide(a >= 0, assumptions) is True:
                return (sp.erfc(a) - sp.erfc(b)) / 2
            return (sp.erfc(-b) - sp.erfc(-a)) / 2

        reduction = reduction.replace(sp.Integral, normal_mass)
    elif has_integral and isinstance(distribution, ExponentialDistribution):
        (rate,) = distribution.args

        def exponential_mass(integrand, limits):
            _, lower, upper = limits
            if rate.has(sp.Float) and upper is not sp.oo:
                gap = rate * (upper - lower)
                if (0 <= gap) is sp.S.true and (gap < 1) is sp.S.true:
                    # Subtracting rounded exponentials can erase a narrow interval.
                    return 2 * sp.exp(-rate * lower - gap / 2) * sp.sinh(gap / 2)
            return sp.exp(-rate * lower) - sp.exp(-rate * upper)

        reduction = reduction.replace(sp.Integral, exponential_mass)
    value = _evaluate_reduction(reduction, assumptions=assumptions)
    if value is None or value.has(sp.nan, sp.zoo, sp.oo, -sp.oo):
        return None
    return value


def _positive_probability(value, assumptions):
    if _decide(value > 0, assumptions) is True:
        return True
    factors = sp.Mul.make_args(value)
    if len(factors) == 2 and any(
        factor.func is sp.erfc
        and factor.args[0].is_real is True
        and factor.args[0].is_finite is True
        and _decide(value / factor > 0, assumptions) is True
        for factor in factors
    ):
        return True
    if value.is_Add and len(value.args) == 2:
        first, second = value.args
        if first.could_extract_minus_sign():
            first, second = second, first
        if first.is_positive and second.is_negative:
            return _decide(sp.log(first) > sp.log(-second), assumptions) is True
    return False


def _conditioning_reduction(event_set, rv, kind, assumptions):
    """Return the denominator integral/PMF, exact value, and proved positive mass."""
    reduction, variable, domain = _event_measure_reduction(
        event_set, rv, kind, assumptions
    )
    value = _evaluate_probability(reduction, rv, assumptions)
    positive = value is not None and _positive_probability(value, assumptions)
    if (
        not positive
        and isinstance(domain, sp.Interval)
        and isinstance(reduction, sp.Integral)
    ):
        law = rv.pspace.distribution
        if isinstance(law, (NormalDistribution, ExponentialDistribution)):
            # On the interior of these laws' support the density is strictly
            # positive, including when the mass formula is exponentially tiny.
            scale_or_rate = law.args[-1]
            positive = (
                _decide(scale_or_rate > 0, assumptions) is True
                and _decide(domain.end > domain.start, assumptions) is True
            )
    return reduction, variable, domain, value, positive


def _gaussian_tail_component(reduction, rv, parameter, point, terms, assumptions):
    """Expand a remote Gaussian half-line with the Mills integration-by-parts bound."""
    law = rv.pspace.distribution
    if not isinstance(law, NormalDistribution) or not isinstance(
        reduction, sp.Integral
    ):
        return None
    variable, lower, upper = reduction.limits[0]
    pdf, coordinate = _continuous_reduction(sp.S.One, rv, _support(rv))
    if pdf.xreplace({coordinate: variable}) != reduction.function:
        # The ratio numerator may include an observable, not just the density.
        return None
    mean, sigma = law.args
    if _decide(sigma > 0, assumptions) is not True:
        return None
    if upper is sp.oo and lower is not -sp.oo:
        z = (lower - mean) / sigma
    elif lower is -sp.oo and upper is not sp.oo:
        z = (mean - upper) / sigma
    else:
        return None
    if bounded_limit(z, parameter, point) is not sp.oo:
        return None
    density_at_z = sp.exp(-(z**2) / 2) / sp.sqrt(2 * sp.pi)
    expression = density_at_z * sp.Add(
        *((-1) ** j * sp.factorial2(2 * j - 1) / z ** (2 * j + 1) for j in range(terms))
    )
    remainder = Remainder.big_o(
        density_at_z / z ** (2 * terms + 1),
        parameter,
        point,
        source="Gaussian Mills expansion by repeated integration by parts",
    )
    # Keep the analytic tail scale intact until the quotient has been formed.
    return StatisticalResult(
        expression,
        parameter,
        point,
        "gaussian-mills",
        "CERTIFIED",
        reduction=reduction,
        integration_variable=variable,
        domain=sp.Interval(lower, upper),
        remainder=remainder,
        error_bound=FiniteErrorBound(
            parameter,
            point,
            density_at_z / z ** (2 * terms + 1),
            sp.factorial2(2 * terms - 1),
            sp.S.One if point is sp.oo else sp.S.NegativeOne,
            conditions=tuple(dict.fromkeys((*sp.And.make_args(assumptions), z > 0))),
        ),
    )


def _window_result(
    observable, rv, reduction, domain, parameter, point, terms, assumptions
):
    lattice_sum = reduction
    if (
        isinstance(reduction, sp.Piecewise)
        and len(reduction.args) == 2
        and reduction.args[0].expr == 0
        and reduction.args[1].cond is sp.true
    ):
        # The Poisson cutoff proves that the rounded range is nonempty.
        lattice_sum = reduction.args[1].expr
    if isinstance(lattice_sum, sp.Sum) and len(lattice_sum.limits) == 1:
        variable, lower, upper = lattice_sum.limits[0]
        lattice = poisson_window(observable, rv, lower, upper, parameter, point, terms)
        if lattice is None:
            return None
        expression, error, cutoff = lattice
        conditions = () if assumptions is sp.true else (assumptions,)
        return StatisticalResult(
            expression,
            parameter,
            point,
            "poisson-window-stirling",
            "CERTIFIED",
            reduction=reduction,
            integration_variable=variable,
            domain=domain,
            conditions=conditions,
            remainder=Remainder.big_o(
                error,
                parameter,
                point,
                source="sum of positive-real log-factorial bounds",
            ),
            error_bound=FiniteErrorBound(
                parameter, point, error, sp.S.One, cutoff, conditions=conditions
            ),
        )
    if not isinstance(reduction, sp.Integral):
        return None
    expanded = shrinking_window(
        observable, rv, reduction, domain, parameter, point, terms, assumptions
    )
    if expanded is None:
        return None
    if expanded.error == 0:
        status = "EXACT"
        remainder = Remainder.exact_zero(parameter, point)
    else:
        status = "CERTIFIED"
        remainder = Remainder.big_o(
            expanded.order_scale,
            parameter,
            point,
            source="uniform Taylor bound on a scalar window",
        )
    try:
        series = transseries_from_expression(
            expanded.expression,
            parameter,
            point=point,
            remainder=remainder,
            complete=remainder.is_exact,
        )
    except (TypeError, ValueError, NotImplementedError):
        series = None
    return StatisticalResult(
        expanded.expression,
        parameter,
        point,
        "shrinking-window-taylor",
        status,
        series,
        reduction=reduction,
        integration_variable=expanded.coordinate,
        domain=domain,
        transformation=(reduction.variables[0], expanded.substitution),
        remainder=remainder,
        conditions=() if assumptions is sp.true else (assumptions,),
        error_bound=FiniteErrorBound(
            parameter,
            point,
            expanded.error,
            sp.S.One,
            sp.S.One if point is sp.oo else sp.S.NegativeOne,
            conditions=() if assumptions is sp.true else (assumptions,),
        ),
    )


def _conditional_component(
    reduction,
    value,
    observable,
    rv,
    domain,
    parameter,
    point,
    terms,
    method,
    assumptions,
):
    if method == "series":
        window = _window_result(
            observable, rv, reduction, domain, parameter, point, terms, assumptions
        )
        if window is not None:
            return window
    if isinstance(reduction, sp.Integral) and isinstance(domain, sp.Interval):
        if observable == 1:
            gaussian = _gaussian_tail_component(
                reduction, rv, parameter, point, terms, assumptions
            )
            if gaussian is not None:
                return gaussian
        if value is None or method == "laplace":
            result = _continuous_statistical_route(
                observable,
                rv,
                domain,
                parameter,
                point,
                terms,
                prefer_laplace=True,
                allow_exact_special=False,
                assumptions=assumptions,
            )
            if result.status == "CERTIFIED":
                return result
    if value is not None:
        return StatisticalResult(
            value,
            parameter,
            point,
            "conditional-component",
            "EXACT",
            reduction=reduction,
        )
    if isinstance(reduction, sp.Sum) and len(reduction.limits) == 1:
        from .sums import _sum_impl

        variable, lower, upper = reduction.limits[0]
        result = _sum_impl(
            reduction.function,
            variable,
            lower,
            upper,
            parameter=parameter,
            point=point,
            terms=terms,
            method=method if method in SUM_METHODS else "auto",
            normalization=None,
            assumptions=assumptions,
        )
        if result.status in ("EXACT", "CERTIFIED"):
            return StatisticalResult(
                result.expression,
                parameter,
                point,
                result.method,
                result.status,
                reduction=reduction,
                domain=domain,
                remainder=result.remainder,
                conditions=result.conditions,
            )
    return None


def _conditional_ratio(
    *,
    numerator,
    numerator_value,
    variable,
    domain,
    denominator,
    observable,
    rv,
    parameter,
    point,
    terms,
    method,
    assumptions,
    floats,
    label,
):
    """Reduce conditioning by exact division or a certified asymptotic quotient."""
    den_reduction, _, den_domain, den_value, positive = denominator
    if not positive:
        return None
    conditions = () if assumptions is sp.true else sp.And.make_args(assumptions)
    exact_ratio = (
        sp.simplify(numerator_value / den_value)
        if numerator_value is not None and den_value is not None
        else None
    )
    wants_expansion = method not in {"exact", "density", "pmf"} and (
        method != "auto" or exact_ratio is None or exact_ratio.has(sp.erfc, sp.erf)
    )
    if wants_expansion:
        top = _conditional_component(
            numerator,
            numerator_value,
            observable,
            rv,
            domain,
            parameter,
            point,
            terms,
            method,
            assumptions,
        )
        bottom = _conditional_component(
            den_reduction,
            den_value,
            sp.S.One,
            rv,
            den_domain,
            parameter,
            point,
            terms,
            method,
            assumptions,
        )
        if (
            top is not None
            and bottom is not None
            and (top.status, bottom.status) != ("EXACT", "EXACT")
        ):
            top_error = top.remainder or Remainder.unknown(parameter, point)
            bottom_error = bottom.remainder or Remainder.unknown(parameter, point)
            value, remainder = divide_expansions(
                top.expression, bottom.expression, top_error, bottom_error, assumptions
            )
            if remainder.is_certified and not value.has(sp.nan, sp.zoo):
                # Expand the quotient only after common scales have cancelled.
                nominal = value
                short, omitted = expansion_candidate(
                    value, parameter, point, max(2, terms), assumptions
                )
                if omitted.is_certified:
                    value, remainder = short, sum_error(remainder, omitted)
                bound = ratio_error_bound(
                    bottom.expression,
                    nominal,
                    top.error_bound,
                    bottom.error_bound,
                    exact_top=top_error.is_exact,
                    exact_bottom=bottom_error.is_exact,
                )
                if bound is not None:
                    bound = bound.include_defect(nominal - value)
                result = _result_from_expression(
                    value,
                    parameter,
                    point,
                    terms,
                    method=label + "-ratio",
                    status="EXACT" if remainder.is_exact else "CERTIFIED",
                    reduction=numerator / den_reduction,
                    integration_variable=variable,
                    domain=domain,
                    conditions=tuple(
                        dict.fromkeys(
                            (*conditions, *top.conditions, *bottom.conditions)
                        )
                    ),
                    remainder=remainder,
                )
                if bound is not None:
                    bound = bound.include_defect(value - result.expression)
                return _with_probability_precision(
                    replace(result, sources=(top, bottom), error_bound=bound), floats
                )
    if exact_ratio is None or exact_ratio.has(sp.nan, sp.zoo):
        return None
    return _result_from_expression(
        _probability_precision(exact_ratio, floats),
        parameter,
        point,
        terms,
        method=label,
        status="EXACT",
        reduction=numerator / den_reduction,
        integration_variable=variable,
        domain=domain,
        conditions=conditions,
    )


def _lift_event_bounds(event, rv):
    floats = event.xreplace({rv: rv.symbol}).atoms(sp.Float)
    return event.xreplace({rv: rv, **{value: sp.Rational(value) for value in floats}})


def _conditional_expectation(
    expr, condition, rv, parameter, point, terms, method, assumptions
):
    """Compute a one-law conditional expectation only after proving positive mass."""
    symbols = _random_symbols(sp.Tuple(expr, condition))
    if rv is None and len(symbols) == 1:
        rv = symbols[0]
    conditions = () if assumptions is sp.S.true else sp.And.make_args(assumptions)
    reduction = variable = domain = None
    if rv is not None and all(symbol == rv for symbol in symbols):
        try:
            kind = _probability_space_kind(rv)
            _validate_route_method(method, kind)
            event_set = _event_domain(
                _lift_event_bounds(condition, rv), rv, assumptions
            )
            if event_set is not None:
                denominator = _conditioning_reduction(event_set, rv, kind, assumptions)
                if denominator[-1]:
                    numerator, variable, domain = _event_measure_reduction(
                        event_set, rv, kind, assumptions, observable=expr
                    )
                    reduction = numerator / denominator[0]
                    numerator_value = _evaluate_reduction(
                        numerator, assumptions=assumptions
                    )
                    result = _conditional_ratio(
                        numerator=numerator,
                        numerator_value=numerator_value,
                        variable=variable,
                        domain=domain,
                        denominator=denominator,
                        observable=expr,
                        rv=rv,
                        parameter=parameter,
                        point=point,
                        terms=terms,
                        method=method,
                        assumptions=assumptions,
                        floats=sp.Tuple(expr, condition, rv).atoms(sp.Float),
                        label="conditional-expectation",
                    )
                    if result is not None:
                        return result
        except NotImplementedError:
            pass
    return StatisticalResult(
        E(expr, condition=condition, evaluate=False)
        if reduction is None
        else reduction,
        parameter,
        point,
        "conditional-expectation",
        "UNKNOWN",
        reduction=reduction,
        integration_variable=variable,
        domain=domain,
        conditions=conditions,
    )


def _probability_precision(value, floats):
    if not floats:
        return value
    bits = max(number._prec for number in floats)
    if value.is_number and value.is_finite:
        return (
            sp.Float(0, precision=bits)
            if value.is_zero
            else value.evalf(prec_to_dps(bits))
        )
    if not value.has(sp.Float):
        # A binary endpoint may have been lifted to inspect lattice membership.
        # Keep the coefficient inexact without rounding symbolic bounds again.
        return sp.Float(1, precision=bits) * value
    return value


def _with_probability_precision(result, floats):
    """Include any rounding of an asymptotic prefix in its error certificate."""
    expression = _probability_precision(result.expression, floats)
    if expression == result.expression:
        return result

    # Interpret the emitted Float bits exactly when measuring the rounding
    # defect. Subtracting in float arithmetic can round the defect to zero.
    def lift(value):
        return value.xreplace(
            {number: sp.Rational(number) for number in value.atoms(sp.Float)}
        )

    defect = lift(result.expression) - lift(expression)
    bound = result.error_bound
    if bound is not None:
        bound = bound.include_defect(defect)
    remainder = result.remainder
    if remainder is not None and not remainder.is_exact and defect != 0:
        remainder = sum_error(
            remainder,
            Remainder.big_o(
                sp.Abs(defect),
                result.parameter,
                result.point,
                exact_expression=defect,
                source="inexact prefix coefficient rounding",
            ),
        )
    return replace(
        result,
        expression=expression,
        error_bound=bound,
        remainder=remainder,
        series=None if defect != 0 else result.series,
    )


def _leading_boundary_scale(
    bound: sp.Expr, parameter: sp.Symbol, point: sp.Expr
) -> sp.Expr | None:
    """Find an exact multiplicative scale making a moving bound constant."""

    if parameter not in bound.free_symbols:
        return sp.S.One
    try:
        ts = transseries_from_expression(bound, parameter, point=point).normalized()
    except (TypeError, ValueError, NotImplementedError):
        return None
    leading = ts.leading_term
    if leading is None or parameter in leading.coefficient.free_symbols:
        return None
    scale = analytic_powsimp(leading.expression / leading.coefficient)
    quotient = analytic_powsimp(bound / scale)
    if parameter in quotient.free_symbols:
        return None
    return scale


def _moving_domain_transform(
    expr: sp.Expr,
    variable: sp.Symbol,
    domain: sp.Set,
    parameter: sp.Symbol,
    point: sp.Expr,
) -> tuple[sp.Expr, sp.Symbol, sp.Set, tuple[sp.Symbol, sp.Expr]] | None:
    """Scale a parameter-dependent interval so its moving endpoint is fixed."""

    if not isinstance(domain, sp.Interval) or point is not sp.oo:
        return None
    moving = []
    if domain.start not in (-sp.oo, sp.oo) and parameter in domain.start.free_symbols:
        moving.append(domain.start)
    if domain.end not in (-sp.oo, sp.oo) and parameter in domain.end.free_symbols:
        moving.append(domain.end)
    if not moving:
        return None
    scale = _leading_boundary_scale(moving[0], parameter, point)
    if scale is None or scale == 0:
        return None
    # All finite moving boundaries must become parameter-free under one scale.
    new_start = (
        domain.start
        if domain.start in (-sp.oo, sp.oo)
        else analytic_powsimp(domain.start / scale)
    )
    new_end = (
        domain.end
        if domain.end in (-sp.oo, sp.oo)
        else analytic_powsimp(domain.end / scale)
    )
    if parameter in sp.Tuple(new_start, new_end).free_symbols:
        return None
    y = sp.Dummy(f"{variable}_scaled", real=True)
    replacement = analytic_powsimp(scale * y)
    transformed = analytic_powsimp(
        expr.xreplace({variable: replacement}) * sp.Abs(scale)
    )
    transformed_domain = sp.Interval(
        new_start,
        new_end,
        left_open=domain.left_open,
        right_open=domain.right_open,
    )
    record_symbolic_event("stat_moving_routes")
    return transformed, y, transformed_domain, (variable, replacement)


def _extract_laplace_form(
    integrand: sp.Expr,
    variable: sp.Symbol,
    parameter: sp.Symbol,
    *,
    terms: int = 4,
) -> tuple[sp.Expr, sp.Expr, sp.Expr, bool] | None:
    """Return prefactor, amplitude, phase, and whether amplitude was truncated."""

    integrand = sp.sympify(integrand)
    # Separate factors independent of the integration variable, but keep
    # parameter-dependent exponentials in the Laplace phase.  SymPy's generic
    # ``as_independent`` may pull exp(-p*c) into the prefactor; the direct
    # factor walk below avoids that ambiguity and is cheaper for the canonical
    # exp(-p*phi(x)) form.
    prefactor = sp.S.One
    dependent_factors = []
    for factor in sp.Mul.make_args(integrand):
        if variable not in factor.free_symbols and factor.func is not sp.exp:
            prefactor *= factor
        else:
            dependent_factors.append(factor)
    dependent = sp.Mul(*dependent_factors)
    exponent = sp.S.Zero
    amplitude = sp.S.One
    found = False
    for factor in sp.Mul.make_args(dependent):
        if factor.func is sp.exp:
            exponent += factor.args[0]
            found = True
        else:
            amplitude *= factor
    if not found and dependent.func is sp.exp:
        exponent = dependent.args[0]
        amplitude = sp.S.One
        found = True
    if not found:
        return None
    try:
        poly = sp.Poly(sp.expand(exponent), parameter)
    except sp.PolynomialError:
        poly = None
    truncated_amplitude = False
    if poly is not None and poly.degree() == 1:
        slope = sp.sympify(poly.coeff_monomial(parameter))
        offset = sp.sympify(poly.coeff_monomial(1))
    else:
        # Stirling-normalized PMFs naturally produce an exponent of the form
        # p*slope(x) + O(log(p)) + O(1/p).  Expand the exponent first: this is
        # substantially cheaper and more reliable than asking a generic limit
        # engine to simplify cancellations among p*log(p), p*log(p*x), etc.
        try:
            expanded_exponent = sp.series(
                exponent, parameter, sp.oo, max(3, terms + 2)
            ).removeO()
        except SYMBOLIC_ERRORS:
            expanded_exponent = exponent
        slope = bounded_limit(
            expanded_exponent / parameter, parameter, sp.oo, allow_general=True
        )
        if slope is None:
            return None
        if isinstance(slope, sp.Limit) or slope in (sp.oo, -sp.oo, sp.zoo, sp.nan):
            return None
        slope = sp.simplify(slope)
        if parameter in sp.sympify(slope).free_symbols:
            return None
        offset = analytic_powsimp(expanded_exponent - parameter * slope)
        truncated_amplitude = expanded_exponent != exponent
        if not truncated_amplitude:
            relative_offset = bounded_limit(
                offset / parameter, parameter, sp.oo, allow_general=True
            )
            if relative_offset is None:
                return None
            if relative_offset != 0:
                return None
    phase = analytic_powsimp(-slope)
    if parameter in phase.free_symbols:
        return None
    amplitude = analytic_powsimp(amplitude * sp.exp(offset))
    return analytic_powsimp(prefactor), amplitude, phase, truncated_amplitude


def _interior_domain_assumptions(domain: sp.Interval, variable: sp.Symbol) -> sp.Expr:
    """Assumptions valid on the open interior of a real integration interval."""

    pieces: list[sp.Expr] = []
    if domain.start is not -sp.oo:
        pieces.append(sp.Q.positive(variable - domain.start))
    if domain.end is not sp.oo:
        pieces.append(sp.Q.positive(domain.end - variable))
    return sp.And(*pieces) if pieces else sp.S.true


def _polynomial_stationary_points(phase, variable):
    """Enumerate all algebraic stationary points, or report incompleteness."""
    derivative = sp.simplify(analytic_powsimp(sp.diff(phase, variable)))
    try:
        poly = sp.Poly(derivative, variable)
    except sp.PolynomialError:
        poly = None
    if (
        poly is not None
        and not poly.is_zero
        and poly.degree() <= 8
        and sp.count_ops(derivative) <= 80
    ):
        try:
            roots = sp.roots(poly.as_expr(), variable)
        except (sp.PolynomialError, ValueError, NotImplementedError):
            roots = {}
        if sum(roots.values()) == poly.degree():
            return tuple(sorted(roots, key=sp.default_sort_key))
        try:
            return tuple(dict.fromkeys(poly.real_roots()))
        except SYMBOLIC_ERRORS:
            pass
    return None


def _stationary_points(phase: sp.Expr, variable: sp.Symbol) -> tuple[sp.Expr, ...]:
    roots = _polynomial_stationary_points(phase, variable)
    if roots is not None:
        return roots
    derivative = sp.simplify(analytic_powsimp(sp.diff(phase, variable)))
    solved = bounded_solve_one(sp.Eq(derivative, 0), variable, allow_general=True)
    return tuple(solved or ())


def _contains(domain: sp.Set, value: sp.Expr) -> bool | None:
    test = domain.contains(value)
    if test is sp.S.true:
        return True
    if test is sp.S.false:
        return False
    return None


def _gaussian_polynomial_integral(
    poly: sp.Expr, u: sp.Symbol, curvature: sp.Expr
) -> sp.Expr | None:
    try:
        polynomial = sp.Poly(sp.expand(poly), u)
    except sp.PolynomialError:
        return None
    total = sp.S.Zero
    for (degree,), coefficient in polynomial.terms():
        if degree % 2:
            continue
        m = degree // 2
        moment = sp.sqrt(2 * sp.pi / curvature)
        if m:
            moment *= sp.factorial2(2 * m - 1) / curvature**m
        total += coefficient * moment
    return analytic_powsimp(total)


def _interior_saddle_expansion(
    prefactor: sp.Expr,
    amplitude: sp.Expr,
    phase: sp.Expr,
    variable: sp.Symbol,
    saddle: sp.Expr,
    parameter: sp.Symbol,
    terms: int,
) -> tuple[sp.Expr, tuple[sp.Expr, ...]] | None:
    curvature = sp.simplify(
        analytic_powsimp(sp.diff(phase, variable, 2).subs(variable, saddle))
    )
    if bounded_assumption_sign(curvature) != 1:
        return None
    eps = sp.Dummy("eps", positive=True)
    u = sp.Dummy("u", real=True)
    local_x = saddle + eps * u
    phi0 = sp.simplify(analytic_powsimp(phase.subs(variable, saddle)))
    phi_local = sp.series(
        phase.subs(variable, local_x), eps, 0, 2 * terms + 3
    ).removeO()
    gaussian = curvature * u**2 * eps**2 / 2
    correction = analytic_powsimp((phi_local - phi0 - gaussian) / eps**2)
    local_amp = amplitude.subs({variable: local_x, parameter: eps**-2})
    try:
        correction_series = sp.series(
            sp.exp(-correction), eps, 0, 2 * terms + 2
        ).removeO()
        product = sp.series(
            local_amp * correction_series, eps, 0, 2 * terms + 2
        ).removeO()
    except SYMBOLIC_ERRORS:
        return None
    integrated = sp.S.Zero
    for item in sp.Add.make_args(sp.expand(product)):
        exponent = sp.sympify(item.as_powers_dict().get(eps, 0))
        if exponent.is_integer is not True:
            return None
        coefficient = analytic_powsimp(item / eps**exponent)
        moment = _gaussian_polynomial_integral(coefficient, u, curvature)
        if moment is None:
            return None
        integrated += moment * eps**exponent
    local = analytic_powsimp(eps * integrated)
    local = sp.series(local, eps, 0, 2 * terms + 1).removeO()
    result = analytic_powsimp(
        prefactor
        * sp.exp(-parameter * phi0)
        * local.xreplace({eps: parameter ** sp.Rational(-1, 2)})
    )
    return result, (sp.Gt(curvature, 0),)


def _endpoint_expansion(
    prefactor: sp.Expr,
    amplitude: sp.Expr,
    phase: sp.Expr,
    variable: sp.Symbol,
    endpoint: sp.Expr,
    parameter: sp.Symbol,
    terms: int,
    *,
    lower: bool,
) -> tuple[sp.Expr, tuple[sp.Expr, ...]] | None:
    derivative = analytic_powsimp(sp.diff(phase, variable).subs(variable, endpoint))
    sign = bounded_assumption_sign(derivative)
    required = 1 if lower else -1
    if sign != required:
        return None
    # For an upper endpoint reverse orientation, which amounts to replacing
    # phi' by -phi' in the Watson endpoint recurrence.
    orient = sp.S.One if lower else -sp.S.One
    phi_prime = analytic_powsimp(orient * sp.diff(phase, variable))
    coeff = analytic_powsimp(amplitude / phi_prime)
    pieces = []
    for _ in range(terms):
        pieces.append(analytic_powsimp(coeff.subs(variable, endpoint)))
        coeff = analytic_powsimp(sp.diff(coeff, variable) / phi_prime)
    body = sp.Add(*(piece / parameter ** (i + 1) for i, piece in enumerate(pieces)))
    result = analytic_powsimp(
        prefactor * sp.exp(-parameter * phase.subs(variable, endpoint)) * body
    )
    condition = sp.Gt(derivative, 0) if lower else sp.Lt(derivative, 0)
    return result, (condition,)


def _first_nonzero_derivative_order(
    phase: sp.Expr,
    variable: sp.Symbol,
    location: sp.Expr,
    *,
    max_order: int = 12,
) -> tuple[int, sp.Expr] | None:
    for order in range(1, max_order + 1):
        value = sp.simplify(
            analytic_powsimp(sp.diff(phase, variable, order).subs(variable, location))
        )
        if value == 0:
            continue
        sign = bounded_assumption_sign(value)
        if sign in (-1, 1) or value.is_zero is False:
            return order, value
        return None
    return None


def _generalized_moment(
    power: int,
    order: int,
    coefficient: sp.Expr,
    *,
    half_line: bool,
) -> sp.Expr:
    if not half_line and power % 2:
        return sp.S.Zero
    factor = sp.S.One if half_line else sp.Integer(2)
    return analytic_powsimp(
        factor
        * sp.gamma(sp.Rational(power + 1, order))
        / (order * coefficient ** sp.Rational(power + 1, order))
    )


def _degenerate_local_expansion(
    prefactor: sp.Expr,
    amplitude: sp.Expr,
    phase: sp.Expr,
    variable: sp.Symbol,
    location: sp.Expr,
    parameter: sp.Symbol,
    terms: int,
    *,
    half_line: bool = False,
    lower: bool = True,
) -> tuple[sp.Expr, tuple[sp.Expr, ...], int] | None:
    """Expand an even-order interior saddle or stationary endpoint."""

    first = _first_nonzero_derivative_order(phase, variable, location)
    if first is None:
        return None
    order, derivative = first
    if half_line:
        oriented = derivative if lower else (-1) ** order * derivative
        if bounded_assumption_sign(oriented) != 1:
            return None
        derivative = oriented
    else:
        if order % 2 or bounded_assumption_sign(derivative) != 1:
            return None
    coefficient = analytic_powsimp(derivative / sp.factorial(order))
    eps = sp.Dummy("eps", positive=True)
    u = sp.Dummy("u", positive=half_line, real=True)
    orientation = sp.S.One if lower else -sp.S.One
    local_x = location + orientation * eps * u
    phi0 = analytic_powsimp(phase.subs(variable, location))
    expansion_order = max(order * terms + order + 2, order + 3)
    try:
        phi_local = sp.series(
            phase.subs(variable, local_x), eps, 0, expansion_order
        ).removeO()
        leading = coefficient * eps**order * u**order
        correction = analytic_powsimp((phi_local - phi0 - leading) / eps**order)
        local_amp = amplitude.subs({variable: local_x, parameter: eps ** (-order)})
        correction_series = sp.series(
            sp.exp(-correction), eps, 0, expansion_order
        ).removeO()
        product = sp.series(
            local_amp * correction_series, eps, 0, expansion_order
        ).removeO()
    except SYMBOLIC_ERRORS:
        return None
    integrated = sp.S.Zero
    for item in sp.Add.make_args(sp.expand(product)):
        exponent = sp.sympify(item.as_powers_dict().get(eps, 0))
        if exponent.is_integer is not True or exponent < 0:
            return None
        coefficient_u = analytic_powsimp(item / eps**exponent)
        try:
            polynomial = sp.Poly(sp.expand(coefficient_u), u)
        except sp.PolynomialError:
            return None
        moment_sum = sp.S.Zero
        for (power,), coeff in polynomial.terms():
            moment_sum += coeff * _generalized_moment(
                power, order, coefficient, half_line=half_line
            )
        integrated += analytic_powsimp(moment_sum) * eps**exponent
    local = analytic_powsimp(eps * integrated)
    # Retain a bounded number of local-scale powers; zero parity coefficients
    # are naturally skipped at symmetric interior saddles.
    local = sp.series(local, eps, 0, order * terms + 2).removeO()
    result = analytic_powsimp(
        prefactor
        * sp.exp(-parameter * phi0)
        * local.xreplace({eps: parameter ** (-sp.Rational(1, order))})
    )
    condition = sp.Gt(derivative, 0)
    return result, (condition,), order


def _polynomial_global_laplace_certificate(
    phase: sp.Expr,
    amplitude: sp.Expr,
    prefactor: sp.Expr,
    variable: sp.Symbol,
    domain: sp.Interval,
    parameter: sp.Symbol,
    dominant: list[tuple[str, sp.Expr, sp.Expr]],
    terms: int,
    expression: sp.Expr,
    roots: tuple[sp.Expr, ...] | None,
) -> LaplaceRemainderCertificate:
    """Certify a narrow but useful real-polynomial Laplace theorem class."""

    try:
        sp.Poly(phase, variable)
    except sp.PolynomialError:
        return LaplaceRemainderCertificate(
            False,
            phase,
            variable,
            domain,
            (),
            tuple(item[1] for item in dominant),
            (),
            dominant[0][2] if dominant else None,
            False,
            None,
            "phase is not a polynomial in the integration variable",
        )
    if (
        roots is None
        or amplitude.has(parameter)
        or not amplitude.is_polynomial(variable)
    ):
        return LaplaceRemainderCertificate(
            False,
            phase,
            variable,
            domain,
            (),
            tuple(item[1] for item in dominant),
            (),
            dominant[0][2] if dominant else None,
            False,
            None,
            "complete critical points and a parameter-independent polynomial amplitude are required",
        )
    stationary = []
    for root in roots:
        if root.is_real is False:
            continue
        contained = _contains(domain, root)
        if contained is True:
            stationary.append(sp.sympify(root))
        elif contained is None:
            return LaplaceRemainderCertificate(
                False,
                phase,
                variable,
                domain,
                tuple(stationary),
                tuple(item[1] for item in dominant),
                (),
                dominant[0][2],
                False,
                None,
                "could not prove that a stationary point lies inside/outside the domain",
            )
    # Infinite real tails of a polynomial are coercive iff the relevant end
    # tends to +infinity. Exact SymPy limit is reliable for polynomial phases.
    coercive = True
    for end in (domain.start, domain.end):
        if end in (-sp.oo, sp.oo):
            lim = bounded_limit(phase, variable, end, allow_general=True)
            if lim is not sp.oo:
                coercive = False
    orders: list[int] = []
    for kind, location, _ in dominant:
        if kind in {"saddle", "degenerate", "degenerate-lower", "degenerate-upper"}:
            first = _first_nonzero_derivative_order(phase, variable, location)
            if first is None:
                return LaplaceRemainderCertificate(
                    False,
                    phase,
                    variable,
                    domain,
                    tuple(stationary),
                    tuple(item[1] for item in dominant),
                    tuple(orders),
                    dominant[0][2],
                    coercive,
                    None,
                    "could not determine the dominant local order",
                )
            local_order, local_derivative = first
            if kind == "degenerate-upper":
                local_derivative = analytic_powsimp(
                    (-1) ** local_order * local_derivative
                )
            if kind in {"saddle", "degenerate"} and local_order % 2:
                return LaplaceRemainderCertificate(
                    False,
                    phase,
                    variable,
                    domain,
                    tuple(stationary),
                    tuple(item[1] for item in dominant),
                    tuple(orders),
                    dominant[0][2],
                    coercive,
                    None,
                    "an interior dominant point has odd local order",
                )
            if bounded_assumption_sign(local_derivative) != 1:
                return LaplaceRemainderCertificate(
                    False,
                    phase,
                    variable,
                    domain,
                    tuple(stationary),
                    tuple(item[1] for item in dominant),
                    tuple(orders),
                    dominant[0][2],
                    coercive,
                    None,
                    "a dominant interior point is not an even-order strict minimum",
                )
            orders.append(local_order)
        else:
            orders.append(1)
    if not coercive:
        return LaplaceRemainderCertificate(
            False,
            phase,
            variable,
            domain,
            tuple(stationary),
            tuple(item[1] for item in dominant),
            tuple(orders),
            dominant[0][2],
            False,
            None,
            "an infinite tail is not polynomially coercive",
        )
    # Standard Laplace/Watson theory for polynomial phase and analytic
    # amplitude gives a full expansion. Use a conservative next local-scale
    # bound based on the slowest dominant local order.
    max_order = max(orders, default=1)
    phi0 = dominant[0][2]
    scale = analytic_powsimp(
        sp.Abs(prefactor)
        * sp.exp(-parameter * phi0)
        * parameter ** (-sp.Rational(terms + 1, max_order))
    )
    remainder = Remainder.big_o(
        scale,
        parameter,
        sp.oo,
        source="global real-polynomial Laplace remainder theorem",
    )
    record_symbolic_event("stat_laplace_certs")
    return LaplaceRemainderCertificate(
        True,
        phase,
        variable,
        domain,
        tuple(stationary),
        tuple(item[1] for item in dominant),
        tuple(orders),
        phi0,
        True,
        remainder,
        "real polynomial phase with exactly enumerated dominant minima and coercive tails",
    )


def airy_uniform_saddle_asymptotic(
    integrand: sp.Expr,
    variable: sp.Symbol,
    domain: sp.Interval | tuple[sp.Expr, sp.Expr],
    *,
    parameter: sp.Symbol,
    control_parameter: sp.Symbol,
    coalescence_value: sp.Expr = 0,
    location: sp.Expr = 0,
    terms: int = 1,
    assumptions: sp.Expr = sp.S.true,
) -> StatisticalResult:
    """Leading uniform Airy approximation at a simple cubic turning point.

    This routine covers the canonical oscillatory coalescence in which an
    integral contains ``exp(I*parameter*phase(x, mu))`` and, at ``(x0, mu0)``,
    ``phase_x = phase_xx = 0`` while ``phase_xxx`` and ``phase_xmu`` are real
    and nonzero.  With ``mu-mu0 = O(parameter**(-2/3))`` two simple stationary
    points coalesce and the local integral is uniformly represented by an Airy
    function. The general local route returns the leading CFU term.
    With ``terms=2``, a full real cubic phase and affine amplitude use
    exact Airy and Airy-prime moments.

    The full real line is required because the normalization uses the standard
    oscillatory identity

        integral exp(I*(t**3/3 + z*t)) dt = 2*pi*Ai(z).

    The local leading-term route is formal. The exact cubic route verifies
    the global phase and uses the convergent full-line oscillatory moments.
    """

    if terms not in (1, 2):
        raise ValueError("the Airy saddle expansion admits one or two terms")
    if not isinstance(domain, sp.Interval):
        domain = sp.Interval(*domain)
    if domain.start is not -sp.oo or domain.end is not sp.oo:
        raise NotImplementedError("Airy uniform saddles require the full real line")

    expression = sp.sympify(integrand)
    parameter = sp.sympify(parameter)
    control_parameter = sp.sympify(control_parameter)
    exponential = None
    phase = None
    for atom in expression.atoms(sp.exp):
        candidate = analytic_powsimp(atom.args[0] / (sp.I * parameter))
        if parameter not in candidate.free_symbols:
            exponential = atom
            phase = candidate
            break
    if exponential is None or phase is None:
        raise NotImplementedError(
            "Airy uniform saddle requires an oscillatory exp(I*parameter*phase) factor"
        )
    amplitude = analytic_powsimp(expression / exponential)
    if parameter in amplitude.free_symbols:
        raise NotImplementedError(
            "Airy leading amplitude must be parameter-independent"
        )

    at = {
        variable: sp.sympify(location),
        control_parameter: sp.sympify(coalescence_value),
    }
    first = analytic_powsimp(sp.diff(phase, variable).subs(at))
    second = analytic_powsimp(sp.diff(phase, variable, 2).subs(at))
    third = analytic_powsimp(sp.diff(phase, variable, 3).subs(at))
    unfolding = analytic_powsimp(sp.diff(phase, variable, control_parameter).subs(at))
    if first != 0 or second != 0:
        raise NotImplementedError(
            "supported Airy coalescence requires phase_x = phase_xx = 0"
        )
    cubic_sign = bounded_assumption_sign(third)
    if cubic_sign not in {-1, 1}:
        raise NotImplementedError("phase_xxx must have a proved nonzero real sign")
    if bounded_assumption_sign(unfolding) not in {-1, 1}:
        raise NotImplementedError(
            "control parameter must unfold the stationary equation linearly"
        )

    if terms == 2:
        from .uniform_transitions import cubic_saddle_transition

        record_symbolic_event("stat_coalescing_saddles")
        return cubic_saddle_transition(phase, amplitude, variable, parameter=parameter)

    # phase = phase0 + a*y**3/3 + b*(mu-mu0)*y + ...,
    # where a = phase_xxx/2.  The canonical scaling t=(p*|a|)^(1/3)y
    # produces Ai(sign(a) * b*(mu-mu0)*p^(2/3)/|a|^(1/3)).
    cubic = analytic_powsimp(third / 2)
    cubic_abs = sp.Abs(cubic)
    sign = sp.Integer(cubic_sign)
    delta = analytic_powsimp(control_parameter - coalescence_value)
    airy_argument = analytic_powsimp(
        sign
        * unfolding
        * delta
        * parameter ** sp.Rational(2, 3)
        / cubic_abs ** sp.Rational(1, 3)
    )
    phase0 = analytic_powsimp(phase.subs(variable, location))
    amplitude0 = analytic_powsimp(amplitude.subs(variable, location))
    result_expression = analytic_powsimp(
        2
        * sp.pi
        * amplitude0
        * sp.exp(sp.I * parameter * phase0)
        * sp.airyai(airy_argument)
        / (parameter * cubic_abs) ** sp.Rational(1, 3)
    )
    record_symbolic_event("stat_coalescing_saddles")
    # The Airy argument is itself a transition variable of size O(1), so it
    # must not be re-expanded by the ordinary one-parameter transseries parser.
    return StatisticalResult(
        expression=result_expression,
        parameter=parameter,
        point=sp.oo,
        method="oscillatory-airy-uniform-saddle",
        status="FORMAL",
        series=None,
        reduction=sp.Integral(expression, (variable, domain.start, domain.end)),
        integration_variable=variable,
        domain=domain,
        conditions=(sp.Ne(third, 0), sp.Ne(unfolding, 0)),
    )


def coalescing_saddle_asymptotic(
    integrand: sp.Expr,
    variable: sp.Symbol,
    domain: sp.Interval | tuple[sp.Expr, sp.Expr],
    *,
    parameter: sp.Symbol,
    control_parameter: sp.Symbol,
    coalescence_value: sp.Expr = 0,
    location: sp.Expr = 0,
    transition_symbol: sp.Symbol | None = None,
    terms: int = 2,
    assumptions: sp.Expr = sp.S.true,
    transition_bound: sp.Expr | None = None,
) -> StatisticalResult:
    """Uniform quartic transition for a symmetric pair of coalescing minima.

    The method targets the real Laplace normal form in which, at the
    coalescence, the first three x-derivatives vanish, the fourth derivative is
    positive, and the control parameter enters the quadratic term.  It uses
    ``x=x0+p^-1/4*u`` and ``mu=mu0+tau*p^-1/2`` and retains the resulting
    canonical quartic profile integrals. Supply a positive
    ``transition_bound`` for a global error bound on the supported polynomial
    family with ``abs(tau) <= transition_bound``.
    """

    if not isinstance(domain, sp.Interval):
        domain = sp.Interval(*domain)
    if domain.start is not -sp.oo or domain.end is not sp.oo:
        raise NotImplementedError(
            "quartic coalescing-saddle profiles require the full real line"
        )
    if transition_symbol is None:
        transition_symbol = sp.Dummy("tau", real=True)
    extracted = _extract_laplace_form(
        sp.sympify(integrand), variable, parameter, terms=terms
    )
    if extracted is None:
        raise NotImplementedError("coalescing saddle requires Laplace exponential form")
    prefactor, amplitude, phase, truncated_amplitude = extracted
    at = {variable: location, control_parameter: coalescence_value}
    derivs = [
        analytic_powsimp(sp.diff(phase, variable, j).subs(at)) for j in range(1, 5)
    ]
    if derivs[:3] != [0, 0, 0] or bounded_assumption_sign(derivs[3]) != 1:
        raise NotImplementedError(
            "supported coalescence requires a positive quartic normal form"
        )
    mixed = analytic_powsimp(
        sp.diff(phase, variable, 2, control_parameter, 1).subs(at) / 2
    )
    if mixed == 0:
        raise NotImplementedError(
            "control parameter does not unfold the quadratic saddle term"
        )
    if transition_bound is not None:
        from .uniform_transitions import quartic_saddle_transition

        if truncated_amplitude or not phase.is_polynomial(variable):
            raise NotImplementedError(
                "a certified quartic chart requires a polynomial phase and untruncated amplitude"
            )
        y = sp.Dummy("displacement", real=True)
        chart = sp.Poly(phase.subs(variable, location + y), y)
        q = sp.Dummy("control_displacement", real=True)
        shift = control_parameter - coalescence_value
        phase_at_center = chart.nth(0)
        if (
            sp.simplify(chart.nth(2) - mixed * shift) != 0
            or chart.nth(1) != 0
            or chart.nth(3) != 0
            or phase_at_center.is_finite is not True
            or phase_at_center.is_real is not True
        ):
            raise NotImplementedError(
                "the global phase does not have the supported quartic unfolding"
            )
        extra = sp.Add(
            *(
                coeff * (variable - location) ** degree
                for (degree,), coeff in chart.terms()
                if degree > 4
            )
        )
        result = quartic_saddle_transition(
            (prefactor * amplitude).subs(control_parameter, q + coalescence_value),
            variable,
            parameter=parameter,
            quadratic_control=q,
            quartic=chart.nth(4).subs(control_parameter, q + coalescence_value),
            quadratic_scale=mixed,
            location=location,
            higher_phase=extra.subs(control_parameter, q + coalescence_value),
            transition_bound=transition_bound,
            terms=terms,
        )
        substitution = {q: shift}
        outside = sp.exp(-parameter * phase_at_center)
        conditions = tuple(
            condition.xreplace(substitution) for condition in result.conditions
        )
        bound = result.error_bound
        if bound is not None:
            bound = replace(bound, scale=bound.scale * outside, conditions=conditions)
        remainder = result.remainder
        if remainder is not None and remainder.scale is not None:
            remainder = replace(remainder, scale=remainder.scale * outside)
        record_symbolic_event("stat_coalescing_saddles")
        floats = sp.Tuple(integrand, shift, transition_bound).atoms(sp.Float)
        return replace(
            result,
            expression=_probability_precision(
                outside * result.expression.xreplace(substitution), floats
            ),
            status="FORMAL" if floats else result.status,
            reduction=sp.Integral(integrand, (variable, domain.start, domain.end)),
            conditions=conditions,
            error_bound=None if floats else bound,
            remainder=None if floats else remainder,
        )

    eps = sp.Dummy("eps", positive=True)
    u = sp.Dummy("u", real=True)
    substitutions = {
        variable: location + eps * u,
        control_parameter: coalescence_value + transition_symbol * eps**2,
        parameter: eps**-4,
    }
    phi0_mu = analytic_powsimp(
        phase.subs(variable, location).subs(
            control_parameter, coalescence_value + transition_symbol * eps**2
        )
    )
    local_phase = analytic_powsimp((phase.subs(substitutions) - phi0_mu) / eps**4)
    try:
        q = sp.series(local_phase, eps, 0, max(2, terms + 1)).removeO()
        local_amp = sp.series(
            amplitude.subs(substitutions), eps, 0, max(1, terms)
        ).removeO()
        correction = sp.series(sp.exp(-q), eps, 0, max(1, terms)).removeO()
        product = sp.series(local_amp * correction, eps, 0, max(1, terms)).removeO()
    except SYMBOLIC_ERRORS as exc:
        raise NotImplementedError(
            "could not form quartic transition expansion"
        ) from exc
    pieces = []
    for j in range(terms):
        coeff = analytic_powsimp(sp.expand(product).coeff(eps, j))
        if coeff == 0:
            continue
        pieces.append(eps ** (j + 1) * sp.Integral(coeff, (u, -sp.oo, sp.oo)))
    if not pieces:
        raise NotImplementedError("empty coalescing-saddle transition expansion")
    outside = analytic_powsimp(
        prefactor.subs(parameter, eps**-4) * sp.exp(-(eps**-4) * phi0_mu)
    )
    expression_eps = analytic_powsimp(outside * sp.Add(*pieces))
    expression = expression_eps.xreplace({eps: parameter ** (-sp.Rational(1, 4))})
    expression = expression.xreplace(
        {
            transition_symbol: (control_parameter - coalescence_value)
            * sp.sqrt(parameter)
        }
    )
    record_symbolic_event("stat_coalescing_saddles")
    # The canonical quartic profile integrals are already the uniform
    # asymptotic representation. Passing them through the ordinary one-scale
    # transseries parser asks SymPy to series-expand unevaluated integrals and
    # can trigger expensive Meijer-G integration without strengthening the
    # formal certificate.
    return StatisticalResult(
        expression=expression,
        parameter=parameter,
        point=sp.oo,
        method="laplace-coalescing-quartic",
        status="FORMAL",
        series=None,
        reduction=sp.Integral(integrand, (variable, domain.start, domain.end)),
        integration_variable=variable,
        domain=domain,
        conditions=(sp.Gt(derivs[3], 0), sp.Ne(mixed, 0)),
    )


def laplace_asymptotic_integral(
    integrand: sp.Expr,
    variable: sp.Symbol,
    domain: sp.Interval | tuple[sp.Expr, sp.Expr],
    *,
    parameter: sp.Symbol,
    point: sp.Expr = sp.oo,
    terms: int = 4,
    certify: bool = True,
    assumptions: sp.Expr = sp.S.true,
    _extracted_form: tuple[sp.Expr, sp.Expr, sp.Expr, bool] | None = None,
) -> StatisticalResult:
    """Expand a one-dimensional Laplace integral at ``parameter -> +oo``.

    Supported geometries include nondegenerate and even-order degenerate
    interior minima plus monotone/stationary finite endpoints.  When ``certify``
    is true, real polynomial phases are checked against a global Laplace
    theorem class; otherwise the local expansion remains formal.
    """

    assumptions = normalize_assumptions(assumptions)
    integrand = sp.refine(sp.sympify(integrand), assumptions)
    if point is not sp.oo:
        raise NotImplementedError("Laplace asymptotics target parameter -> +oo")
    if terms < 1:
        raise ValueError("terms must be positive")
    if not isinstance(variable, sp.Symbol) or not isinstance(parameter, sp.Symbol):
        raise TypeError("variable and parameter must be symbols")
    if variable == parameter:
        raise ValueError("the Laplace parameter cannot be an integration variable")
    if (
        assumptions is sp.false
        or parameter.is_nonpositive
        or parameter.is_real is False
    ):
        raise ValueError("the Laplace parameter must admit a positive real limit")
    if not isinstance(domain, sp.Interval):
        domain = sp.Interval(*domain)
    if domain.has(parameter):
        raise NotImplementedError(
            "normalise moving integration bounds before Laplace expansion"
        )
    extracted = _extracted_form
    if extracted is None:
        extracted = _extract_laplace_form(integrand, variable, parameter, terms=terms)
    if extracted is None:
        raise NotImplementedError(
            "integrand is not a supported A(x,p)*exp(-p*phi(x)) Laplace form"
        )
    prefactor, amplitude, phase, truncated_amplitude = extracted
    # Principal-branch logarithms arising from positive lattice/Stirling
    # factors can be expanded exactly on the open integration interval.  This
    # keeps the phase branch-correct while exposing entropy derivatives such as
    # log(x/(1-x)) to the stationary-point solver.
    interior_assumptions = normalize_assumptions(
        sp.And(assumptions, _interior_domain_assumptions(domain, variable))
    )
    phase = analytic_powsimp(sp.expand(power_expand_exact(phase, interior_assumptions)))

    derivative = sp.simplify(analytic_powsimp(sp.diff(phase, variable)))
    complete_roots = _polynomial_stationary_points(phase, variable)
    if complete_roots is None:
        stationary = (
            bounded_solve_one(sp.Eq(derivative, 0), variable, allow_general=True) or ()
        )
    else:
        stationary = complete_roots
    local_candidates: list[tuple[str, sp.Expr, sp.Expr]] = []
    for candidate in stationary:
        if _contains(domain, candidate) is not True:
            continue
        if candidate == domain.start or candidate == domain.end:
            continue
        first = _first_nonzero_derivative_order(phase, variable, candidate)
        if first is None:
            continue
        order, derivative_value = first
        if order % 2 == 0 and bounded_assumption_sign(derivative_value) == 1:
            kind = "saddle" if order == 2 else "degenerate"
            local_candidates.append(
                (kind, candidate, analytic_powsimp(phase.subs(variable, candidate)))
            )

    if domain.start not in (-sp.oo, sp.oo):
        slope = analytic_powsimp(derivative.subs(variable, domain.start))
        slope_sign = bounded_assumption_sign(slope)
        if slope_sign == 1:
            local_candidates.append(
                (
                    "lower",
                    domain.start,
                    analytic_powsimp(phase.subs(variable, domain.start)),
                )
            )
        elif slope == 0:
            first = _first_nonzero_derivative_order(phase, variable, domain.start)
            if first is not None and bounded_assumption_sign(first[1]) == 1:
                local_candidates.append(
                    (
                        "degenerate-lower",
                        domain.start,
                        analytic_powsimp(phase.subs(variable, domain.start)),
                    )
                )
    if domain.end not in (-sp.oo, sp.oo):
        slope = analytic_powsimp(derivative.subs(variable, domain.end))
        slope_sign = bounded_assumption_sign(slope)
        if slope_sign == -1:
            local_candidates.append(
                (
                    "upper",
                    domain.end,
                    analytic_powsimp(phase.subs(variable, domain.end)),
                )
            )
        elif slope == 0:
            first = _first_nonzero_derivative_order(phase, variable, domain.end)
            if first is not None:
                order, value = first
                oriented = analytic_powsimp((-1) ** order * value)
                if bounded_assumption_sign(oriented) == 1:
                    local_candidates.append(
                        (
                            "degenerate-upper",
                            domain.end,
                            analytic_powsimp(phase.subs(variable, domain.end)),
                        )
                    )
    if not local_candidates:
        raise NotImplementedError(
            "no supported nondegenerate saddle or monotone endpoint was found"
        )

    dominant = [local_candidates[0]]
    best_value = local_candidates[0][2]
    for item in local_candidates[1:]:
        difference = analytic_powsimp(item[2] - best_value)
        if difference == 0:
            dominant.append(item)
            continue
        sign = bounded_assumption_sign(difference)
        if sign == -1:
            dominant = [item]
            best_value = item[2]
        elif sign == 1:
            continue
        else:
            raise NotImplementedError(
                "dominant Laplace points have unresolved phase ordering"
            )

    contributions = []
    conditions: list[sp.Expr] = []
    methods = []
    for kind, location, _ in dominant:
        if kind == "saddle":
            expanded = _interior_saddle_expansion(
                prefactor, amplitude, phase, variable, location, parameter, terms
            )
            metric = "stat_laplace_saddles"
            method = "laplace-interior-saddle"
        elif kind == "degenerate":
            degenerate = _degenerate_local_expansion(
                prefactor, amplitude, phase, variable, location, parameter, terms
            )
            expanded = None if degenerate is None else degenerate[:2]
            metric = "stat_degenerate_saddles"
            local_order = None if degenerate is None else degenerate[2]
            method = (
                "laplace-degenerate-saddle"
                if local_order is None
                else f"laplace-degenerate-saddle-order-{local_order}"
            )
        elif kind in {"degenerate-lower", "degenerate-upper"}:
            degenerate = _degenerate_local_expansion(
                prefactor,
                amplitude,
                phase,
                variable,
                location,
                parameter,
                terms,
                half_line=True,
                lower=kind == "degenerate-lower",
            )
            expanded = None if degenerate is None else degenerate[:2]
            metric = "stat_degenerate_saddles"
            local_order = None if degenerate is None else degenerate[2]
            side = "lower" if kind == "degenerate-lower" else "upper"
            method = f"laplace-{side}-degenerate-endpoint-order-{local_order}"
        else:
            expanded = _endpoint_expansion(
                prefactor,
                amplitude,
                phase,
                variable,
                location,
                parameter,
                terms,
                lower=kind == "lower",
            )
            metric = "stat_laplace_endpoints"
            method = (
                "laplace-lower-endpoint"
                if kind == "lower"
                else "laplace-upper-endpoint"
            )
        if expanded is None:
            raise NotImplementedError("dominant Laplace point could not be expanded")
        expression, local_conditions = expanded
        contributions.append(expression)
        conditions.extend(local_conditions)
        methods.append(method)
        record_symbolic_event(metric)

    expression = analytic_powsimp(sp.Add(*contributions))
    method = methods[0] if len(methods) == 1 else "laplace-co-dominant-points"
    real_laplace_problem = (
        parameter.is_positive is True
        and variable.is_real is True
        and phase.is_real is True
    )
    certificate = (
        _polynomial_global_laplace_certificate(
            phase,
            amplitude,
            prefactor,
            variable,
            domain,
            parameter,
            dominant,
            terms,
            expression,
            complete_roots,
        )
        if certify and not truncated_amplitude and real_laplace_problem
        else None
    )
    certified = certificate is not None and certificate.certified
    return _result_from_expression(
        expression,
        parameter,
        point,
        terms,
        method=method,
        status="CERTIFIED" if certified else "FORMAL",
        reduction=sp.Integral(integrand, (variable, domain.start, domain.end)),
        integration_variable=variable,
        domain=domain,
        conditions=tuple(dict.fromkeys((*conditions, *sp.And.make_args(assumptions)))),
        remainder=certificate.remainder if certified else None,
        certificate=certificate,
    )


@dataclass(frozen=True)
class _ContinuousStatProblem:
    observable: sp.Expr
    rv: RandomSymbol
    domain: sp.Set
    parameter: sp.Symbol
    point: sp.Expr
    terms: int
    prefer_laplace: bool
    allow_exact_special: bool
    reduction_integrand: sp.Expr
    variable: sp.Symbol
    reduction: sp.Expr
    assumptions: sp.Basic


def _continuous_route_construct(
    route: str, p: _ContinuousStatProblem
) -> StatisticalResult | None:
    if route == "exact-density":
        if p.prefer_laplace:
            return None
        exact = _evaluate_reduction(p.reduction, assumptions=p.assumptions)
        if exact is None:
            return None
        usable = _finite_asymptotic_series(
            exact, p.parameter, p.point, p.terms, complete=True
        )
        if usable is None and not p.allow_exact_special:
            return None
        return _result_from_expression(
            exact,
            p.parameter,
            p.point,
            p.terms,
            method="density-exact-integral",
            status="EXACT",
            reduction=p.reduction,
            integration_variable=p.variable,
            domain=p.domain,
        )
    if route == "moving-domain-laplace":
        transformed = _moving_domain_transform(
            p.reduction_integrand, p.variable, p.domain, p.parameter, p.point
        )
        if transformed is None:
            return None
        transformed, new_variable, new_domain, rule = transformed
        try:
            result = laplace_asymptotic_integral(
                transformed,
                new_variable,
                new_domain,
                parameter=p.parameter,
                point=p.point,
                terms=p.terms,
            )
        except NotImplementedError:
            return None
        return StatisticalResult(
            result.expression,
            result.parameter,
            result.point,
            "moving-domain/" + result.method,
            result.status,
            result.series,
            p.reduction,
            new_variable,
            new_domain,
            rule,
            result.conditions,
            result.remainder,
            result.certificate,
        )
    if route == "laplace":
        if not isinstance(p.domain, sp.Interval):
            return None
        try:
            result = laplace_asymptotic_integral(
                p.reduction_integrand,
                p.variable,
                p.domain,
                parameter=p.parameter,
                point=p.point,
                terms=p.terms,
            )
        except NotImplementedError:
            return None
        return StatisticalResult(
            result.expression,
            result.parameter,
            result.point,
            result.method,
            result.status,
            result.series,
            p.reduction,
            p.variable,
            p.domain,
            None,
            result.conditions,
            result.remainder,
            result.certificate,
        )
    raise ValueError(f"unknown continuous statistical theorem route: {route}")


_CONTINUOUS_ROUTES = TheoremRegistry()
for _priority, (_route, _strength) in enumerate(
    (
        ("exact-density", CertificationStrength.EXACT),
        ("moving-domain-laplace", CertificationStrength.CERTIFIED),
        ("laplace", CertificationStrength.CERTIFIED),
    )
):
    _CONTINUOUS_ROUTES.register(
        Theorem(
            name=f"probability:{_route}",
            family="probability-continuous",
            applicability=lambda _problem: True,
            hypotheses=lambda _problem: (),
            constructor=lambda problem, route=_route: _continuous_route_construct(
                route, problem
            ),
            certification=_strength,
            priority=_priority,
        )
    )


def _continuous_statistical_route(
    observable: sp.Expr,
    rv: RandomSymbol,
    domain: sp.Set,
    parameter: sp.Symbol,
    point: sp.Expr,
    terms: int,
    *,
    prefer_laplace: bool,
    allow_exact_special: bool,
    assumptions: sp.Basic = sp.S.true,
) -> StatisticalResult:
    """Dispatch a continuous statistical reduction through the theorem registry."""
    reduction_integrand, variable = _continuous_reduction(observable, rv, domain)
    reduction = _set_integral(reduction_integrand, variable, domain)
    if isinstance(reduction, sp.Integral):
        obstructed, value = _rational_integral_obstruction(reduction, assumptions)
        if obstructed:
            if value is None:
                return StatisticalResult(
                    reduction,
                    parameter,
                    point,
                    "density-reduction",
                    "UNKNOWN",
                    reduction=reduction,
                    integration_variable=variable,
                    domain=domain,
                )
            return _result_from_expression(
                value,
                parameter,
                point,
                terms,
                method="density-improper-integral",
                status="EXACT",
                reduction=reduction,
                integration_variable=variable,
                domain=domain,
            )
    problem = _ContinuousStatProblem(
        observable,
        rv,
        domain,
        parameter,
        point,
        terms,
        prefer_laplace,
        allow_exact_special,
        reduction_integrand,
        variable,
        reduction,
        assumptions,
    )
    context = AsymptoticContext(parameter, point=point)
    for decision in _CONTINUOUS_ROUTES.candidates(problem, context=context):
        result = decision.theorem.constructor(problem)
        if result is not None:
            return result
    return StatisticalResult(
        reduction,
        parameter,
        point,
        "density-reduction",
        "UNKNOWN",
        None,
        reduction,
        variable,
        domain,
    )


def _discrete_statistical_route(
    observable: sp.Expr,
    rv: RandomSymbol,
    domain: sp.Set,
    parameter: sp.Symbol,
    point: sp.Expr,
    terms: int,
    *,
    sum_method: str = "auto",
    assumptions=sp.true,
) -> StatisticalResult:
    """Dispatch one discrete expectation or probability to exact, sum, Stirling, or lattice-saddle machinery."""
    observed, pmf, variable = _discrete_components(observable, rv)
    pmf = _restrict_piecewise_to_support(pmf, domain, variable)
    summand = analytic_powsimp(observed * pmf)
    reduction = _set_sum(summand, variable, domain)
    exact = (
        _evaluate_reduction(reduction, assumptions=assumptions)
        if sum_method in {"auto", "exact", "pmf"}
        else None
    )
    if exact is not None and sum_method in {"auto", "exact", "pmf"}:
        return _result_from_expression(
            exact,
            parameter,
            point,
            terms,
            method="pmf-exact-sum",
            status="EXACT",
            reduction=reduction,
            integration_variable=variable,
            domain=domain,
        )
    if isinstance(reduction, sp.Sum) and len(reduction.limits) == 1:
        from .sums import _sum_impl

        _, lower, upper = reduction.limits[0]
        requested = sum_method if sum_method in SUM_METHODS else "auto"
        saddle_summand = summand
        normalization = None
        if requested in {"auto", "saddle"} and pmf.has(
            sp.factorial, sp.gamma, sp.binomial
        ):
            from .stirling import normalize_positive_pmf

            support_assumptions = sp.And(
                assumptions, _support_assumptions(domain, variable)
            )
            try:
                normalization = normalize_positive_pmf(
                    pmf,
                    variable=variable,
                    parameter=parameter,
                    point=point,
                    terms=max(2, terms),
                    assumptions=support_assumptions,
                )
            except (ValueError, NotImplementedError):
                normalization = None
            else:
                saddle_summand = analytic_powsimp(observed * normalization.expression)
                record_symbolic_event("stat_stirling_routes")

        if normalization is not None and observed == 1:
            distribution = rv.pspace.distribution
            if (
                type(distribution).__name__ == "BinomialDistribution"
                and len(distribution.args) >= 4
            ):
                count, success_probability, success_value, failure_value = (
                    distribution.args[:4]
                )
                bounds = _discrete_bounds(domain)
                if bounds is not None and success_value == 1 and failure_value == 0:
                    from .binomial_lattice import binomial_lattice_tail_expansion

                    try:
                        lattice_tail = binomial_lattice_tail_expansion(
                            normalization,
                            variable=variable,
                            parameter=parameter,
                            probability=success_probability,
                            lower=bounds[0],
                            upper=bounds[1],
                            count=count,
                            terms=terms,
                        )
                    except (ValueError, TypeError, NotImplementedError):
                        lattice_tail = None
                    if lattice_tail is not None:
                        record_symbolic_event("binomial_tail_routes")
                        result = _result_from_expression(
                            lattice_tail.expression,
                            parameter,
                            point,
                            terms,
                            method=f"pmf/stirling+binomial-lattice-{lattice_tail.side}-endpoint",
                            status="CERTIFIED",
                            reduction=reduction,
                            integration_variable=variable,
                            domain=domain,
                            conditions=lattice_tail.conditions,
                            remainder=lattice_tail.remainder,
                            certificate=lattice_tail.certificate,
                        )
                        return replace(result, normalization=lattice_tail)

        result = _sum_impl(
            saddle_summand,
            variable,
            lower,
            upper,
            parameter=parameter,
            point=point,
            terms=terms,
            method=requested,
            normalization=normalization,
            assumptions=assumptions,
        )
        if result.status != "UNKNOWN":
            status = result.status
            method_name = "pmf/" + result.method
            remainder = result.remainder
            if normalization is not None:
                # The Stieltjes bound is pointwise and exact, but lifting it
                # through an entire moving lattice sum requires a separate
                # uniform theorem.  Until that theorem is proved, retain the
                # useful normalized saddle expansion but do not overstate the
                # overall sum as certified.
                if status in {"EXACT", "CERTIFIED"}:
                    status = "FORMAL"
                    remainder = None
                method_name = "pmf/stirling+" + result.method
            return StatisticalResult(
                result.expression,
                parameter,
                point,
                method_name,
                status,
                result.series,
                reduction,
                variable,
                domain,
                None,
                result.conditions,
                remainder,
                result.certificate
                if isinstance(result.certificate, LaplaceRemainderCertificate)
                else None,
                normalization,
            )
    return StatisticalResult(
        reduction,
        parameter,
        point,
        "pmf-reduction",
        "UNKNOWN",
        None,
        reduction,
        variable,
        domain,
    )


def expectation(
    expr: sp.Expr,
    random_symbol: RandomSymbol | None = None,
    *,
    parameter: sp.Symbol,
    point: sp.Expr = sp.oo,
    direction: Literal["+", "-"] | None = None,
    terms: int = 4,
    method: Literal[
        "auto",
        "exact",
        "density",
        "pmf",
        "laplace",
        "sum",
        "series",
        "summation-by-parts",
        "saddle",
        "euler-maclaurin",
        "mellin",
        "riemann",
        "zeilberger",
        "poisson",
        "oscillatory",
    ] = "auto",
    bindings: dict[object, object] | None = None,
    condition: sp.Expr | None = None,
    assumptions: sp.Expr = sp.S.true,
) -> StatisticalResult:
    """Compute the asymptotic expectation of ``expr``.

    The first argument is always the expression being averaged and may depend
    on one or more SymPy random variables. ``bindings`` may map ordinary SymPy
    symbols in that expression to ``RandomSymbol`` objects; ``condition`` forms
    a scalar conditional expectation on the original law's support when
    the conditioning mass is provably positive. The conditional route
    evaluates the exact ratio of the restricted moment and event mass.
    ``auto`` first asks SymPy for the exact joint expectation. If that route does
    not settle the problem, the package provides density/PMF and
    Laplace/saddle fallbacks for a single random variable; ``random_symbol`` can
    disambiguate that fallback. ``laplace`` skips exact integration after density
    reduction so concentration asymptotics can be inspected directly.
    """

    assumptions = normalize_assumptions(assumptions)
    if assumptions is sp.S.false:
        raise ValueError("expectation assumptions must admit a parameter value")
    point = sp.sympify(point)
    chart = StatisticalLimit.from_query(parameter, point, direction, assumptions)
    if isinstance(terms, bool) or not isinstance(terms, (int, sp.Integer)) or terms < 1:
        raise ValueError("terms must be a positive integer")
    expr = sp.refine(
        _prepare_statistical_query(
            expr,
            bindings=bindings,
            random_symbol=random_symbol,
            method=method,
            label="expectation",
        ),
        assumptions,
    )
    if condition is not None:
        condition = _apply_random_bindings(condition, bindings)
    if chart is not None:
        result = expectation(
            chart.normalize(expr),
            chart.normalize(random_symbol),
            parameter=chart.scale,
            terms=terms,
            method=method,
            condition=chart.normalize(condition),
            assumptions=chart.hypotheses(assumptions),
        )
        return chart.restore_result(result, assumptions)
    if condition is not None:
        if condition is not sp.S.true and (
            _random_symbols(condition) or _decide(condition, assumptions) is not True
        ):
            return _conditional_expectation(
                expr,
                condition,
                random_symbol,
                parameter,
                point,
                terms,
                method,
                assumptions,
            )
    if not _random_symbols(expr) and _defined_extended_value(expr):
        return _result_from_expression(
            expr,
            parameter,
            point,
            terms,
            method="deterministic-expectation",
            status="EXACT",
            conditions=() if assumptions is sp.true else (assumptions,),
        )
    # Exact SymPy expectation can handle products of multiple random variables.
    # Resolve a single RV only when we actually need the one-dimensional
    # density/PMF fallback.  This is important for covariance and joint moments.
    if method in {"auto", "exact"}:
        exact = _try_exact_expectation(expr, assumptions)
        if exact is not None:
            return _result_from_expression(
                exact,
                parameter,
                point,
                terms,
                method="exact-expectation",
                status="EXACT",
                conditions=() if assumptions is sp.S.true else (assumptions,),
            )
        if method == "exact":
            return StatisticalResult(
                E(expr, evaluate=False),
                parameter,
                point,
                "exact-expectation",
                "UNKNOWN",
            )

    if random_symbol is not None and any(
        symbol != random_symbol for symbol in _random_symbols(expr)
    ):
        raise ValueError(
            "the selected scalar route cannot integrate other random variables"
        )
    rv = _resolve_random_symbol(expr, random_symbol)
    support = _support(rv)
    kind = _probability_space_kind(rv)
    _validate_route_method(method, kind)
    if kind == "continuous":
        if method == "series":
            integrand, variable = _continuous_reduction(expr, rv, support)
            reduction = _set_integral(integrand, variable, support)
            result = _window_result(
                expr, rv, reduction, support, parameter, point, terms, assumptions
            )
            return result or StatisticalResult(
                reduction,
                parameter,
                point,
                "density-series",
                "UNKNOWN",
                reduction=reduction,
                integration_variable=variable,
                domain=support,
                conditions=() if assumptions is sp.true else (assumptions,),
            )
        result = _continuous_statistical_route(
            expr,
            rv,
            support,
            parameter,
            point,
            terms,
            prefer_laplace=method == "laplace",
            allow_exact_special=method == "density",
            assumptions=assumptions,
        )
        if assumptions is not sp.S.true:
            result = replace(result, conditions=(*result.conditions, assumptions))
        return result
    result = _discrete_statistical_route(
        expr,
        rv,
        support,
        parameter,
        point,
        terms,
        sum_method=method,
        assumptions=assumptions,
    )
    return replace(
        result,
        conditions=tuple(
            dict.fromkeys((*result.conditions, *sp.And.make_args(assumptions)))
        ),
    )


def probability(
    event: sp.Expr,
    random_symbol: RandomSymbol | None = None,
    *,
    parameter: sp.Symbol,
    point: sp.Expr = sp.oo,
    direction: Literal["+", "-"] | None = None,
    terms: int = 4,
    method: Literal[
        "auto",
        "exact",
        "density",
        "pmf",
        "laplace",
        "sum",
        "series",
        "summation-by-parts",
        "saddle",
        "euler-maclaurin",
        "mellin",
        "riemann",
        "zeilberger",
        "poisson",
        "oscillatory",
    ] = "auto",
    bindings: dict[object, object] | None = None,
    condition: sp.Expr | None = None,
    assumptions: sp.Expr = sp.S.true,
) -> StatisticalResult:
    """Compute an asymptotic probability for an event.

    ``event`` may contain a SymPy ``RandomSymbol`` directly or use ordinary
    symbols mapped through ``bindings``. Scalar affine comparisons and their
    Boolean combinations are evaluated on the original support. Conditional
    probabilities require a provably positive conditioning probability.
    Fixed affine comparisons of independent Gaussian variables can use
    SymPy's joint reduction. Other unsupported events return ``UNKNOWN``.
    """

    assumptions = normalize_assumptions(assumptions)
    if assumptions is sp.S.false:
        raise ValueError("probability assumptions must admit a parameter value")
    conditions = () if assumptions is sp.S.true else sp.And.make_args(assumptions)
    point = sp.sympify(point)
    chart = StatisticalLimit.from_query(parameter, point, direction, assumptions)
    if isinstance(terms, bool) or not isinstance(terms, (int, sp.Integer)) or terms < 1:
        raise ValueError("terms must be a positive integer")
    event = _prepare_statistical_query(
        event,
        bindings=bindings,
        random_symbol=random_symbol,
        method=method,
        label="probability",
    )
    if condition is not None:
        condition = _apply_random_bindings(condition, bindings)
    if chart is not None:
        result = probability(
            chart.normalize(event),
            chart.normalize(random_symbol),
            parameter=chart.scale,
            terms=terms,
            method=method,
            condition=chart.normalize(condition),
            assumptions=chart.hypotheses(assumptions),
        )
        return chart.restore_result(result, assumptions)
    if (
        condition is not None
        and not _random_symbols(condition)
        and (_decide(condition, assumptions) is True)
    ):
        condition = None
    observed = event if condition is None else sp.And(event, condition)
    symbols = (
        _random_symbols(sp.Tuple(event, condition))
        if condition is not None
        else _random_symbols(event)
    )
    rv = random_symbol if random_symbol is not None else symbols[0] if symbols else None
    floats = event.atoms(sp.Float)
    if condition is not None:
        floats |= condition.atoms(sp.Float)
    if rv is not None:
        floats |= rv.atoms(sp.Float)

    def unknown(reduction=None, variable=None, domain=None):
        expression = (
            P(event, given_condition=condition, evaluate=False)
            if reduction is None
            else reduction
        )
        return StatisticalResult(
            expression,
            parameter,
            point,
            "event-reduction",
            "UNKNOWN",
            reduction=reduction,
            integration_variable=variable,
            domain=domain,
            conditions=conditions,
        )

    def exact(value, route, reduction=None, variable=None, domain=None):
        record_symbolic_event("stat_exact_reductions")
        if value.has(sp.erf):
            value = sp.expand(value.rewrite(sp.erfc))
        value = _probability_precision(value, floats)
        result = _result_from_expression(
            value,
            parameter,
            point,
            terms,
            method=route,
            status="EXACT",
            reduction=reduction,
            integration_variable=variable,
            domain=domain,
            conditions=conditions,
        )
        return (
            replace(result, series=None) if value.is_Float and value.is_zero else result
        )

    if rv is None and condition is None:
        decision = _decide(event, assumptions)
        if decision is not None:
            return exact(sp.Integer(decision), "deterministic-event")
    if len(symbols) > 1 or (symbols and rv != symbols[0]):
        if method in {"auto", "exact"} and condition is None:
            value = _try_exact_probability(event, assumptions)
            if value is not None:
                return exact(value, "exact-probability")
        return unknown()
    try:
        kind = _probability_space_kind(rv) if rv is not None else None
    except NotImplementedError:
        return unknown()
    if kind is None:
        return unknown()
    _validate_route_method(method, kind)
    # Lift floating bounds for set comparisons. In particular, an exactly
    # represented floating integer is still a member of the counting lattice.
    bound_expression = event if condition is None else sp.Tuple(event, condition)
    bound_floats = {
        value: sp.Rational(value)
        for value in bound_expression.xreplace({rv: rv.symbol}).atoms(sp.Float)
    }
    bound_floats[rv] = rv
    event_set = _event_domain(observed.xreplace(bound_floats), rv, assumptions)
    if event_set is None:
        return unknown()
    try:
        reduction, variable, domain = _event_measure_reduction(
            event_set, rv, kind, assumptions
        )
    except NotImplementedError:
        return unknown()
    if condition is not None:
        conditioning_set = _event_domain(
            condition.xreplace(bound_floats), rv, assumptions
        )
        if conditioning_set is None:
            return unknown()
        try:
            denominator = _conditioning_reduction(
                conditioning_set, rv, kind, assumptions
            )
            if not denominator[-1]:
                return unknown()
            numerator_value = _evaluate_probability(reduction, rv, assumptions)
            result = _conditional_ratio(
                numerator=reduction,
                numerator_value=numerator_value,
                variable=variable,
                domain=domain,
                denominator=denominator,
                observable=sp.S.One,
                rv=rv,
                parameter=parameter,
                point=point,
                terms=terms,
                method=method,
                assumptions=assumptions,
                floats=floats,
                label="conditional-probability",
            )
        except NotImplementedError:
            return unknown()
        return result or unknown(reduction / denominator[0], variable, domain)
    if variable is None:
        route = "empty-event" if reduction == 0 else "support-event"
        return exact(reduction, route)
    if kind == "continuous" and reduction == 0:
        route = (
            "continuous-point-event"
            if isinstance(event_set, sp.FiniteSet)
            else "empty-event"
        )
        return exact(reduction, route, reduction, variable, domain)
    if (
        kind == "continuous"
        and isinstance(domain, sp.Interval)
        and (
            method == "series"
            or (
                method == "auto"
                and isinstance(rv.pspace.distribution, NormalDistribution)
            )
        )
    ):
        window = _window_result(
            sp.S.One, rv, reduction, domain, parameter, point, terms, assumptions
        )
        if window is not None:
            return _with_probability_precision(window, floats)
        if method == "series":
            tail = _gaussian_tail_component(
                reduction, rv, parameter, point, terms, assumptions
            )
            if tail is not None:
                return _with_probability_precision(tail, floats)
            return unknown(reduction, variable, domain)
    if kind == "discrete" and method == "series":
        window = _window_result(
            sp.S.One, rv, reduction, domain, parameter, point, terms, assumptions
        )
        if window is not None:
            return _with_probability_precision(window, floats)
    native = None
    if method in {"auto", "exact", "density", "pmf"}:
        value = _evaluate_probability(reduction, rv, assumptions)
        if value is not None:
            if kind == "continuous":
                route = "density-exact-integral"
            else:
                route = "pmf-exact-sum"
            native = exact(value, route, reduction, variable, domain)
            if (
                method != "auto"
                or native.series is not None
                or value.is_number
                or value.has(sp.Piecewise)
            ):
                return native
        if method == "exact":
            return unknown(reduction, variable, domain)

    # Only an unguarded single interval or lattice range may enter a theorem.
    try:
        if (
            kind == "continuous"
            and isinstance(reduction, sp.Integral)
            and isinstance(domain, sp.Interval)
        ):
            result = _continuous_statistical_route(
                sp.S.One,
                rv,
                domain,
                parameter,
                point,
                terms,
                prefer_laplace=True,
                allow_exact_special=False,
                assumptions=assumptions,
            )
            if result.status != "UNKNOWN":
                bound = result.error_bound
                if result.status == "CERTIFIED" and bound is None:
                    tail = _gaussian_tail_component(
                        reduction, rv, parameter, point, terms, assumptions
                    )
                    if tail is not None and tail.error_bound is not None:
                        bound = tail.error_bound.include_defect(
                            tail.expression - result.expression
                        )
                return _with_probability_precision(
                    replace(
                        result,
                        error_bound=bound,
                        conditions=tuple(
                            dict.fromkeys((*conditions, *result.conditions))
                        ),
                    ),
                    floats,
                )
        if kind == "discrete" and isinstance(reduction, sp.Sum):
            result = _discrete_statistical_route(
                sp.S.One,
                rv,
                domain,
                parameter,
                point,
                terms,
                sum_method=method,
                assumptions=assumptions,
            )
            if result.status != "UNKNOWN":
                return _with_probability_precision(
                    replace(result, conditions=(*conditions, *result.conditions)),
                    floats,
                )
    except NotImplementedError:
        pass
    if native is not None:
        return native
    if (
        method == "laplace"
        and (value := _evaluate_probability(reduction, rv, assumptions)) is not None
    ):
        return exact(value, "density-exact-integral", reduction, variable, domain)
    return unknown(reduction, variable, domain)
