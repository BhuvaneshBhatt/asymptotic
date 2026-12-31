"""High-level statistical asymptotic transforms built from probability primitives."""

from __future__ import annotations

from dataclasses import dataclass, replace

import sympy as sp
from funcprops import normalize_assumptions
from sympy.core.evalf import prec_to_dps
from sympy.core.relational import Relational
from sympy.stats import density
from sympy.stats.crv import SingleContinuousPSpace
from sympy.stats.crv_types import (
    ExponentialDistribution,
    NormalDistribution,
    UniformDistribution,
)
from sympy.stats.rv import RandomSymbol

from ._statistical_limit import StatisticalLimit
from ._statistical_remainders import (
    divide_expansions,
    eventual_sign,
    expansion_candidate,
    log_error_bound,
    logarithm_error,
    ratio_error_bound,
    statistical_truncation,
    sum_error,
)
from ._symbolic_policy import (
    bounded_ask,
    bounded_limit,
    bounded_simplify,
    bounded_solve_one,
)
from .context import AsymptoticContext
from .probability import (
    StatisticalResult,
    _apply_random_bindings,
    _density_value,
    _positive_probability,
    _restrict_piecewise_to_support,
    _support,
    _support_assumptions,
    expectation,
    probability,
)
from .remainder import FiniteErrorBound, Remainder
from .stirling import (
    normalize_positive_pmf,
    stirling_local_mass_expansion,
    stirling_sqrt_local_mass_expansion,
)
from .transseries import transseries_from_expression


@dataclass(frozen=True)
class StatisticalTransformResult:
    expression: sp.Expr
    parameter: sp.Symbol
    point: sp.Expr
    method: str
    status: str
    sources: tuple[object, ...] = ()
    conditions: tuple[sp.Expr, ...] = ()
    remainder: Remainder | None = None
    direction: str | None = None
    error_bound: FiniteErrorBound | None = None

    def __post_init__(self):
        if self.status == "EXACT" and self.remainder is None:
            object.__setattr__(
                self, "remainder", Remainder.exact_zero(self.parameter, self.point)
            )
        if self.status == "CERTIFIED" and (
            self.remainder is None or not self.remainder.is_certified
        ):
            object.__setattr__(self, "status", "FORMAL")

    def truncation(self, terms: int | None = None):
        """Return a statistical prefix with its matching remainder."""
        return statistical_truncation(self, terms)

    @property
    def certified(self) -> bool:
        return self.status in {"EXACT", "CERTIFIED"}

    def truncate(self, terms: int | None = None) -> sp.Expr:
        return self.truncation(terms).prefix


@dataclass(frozen=True)
class LogProbabilityResult:
    """Logarithmic probability asymptotic retaining rate and prefactor pieces."""

    expression: sp.Expr
    rate: sp.Expr | None
    log_prefactor: sp.Expr | None
    parameter: sp.Symbol
    point: sp.Expr
    status: str
    probability: StatisticalResult
    conditions: tuple[sp.Basic, ...] = ()
    remainder: Remainder | None = None
    direction: str | None = None
    error_bound: FiniteErrorBound | None = None

    def truncation(self, terms: int | None = None):
        """Return a log prefix with its own error and validity conditions."""
        return statistical_truncation(self, terms)

    @property
    def certified(self) -> bool:
        return self.status in {"EXACT", "CERTIFIED"}


@dataclass(frozen=True)
class ModeResult:
    """Continuous saddle and lattice-corrected mode information."""

    expression: sp.Expr
    continuous_location: sp.Expr
    lattice_candidates: tuple[sp.Expr, ...]
    rounding_correction: sp.Expr
    parameter: sp.Symbol
    point: sp.Expr
    status: str
    method: str
    conditions: tuple[sp.Expr, ...] = ()

    @property
    def certified(self) -> bool:
        return self.status in {"EXACT", "CERTIFIED"}


def _expr(result: StatisticalResult) -> sp.Expr:
    # Exact special functions must not be run through an inappropriate
    # Poincare truncation merely because the threshold remains symbolic.
    return result.expression if result.status == "EXACT" else result.truncate()


def _undefined_center(mean):
    return mean.status == "UNKNOWN" or mean.expression in (
        sp.nan,
        sp.zoo,
        sp.oo,
        -sp.oo,
    )


def _status(*results: object) -> str:
    statuses = [getattr(r, "status", "FORMAL") for r in results]
    if statuses and all(s == "EXACT" for s in statuses):
        return "EXACT"
    if statuses and all(s in {"EXACT", "CERTIFIED"} for s in statuses):
        return "CERTIFIED"
    if any(s == "UNKNOWN" for s in statuses):
        return "UNKNOWN"
    return "FORMAL"


def _guard_terms(terms: int) -> int:
    """Return a small composition guard for cancellation-sensitive transforms."""
    if terms < 1:
        raise ValueError("terms must be positive")
    return terms + max(2, terms // 2)


def _truncate_composite(
    expression: sp.Expr, parameter: sp.Symbol, point: sp.Expr, terms: int
) -> sp.Expr:
    """Truncate a composed statistical expression only after cancellation."""
    expression = sp.expand(sp.sympify(expression))
    if parameter not in expression.free_symbols:
        return expression
    try:
        return sp.series(expression, parameter, point, terms).removeO()
    except (ValueError, TypeError, NotImplementedError):
        return expression


def _support_subset_condition(
    source: sp.Set, target: sp.Set, *, continuous=False
) -> tuple[bool | None, sp.Expr]:
    """Decide support containment and return its exact set-theoretic obligation."""
    decision = source.is_subset(target)
    if decision is True:
        return True, sp.true
    missing = source - target
    if continuous:
        try:
            if missing.measure == 0:
                return True, sp.true
        except NotImplementedError:
            pass
    if decision is False:
        return False, sp.false
    condition = sp.Eq(missing, sp.S.EmptySet, evaluate=False)
    return None, condition


def moment(
    expr: sp.Expr,
    random_symbol: RandomSymbol | None = None,
    *,
    order: int,
    parameter: sp.Symbol,
    point: sp.Expr = sp.oo,
    terms: int = 4,
    central: bool = False,
) -> StatisticalTransformResult:
    """Return a raw or central moment using the asymptotic expectation pipeline."""
    if not isinstance(order, int) or order < 0:
        raise ValueError("order must be a nonnegative integer")
    if central:
        work_terms = _guard_terms(terms)
        mean = expectation(
            expr, random_symbol, parameter=parameter, point=point, terms=work_terms
        )
        if order and _undefined_center(mean):
            return StatisticalTransformResult(
                sp.nan, parameter, point, "central-moment", "UNKNOWN", (mean,)
            )
        centered = (sp.sympify(expr) - _expr(mean)) ** order
        moment = expectation(
            centered, random_symbol, parameter=parameter, point=point, terms=work_terms
        )
        value = (
            _expr(moment)
            if moment.status == "EXACT"
            else _truncate_composite(_expr(moment), parameter, point, terms)
        )
        return StatisticalTransformResult(
            value,
            parameter,
            point,
            "central-moment",
            _status(mean, moment),
            (mean, moment),
        )
    moment = expectation(
        sp.sympify(expr) ** order,
        random_symbol,
        parameter=parameter,
        point=point,
        terms=terms,
    )
    return StatisticalTransformResult(
        _expr(moment), parameter, point, "raw-moment", moment.status, (moment,)
    )


def variance(
    expr: sp.Expr,
    random_symbol: RandomSymbol | None = None,
    *,
    parameter: sp.Symbol,
    point: sp.Expr = sp.oo,
    terms: int = 4,
) -> StatisticalTransformResult:
    """Compute variance through a guarded centered expectation.

    Centering before the final expectation avoids loss of requested precision
    when large raw moments cancel. Exact centered results are never truncated.
    """
    work_terms = _guard_terms(terms)
    mean = expectation(
        expr, random_symbol, parameter=parameter, point=point, terms=work_terms
    )
    if _undefined_center(mean):
        return StatisticalTransformResult(
            sp.nan,
            parameter,
            point,
            "variance-centered-expectation",
            "UNKNOWN",
            (mean,),
        )
    centered = (sp.sympify(expr) - _expr(mean)) ** 2
    variance = expectation(
        centered, random_symbol, parameter=parameter, point=point, terms=work_terms
    )
    out = (
        _expr(variance)
        if variance.status == "EXACT"
        else _truncate_composite(_expr(variance), parameter, point, terms)
    )
    return StatisticalTransformResult(
        out,
        parameter,
        point,
        "variance-centered-expectation",
        _status(mean, variance),
        (mean, variance),
    )


def covariance(
    left: sp.Expr,
    right: sp.Expr,
    *,
    parameter: sp.Symbol,
    point: sp.Expr = sp.oo,
    terms: int = 4,
) -> StatisticalTransformResult:
    """Compute covariance through guarded centered expectations.

    Marginal means are evaluated with guard terms and cancellation occurs
    before the final truncation, avoiding subtraction of large raw moments.
    """
    work_terms = _guard_terms(terms)
    ml = expectation(left, parameter=parameter, point=point, terms=work_terms)
    mr = expectation(right, parameter=parameter, point=point, terms=work_terms)
    if _undefined_center(ml) or _undefined_center(mr):
        return StatisticalTransformResult(
            sp.nan,
            parameter,
            point,
            "covariance-centered-expectation",
            "UNKNOWN",
            (ml, mr),
        )
    centered = (sp.sympify(left) - _expr(ml)) * (sp.sympify(right) - _expr(mr))
    covariance = expectation(
        centered, parameter=parameter, point=point, terms=work_terms
    )
    out = (
        _expr(covariance)
        if covariance.status == "EXACT"
        else _truncate_composite(_expr(covariance), parameter, point, terms)
    )
    return StatisticalTransformResult(
        out,
        parameter,
        point,
        "covariance-centered-expectation",
        _status(ml, mr, covariance),
        (ml, mr, covariance),
    )


def _native_scalar_transform(expr, random_symbol, t, *, characteristic):
    """Use exact transform formulas and real MGF convergence domains."""
    from sympy.stats.crv_types import CauchyDistribution, ExponentialDistribution
    from sympy.stats.drv_types import GeometricDistribution, PoissonDistribution

    rv = sp.sympify(expr)
    t = sp.sympify(t)
    if (
        not isinstance(rv, RandomSymbol)
        or random_symbol not in (None, rv)
        or t.is_real is not True
    ):
        return None
    law = rv.pspace.distribution
    if isinstance(law, PoissonDistribution):
        mean = law.args[0]
        if mean.is_nonnegative is not True:
            return None
        argument = sp.I * t if characteristic else t
        return sp.exp(mean * (sp.exp(argument) - 1))
    if isinstance(law, CauchyDistribution):
        center, scale = law.args
        if scale.is_positive is not True or center.is_real is not True:
            return None
        if characteristic:
            return sp.exp(sp.I * center * t - scale * sp.Abs(t))
        return sp.Piecewise((1, sp.Eq(t, 0)), (sp.oo, True))
    if isinstance(law, GeometricDistribution):
        (p,) = law.args
        if p.is_positive is not True or (1 - p).is_nonnegative is not True:
            return None
        z = sp.exp((sp.I if characteristic else 1) * t)
        value = p * z / (1 - (1 - p) * z)
        return (
            value
            if characteristic
            else sp.Piecewise((value, (1 - p) * z < 1), (sp.oo, True))
        )
    if isinstance(law, ExponentialDistribution):
        (rate,) = law.args
        if rate.is_positive is not True:
            return None
        if characteristic:
            return rate / (rate - sp.I * t)
        return sp.Piecewise((rate / (rate - t), t < rate), (sp.oo, True))
    return None


def mgf(
    expr: sp.Expr,
    random_symbol: RandomSymbol | None = None,
    *,
    transform_variable: sp.Symbol,
    parameter: sp.Symbol,
    point: sp.Expr = sp.oo,
    terms: int = 4,
) -> StatisticalTransformResult:
    """Compute the asymptotic moment-generating function by expectation reduction."""
    native = _native_scalar_transform(
        expr, random_symbol, transform_variable, characteristic=False
    )
    if native is not None:
        return StatisticalTransformResult(native, parameter, point, "mgf", "EXACT")
    r = expectation(
        sp.exp(transform_variable * sp.sympify(expr)),
        random_symbol,
        parameter=parameter,
        point=point,
        terms=terms,
    )
    return StatisticalTransformResult(_expr(r), parameter, point, "mgf", r.status, (r,))


def characteristic_function(
    expr: sp.Expr,
    random_symbol: RandomSymbol | None = None,
    *,
    transform_variable: sp.Symbol,
    parameter: sp.Symbol,
    point: sp.Expr = sp.oo,
    terms: int = 4,
) -> StatisticalTransformResult:
    """Compute the asymptotic characteristic function through complex expectation."""
    native = _native_scalar_transform(
        expr, random_symbol, transform_variable, characteristic=True
    )
    if native is not None:
        return StatisticalTransformResult(
            native, parameter, point, "characteristic-function", "EXACT"
        )
    r = expectation(
        sp.exp(sp.I * transform_variable * sp.sympify(expr)),
        random_symbol,
        parameter=parameter,
        point=point,
        terms=terms,
    )
    return StatisticalTransformResult(
        _expr(r), parameter, point, "characteristic-function", r.status, (r,)
    )


def cgf(
    expr: sp.Expr,
    random_symbol: RandomSymbol | None = None,
    *,
    transform_variable: sp.Symbol,
    parameter: sp.Symbol,
    point: sp.Expr = sp.oo,
    terms: int = 4,
) -> StatisticalTransformResult:
    """Compute the cumulant-generating function from a branch-safe MGF result."""
    mgf_result = mgf(
        expr,
        random_symbol,
        transform_variable=transform_variable,
        parameter=parameter,
        point=point,
        terms=terms,
    )
    mgf_value = mgf_result.expression
    hypotheses = sp.And(*mgf_result.conditions)
    remainder = logarithm_error(
        mgf_value,
        mgf_result.remainder or Remainder.unknown(parameter, point),
        hypotheses,
    )
    if (
        mgf_result.status == "UNKNOWN"
        or mgf_value.is_zero is True
        or mgf_value.has(-sp.oo, sp.zoo, sp.nan)
    ):
        status = "UNKNOWN"
    elif remainder.is_exact or (
        mgf_result.status == "EXACT"
        and isinstance(mgf_value, sp.Piecewise)
        and all(
            branch.expr.is_positive or branch.expr is sp.oo for branch in mgf_value.args
        )
    ):
        status = "EXACT"
    else:
        status = "CERTIFIED" if remainder.is_certified else "FORMAL"
    value = (
        _logarithmic_scale(mgf_value) if remainder.is_certified else sp.log(mgf_value)
    )
    return StatisticalTransformResult(
        value,
        parameter,
        point,
        "cgf-from-mgf",
        status,
        (mgf_result,),
        mgf_result.conditions,
        remainder,
    )


def cumulant(
    expr: sp.Expr,
    random_symbol: RandomSymbol | None = None,
    *,
    order: int,
    parameter: sp.Symbol,
    transform_variable: sp.Symbol | None = None,
    point: sp.Expr = sp.oo,
    terms: int = 4,
) -> StatisticalTransformResult:
    """Extract an asymptotic cumulant by differentiating the asymptotic CGF."""
    if not isinstance(order, int) or order < 1:
        raise ValueError("order must be a positive integer")
    t = transform_variable or sp.Dummy("t", real=True)
    if not isinstance(t, sp.Symbol) or t == parameter or sp.sympify(expr).has(t):
        raise ValueError("the transform variable must be a fresh symbol")
    cgf_result = cgf(
        expr,
        random_symbol,
        transform_variable=t,
        parameter=parameter,
        point=point,
        terms=terms,
    )
    from ._piecewise_germ import select_piecewise_germ

    log_transform = cgf_result.expression
    if log_transform.has(sp.Piecewise):
        right, left = (
            select_piecewise_germ(log_transform, t, sp.S.Zero, sp.true, direction=side)
            for side in ("+", "-")
        )
        if (
            right is not None
            and right == left
            and not right.has(sp.oo, -sp.oo, sp.zoo, sp.nan)
        ):
            value = sp.diff(right, t, order).subs(t, 0)
        else:
            value = sp.Derivative(log_transform, (t, order), evaluate=False)
            return StatisticalTransformResult(
                sp.Subs(value, t, 0),
                parameter,
                point,
                f"cumulant-{order}",
                "UNKNOWN",
                (cgf_result,),
                cgf_result.conditions,
            )
    else:
        value = sp.diff(log_transform, t, order).subs(t, 0)
    status = cgf_result.status
    if status == "CERTIFIED":
        # A pointwise asymptotic bound in t does not justify differentiating
        # it near zero. Exact MGFs can be differentiated directly.
        status = "FORMAL"
    if value.has(sp.nan, sp.zoo, sp.oo, -sp.oo):
        status = "UNKNOWN"
    return StatisticalTransformResult(
        sp.simplify(value),
        parameter,
        point,
        f"cumulant-{order}",
        status,
        (cgf_result,),
        cgf_result.conditions,
    )


def cdf(
    random_symbol: RandomSymbol,
    threshold: sp.Expr,
    *,
    parameter: sp.Symbol,
    point: sp.Expr = sp.oo,
    direction: str | None = None,
    terms: int = 4,
    method: str = "auto",
    assumptions: sp.Basic = sp.true,
) -> StatisticalTransformResult:
    """Compute an asymptotic cumulative distribution function at a threshold."""
    r = probability(
        random_symbol <= threshold,
        random_symbol,
        parameter=parameter,
        point=point,
        direction=direction,
        terms=terms,
        method=method,
        assumptions=assumptions,
    )
    return StatisticalTransformResult(
        r.expression,
        parameter,
        point,
        "cdf",
        r.status,
        (r,),
        r.conditions,
        r.remainder,
        r.direction,
        r.error_bound,
    )


def survival(
    random_symbol: RandomSymbol,
    threshold: sp.Expr,
    *,
    parameter: sp.Symbol,
    point: sp.Expr = sp.oo,
    direction: str | None = None,
    terms: int = 4,
    method: str = "auto",
    assumptions: sp.Basic = sp.true,
) -> StatisticalTransformResult:
    """Compute an asymptotic survival function for a one-sided upper-tail event."""
    r = probability(
        random_symbol > threshold,
        random_symbol,
        parameter=parameter,
        point=point,
        direction=direction,
        terms=terms,
        method=method,
        assumptions=assumptions,
    )
    return StatisticalTransformResult(
        r.expression,
        parameter,
        point,
        "survival",
        r.status,
        (r,),
        r.conditions,
        r.remainder,
        r.direction,
        r.error_bound,
    )


def _finite_quantile(rv, support, p):
    """Invert cumulative masses in physical support order, including ties."""
    if len(support) > 64:
        return None
    try:
        points = sorted(support)
    except TypeError:
        return None
    cumulative = sp.S.Zero
    clauses = []
    for value in points[:-1]:
        cumulative += _density_value(rv, value)
        clauses.append((value, p <= cumulative))
    if points:
        return sp.Piecewise(*clauses, (points[-1], True))
    return None


def _atomic_support(rv, support):
    """Drop points known to carry zero probability before using support extrema."""
    if isinstance(support, sp.FiniteSet) and len(support) <= 64:
        return sp.FiniteSet(
            *(x for x in support if _density_value(rv, x).is_zero is not True)
        )
    binomial = _standard_binomial_parameters(rv)
    if binomial is not None:
        count, probability = binomial
        if probability.is_zero is True:
            return sp.FiniteSet(0)
        if (probability - 1).is_zero is True:
            return sp.FiniteSet(count)
    return support


def quantile(
    random_symbol: RandomSymbol,
    probability: sp.Expr,
    *,
    parameter: sp.Symbol,
    quantile_variable: sp.Symbol | None = None,
    point: sp.Expr = sp.oo,
    terms: int = 4,
) -> StatisticalTransformResult:
    """Return the generalized-inverse quantile ``inf{x: F(x) >= p}``.

    Endpoints are the support extrema. Finite atomic laws use cumulative
    masses, and known continuous families use their native scalar formulas.
    An exact CDF inversion requires support membership, a zero residual,
    and strict monotonicity. An approximate CDF yields at most a formal
    inverse without a bound in quantile coordinates.
    """
    probability = sp.sympify(probability)
    if probability in (sp.nan, sp.zoo, sp.oo, -sp.oo) or probability.is_real is False:
        raise ValueError("probability must be finite and real")
    if probability.is_number and not (0 <= probability <= 1):
        raise ValueError("probability must lie in [0, 1]")

    support = _atomic_support(random_symbol, _support(random_symbol))
    p = probability

    def unresolved(sources=()):
        return StatisticalTransformResult(
            sp.Function("QuantileAsymptotic")(p),
            parameter,
            point,
            "generalized-inverse-quantile",
            "UNKNOWN",
            sources,
        )

    def native(value):
        return StatisticalTransformResult(
            value, parameter, point, "generalized-inverse-quantile", "EXACT"
        )

    if p == 0 or p == 1 or p.is_zero or (p - 1).is_zero:
        try:
            endpoint = support.inf if p.is_zero else support.sup
        except NotImplementedError:
            return unresolved()
        if p.is_Float and endpoint.is_finite:
            endpoint = endpoint.evalf(prec_to_dps(p._prec))
            if endpoint.is_zero:
                endpoint = sp.Float(0, precision=p._prec)
        return native(endpoint)

    distribution = random_symbol.pspace.distribution
    exact = None
    if isinstance(support, sp.FiniteSet):
        exact = _finite_quantile(random_symbol, support, p)
    elif isinstance(distribution, (NormalDistribution, ExponentialDistribution)):
        exact = distribution._quantile(p)
    elif isinstance(distribution, UniformDistribution):
        lower, upper = distribution.args
        exact = lower + p * (upper - lower)
    if exact is not None:
        if ((p > 0) & (p < 1)) is not sp.S.true:
            exact = sp.Piecewise(
                (support.inf, sp.Eq(p, 0)),
                (support.sup, sp.Eq(p, 1)),
                (exact, (p > 0) & (p < 1)),
                (sp.nan, True),
            )
        return native(exact)

    if not isinstance(random_symbol.pspace, SingleContinuousPSpace) or not isinstance(
        support, sp.Interval
    ):
        return unresolved()

    q = quantile_variable or sp.Dummy("q", real=True)
    if not isinstance(q, sp.Symbol) or q == parameter or p.has(q):
        raise ValueError(
            "quantile_variable must be distinct from the probability and limit parameter"
        )
    cdf_result = cdf(
        random_symbol, q, parameter=parameter, point=point, terms=terms, method="exact"
    )
    if cdf_result.status == "UNKNOWN":
        cdf_result = cdf(
            random_symbol, q, parameter=parameter, point=point, terms=terms
        )
    if cdf_result.status == "UNKNOWN":
        return unresolved((cdf_result,))
    sols = (
        bounded_solve_one(sp.Eq(cdf_result.expression, p), q, allow_general=True) or ()
    )
    verified = []
    for solution in sols:
        if (
            isinstance(solution, sp.Expr)
            and solution.is_real is True
            and support.contains(solution) is sp.S.true
            and bounded_simplify(cdf_result.expression.subs(q, solution) - p).is_zero
            is True
        ):
            verified.append(solution)
    if len(verified) != 1:
        return unresolved((cdf_result,))
    status = "FORMAL"
    if cdf_result.status == "EXACT":
        z = sp.Dummy("quantile_density", real=True)
        interior = sp.Interval.open(support.start, support.end)
        pdf = _restrict_piecewise_to_support(density(random_symbol)(z), interior, z)
        if (
            bounded_ask(sp.Q.positive(pdf), _support_assumptions(interior, z))
            is not True
        ):
            return unresolved((cdf_result,))
        status = "EXACT"
    return StatisticalTransformResult(
        verified[0], parameter, point, "quantile-inversion", status, (cdf_result,)
    )


def rate_function(
    probability_result: StatisticalResult
    | StatisticalTransformResult
    | LogProbabilityResult,
    *,
    parameter: sp.Symbol,
    speed: sp.Expr | None = None,
    point: sp.Expr = sp.oo,
) -> StatisticalTransformResult:
    """Extract the leading large-deviation rate from a probability asymptotic.

    ``LogProbabilityResult`` carries the rate explicitly, so that route avoids
    taking a logarithm of a truncated tiny probability and preserves lattice
    prefactors separately from the exponential speed.
    """
    source = probability_result
    point = sp.sympify(point)
    if (source.parameter, source.point) != (parameter, point):
        raise ValueError("the rate must use the source parameter and limit point")
    speed = sp.sympify(parameter if speed is None else speed)
    conditions = source.conditions
    assumptions = sp.And(*conditions)
    chart = StatisticalLimit.from_query(parameter, point, source.direction, assumptions)
    value = source.expression
    error = source.remainder or Remainder.unknown(parameter, point)
    if chart is not None:
        value, speed = chart.normalize(value), chart.normalize(speed)
        error = replace(
            error,
            variable=chart.scale,
            point=sp.oo,
            direction=None,
            scale=chart.normalize(error.scale),
            exact_expression=chart.normalize(error.exact_expression),
        )
        assumptions = chart.hypotheses(assumptions)
    variable, center = error.variable, error.point
    if (
        speed.is_nonpositive
        or eventual_sign(speed, variable, center, assumptions) == -1
    ):
        raise ValueError("large-deviation speed must be positive")
    speed_limit = bounded_limit(speed, variable, center)
    if speed_limit is not None and speed_limit.is_finite is True:
        raise ValueError("large-deviation speed must tend to positive infinity")
    speed_is_positive = speed_limit is sp.oo
    if isinstance(source, LogProbabilityResult):
        log_value, log_error = value, error
    elif error.is_exact and value == 0:
        log_value, log_error = -sp.oo, error
    else:
        log_value = sp.log(value)
        log_error = logarithm_error(value, error, assumptions)
    rate_expr = -log_value / speed
    computed = (
        bounded_limit(rate_expr, variable, center, allow_general=True)
        if speed_is_positive and source.status != "UNKNOWN"
        else None
    )
    valid_error = log_error.is_exact or (
        log_error.is_certified
        and bounded_limit(sp.Abs(log_error.scale / speed), variable, center) == 0
    )
    status = (
        "EXACT"
        if computed is not None and valid_error
        else "UNKNOWN"
        if computed is None
        else "FORMAL"
    )
    rate = computed if computed is not None else rate_expr
    if chart is not None:
        rate = chart.restore(rate)
    return StatisticalTransformResult(
        rate,
        parameter,
        point,
        "large-deviation-rate",
        status,
        (source,),
        conditions,
        direction=source.direction,
    )


def product(
    factor: sp.Expr,
    variable: sp.Symbol,
    lower: sp.Expr,
    upper: sp.Expr,
    *,
    parameter: sp.Symbol,
    point: sp.Expr = sp.oo,
    terms: int = 4,
    assumptions: sp.Expr = sp.S.true,
    method: str = "auto",
) -> StatisticalTransformResult:
    """Compute a positive asymptotic product by reducing its logarithm to a sum."""
    factor = sp.sympify(factor)
    if not (
        factor.is_positive is True or bounded_ask(sp.Q.positive(factor), assumptions)
    ):
        raise ValueError(
            "product requires a provably positive factor for branch-safe logarithms"
        )
    from .products import product as certified_product

    result = certified_product(
        factor,
        variable,
        lower,
        upper,
        parameter=parameter,
        point=point,
        terms=terms,
        assumptions=assumptions,
        method=method,
    )
    summed = result.logarithmic_sum
    relative = result.relative_remainder
    remainder = None
    status = "UNKNOWN" if summed is None else summed.status
    if relative is not None:
        remainder = (
            relative
            if relative.is_exact
            else Remainder(
                relative.variable,
                relative.point,
                relative.kind,
                result.expression * relative.scale,
                provenance=relative.provenance,
            )
        )
    elif status == "CERTIFIED":
        status = "FORMAL"
    return StatisticalTransformResult(
        result.expression,
        parameter,
        point,
        "product-via-log-sum",
        status,
        () if summed is None else (summed,),
        conditions=result.conditions,
        remainder=remainder,
    )


def _density_on_support(random_symbol: RandomSymbol, variable: sp.Expr) -> sp.Expr:
    raw = _density_value(random_symbol, variable)
    return _restrict_piecewise_to_support(raw, _support(random_symbol), variable)


def _logarithmic_scale(expression):
    """Separate positive factors so Taylor expansion sees the small correction."""
    parts = []
    residual = sp.S.One
    for factor in sp.Mul.make_args(sp.factor_terms(expression)):
        if factor.func is sp.exp and factor.args[0].is_real is True:
            parts.append(factor.args[0])
        elif factor.is_positive is True:
            parts.append(sp.expand_log(sp.log(factor)))
        else:
            residual *= factor
    if residual != 1:
        # The caller has verified positivity of the product and all removed factors.
        parts.append(sp.log(residual))
    return sp.Add(*parts)


def _remote_normal_comparison(event, parameter, point):
    """Identify the simple remote Gaussian tails with direct Mills bounds."""
    if not isinstance(event, Relational):
        return False
    if isinstance(event.rhs, RandomSymbol):
        event = event.reversed
    rv, threshold = event.lhs, event.rhs
    if (
        not isinstance(rv, RandomSymbol)
        or not isinstance(rv.pspace.distribution, NormalDistribution)
        or threshold.has(rv)
        or not isinstance(
            event,
            (sp.StrictGreaterThan, sp.GreaterThan, sp.StrictLessThan, sp.LessThan),
        )
    ):
        return False
    mean, sigma = rv.pspace.distribution.args
    if sigma.is_positive is not True:
        return False
    distance = (threshold - mean) / sigma
    if isinstance(event, (sp.StrictLessThan, sp.LessThan)):
        distance = -distance
    return bounded_limit(distance, parameter, point) is sp.oo


def log_probability(
    event: sp.Expr,
    random_symbol: RandomSymbol | None = None,
    *,
    parameter: sp.Symbol,
    point: sp.Expr = sp.oo,
    direction: str | None = None,
    terms: int = 4,
    method: str = "auto",
    assumptions: sp.Basic = sp.true,
    condition: sp.Basic | None = None,
    bindings: dict | None = None,
) -> LogProbabilityResult:
    """Expand a log probability with its own positivity proof and error bound."""
    assumptions = normalize_assumptions(assumptions)
    point = sp.sympify(point)
    chart = StatisticalLimit.from_query(parameter, point, direction, assumptions)
    if chart is not None:
        event = _apply_random_bindings(event, bindings)
        condition = (
            _apply_random_bindings(condition, bindings)
            if condition is not None
            else None
        )
        result = log_probability(
            chart.normalize(event),
            chart.normalize(random_symbol),
            parameter=chart.scale,
            terms=terms,
            method=method,
            assumptions=chart.hypotheses(assumptions),
            condition=chart.normalize(condition),
        )
        probability_result = chart.restore_result(result.probability, assumptions)
        return replace(
            result,
            expression=chart.restore(result.expression),
            rate=None,
            log_prefactor=None,
            parameter=parameter,
            point=point,
            direction=chart.direction,
            probability=probability_result,
            conditions=probability_result.conditions,
            remainder=chart.restore_remainder(result.remainder),
            error_bound=chart.restore_bound(result.error_bound, assumptions),
        )
    source_method = method
    if (
        method == "auto"
        and condition is None
        and not bindings
        and _remote_normal_comparison(sp.sympify(event), parameter, point)
    ):
        source_method = "series"
    source = probability(
        event,
        random_symbol,
        parameter=parameter,
        point=point,
        terms=terms,
        method=source_method,
        assumptions=assumptions,
        condition=condition,
        bindings=bindings,
    )
    point = sp.sympify(point)
    conditions = source.conditions
    hypotheses = sp.And(assumptions, *conditions)
    expression = source.expression
    error = source.remainder or (
        Remainder.exact_zero(parameter, point)
        if source.status == "EXACT"
        else Remainder.unknown(parameter, point)
    )
    rate = log_prefactor = None
    if source.status == "EXACT" and expression.is_zero is True:
        return LogProbabilityResult(
            -sp.oo, None, None, parameter, point, "EXACT", source, conditions, error
        )
    positive = source.status != "UNKNOWN" and (
        _positive_probability(expression, hypotheses)
        or eventual_sign(expression, parameter, point, hypotheses) == 1
    )
    if not positive:
        return LogProbabilityResult(
            sp.log(expression, evaluate=False),
            None,
            None,
            parameter,
            point,
            "UNKNOWN",
            source,
            conditions,
            Remainder.unknown(parameter, point, source="positive log germ unresolved"),
        )
    log_error = logarithm_error(expression, error, hypotheses, positive=positive)
    exact_log = _logarithmic_scale(expression)
    if method == "exact" and source.status == "EXACT":
        value, omitted = exact_log, Remainder.exact_zero(parameter, point)
    else:
        value, omitted = expansion_candidate(
            exact_log, parameter, point, max(2, terms), hypotheses
        )
    bound = log_error_bound(expression, source.error_bound)
    if bound is not None:
        bound = bound.include_defect(exact_log - value)
    remainder = sum_error(log_error, omitted)
    status = (
        "EXACT"
        if remainder.is_exact
        else "CERTIFIED"
        if remainder.is_certified
        else "FORMAL"
    )
    if (
        point is sp.oo
        and remainder.is_certified
        and (
            remainder.is_exact
            or bounded_limit(sp.Abs(remainder.scale / parameter), parameter, point) == 0
        )
    ):
        candidate = bounded_limit(-value / parameter, parameter, point)
        if candidate is not None and candidate.is_finite is True:
            rate = candidate
            log_prefactor = sp.expand(value + parameter * rate)
    return LogProbabilityResult(
        value,
        rate,
        log_prefactor,
        parameter,
        point,
        status,
        source,
        conditions,
        remainder,
        error_bound=bound,
    )


def _distribution_mode_data(random_symbol: RandomSymbol):
    distribution = random_symbol.pspace.distribution
    name = type(distribution).__name__
    if name == "BinomialDistribution" and len(distribution.args) >= 4:
        count, probability, success, failure = distribution.args[:4]
        if success == 1 and failure == 0:
            continuous = sp.simplify(count * probability)
            exact_parameter = sp.simplify((count + 1) * probability)
            primary = sp.Min(count, sp.floor(exact_parameter))
            alternate = sp.Max(0, sp.ceiling(exact_parameter) - 1)
            return continuous, primary, (primary, alternate), "binomial-lattice-mode"
    if name == "PoissonDistribution" and distribution.args:
        mean = distribution.args[0]
        primary = sp.floor(mean)
        alternate = sp.ceiling(mean) - 1
        return mean, primary, (primary, alternate), "poisson-lattice-mode"
    return None


def mode(
    random_symbol: RandomSymbol,
    *,
    parameter: sp.Symbol,
    point: sp.Expr = sp.oo,
    terms: int = 4,
) -> ModeResult:
    """Return an asymptotic mode with explicit lattice-rounding information."""

    if not isinstance(random_symbol, RandomSymbol):
        raise TypeError("random_symbol must be a SymPy RandomSymbol")
    special = _distribution_mode_data(random_symbol)
    if special is not None:
        continuous, primary, candidates, method = special
        unique = tuple(dict.fromkeys(candidates))
        return ModeResult(
            primary,
            continuous,
            unique,
            sp.simplify(primary - continuous),
            parameter,
            point,
            "EXACT",
            method,
        )

    support = _support(random_symbol)
    if isinstance(support, sp.FiniteSet) and len(support) <= 64:
        masses = tuple((x, _density_value(random_symbol, x)) for x in support)
        maxima = tuple(
            x
            for x, mass in masses
            if all((mass - other).is_nonnegative is True for _, other in masses)
        )
        if not maxima:
            raise NotImplementedError("could not order the finite probability masses")
        return ModeResult(
            maxima[0],
            maxima[0],
            maxima,
            sp.S.Zero,
            parameter,
            point,
            "EXACT",
            "finite-atom-mode",
        )

    z = sp.Dummy(str(random_symbol.symbol), real=True)
    weight = _density_on_support(random_symbol, z)
    log_weight = sp.log(weight)
    derivative = sp.simplify(sp.diff(log_weight, z))
    candidates = bounded_solve_one(sp.Eq(derivative, 0), z, allow_general=True) or ()
    maxima = []
    for candidate in candidates:
        second = sp.simplify(sp.diff(log_weight, z, 2).subs(z, candidate))
        if second.is_negative is True and support.contains(candidate) is sp.true:
            maxima.append(candidate)
    if not maxima:
        raise NotImplementedError("could not determine a dominant mode saddle")

    dominant = [maxima[0]]
    best_value = sp.simplify(log_weight.subs(z, maxima[0]))
    for candidate in maxima[1:]:
        value = sp.simplify(log_weight.subs(z, candidate))
        difference = sp.simplify(value - best_value)
        if difference == 0 or difference.is_zero is True:
            dominant.append(candidate)
        elif difference.is_positive is True:
            dominant = [candidate]
            best_value = value
        elif difference.is_negative is True:
            continue
        else:
            raise NotImplementedError("could not determine the dominant mode saddle")

    continuous = dominant[0]
    if random_symbol.pspace.is_Discrete:
        lattice = tuple(
            dict.fromkeys(sp.floor(item + sp.Rational(1, 2)) for item in dominant)
        )
        primary = lattice[0]
    else:
        lattice = tuple(dominant)
        primary = continuous
    return ModeResult(
        primary,
        continuous,
        lattice,
        sp.simplify(primary - continuous),
        parameter,
        point,
        "FORMAL",
        "density-saddle-mode",
    )


def map(random_symbol: RandomSymbol, **kwargs) -> ModeResult:
    """Alias of :func:`mode` for maximum-a-posteriori calculations."""

    return mode(random_symbol, **kwargs)


def _standard_binomial_parameters(random_symbol: RandomSymbol):
    distribution = random_symbol.pspace.distribution
    if (
        type(distribution).__name__ != "BinomialDistribution"
        or len(distribution.args) < 4
    ):
        return None
    count, probability, success, failure = distribution.args[:4]
    if success != 1 or failure != 0:
        return None
    return count, probability


def _binomial_entropy_expansion(
    count: sp.Expr, probability: sp.Expr, parameter: sp.Symbol, terms: int
) -> sp.Expr | None:
    if count != parameter or sp.sympify(probability).has(parameter):
        return None
    p = sp.sympify(probability)
    q = 1 - p
    if not (
        (p.is_positive is True or bounded_ask(sp.Q.positive(p)))
        and (q.is_positive is True or bounded_ask(sp.Q.positive(q)))
    ):
        return None
    value = sp.log(2 * sp.pi * sp.E * parameter * p * q) / 2
    if terms >= 2:
        value -= (1 - 2 * p) ** 2 / (12 * parameter * p * q)
    return value


def _relative_log_mass(p, q):
    """Evaluate p log(p/q) with its zero-mass conventions."""
    if p.is_zero is True:
        return sp.S.Zero
    if q.is_zero is True and p.is_positive is True:
        return sp.oo
    return sp.Piecewise(
        (0, sp.Eq(p, 0)), (sp.oo, sp.Eq(q, 0)), (p * sp.log(p / q), True)
    )


def _finite_information(reference, target, *, relative):
    """Compute information integrals on a finite reference support."""
    support = _atomic_support(reference, _support(reference))
    if not isinstance(support, sp.FiniteSet):
        return None
    target_support = _support(target)
    contributions = []
    for value in support:
        p = _density_value(reference, value)
        if p.is_zero is True:
            continue
        q = (
            sp.S.Zero
            if target_support.contains(value) is sp.false
            else _density_value(target, value)
        )
        if relative:
            contributions.append(_relative_log_mass(p, q))
        elif q.is_zero is True and p.is_positive is True:
            return sp.oo
        else:
            contributions.append(
                sp.Piecewise(
                    (0, sp.Eq(p, 0)), (sp.oo, sp.Eq(q, 0)), (-p * sp.log(q), True)
                )
            )
    return sp.Add(*contributions)


def entropy(
    random_symbol: RandomSymbol,
    *,
    parameter: sp.Symbol,
    point: sp.Expr = sp.oo,
    terms: int = 4,
    method: str = "auto",
) -> StatisticalTransformResult:
    """Compute Shannon entropy (or differential entropy) asymptotically."""

    finite = _finite_information(random_symbol, random_symbol, relative=False)
    if finite is not None:
        return StatisticalTransformResult(finite, parameter, point, "entropy", "EXACT")
    binomial = _standard_binomial_parameters(random_symbol)
    if binomial is not None and point == sp.oo and method != "exact":
        expansion = _binomial_entropy_expansion(*binomial, parameter, terms)
        if expansion is not None:
            remainder = Remainder.big_o(
                parameter**-2 if terms >= 2 else parameter**-1,
                parameter,
                point,
                source="formal Binomial entropy expansion",
            )
            return StatisticalTransformResult(
                expansion,
                parameter,
                point,
                "binomial-entropy",
                "FORMAL",
                remainder=remainder,
            )
    weight = _density_on_support(random_symbol, random_symbol)
    result = expectation(
        -sp.log(weight),
        random_symbol,
        parameter=parameter,
        point=point,
        terms=terms,
        method=method,
    )
    return StatisticalTransformResult(
        _expr(result),
        parameter,
        point,
        "entropy",
        result.status,
        (result,),
        remainder=result.remainder,
    )


def cross_entropy(
    reference: RandomSymbol,
    target: RandomSymbol,
    *,
    parameter: sp.Symbol,
    point: sp.Expr = sp.oo,
    terms: int = 4,
    method: str = "auto",
) -> StatisticalTransformResult:
    """Compute ``-E_reference[log q(X)]`` for two distributions."""

    continuous = isinstance(reference.pspace, SingleContinuousPSpace)
    if continuous != isinstance(target.pspace, SingleContinuousPSpace):
        return StatisticalTransformResult(
            sp.oo, parameter, point, "cross-entropy", "EXACT"
        )
    finite = _finite_information(reference, target, relative=False)
    if finite is not None:
        return StatisticalTransformResult(
            finite, parameter, point, "cross-entropy", "EXACT"
        )
    left_binomial = _standard_binomial_parameters(reference)
    right_binomial = _standard_binomial_parameters(target)
    if (
        left_binomial is not None
        and right_binomial is not None
        and left_binomial[0] == right_binomial[0]
        and point == sp.oo
        and method != "exact"
    ):
        count, p = left_binomial
        _count, q = right_binomial
        entropy = _binomial_entropy_expansion(count, p, parameter, terms)
        if entropy is not None:
            divergence = count * (
                _relative_log_mass(p, q) + _relative_log_mass(1 - p, 1 - q)
            )
            if divergence is sp.oo:
                return StatisticalTransformResult(
                    sp.oo, parameter, point, "cross-entropy", "EXACT"
                )
            return StatisticalTransformResult(
                entropy + divergence,
                parameter,
                point,
                "binomial-cross-entropy",
                "FORMAL",
            )
    source_support = _support(reference)
    target_support = _support(target)
    subset, support_condition = _support_subset_condition(
        source_support, target_support, continuous=continuous
    )
    if subset is False:
        return StatisticalTransformResult(
            sp.oo, parameter, point, "cross-entropy", "EXACT"
        )
    target_weight = _density_on_support(target, reference)
    result = expectation(
        -sp.log(target_weight),
        reference,
        parameter=parameter,
        point=point,
        terms=terms,
        method=method,
    )
    conditions = () if subset is True else (support_condition,)
    return StatisticalTransformResult(
        _expr(result),
        parameter,
        point,
        "cross-entropy",
        result.status,
        (result,),
        conditions,
        result.remainder,
    )


def kl_divergence(
    reference: RandomSymbol,
    target: RandomSymbol,
    *,
    parameter: sp.Symbol,
    point: sp.Expr = sp.oo,
    terms: int = 4,
    method: str = "auto",
) -> StatisticalTransformResult:
    """Compute Kullback--Leibler divergence asymptotically."""

    continuous = isinstance(reference.pspace, SingleContinuousPSpace)
    if continuous != isinstance(target.pspace, SingleContinuousPSpace):
        return StatisticalTransformResult(
            sp.oo, parameter, point, "kl-divergence", "EXACT"
        )
    left_binomial = _standard_binomial_parameters(reference)
    right_binomial = _standard_binomial_parameters(target)
    if (
        left_binomial is not None
        and right_binomial is not None
        and left_binomial[0] == right_binomial[0]
    ):
        count, p = left_binomial
        _count, q = right_binomial
        per_trial = _relative_log_mass(p, q) + _relative_log_mass(1 - p, 1 - q)
        value = sp.Piecewise((0, sp.Eq(count, 0)), (count * per_trial, True))
        return StatisticalTransformResult(
            value, parameter, point, "binomial-kl-divergence", "EXACT"
        )
    finite = _finite_information(reference, target, relative=True)
    if finite is not None:
        return StatisticalTransformResult(
            finite, parameter, point, "kl-divergence", "EXACT"
        )
    p_weight = _density_on_support(reference, reference)
    q_weight = _density_on_support(target, reference)
    source_support = _support(reference)
    target_support = _support(target)
    subset, support_condition = _support_subset_condition(
        source_support, target_support, continuous=continuous
    )
    if subset is False:
        return StatisticalTransformResult(
            sp.oo, parameter, point, "kl-divergence", "EXACT"
        )
    result = expectation(
        sp.log(p_weight / q_weight),
        reference,
        parameter=parameter,
        point=point,
        terms=terms,
        method=method,
    )
    conditions = () if subset is True else (support_condition,)
    return StatisticalTransformResult(
        _expr(result),
        parameter,
        point,
        "kl-divergence",
        result.status,
        (result,),
        conditions,
        result.remainder,
    )


def cumulative_hazard(
    random_symbol: RandomSymbol,
    threshold: sp.Expr,
    *,
    parameter: sp.Symbol,
    point: sp.Expr = sp.oo,
    direction: str | None = None,
    terms: int = 4,
    method: str = "auto",
    assumptions: sp.Basic = sp.true,
) -> StatisticalTransformResult:
    """Compute cumulative hazard ``-log S(threshold)`` asymptotically."""

    log_survival = log_probability(
        random_symbol > threshold,
        random_symbol,
        parameter=parameter,
        point=point,
        direction=direction,
        terms=terms,
        method=method,
        assumptions=assumptions,
    )
    return StatisticalTransformResult(
        -log_survival.expression,
        parameter,
        point,
        "cumulative-hazard",
        log_survival.status,
        (log_survival,),
        log_survival.conditions,
        log_survival.remainder.scale_by(-1)
        if log_survival.remainder is not None
        else None,
        log_survival.direction,
        log_survival.error_bound,
    )


def hazard(
    random_symbol: RandomSymbol,
    threshold: sp.Expr,
    *,
    parameter: sp.Symbol,
    point: sp.Expr = sp.oo,
    direction: str | None = None,
    terms: int = 4,
    method: str = "auto",
    assumptions: sp.Basic = sp.true,
) -> StatisticalTransformResult:
    """Compute discrete or continuous hazard from local mass/density and survival."""

    point = sp.sympify(point)
    assumptions = normalize_assumptions(assumptions)
    chart = StatisticalLimit.from_query(parameter, point, direction, assumptions)
    if chart is not None:
        result = hazard(
            chart.normalize(random_symbol),
            chart.normalize(threshold),
            parameter=chart.scale,
            terms=terms,
            method=method,
            assumptions=chart.hypotheses(assumptions),
        )
        local, survival_result = result.sources
        restored_survival = chart.restore_result(survival_result, assumptions)
        restored_local = replace(
            local,
            parameter=parameter,
            point=point,
            direction=chart.direction,
            expression=chart.restore(local.expression),
            conditions=tuple(chart.restore(value) for value in local.conditions),
            remainder=chart.restore_remainder(local.remainder),
            error_bound=chart.restore_bound(local.error_bound, assumptions),
        )
        return replace(
            result,
            expression=chart.restore(result.expression),
            parameter=parameter,
            point=point,
            direction=chart.direction,
            sources=(restored_local, restored_survival),
            conditions=tuple(
                dict.fromkeys(
                    (*restored_local.conditions, *restored_survival.conditions)
                )
            ),
            remainder=chart.restore_remainder(result.remainder),
            error_bound=chart.restore_bound(result.error_bound, assumptions),
        )
    if not isinstance(random_symbol.pspace, SingleContinuousPSpace):
        survival_result = probability(
            random_symbol >= threshold,
            random_symbol,
            parameter=parameter,
            point=point,
            terms=terms,
            method=method,
            assumptions=assumptions,
        )
    else:
        survival_result = probability(
            random_symbol > threshold,
            random_symbol,
            parameter=parameter,
            point=point,
            terms=terms,
            method=method,
            assumptions=assumptions,
        )
    local = local_limit(
        random_symbol,
        threshold,
        parameter=parameter,
        point=point,
        terms=terms,
        method="exact" if method == "exact" else "auto",
    )
    conditions = tuple(dict.fromkeys((*local.conditions, *survival_result.conditions)))
    status = _status(local, survival_result)
    remainder = Remainder.unknown(parameter, point)
    bound = None
    if status == "UNKNOWN" or survival_result.expression == 0:
        value, status = sp.nan, "UNKNOWN"
    else:
        value, remainder = divide_expansions(
            local.expression,
            survival_result.expression,
            local.remainder or remainder,
            survival_result.remainder or remainder,
            sp.And(*conditions),
        )
        status = (
            "EXACT"
            if remainder.is_exact
            else "CERTIFIED"
            if remainder.is_certified
            else "FORMAL"
        )
        if status != "FORMAL":
            bound = ratio_error_bound(
                survival_result.expression,
                value,
                local.error_bound,
                survival_result.error_bound,
                exact_top=local.status == "EXACT",
                exact_bottom=survival_result.status == "EXACT",
            )
    return StatisticalTransformResult(
        value,
        parameter,
        point,
        "hazard",
        status,
        (local, survival_result),
        conditions,
        remainder,
        error_bound=bound,
    )


def factorial_moment(
    random_symbol: RandomSymbol,
    *,
    order: int,
    parameter: sp.Symbol,
    point: sp.Expr = sp.oo,
    terms: int = 4,
) -> StatisticalTransformResult:
    """Compute the falling-factorial moment ``E[(X)_order]``."""

    if not isinstance(order, int) or order < 0:
        raise ValueError("order must be a nonnegative integer")
    binomial = _standard_binomial_parameters(random_symbol)
    if binomial is not None:
        count, probability = binomial
        value = sp.prod(count - j for j in range(order)) * probability**order
        return StatisticalTransformResult(
            sp.simplify(value),
            parameter,
            point,
            f"binomial-factorial-moment-{order}",
            "EXACT",
        )
    distribution = random_symbol.pspace.distribution
    if type(distribution).__name__ == "PoissonDistribution" and distribution.args:
        return StatisticalTransformResult(
            distribution.args[0] ** order,
            parameter,
            point,
            f"poisson-factorial-moment-{order}",
            "EXACT",
        )
    falling = sp.prod(random_symbol - j for j in range(order))
    result = expectation(
        falling, random_symbol, parameter=parameter, point=point, terms=terms
    )
    return StatisticalTransformResult(
        _expr(result),
        parameter,
        point,
        f"factorial-moment-{order}",
        result.status,
        (result,),
    )


def pgf(
    random_symbol: RandomSymbol,
    *,
    transform_variable: sp.Symbol,
    parameter: sp.Symbol,
    point: sp.Expr = sp.oo,
    terms: int = 4,
) -> StatisticalTransformResult:
    """Compute a probability-generating function asymptotically."""

    binomial = _standard_binomial_parameters(random_symbol)
    if binomial is not None:
        count, probability = binomial
        value = (1 - probability + probability * transform_variable) ** count
        return StatisticalTransformResult(
            value, parameter, point, "binomial-pgf", "EXACT"
        )
    distribution = random_symbol.pspace.distribution
    if type(distribution).__name__ == "PoissonDistribution" and distribution.args:
        value = sp.exp(distribution.args[0] * (transform_variable - 1))
        return StatisticalTransformResult(
            value, parameter, point, "poisson-pgf", "EXACT"
        )
    result = expectation(
        transform_variable**random_symbol,
        random_symbol,
        parameter=parameter,
        point=point,
        terms=terms,
    )
    return StatisticalTransformResult(
        _expr(result), parameter, point, "pgf", result.status, (result,)
    )


def local_limit(
    random_symbol: RandomSymbol,
    location: sp.Expr,
    *,
    parameter: sp.Symbol,
    point: sp.Expr = sp.oo,
    terms: int = 4,
    method: str = "auto",
) -> StatisticalTransformResult:
    """Expand the local mass/density at a parameter-dependent location.

    Discrete factorial/Gamma PMFs are first put into the certified positive
    Stirling form, so central and moderate-deviation locations can retain the
    pointwise Stieltjes error certificate.
    """

    if terms < 1:
        raise ValueError("terms must be positive")
    if method not in {"auto", "exact"}:
        raise ValueError("method must be 'auto' or 'exact'")
    location = sp.sympify(location)
    support = _support(random_symbol)
    if support.is_subset(sp.S.Integers) is True and location.is_Float:
        location = sp.Rational(location)
    member = support.contains(location)
    if member is sp.false:
        return StatisticalTransformResult(
            sp.S.Zero,
            parameter,
            point,
            "local-limit",
            "EXACT",
        )
    discrete = support.is_subset(sp.S.Integers) is True
    z = (
        sp.Dummy(str(random_symbol.symbol), integer=True)
        if discrete
        else sp.Dummy(str(random_symbol.symbol), real=True)
    )
    raw = _restrict_piecewise_to_support(_density_value(random_symbol, z), support, z)
    exact = raw.subs(z, location)
    if method == "exact" or (parameter not in exact.free_symbols and member is sp.true):
        if member is not sp.true:
            exact = sp.Piecewise((exact, member), (0, True))
        return StatisticalTransformResult(
            exact,
            parameter,
            point,
            "local-limit",
            "EXACT",
        )
    normalization = None
    approximant = raw
    remainder = None
    status = "FORMAL"
    if raw.has(sp.factorial, sp.gamma, sp.binomial):
        try:
            normalization = normalize_positive_pmf(
                raw,
                variable=z,
                parameter=parameter,
                point=point,
                terms=max(2, terms),
                assumptions=_support_assumptions(support, z),
            )
        except (ValueError, NotImplementedError):
            normalization = None
        if normalization is not None:
            approximant = normalization.expression
    localized = sp.simplify(approximant.subs(z, location))
    if normalization is not None and point is sp.oo:
        try:
            local_stirling = stirling_local_mass_expansion(
                normalization,
                location=location,
                variable=z,
                parameter=parameter,
                terms=terms,
            )
            expression = local_stirling.expression
        except (ValueError, TypeError, NotImplementedError):
            try:
                local_stirling = stirling_sqrt_local_mass_expansion(
                    normalization,
                    location=location,
                    variable=z,
                    parameter=parameter,
                    terms=terms,
                )
                expression = local_stirling.expression
            except (ValueError, TypeError, NotImplementedError):
                local_stirling = None
    else:
        local_stirling = None
    if local_stirling is None:
        try:
            expansion = transseries_from_expression(
                localized, parameter, point=point
            ).prefix(terms)
            expression = expansion.truncate()
        except (ValueError, TypeError, NotImplementedError):
            try:
                expression = sp.series(
                    localized, parameter, point, max(2, terms)
                ).removeO()
            except (ValueError, TypeError, NotImplementedError):
                expression = localized
    if normalization is not None and normalization.relative_error_bound is not None:
        bound = sp.simplify(normalization.relative_error_bound.subs(z, location))
        ctx = AsymptoticContext(parameter, point=point)
        truncation = (
            local_stirling.truncation_scale if local_stirling is not None else sp.S.One
        )
        bound_limit = ctx.limit(bound)
        if bound_limit != 0 and (bound.has(sp.floor) or bound.has(sp.ceiling)):
            # floor(u)-u and ceiling(u)-u are uniformly bounded.  For the
            # positive Stirling certificates used here, replacing rounded
            # moving Gamma arguments by their smooth centers preserves the
            # vanishing inverse-power error scale.
            smooth_bound = bound.replace(
                lambda node: node.func in (sp.floor, sp.ceiling),
                lambda node: node.args[0],
            )
            if ctx.limit(smooth_bound) == 0:
                bound_limit = sp.S.Zero
        if bound_limit == 0 and ctx.limit(truncation) == 0:
            remainder = Remainder.big_o(
                sp.Abs(expression) * (bound + truncation),
                parameter,
                point,
                source=(
                    "positive-real Stirling bound plus analytic local-limit "
                    "Taylor truncation"
                ),
            )
            status = "CERTIFIED"
    condition = sp.Contains(location, support, evaluate=False)
    return StatisticalTransformResult(
        expression,
        parameter,
        point,
        "local-limit",
        status,
        tuple(item for item in (normalization,) if item is not None),
        (condition,),
        remainder,
    )
