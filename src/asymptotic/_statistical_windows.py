"""Uniform Taylor integration for shrinking scalar windows."""

from dataclasses import dataclass

import sympy as sp
from sympy.stats.crv_types import ExponentialDistribution, NormalDistribution

from ._polynomial_bounds import bounded_degree
from ._symbolic_policy import bounded_assumption_entails, bounded_limit


@dataclass(frozen=True)
class WindowExpansion:
    expression: sp.Expr
    error: sp.Expr
    order_scale: sp.Expr
    coordinate: sp.Symbol
    substitution: sp.Expr


def shrinking_window(
    observable, rv, reduction, domain, parameter, point, terms, assumptions
):
    """Integrate Taylor terms on a fixed unit interval with a uniform bound.

    For a nonpositive exponent increment, Taylor error is bounded pointwise
    by its first omitted term. Otherwise an exponential envelope supplies
    the Lagrange bound. The observable must be polynomial on the chart.
    """
    if not isinstance(domain, sp.Interval) or terms > 8:
        return None
    lower, upper = domain.start, domain.end
    if any(
        bound.is_extended_real is not True or bound.is_finite is not True
        for bound in (lower, upper)
    ):
        return None
    law = rv.pspace.distribution
    if parameter not in (lower.free_symbols | upper.free_symbols | law.free_symbols):
        return None

    def proves(condition):
        return (
            condition is sp.true
            or bounded_assumption_entails(condition, assumptions) is True
        )

    coordinate = sp.Dummy("window", real=True)
    substitution = lower + (upper - lower) * coordinate
    width = sp.factor(upper - lower)
    if not proves(width > 0):
        return None
    gaussian = isinstance(law, NormalDistribution)
    exponential = isinstance(law, ExponentialDistribution)
    if gaussian or exponential:
        if gaussian:
            mean, scale = law.args
            if not proves(scale > 0):
                return None
            left, right = (lower - mean) / scale, (upper - mean) / scale
            normalizer = 1 / sp.sqrt(2 * sp.pi)
        else:
            (rate,) = law.args
            if not proves(rate > 0) or not proves(lower >= 0):
                return None
            left, right = rate * lower, rate * upper
            normalizer = sp.S.One
        width = sp.factor(right - left)
        if bounded_limit(width, parameter, point) != 0:
            return None
        center = bounded_limit(left, parameter, point)
        if center is None or center.is_real is not True or center.is_finite is not True:
            return None
        deviation = (left - center) + width * coordinate
        exponent0 = -(center**2) / 2 if gaussian else -center
        perturbation = -deviation * (center + deviation / 2) if gaussian else -deviation
        amplitude = normalizer * observable.xreplace({rv: substitution})
        nonpositive = (gaussian and center == 0) or (
            exponential and proves(left >= center)
        )
    else:
        if bounded_limit(width, parameter, point) != 0:
            return None
        density = reduction.function.xreplace({reduction.variables[0]: substitution})
        factors = sp.Mul.make_args(density)
        exponent = sp.Add(*(f.args[0] for f in factors if f.func is sp.exp))
        if bounded_degree(exponent, (coordinate,), 8) is None:
            return None
        exponent0 = exponent.subs(coordinate, 0)
        perturbation = exponent - exponent0
        amplitude = sp.Mul(*(f for f in factors if f.func is not sp.exp))
        nonpositive = False
    if (
        bounded_degree(amplitude, (coordinate,), 16) is None
        or sp.count_ops(amplitude) > 60
    ):
        return None
    amplitude = sp.Poly(amplitude, coordinate)
    increment = sp.Poly(perturbation, coordinate)
    if exponent0.is_real is not True or any(
        c.is_real is not True for c in increment.coeffs()
    ):
        return None
    envelope = sp.Add(*(sp.Abs(c) for c in increment.coeffs()))
    if not gaussian and not exponential:
        if bounded_limit(envelope, parameter, point) != 0:
            return None
        nonpositive = all(c.is_nonpositive is True for c in increment.coeffs())
    unit = sp.Poly(1, coordinate)
    power, series = unit, unit
    for j in range(1, terms):
        power = power * increment / j
        series += power
    omitted = power * increment / terms

    def unit_integral(poly):
        return sp.Add(
            *(coefficient / (degree + 1) for (degree,), coefficient in poly.terms())
        )

    prefactor = width * sp.exp(exponent0)
    expression = prefactor * unit_integral(amplitude * series)
    if increment.is_zero or amplitude.is_zero:
        return WindowExpansion(
            expression, sp.S.Zero, sp.S.Zero, coordinate, substitution
        )

    amplitude_bound = sp.Add(
        *(sp.Abs(coefficient) for coefficient in amplitude.coeffs())
    )
    if nonpositive:
        # Integrate the first omitted term's absolute envelope directly.
        weight = (
            amplitude
            if all(c.is_nonnegative is True for c in amplitude.coeffs())
            else amplitude_bound
        )
        bound = prefactor * unit_integral(weight * omitted * (-1) ** terms)
        return WindowExpansion(expression, bound, bound, coordinate, substitution)
    order_scale = prefactor * amplitude_bound * envelope**terms / sp.factorial(terms)
    return WindowExpansion(
        expression,
        order_scale * sp.exp(envelope),
        order_scale,
        coordinate,
        substitution,
    )


def poisson_window(observable, rv, lower, upper, parameter, point, terms):
    """Bound a fixed-width lattice window moving with an integer Poisson mean.

    Bounds are already rounded by the event reducer. Intersecting the lower
    bound with the natural-number support can introduce a Max; record the
    exact cutoff past which the moving bound wins. Each mass uses the
    positive-real Stieltjes bound on its log factorial.
    """
    from sympy.stats.drv_types import PoissonDistribution

    from .stirling import certified_logfactorial

    law = rv.pspace.distribution
    if (
        not isinstance(law, PoissonDistribution)
        or law.args != (parameter,)
        or parameter.is_integer is not True
        or point is not sp.oo
        or terms > 8
        or not observable.is_polynomial(rv, parameter)
    ):
        return None
    candidates = sp.Max.make_args(lower)
    moving = [value for value in candidates if value.has(parameter)]
    if len(moving) != 1:
        return None
    start, stop = (sp.expand(value - parameter) for value in (moving[0], upper))
    if not start.is_Integer or not stop.is_Integer or not 0 <= stop - start <= 32:
        return None
    fixed = tuple(value for value in candidates if value != moving[0])
    if any(value.is_Integer is not True for value in fixed):
        return None
    cutoff = max(1, -int(start), *(int(value - start) for value in fixed))
    # A positive auxiliary shift makes the factorial arguments positive even
    # when the original mean symbol alone cannot prove n + start >= 0.
    distance = sp.Dummy("poisson_window_distance", nonnegative=True)
    approximation, error = [], []
    for offset in range(int(start), int(stop) + 1):
        count = parameter + offset
        factor = observable.xreplace({rv: count})
        normalizer = certified_logfactorial(
            distance + cutoff + offset, parameter=parameter, terms=terms
        )
        log_factorial = normalizer.expression.xreplace({distance: parameter - cutoff})
        log_error = normalizer.absolute_error_bound.xreplace(
            {distance: parameter - cutoff}
        )
        mass = sp.exp(count * sp.log(parameter) - parameter - log_factorial)
        approximation.append(factor * mass)
        error.append(sp.Abs(factor) * mass * sp.exp(log_error) * log_error)
    return sp.Add(*approximation), sp.Add(*error), sp.Integer(cutoff)
