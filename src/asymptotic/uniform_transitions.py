"""Uniform polynomial saddle and endpoint transitions with explicit regimes."""

from math import factorial

import sympy as sp

from ._polynomial_bounds import bounded_expansion_width
from .evaluation import checkpoint, proof_stage
from .probability import StatisticalResult, _probability_precision
from .remainder import FiniteErrorBound, Remainder


def _coordinates(variable, parameter, controls, terms):
    axes = (variable, parameter, *controls)
    if not all(isinstance(axis, sp.Symbol) for axis in axes) or len(set(axes)) != len(
        axes
    ):
        raise ValueError(
            "integration, large parameter and control coordinates must be distinct symbols"
        )
    if (
        variable.is_real is False
        or parameter.is_real is False
        or parameter.is_nonpositive is True
    ):
        raise ValueError(
            "the integration coordinate and positive large parameter must be real"
        )
    if any(control.is_real is not True for control in controls):
        raise ValueError("control symbols must be declared real")
    if type(terms) is not int or not 1 <= terms <= 8:
        raise ValueError("terms must be an integer from 1 to 8")
    return axes


def _fixed_reals(values, axes):
    values = tuple(map(sp.sympify, values))
    if any(
        v.is_real is not True or v.is_finite is not True or v.has(*axes) for v in values
    ):
        raise ValueError("chart constants must be fixed finite real values")
    return values


def _polynomial(expression, variables, *, max_degree=16):
    if bounded_expansion_width(expression, 4096) > 4096:
        raise NotImplementedError("transition polynomial exceeds the expansion budget")
    try:
        poly = sp.Poly(expression, *variables)
    except sp.PolynomialError as exc:
        raise NotImplementedError(
            "the transition theorem requires polynomial data"
        ) from exc
    if poly.total_degree() > max_degree or any(
        c.is_finite is not True for c in poly.coeffs()
    ):
        raise NotImplementedError(
            "transition polynomial degree or coefficient finiteness is unresolved"
        )
    return poly


def _split_jet(expression, epsilon, terms):
    poly = sp.Poly(expression, epsilon)
    inc, omitted = [], []
    for (order,), coefficient in poly.terms():
        checkpoint("transition_jet_term")
        (inc if order < terms else omitted).append((order, coefficient))
    return inc, omitted


def _absolute_polynomial(expression, radius, controls, bound):
    """Majorize a polynomial on |control| <= bound using absolute coefficients."""
    p = sp.Poly(expression, radius, *controls)
    return sp.Add(
        *(sp.Abs(c) * radius**k * bound ** sum(powers) for (k, *powers), c in p.terms())
    )


def _finish(
    value,
    parameter,
    method,
    reduction,
    variable,
    domain,
    conditions,
    scale,
    constant,
    inputs,
):
    floats = sp.Tuple(*inputs).atoms(sp.Float)
    expression = _probability_precision(value, floats)
    if floats:
        return StatisticalResult(
            expression,
            parameter,
            sp.oo,
            method,
            "FORMAL",
            reduction=reduction,
            integration_variable=variable,
            domain=domain,
            conditions=conditions,
        )
    if constant == 0:
        return StatisticalResult(
            expression,
            parameter,
            sp.oo,
            method,
            "EXACT",
            reduction=reduction,
            integration_variable=variable,
            domain=domain,
            conditions=conditions,
        )
    remainder = Remainder.big_o(
        scale,
        parameter,
        sp.oo,
        source="explicit finite bound uniform on the bounded transition chart",
    )
    error = FiniteErrorBound(
        parameter, sp.oo, scale, constant, sp.S.One, conditions=conditions
    )
    return StatisticalResult(
        expression,
        parameter,
        sp.oo,
        method,
        "CERTIFIED",
        reduction=reduction,
        integration_variable=variable,
        domain=domain,
        conditions=conditions,
        remainder=remainder,
        error_bound=error,
    )


def gaussian_endpoint_transition(
    amplitude,
    variable,
    endpoint,
    *,
    parameter,
    center,
    curvature=1,
    direction="+",
    transition_bound=1,
    terms=2,
):
    """Expand a Gaussian saddle which crosses one fixed integration endpoint.

    The phase is curvature*(variable-center)**2. The amplitude is polynomial
    in the integration coordinate and center. The expansion is uniform for
    abs(center-endpoint)*sqrt(parameter) <= transition_bound. Exact
    coefficients use erfc and Gaussian moments. A finite error bound covers
    every retained order for exact input and parameter >= 1.
    """
    axes = _coordinates(variable, parameter, (center,), terms)
    endpoint, a, bound = _fixed_reals((endpoint, curvature, transition_bound), axes)
    if a.is_positive is not True or bound.is_positive is not True:
        raise ValueError("curvature and transition_bound must be positive")
    if direction not in ("+", "-"):
        raise ValueError("direction must be '+' or '-'")
    amplitude = sp.sympify(amplitude)
    if amplitude.has(parameter):
        raise NotImplementedError(
            "the transition amplitude must be independent of the large parameter"
        )
    _polynomial(amplitude, (variable, center), max_degree=12)

    sign = 1 if direction == "+" else -1
    epsilon = sp.Dummy("epsilon", positive=True)
    u = sp.Dummy("distance", nonnegative=True)
    tau = sp.Dummy("transition", real=True)
    root = sp.sqrt(a)
    with proof_stage("Gaussian endpoint moments"):
        local = amplitude.xreplace(
            {
                variable: endpoint + sign * epsilon * u,
                center: endpoint + sign * epsilon * tau,
            }
        )
        jet, omitted = _split_jet(local, epsilon, terms)
        m0 = sp.sqrt(sp.pi) * sp.erfc(-root * tau) / (2 * root)
        moments = [m0, tau * m0 + sp.exp(-a * tau**2) / (2 * a)]
        result = sp.S.Zero
        for order, coefficient in jet:
            for (power,), scalar in sp.Poly(coefficient, u).terms():
                while len(moments) <= power:
                    k = len(moments)
                    moments.append(
                        tau * moments[k - 1] + (k - 1) * moments[k - 2] / (2 * a)
                    )
                result += epsilon ** (order + 1) * scalar * moments[power]
        majorant = sp.Add(
            *(_absolute_polynomial(c, u, (tau,), bound) for _, c in omitted)
        )
        # (u-tau)^2 >= u^2/2 - bound^2, uniformly over this chart.
        constant = sp.exp(a * bound**2) * sp.Add(
            *(
                c
                * (2 / a) ** sp.Rational(k + 1, 2)
                * sp.gamma(sp.Rational(k + 1, 2))
                / 2
                for (k,), c in sp.Poly(majorant, u).terms()
            )
        )
    transition = sign * (center - endpoint) * sp.sqrt(parameter)
    result = result.xreplace({tau: transition, epsilon: parameter ** (-sp.S.Half)})
    conditions = (sp.Ge(parameter, 1), sp.Le(sp.Abs(transition), bound))
    start, end = (endpoint, sp.oo) if sign == 1 else (-sp.oo, endpoint)
    reduction = sp.Integral(
        amplitude * sp.exp(-parameter * a * (variable - center) ** 2),
        (variable, start, end),
    )
    return _finish(
        result,
        parameter,
        "gaussian-endpoint-transition",
        reduction,
        variable,
        sp.Interval(start, end),
        conditions,
        parameter ** (-sp.Rational(terms + 1, 2)),
        constant,
        (amplitude, endpoint, a, bound),
    )


def quartic_saddle_transition(
    amplitude,
    variable,
    *,
    parameter,
    quadratic_control,
    linear_control=None,
    quartic=1,
    quadratic_scale=1,
    linear_scale=1,
    location=0,
    higher_phase=0,
    transition_bound=1,
    terms=2,
):
    """Expand a quartic saddle with quadratic and optional linear unfolding.

    In displacement y the phase is quartic*y**4 + quadratic_scale*q*y**2
    + linear_scale*l*y + higher_phase. The optional higher phase is a
    nonnegative sum of even powers of y of degree at least six. The full-line
    expansion is uniform when abs(q)*sqrt(parameter) and
    abs(l)*parameter**(3/4) are bounded. Polynomial amplitudes may depend
    on either control. Exact inputs carry an explicit finite error bound
    when the expansion is truncated.
    """
    controls = (
        (quadratic_control,)
        if linear_control is None
        else (quadratic_control, linear_control)
    )
    axes = _coordinates(variable, parameter, controls, terms)
    a, b, c, center, bound = _fixed_reals(
        (quartic, quadratic_scale, linear_scale, location, transition_bound), axes
    )
    if a.is_positive is not True or bound.is_positive is not True:
        raise ValueError("quartic and transition_bound must be positive")
    amplitude, higher_phase = map(sp.sympify, (amplitude, higher_phase))
    if amplitude.has(parameter) or higher_phase.has(parameter, *controls):
        raise NotImplementedError(
            "higher phase coefficients must be fixed and amplitude independent of the large parameter"
        )
    _polynomial(amplitude, (variable, *controls), max_degree=12)

    epsilon = sp.Dummy("epsilon", positive=True)
    u = sp.Dummy("displacement", real=True)
    tau, sigma = (
        sp.Dummy(name, real=True)
        for name in ("quadratic_transition", "linear_transition")
    )
    extra = _polynomial(
        higher_phase.xreplace({variable: center + u}), (u,), max_degree=16
    )
    if any(
        coefficient != 0
        and (degree < 6 or degree % 2 or coefficient.is_nonnegative is not True)
        for (degree,), coefficient in extra.terms()
    ):
        raise NotImplementedError(
            "higher phase must have nonnegative coefficients of even powers of degree at least six"
        )

    with proof_stage("quartic saddle moments"):
        substitutions = {
            variable: center + epsilon * u,
            quadratic_control: epsilon**2 * tau,
        }
        if linear_control is not None:
            substitutions[linear_control] = epsilon**3 * sigma
        local = amplitude.xreplace(substitutions)
        perturbation = sp.Add(
            *(
                coefficient * epsilon ** (degree - 4) * u**degree
                for (degree,), coefficient in extra.terms()
                if coefficient != 0
            )
        )
        correction = sum((-perturbation) ** k / factorial(k) for k in range(terms))
        jet, omitted = _split_jet(local * correction, epsilon, terms)
        kernel = sp.exp(
            -a * u**4
            - b * tau * u**2
            - (c * sigma * u if linear_control is not None else 0)
        )
        result = sp.S.Zero
        for order, coefficient in jet:
            if linear_control is None:
                coefficient = sp.expand(
                    (coefficient + coefficient.xreplace({u: -u})) / 2
                )
            if coefficient != 0:
                result += epsilon ** (order + 1) * sp.Integral(
                    coefficient * kernel, (u, -sp.oo, sp.oo)
                )
        majorant = sp.Add(
            *(
                _absolute_polynomial(scalar, u, (tau, sigma), bound)
                for _, scalar in omitted
            )
        )
        if perturbation != 0:
            # For 0<epsilon<=1, the nonnegative perturbation is at most
            # epsilon*extra(abs(u)). Taylor's remainder for exp(-v) is
            # bounded by v**terms/terms! for v>=0.
            amplitude_bound = _absolute_polynomial(
                local, u, (tau, sigma, epsilon), bound
            )
            # Epsilon can be as large as one even when the control box is smaller.
            if (bound - 1).is_nonnegative is not True:
                amplitude_bound = _absolute_polynomial(
                    local, u, (tau, sigma, epsilon), sp.Max(sp.S.One, bound)
                )
            majorant += amplitude_bound * extra.as_expr() ** terms / factorial(terms)
        B = sp.Abs(b) * bound
        C = sp.Abs(c) * bound if linear_control is not None else sp.S.Zero
        # The quadratic and linear control terms each use at most a*u**4/4
        # plus their maximized defects for u>=0.
        defect = B**2 / a + 3 * C ** sp.Rational(4, 3) / (4 * a ** sp.Rational(1, 3))
        constant = sp.exp(defect) * sp.Add(
            *(
                coefficient
                * (2 / a) ** sp.Rational(k + 1, 4)
                * sp.gamma(sp.Rational(k + 1, 4))
                / 2
                for (k,), coefficient in sp.Poly(majorant, u).terms()
            )
        )
    tau_value = quadratic_control * sp.sqrt(parameter)
    mapping = {epsilon: parameter ** (-sp.Rational(1, 4)), tau: tau_value}
    conditions = [sp.Ge(parameter, 1), sp.Le(sp.Abs(tau_value), bound)]
    y = variable - center
    phase = a * y**4 + b * quadratic_control * y**2 + higher_phase
    if linear_control is not None:
        sigma_value = linear_control * parameter ** sp.Rational(3, 4)
        mapping[sigma] = sigma_value
        conditions.append(sp.Le(sp.Abs(sigma_value), bound))
        phase += c * linear_control * y
    reduction = sp.Integral(
        amplitude * sp.exp(-parameter * phase), (variable, -sp.oo, sp.oo)
    )
    return _finish(
        result.xreplace(mapping),
        parameter,
        "quartic-saddle-transition",
        reduction,
        variable,
        sp.S.Reals,
        tuple(conditions),
        parameter ** (-sp.Rational(terms + 1, 4)),
        constant,
        (amplitude, higher_phase, a, b, c, center, bound),
    )


def cubic_saddle_transition(phase, amplitude, variable, *, parameter):
    """Evaluate a full-line real cubic oscillatory integral via Ai and Ai'.

    The phase must be a real cubic with proved nonzero leading coefficient
    and the amplitude affine in the integration coordinate. Completing the
    cubic retains the exact transition argument even when its linear term
    changes sign or vanishes.
    """
    _coordinates(variable, parameter, (), 2)
    phase, amplitude = map(sp.sympify, (phase, amplitude))
    if phase.has(parameter) or amplitude.has(parameter):
        raise NotImplementedError(
            "phase and amplitude must be independent of the large parameter"
        )
    p = _polynomial(phase, (variable,), max_degree=3)
    _polynomial(amplitude, (variable,), max_degree=1)
    cubic = p.nth(3)
    sign = sp.sign(cubic)
    if sign not in (-1, 1) or any(coef.is_real is not True for coef in p.coeffs()):
        raise NotImplementedError(
            "the phase must be real cubic with a proved leading sign"
        )
    with proof_stage("cubic completion and Airy moments"):
        center = -p.nth(2) / (3 * cubic)
        dilation = (3 * parameter * sp.Abs(cubic)) ** sp.Rational(1, 3)
        argument = (
            sign * parameter * phase.diff(variable).subs(variable, center) / dilation
        )
        value = (
            2
            * sp.pi
            * sp.exp(sp.I * parameter * phase.subs(variable, center))
            / dilation
            * (
                amplitude.subs(variable, center) * sp.airyai(argument)
                - sp.I
                * sign
                * amplitude.diff(variable)
                * sp.airyaiprime(argument)
                / dilation
            )
        )
    reduction = sp.Integral(
        amplitude * sp.exp(sp.I * parameter * phase), (variable, -sp.oo, sp.oo)
    )
    return _finish(
        value,
        parameter,
        "cubic-saddle-transition",
        reduction,
        variable,
        sp.S.Reals,
        (sp.Gt(parameter, 0),),
        sp.S.Zero,
        sp.S.Zero,
        (phase, amplitude),
    )
