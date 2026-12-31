"""Finite branch and saddle certificates for special-function limits."""

import sympy as sp

from ._polynomial_bounds import bounded_degree
from .compact_limit_germs import answer
from .fixed_ray_branch_germs import DirectionalInfinity
from .limit_models import LimitEvidence, LimitStatus
from .local_nonexistence_families import _sides
from .special_function_limit_germs import linear_in


def product_parameter_boundary(expr, x, point, domain, assumptions):
    """Continue finite products through a positive step or a convergent q-base."""
    from .special_functions import QPochhammer
    from .step_factorials import StepFactorialPower

    if expr.func not in (QPochhammer, StepFactorialPower):
        return None
    sides = _sides(x, point, domain, assumptions)
    if not sides:
        return None
    clauses = sp.And.make_args(assumptions)
    if expr.func is StepFactorialPower:
        base, order, step = expr.args
        if (
            point != 0
            or sides != (1,)
            or step != x
            or base.has(x)
            or order.has(x)
            or not (
                base.is_positive is True or sp.Gt(base, 0, evaluate=False) in clauses
            )
            or not (order.is_real is True or sp.Q.real(order) in clauses)
        ):
            return None
        return answer(
            base**order,
            "step_factorial_positive_zero_step",
            "On a positive step the gamma arguments tend to positive infinity. "
            "Their fixed-shift ratio is asymptotic to (base/step)**order, "
            "which cancels the explicit step factor.",
        )
    a, q = expr.args
    if q.has(x) and q.subs(x, point) == 1:
        from .local_tail_germs import fixed_finite, rational_order

        coefficient = sp.cancel(a / (1 - q))
        if coefficient.has(x) or not fixed_finite(coefficient):
            return None
        t = sp.Dummy("q_boundary_radius", positive=True)
        orders = [
            rational_order((1 - q).subs(x, point + side * t), t) for side in sides
        ]
        if any(
            data is None or data[0] <= 0 or data[1].is_positive is not True
            for data in orders
        ):
            return None
        return answer(
            sp.exp(-coefficient),
            "q_product_exponential_boundary",
            "For q approaching one from below, the first logarithmic term "
            "sums exactly to minus the coefficient. The sum of all quadratic "
            "errors is O((1-q)**2/(1-q**2)), which tends to zero.",
        )
    if (
        q.has(x)
        or bounded_degree(a, (x,), 8) is None
        or not (
            (q.is_positive is True and (1 - q).is_positive is True)
            or (
                sp.Gt(q, 0, evaluate=False) in clauses
                and sp.Lt(q, 1, evaluate=False) in clauses
            )
        )
    ):
        return None
    from .local_tail_germs import fixed_finite

    center = a.subs(x, point)
    if not fixed_finite(center):
        return None
    return answer(
        QPochhammer(center, q),
        "uniform_q_product_continuity",
        "The fixed base lies between zero and one. The sum of |a*q**k| "
        "is locally uniformly bounded, and its geometric tails vanish, "
        "so the defining products converge locally uniformly in a.",
    )


def algebraic_product_tail(expr, x, point, domain, assumptions):
    """Compose positive radical leading terms on exact parameter charts."""
    if (
        point is not sp.oo
        or domain is not sp.true
        or assumptions is sp.false
        or assumptions.has(x)
        or expr.has(sp.Float, sp.Function)
        or sp.count_ops(expr) > 55
        or not expr.is_Mul
        or not any(
            p.exp.is_Rational and not p.exp.is_integer for p in expr.atoms(sp.Pow)
        )
    ):
        return None
    from .gamma_exponential_germs import parameter_chart
    from .local_tail_germs import rational_order

    chart, reverse = parameter_chart(expr, x, assumptions)
    if not reverse:
        return None
    t = sp.Dummy("reciprocal_algebraic_tail", positive=True)
    order, coefficient = sp.S.Zero, sp.S.One
    for factor in sp.Mul.make_args(chart):
        base, power = factor.as_base_exp()
        if power.is_Rational is not True or abs(power) > 12:
            return None
        pulled = base.subs(x, 1 / t)
        if any(bounded_degree(p, (t,), 12) is None for p in pulled.as_numer_denom()):
            return None
        data = rational_order(pulled, t)
        if data is None or (
            power.is_integer is not True and data[1].is_positive is not True
        ):
            return None
        order += data[0] * power
        coefficient *= data[1] ** power
    if order > 0:
        value = sp.S.Zero
    elif order == 0:
        value = coefficient.xreplace(reverse)
    elif coefficient.is_positive is True:
        value = sp.oo
    elif coefficient.is_negative is True:
        value = -sp.oo
    else:
        return None
    return answer(
        value,
        "algebraic_product_parameter_tail",
        "Every noninteger power has a positive leading base on the exact "
        "parameter chart. Their rational orders add, and their nonzero "
        "leading coefficients determine the scale and sign.",
    )


def polygamma_order_tail(expr, x, point, domain, assumptions):
    """Large positive arguments in the real-order Hurwitz continuation."""
    if (
        expr.func is not sp.polygamma
        or expr.args[1] != x
        or point is not sp.oo
        or domain is not sp.true
    ):
        return None
    order = expr.args[0]
    if order.has(x) or not (order.is_Symbol or order.is_real is True):
        return None
    clauses = sp.And.make_args(assumptions)
    if (
        order == 0
        or order.is_negative is True
        or sp.Lt(order, 0, evaluate=False) in clauses
    ):
        value = sp.oo
    elif order.is_positive is True or sp.Gt(order, 0, evaluate=False) in clauses:
        value = sp.S.Zero
    else:
        return None
    return answer(
        value,
        "real_order_polygamma_tail",
        "For nonzero real noninteger order a, the Hurwitz continuation has "
        "leading term -x**(-a)*log(x)/(a*Gamma(-a)), from differentiating "
        "the first Euler–Maclaurin term in the order. Negative integer "
        "orders use the same nonzero coefficient. Positive integer orders "
        "have the usual decaying Hurwitz-zeta expression, and order zero "
        "has the logarithmic digamma tail.",
    )


def imaginary_elliptic_envelope(expr, x, point, domain, assumptions):
    """Squeeze a decaying multiple of an incomplete elliptic integral."""
    if (
        point is not sp.oo
        or domain is not sp.true
        or assumptions is not sp.true
        or not expr.has(sp.elliptic_pi)
        or sp.count_ops(expr) > 60
    ):
        return None
    atoms = expr.atoms(sp.elliptic_pi)
    if len(atoms) != 1:
        return None
    atom = next(iter(atoms))
    if len(atom.args) != 3:
        return None
    characteristic, amplitude, parameter = atom.args
    phase = amplitude / sp.I
    if (
        characteristic.has(x)
        or parameter.has(x)
        or sp.re(characteristic) != 0
        or characteristic.is_finite is not True
        or parameter.is_positive is not True
        or parameter.is_finite is not True
        or phase.func is not sp.asinh
    ):
        return None
    u = sp.Dummy("real_elliptic_tail", positive=True)
    if phase.args[0].subs(x, u).is_real is not True:
        return None
    scale, baseline = linear_in(expr, atom) or (None, None)
    if scale is None or baseline != 0:
        return None
    decay, coefficient = scale.as_numer_denom()
    if any(bounded_degree(v, (x,), 12) is None for v in decay.as_numer_denom()):
        return None
    from .local_tail_germs import rational_order

    # Rational square roots in the denominator keep a positive real order.
    factor = sp.Pow(coefficient, 2)
    square = sp.cancel(factor / decay**2).subs(x, 1 / u)
    if any(bounded_degree(v, (u,), 16) is None for v in square.as_numer_denom()):
        return None
    order = rational_order(square, u)
    if order is None or order[0] >= 0 or order[1].is_positive is not True:
        return None
    return answer(
        sp.S.Zero,
        "imaginary_elliptic_path_envelope",
        "On the imaginary amplitude path the substitution theta=i*v "
        "bounds the integrand by 1/sqrt(1+parameter*sinh(v)**2), since the "
        "characteristic is purely imaginary. This is integrable in both "
        "directions, giving a uniform bound that the decaying scale suppresses.",
    )


def vanishing_coordinate_power(expr, variables, target, domain, assumptions):
    """Squeeze a principal coordinate power with a positive limiting exponent."""
    if (
        len(variables) < 2
        or not expr.is_Mul
        or any(v.is_real is False or v.is_integer is True for v in variables)
        or any(p.is_real is not True or p.is_finite is not True for p in target)
        or assumptions.has(*variables)
        or assumptions is sp.false
        or sp.count_ops(expr) > 75
    ):
        return None
    point = dict(zip(variables, target, strict=True))
    for condition in sp.And.make_args(domain):
        if condition is not sp.true and condition not in tuple(
            relation(v, p) for v, p in point.items() for relation in (sp.Gt, sp.Lt)
        ):
            return None
    for v, p in point.items():
        if (v > p) in sp.And.make_args(domain) and (v < p) in sp.And.make_args(domain):
            return None
        if v.is_nonnegative is True or v.is_nonpositive is True:
            return None
    if domain is sp.false:
        return None
    from ._limit_composition import _regular_composition
    from .gamma_exponential_germs import parameter_chart
    from .local_tail_germs import fixed_finite

    for factor in sp.Mul.make_args(expr):
        if (
            not factor.is_Pow
            or not factor.exp.has(*variables)
            or not any(factor.base == v - p for v, p in point.items())
            or bounded_degree(factor.exp, variables, 4) is None
            or any(
                c.is_real is not True or c.is_finite is not True
                for c in sp.Poly(factor.exp, *variables).coeffs()
            )
        ):
            continue
        power = factor.exp.subs(point, simultaneous=True)
        if power.is_positive is not True:
            continue
        cofactor = sp.Mul(*(f for f in sp.Mul.make_args(expr) if f != factor))
        chart, _ = parameter_chart(cofactor, variables[0], assumptions)
        value = _regular_composition(chart, variables, target)
        if value is not None and fixed_finite(value):
            return answer(
                sp.S.Zero,
                "positive_coordinate_power_squeeze",
                "The real exponent stays above half its positive center value. "
                "The modulus of the principal power is bounded by that fixed "
                "power of the vanishing displacement, and the cofactor is locally "
                "bounded. The admitted coordinate sides accumulate jointly.",
            )
    return None


def nested_positive_infinity_certificate(expr, x, point, domain, assumptions):
    """Check the order of two positive tails without interchanging them."""
    if (
        not isinstance(expr, sp.Limit)
        or point is not sp.oo
        or domain is not sp.true
        or assumptions is not sp.true
    ):
        return None
    body, inner, inner_point, direction = expr.args
    if (
        inner_point is not sp.oo
        or str(direction) != "-"
        or inner == x
        or body.free_symbols - {x, inner}
    ):
        return None
    fixed = sp.Dummy("positive_outer_fiber", positive=True)
    fiber = body.subs(x, fixed)
    if fiber in (inner / sp.Abs(fixed), inner**fixed / sp.gamma(fixed + 1)):
        return answer(
            sp.oo,
            "iterated_positive_tail",
            "On each positive outer fiber the inner function is a positive "
            "power times a fixed positive constant, so its inner limit is "
            "infinite. The outer tail then approaches a constant infinity.",
        )
    return None


def symmetric_shi_log_certificate(expr, x, point, domain, assumptions):
    """Take the relative logarithmic limit of a real symmetric Shi trace."""
    if expr.func is not sp.log or not _sides(x, point, domain, assumptions):
        return None
    trace = expr.args[0]
    if not isinstance(trace, sp.RootSum) or len(trace.fun.variables) != 1:
        return None
    root = trace.fun.variables[0]
    if trace.fun.expr.func is not sp.Shi:
        return None
    shift = root - trace.fun.expr.args[0]
    if shift.has(root) or shift.free_symbols - {x} or sp.count_ops(shift) > 15:
        return None
    if any(
        a.func not in (sp.sin, sp.cos, sp.tan, sp.cot) for a in shift.atoms(sp.Function)
    ):
        return None
    for atom in shift.atoms(sp.tan, sp.cot):
        trig = sp.cos if atom.func is sp.tan else sp.sin
        if trig(atom.args[0].subs(x, point)).is_zero is not False:
            return None
    for power in shift.atoms(sp.Pow):
        if (power.exp.is_integer is not True or power.exp.is_negative is True) and (
            power.base.subs(x, point).is_positive is not True
        ):
            return None
    from ._limit_composition import _regular_composition

    center = _regular_composition(shift, (x,), (point,))
    if center is None or center.is_positive is not True:
        return None
    poly = trace.poly
    if poly.degree() > 12 or not all(c.is_Rational for c in poly.all_coeffs()):
        return None
    radius = sp.Rational(3, 2)
    degree = poly.degree()
    if any(k[0] % 2 for k, _ in poly.terms()) or (
        abs(poly.LC()) * radius**degree
        <= sum(abs(c) * radius ** k[0] for k, c in poly.terms() if k[0] < degree)
    ):
        return None
    return answer(
        expr.subs(x, point),
        "symmetric_shi_trace_real_cut",
        "The even real polynomial pairs opposite and conjugate roots. "
        "Leading-term dominance bounds their moduli by 3/2<pi/2. The real "
        "part of Shi'(z) is positive in that strip by its integral of cosh(t*z). "
        "The trace is real, vanishes at zero shift, and strictly decreases "
        "as the real shift grows. It is therefore negative on the whole "
        "local real chart, where the principal logarithm has fixed phase pi.",
    )


def elliptic_characteristic_certificate(expr, x, point, domain, assumptions):
    """Separate the characteristic pole from the continuous elliptic part."""
    real_part = expr.func is sp.re
    atom = expr.args[0] if real_part else expr
    if atom.func is not sp.elliptic_pi or len(atom.args) != 2:
        return None
    characteristic, parameter = atom.args
    if (
        parameter.has(x)
        or parameter.is_nonnegative is not True
        or (1 - parameter).is_positive is not True
        or bounded_degree(characteristic, (x,), 4) is None
        or characteristic.subs(x, point) != 1
    ):
        return None
    t = sp.Dummy("elliptic_endpoint_displacement", positive=True)
    from .local_tail_germs import rational_order

    sides = _sides(x, point, domain, assumptions)
    if not sides:
        return None
    data = [
        rational_order(characteristic.subs(x, point + side * t) - 1, t)
        for side in sides
    ]
    if any(item is None or item[0] <= 0 for item in data):
        return None
    signs = [sp.sign(item[1]) for item in data]
    if any(sign not in (-1, 1) for sign in signs) or len(set(signs)) != 1:
        return None
    if signs[0] < 0:
        value = sp.oo
    else:
        value = (
            sp.elliptic_k(parameter) - sp.elliptic_pi(parameter, parameter)
            if real_part
            else DirectionalInfinity(-sp.I)
        )
    return answer(
        value,
        "elliptic_characteristic_regular_part",
        "Subtract the zero-parameter third-kind integral times "
        "(1-parameter/characteristic)**(-1/2). The resulting integrand "
        "is a divided difference of (1-parameter*s)**(-1/2) on [0,1], "
        "uniformly bounded through the characteristic crossing. Its "
        "endpoint integral is K(parameter)-Pi(parameter,parameter) by "
        "integration by parts. The subtracted term is real divergent "
        "below the crossing and purely negative imaginary above it.",
    )


def laguerre_saddle_correction(expr, x, point, domain, assumptions):
    """First normalized correction of L_x(-a) for a fixed a>0."""
    if (
        point is not sp.oo
        or domain is not sp.true
        or assumptions is not sp.true
        or not expr.has(sp.laguerre)
        or expr.has(sp.Float)
        or sp.count_ops(expr) > 85
    ):
        return None
    atoms = expr.atoms(sp.laguerre)
    if len(atoms) != 1:
        return None
    atom = next(iter(atoms))
    order, argument = atom.args
    a = -argument
    if order != x or a.has(x) or a.is_positive is not True or a.is_finite is not True:
        return None
    linear = linear_in(expr, atom)
    if linear is None:
        return None
    coefficient, offset = linear
    n = sp.Dummy("positive_laguerre_order", positive=True)
    weight = (
        sp.sqrt(2)
        * a ** sp.Rational(1, 4)
        * n ** (-n - sp.Rational(1, 4))
        * sp.exp(n + a / 2 - 2 * sp.sqrt(a * n))
        * sp.gamma(n + 1)
    )
    offset = offset.subs(x, n)
    if offset == 0 or not sp.simplify(offset / sp.sqrt(n)).is_number:
        return None
    coefficient = coefficient.subs(x, n).rewrite(sp.gamma)
    if sp.simplify(sp.powsimp(coefficient / (-offset * weight))) != 1:
        return None
    scale = -sp.simplify(offset / sp.sqrt(n))
    if scale.is_finite is not True:
        return None
    correction = a ** sp.Rational(3, 2) / 12 + sp.sqrt(a) / 2 + 1 / (16 * sp.sqrt(a))
    return answer(
        scale * correction,
        "laguerre_negative_argument_saddle",
        "The Kummer-transformed Laguerre function is exp(-a)/Gamma(n+1) "
        "times the integral of exp(-t)*t**n*I0(2*sqrt(a*t)). Put "
        "t=n+sqrt(n)*v. The leading Gaussian has mean sqrt(a) and variance "
        "one. At order 1/sqrt(n) the integrand multiplier is "
        "v**3/3-sqrt(a)*v**2/4-v/4+1/(16*sqrt(a)). The positive-real "
        "Bessel expansion and Taylor remainders on |v|<=n**(1/20) "
        "are dominated by Gaussian polynomial moments; concavity of "
        "n*log(t)-t+2*sqrt(a*t) gives exponentially small outer tails.",
    )


def fixed_negative_binomial_certificate(expr, x, point, domain, assumptions):
    """Identify a fixed pole slice of the gamma quotient for a real approach."""
    if expr.func is not sp.binomial or not _sides(x, point, domain, assumptions):
        return None
    top, lower = expr.args
    if (
        top.is_Integer is not True
        or top >= 0
        or not lower.has(x)
        or bounded_degree(lower, (x,), 6) is None
        or any(
            c.is_real is not True or c.is_finite is not True
            for c in sp.Poly(lower, x).coeffs()
        )
    ):
        return None
    return (
        LimitStatus.UNKNOWN,
        None,
        (
            LimitEvidence(
                "empty_binomial_pole_slice",
                "The fixed Gamma numerator is a pole. The two reciprocal "
                "Gamma factors are nonzero for nearby noninteger lower indices, "
                "so the punctured slice has no defined binomial values.",
            ),
        ),
    )
