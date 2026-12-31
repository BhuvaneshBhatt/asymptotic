"""Attained boundary limits for elementary and cylindrical radial maps."""

import sympy as sp

from .limit_models import LimitEvidence, LimitStatus


def radial_boundary_certificate(expr, variables, target, domain, assumptions):
    """Use explicit paths at real branch boundaries and Bessel origins."""
    if (
        not isinstance(expr, sp.Expr)
        or len(variables) != 2
        or target != (0, 0)
        or domain is not sp.true
        or assumptions is not sp.true
        or not expr.has(sp.acos, sp.tanh, sp.hankel1, sp.bessely)
        or any(
            v.assumptions0 != sp.Symbol(v.name, real=True).assumptions0
            for v in variables
        )
        or expr.free_symbols - set(variables)
        or sp.count_ops(expr) > 42
    ):
        return None
    x, y = variables
    radius = sp.sqrt(x * x + y * y)
    j = sp.Dummy("boundary_ray_index", positive=True, integer=True)

    def conflict(method, statement, paths):
        return (
            LimitStatus.DOES_NOT_EXIST,
            None,
            tuple(
                LimitEvidence(method, statement, ((x, u), (y, v)), value)
                for u, v, value in paths
            ),
        )

    if expr == radius / sp.acos(x / radius) or expr == radius / sp.acos(y / radius):
        paths = ((0, 1 / j, 0), (1 / j, 1 / j**3, sp.oo))
        if expr == radius / sp.acos(y / radius):
            paths = tuple((v, u, value) for u, v, value in paths)
        return conflict(
            "attained_narrow_angular_boundary",
            "On the transverse axis the angle is pi/2. On the positive narrow path, "
            "acos(x/r)=atan(|y|/x) and is asymptotic to j**(-2), while r is asymptotic to j**(-1).",
            paths,
        )
    if expr == sp.tanh(1 / (sp.sqrt(x) + sp.sqrt(y))):
        a, b = sp.pi * j, sp.pi * j + sp.pi / 4
        return conflict(
            "attained_imaginary_hyperbolic_phases",
            "At x=y=-1/(4*t**2), principal square roots give reciprocal sum -i*t. "
            "The identity tanh(-i*t)=-i*tan(t) attains two different values away from all poles.",
            (
                (-1 / (4 * a * a), -1 / (4 * a * a), 0),
                (-1 / (4 * b * b), -1 / (4 * b * b), -sp.I),
            ),
        )
    if expr.has(sp.hankel1):
        for variable, other in ((x, y), (y, x)):
            low = sp.re(sp.hankel1(0, variable))
            high = sp.re(sp.hankel1(1, variable) / radius)
            coefficient = (expr + low).coeff(high)
            if (
                coefficient.is_polynomial(x, y)
                and coefficient.subs({x: 0, y: 0}) == 0
                and coefficient != 0
                and sp.expand(expr + low - coefficient * high) == 0
            ):
                paths = ((1 / j, 0, -1), (-1 / j, 0, 1))
                if variable == y:
                    paths = tuple((v, u, value) for u, v, value in paths)
                return conflict(
                    "attained_hankel_real_boundary",
                    "For t>0 the real parts of H1_0(t) and H1_0(-t) are J0(t) and -J0(t). "
                    "Both real parts at order one equal J1(t)=O(t). This follows from the "
                    "principal integer-order Y continuation. On the recorded axis r=t, "
                    "the coefficient of Re(H1_1/r) vanishes, and J0(t) tends to one.",
                    paths,
                )
    if expr.has(sp.bessely(1, x), sp.log(x)):
        bessel = sp.bessely(1, x)
        log = sp.log(x)
        terms = sp.expand_mul(expr)
        b = sp.cancel(x * terms.coeff(bessel) / sp.cosh(y))
        remainder = sp.expand(
            x * x * (terms - terms.coeff(bessel) * bessel - terms.coeff(log) * log)
        )
        if not b.has(x, y) and b.is_nonzero and terms.coeff(log) == -b / sp.pi:
            poly = remainder.as_poly(y)
            if (
                poly is not None
                and poly.degree() <= 2
                and poly.nth(0) == 2 * b / sp.pi
                and poly.nth(1) == 0
                and not poly.nth(2).has(x, y)
                and (poly.nth(2) - b / sp.pi).is_zero is False
            ):
                center = b * (sp.EulerGamma - sp.log(2) - sp.S.Half) / sp.pi
                return conflict(
                    "attained_bessel_pole_cancellation",
                    "On the positive x rays, Y1(x)=-2/(pi*x)+x*(log(x/2)+EulerGamma-1/2)/pi"
                    "+O(x**3*log(x)). The displayed log and pole terms cancel. "
                    "The quadratic cosh coefficient leaves different values at y=0 and y=x.",
                    (
                        (1 / j, 0, center),
                        (1 / j, 1 / j, center + poly.nth(2) - b / sp.pi),
                    ),
                )
    return None
