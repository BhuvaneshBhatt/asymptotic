"""Certified local and tail limits of zeta and gamma compositions."""

import sympy as sp

from ._polynomial_bounds import bounded_degree
from .compact_limit_germs import answer
from .fixed_ray_branch_germs import DirectionalInfinity
from .limit_models import LimitEvidence, LimitStatus
from .local_tail_germs import fixed_finite, rational_order, real_endpoint_charts
from .special_functions import QPolyGamma, RiemannSiegelZ


def dirichlet_zeta_tail_certificate(expr, x, point, domain, assumptions):
    """Propagate the first two Dirichlet terms through algebraic factors.

    Requires fixed real shifts and noncancelling constant or linear terms in
    each factor. Higher-order cancellations need additional Dirichlet terms.
    """
    if (
        point is not sp.oo
        or domain is not sp.true
        or assumptions is not sp.true
        or not expr.has(sp.zeta)
        or expr.has(sp.Float)
        or sp.count_ops(expr) > 90
    ):
        return None
    atoms = expr.atoms(sp.zeta)
    if len(atoms) > 5:
        return None
    delta = sp.Dummy("first_dirichlet_tail", positive=True)
    markers = {a: sp.Dummy("zeta_factor") for a in atoms}
    models = {}
    for atom, marker in markers.items():
        if len(atom.args) != 1:
            return None
        shift = sp.expand_mul(atom.args[0] - x)
        if shift.has(x) or shift.is_real is not True or shift.is_finite is not True:
            return None
        models[marker] = 1 + 2 ** (-shift) * delta
    order, coefficient = sp.S.Zero, sp.S.One
    for factor in sp.Mul.make_args(expr.xreplace(markers)):
        base, exponent = factor.as_base_exp()
        if exponent.is_Rational is not True or abs(exponent) > 12 or base.has(x):
            return None
        if bounded_degree(base, tuple(models), 8) is None:
            return None
        approx = sp.Poly(base.xreplace(models), delta)
        if any(
            c.is_finite is not True or c.is_real is not True for c in approx.coeffs()
        ):
            return None
        lead = approx.nth(0)
        if lead == 0:
            lead = approx.nth(1)
            order += exponent
        if lead.is_zero is not False or (
            exponent.is_Integer is not True and lead.is_positive is not True
        ):
            return None
        coefficient *= lead**exponent
    if order > 0:
        value = sp.S.Zero
    elif order == 0:
        value = coefficient
    else:
        value = DirectionalInfinity(coefficient)
    return answer(
        value,
        "dirichlet_zeta_first_tail",
        "For fixed real shift c, summing the Dirichlet series past n=2 "
        "bounds its tail by O(3**(-x)). Nonzero constant or 2**(-x) "
        "coefficients therefore control each algebraic factor.",
    )


def _right_half_plane_tail(argument, t):
    real = sp.expand_mul(sp.re(argument))
    log_coefficient = real.coeff(sp.log(t))
    rest = real - log_coefficient * sp.log(t)
    if not rest.has(t):
        return log_coefficient.is_negative is True and fixed_finite(rest)
    if any(bounded_degree(p, (t,), 8) is None for p in rest.as_numer_denom()):
        return False
    data = rational_order(rest, t)
    return data is not None and data[0] < 0 and data[1].is_positive is True


def _q_digamma_on_chart(expr, x, chart, t):
    along = expr.subs(x, chart)
    atoms = list(along.atoms(QPolyGamma))
    if not atoms or len(atoms) > 4:
        return None
    markers = {atom: sp.Dummy("q_digamma") for atom in atoms}
    skeleton = along.xreplace(markers)
    if skeleton.has(t) or bounded_degree(skeleton, tuple(markers.values()), 1) is None:
        return None
    if not all(fixed_finite(c) for c in sp.Poly(skeleton, *markers.values()).coeffs()):
        return None
    replacements = {}
    for atom, marker in markers.items():
        order, argument, q = atom.args
        if (
            order != 0
            or q.has(t)
            or q.is_finite is not True
            or q.is_positive is not True
            or (q - 1).is_zero is not False
            or not _right_half_plane_tail(argument, t)
        ):
            return None
        # The reciprocal-base identity contributes a quadratic to log Gamma_q.
        # The product for 0<q<1 supplies an exponentially small digamma error.
        if (q - 1).is_positive is True:
            replacements[marker] = (argument - sp.Rational(3, 2)) * sp.log(q) - sp.log(
                1 - 1 / q
            )
        elif (q - 1).is_negative is True:
            replacements[marker] = -sp.log(1 - q)
        else:
            return None
    model = sp.expand_mul(skeleton.xreplace(replacements))
    if not model.has(t):
        return sp.simplify(model) if fixed_finite(model) else None
    if any(bounded_degree(p, (t,), 8) is None for p in model.as_numer_denom()):
        return None
    data = rational_order(model, t)
    if data is not None and data[0] < 0:
        return DirectionalInfinity(data[1])
    # A complex constant offset can coexist with a real rational divergence.
    real, imaginary = map(sp.expand_mul, (sp.re(model), sp.im(model)))
    data = rational_order(real, t)
    if (
        data is not None
        and data[0] < 0
        and not imaginary.has(t)
        and fixed_finite(imaginary)
    ):
        return DirectionalInfinity(data[1])
    return None


def q_digamma_certificate(expr, x, point, domain, assumptions):
    """Use the convergent q-product for fixed positive bases other than one."""
    if (
        not expr.has(QPolyGamma)
        or assumptions is not sp.true
        or expr.has(sp.Float)
        or sp.count_ops(expr) > 65
    ):
        return None
    t = sp.Dummy("q_digamma_coordinate", positive=True)
    charts = real_endpoint_charts(x, point, domain, t)
    values = [_q_digamma_on_chart(expr, x, chart, t) for chart in charts]
    if not values or values[0] is None or any(value != values[0] for value in values):
        return None
    return answer(
        values[0],
        "q_digamma_right_half_plane",
        "The digamma q-product remainder is bounded by a constant times "
        "min(q,1/q)**Re(argument), uniformly in its imaginary part. For q>1 "
        "the reciprocal-base identity contributes (argument-3/2)*log(q).",
    )


def _loggamma_boundary(center, rotation):
    if center.is_positive is True:
        return sp.log(sp.gamma(center))
    if (
        center.is_negative is not True
        or center.is_integer is not False
        or rotation == 0
    ):
        return None
    shifts = sp.ceiling(-center)
    return sp.log(sp.Abs(sp.gamma(center))) - sp.I * sp.pi * shifts * rotation


def riemann_siegel_certificate(expr, x, point, domain, assumptions):
    """Use the log-gamma recurrence and zeta analyticity on horizontal rays."""
    if (
        expr.func is not RiemannSiegelZ
        or assumptions is not sp.true
        or domain is not sp.true
        or x.is_integer is True
        or x.is_real is False
        or x.is_finite is False
        or point.is_finite is not True
        or (x.is_real is True and point.is_real is False)
    ):
        return None
    z = expr.args[0]
    slope = sp.diff(z, x)
    center = z.subs(x, point)
    if (
        slope.has(x)
        or slope.is_real is not True
        or slope.is_zero is not False
        or center.is_finite is not True
        or sp.re(center) != 0
    ):
        return None
    alpha = sp.Rational(1, 4) + sp.I * center / 2
    beta = sp.Rational(1, 4) - sp.I * center / 2
    zeta_argument = sp.S.Half + sp.I * center
    if zeta_argument == 1 or alpha.is_real is not True or beta.is_real is not True:
        return None
    t = sp.Dummy("siegel_ray_radius", positive=True)
    if point.is_real is True:
        charts = real_endpoint_charts(x, point, domain, t)
        sides = tuple(sp.sign((q - point) / t) for q in charts)
        if not sides:
            return None
    else:
        sides = (1, -1)
    zeta_value = sp.zeta(zeta_argument)
    alpha_pole = alpha.is_nonpositive is True and alpha.is_integer is True
    beta_pole = beta.is_nonpositive is True and beta.is_integer is True
    if (alpha_pole and zeta_value == 0 and not beta_pole) or (
        beta_pole and not alpha_pole
    ):
        return answer(
            sp.S.Zero,
            "riemann_siegel_gamma_order",
            "The log-gamma phase has modulus equal to the square root of "
            "the absolute gamma ratio times a finite nonzero exponential. "
            "The gamma poles are simple, and the zeta factor is analytic "
            "and vanishes if the numerator has a pole.",
        )
    if alpha_pole or beta_pole:
        return None
    n = sp.Dummy("siegel_ray_index", positive=True, integer=True)
    evidence = []
    for side in sides:
        rotation = side * sp.sign(slope)
        a, b = _loggamma_boundary(alpha, rotation), _loggamma_boundary(beta, -rotation)
        if a is None or b is None:
            return None
        value = sp.simplify(
            sp.exp((a - b) / 2 - sp.I * center * sp.log(sp.pi) / 2) * zeta_value
        )
        evidence.append(
            LimitEvidence(
                "riemann_siegel_loggamma_boundary",
                "The log-gamma recurrence moves both arguments to positive real "
                "centers. Each crossed negative factor contributes its signed "
                "principal-log phase. Zeta is regular at the stated point.",
                ((x, point + side / n),),
                value,
            )
        )
    if not evidence:
        return None
    if any(item.value != evidence[0].value for item in evidence):
        return LimitStatus.DOES_NOT_EXIST, None, tuple(evidence)
    if point.is_real is not True:
        # Agreement along the horizontal rays does not certify a whole-plane limit.
        return None
    return LimitStatus.PROVED, evidence[0].value, tuple(evidence)
