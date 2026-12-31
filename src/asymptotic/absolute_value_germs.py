"""Exact real absolute-value identities and monotone pole composition."""

import sympy as sp

from ._limit_composition import _regular_composition
from .limit_models import LimitEvidence, LimitStatus
from .local_path_witnesses import _nonzero_germ


def absolute_value_certificate(expr, variables, target, domain, assumptions):
    """Certify an absolute-value quotient on its original punctured domain."""
    if (
        not isinstance(expr, sp.Expr)
        or not expr.has(sp.Abs)
        or domain is not sp.true
        or assumptions is not sp.true
        or any(
            v.assumptions0 != sp.Symbol(v.name, real=True).assumptions0
            for v in variables
        )
        or any(p.is_real is not True or p.is_finite is not True for p in target)
        or expr.free_symbols - set(variables)
        or sp.count_ops(expr) > 32
    ):
        return None
    head = expr.func
    argument = expr.args[0] if head in (sp.atan, sp.tanh) else expr
    coefficient, quotient = argument.as_coeff_Mul()
    if coefficient.is_zero is not False:
        return None
    absolute = quotient.atoms(sp.Abs)
    if len(absolute) != 1:
        return None
    atom = next(iter(absolute))
    inner = atom.args[0]
    if inner.is_real is not True:
        return None
    if _regular_composition(inner, variables, target) != 0:
        from ._continuous_germs import continuous_germ

        regular = continuous_germ(inner, variables, target, domain, assumptions)
        if regular is None or regular[1] != 0:
            return None
    power = quotient.as_powers_dict().get(atom, sp.S.Zero)
    if power.is_Rational is not True:
        return None
    remainder = sp.factor(sp.cancel(quotient / atom**power))
    if remainder == inner * sp.sign(inner) and power == -1:
        value = coefficient
    elif remainder == sp.sign(inner) / inner and power == 0:
        value = coefficient * sp.oo
    else:
        base, exponent = remainder.as_base_exp()
        if base == 1:
            exponent = 0
        elif base != inner or exponent.is_even is not True:
            return None
        order = power + exponent
        if order > 0:
            value = sp.S.Zero
        elif order < 0:
            value = coefficient * sp.oo
        else:
            value = coefficient
    if head in (sp.atan, sp.tanh):
        value = head(value)
    t = sp.Dummy("absolute_ray_radius", positive=True)
    j = sp.Dummy("absolute_ray_index", positive=True, integer=True)
    guards = [inner, *(p.base for p in expr.atoms(sp.Pow) if p.exp.is_negative is True)]
    for slopes in ((1,) * len(variables), tuple(range(1, len(variables) + 1))):
        ray = {
            v: p + slope * t
            for v, p, slope in zip(variables, target, slopes, strict=True)
        }
        if all(_nonzero_germ(guard.xreplace(ray), t) for guard in guards):
            evidence = LimitEvidence(
                "absolute_value_quotient",
                "On the defined real germ, even powers equal the matching absolute powers and u sign(u)=|u|. The recorded ray avoids the removed zero set.",
                tuple((v, ray[v].xreplace({t: 1 / j})) for v in variables),
                value,
            )
            return LimitStatus.PROVED, value, evidence
    return None
