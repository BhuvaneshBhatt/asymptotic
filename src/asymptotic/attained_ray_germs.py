"""Bounded Puiseux leading terms on attained elementary rays."""

from functools import lru_cache

import sympy as sp

from ._polynomial_bounds import bounded_degree, bounded_expansion_width
from .limit_models import LimitEvidence, LimitStatus


def _real_coefficient(value):
    return value.is_real is True and value.is_finite is True and value.is_zero is False


def ray_leading_term(expression, parameter):
    """Return an exact c*t**q*(1+o(1)) germ, or an identically zero germ.

    Polynomial coefficients, products and fixed rational powers propagate
    their leading terms. Fractional powers require a positive leading base.
    Analytic scalar heads use their first nonzero constant or linear term.
    Cancellation without a supported next term remains unresolved. No series
    call or agreement of sampled paths is used.
    """

    @lru_cache(maxsize=256)
    def leading(expr):
        if expr == 0:
            return sp.S.Zero, sp.S.Zero
        if expr.is_number:
            return (expr, sp.S.Zero) if _real_coefficient(expr) else None
        if expr == parameter:
            return sp.S.One, sp.S.One
        if expr.has(sp.nan, sp.zoo, sp.oo, -sp.oo):
            return None
        degree = bounded_degree(expr, (parameter,), 64)
        if degree is not None:
            try:
                polynomial = sp.Poly(expr, parameter, domain=sp.EX)
            except (sp.PolynomialError, sp.polys.polyerrors.CoercionFailed):
                return None
            if polynomial.is_zero:
                return sp.S.Zero, sp.S.Zero
            powers, coefficient = min(polynomial.terms(), key=lambda item: item[0][0])
            return (
                (coefficient, sp.Integer(powers[0]))
                if _real_coefficient(coefficient)
                else None
            )
        if expr.is_Mul:
            parts = [leading(a) for a in expr.args]
            if any(p is None for p in parts):
                return None
            if any(p[0] == 0 for p in parts):
                return sp.S.Zero, sp.S.Zero
            coefficient = sp.Mul(*(p[0] for p in parts))
            return (
                (coefficient, sp.Add(*(p[1] for p in parts)))
                if _real_coefficient(coefficient)
                else None
            )
        if expr.is_Add:
            constant, rest = expr.as_coeff_Add()
            factor, head = rest.as_coeff_Mul()
            if (constant, factor) in ((-1, 1), (1, -1)) and head.func in (
                sp.exp,
                sp.cos,
            ):
                inner = leading(head.args[0])
                if inner is not None and inner[0] != 0 and inner[1] > 0:
                    if head.func is sp.exp:
                        return factor * inner[0], inner[1]
                    return -factor * inner[0] ** 2 / 2, 2 * inner[1]
            if (
                constant == -factor
                and factor.is_Rational
                and factor != 0
                and head.is_Pow
                and head.exp.is_Rational
            ):
                # Near the positive center 1, the principal power has
                # first variation q*u in (1+u)**q-1.
                center = head.base.subs(parameter, 0)
                if center == 1:
                    displacement = leading(head.base - 1)
                    if (
                        displacement is not None
                        and displacement[0] != 0
                        and displacement[1] > 0
                    ):
                        return factor * head.exp * displacement[0], displacement[1]
            parts = [leading(a) for a in expr.args]
            if any(p is None for p in parts):
                return None
            nonzero = [p for p in parts if p[0] != 0]
            if not nonzero:
                return sp.S.Zero, sp.S.Zero
            order = min(p[1] for p in nonzero)
            coefficient = sp.Add(*(p[0] for p in nonzero if p[1] == order))
            return (coefficient, order) if _real_coefficient(coefficient) else None
        if expr.func is sp.polylog and expr.args[0].is_Integer and expr.args[0] > 0:
            inner = leading(expr.args[1])
            if inner is not None and inner[1].is_positive is True:
                # Li_s(u)=u+O(u**2) at the origin on its principal branch.
                return inner
        if expr.is_Pow:
            if (
                expr.exp.is_Rational is not True
                or abs(expr.exp) > 64
                or expr.exp.q > 64
            ):
                return None
            base = leading(expr.base)
            if base is None:
                return None
            coefficient, order = base
            if coefficient == 0:
                return (sp.S.Zero, sp.S.Zero) if expr.exp > 0 else None
            if expr.exp.is_Integer is not True and coefficient.is_positive is not True:
                return None
            coefficient = coefficient**expr.exp
            return (
                (coefficient, order * expr.exp)
                if _real_coefficient(coefficient)
                else None
            )
        if expr.func is sp.Heaviside:
            from .multivariate_pole_bounds import _locally_real

            if not _locally_real(expr.args[0], (parameter,), (sp.S.Zero,)):
                return None
            inner = leading(expr.args[0])
            if inner is None:
                return None
            if inner[0] == 0:
                value = expr.args[1]
                return (
                    (value, sp.S.Zero)
                    if value == 0 or _real_coefficient(value)
                    else None
                )
            if inner[0].is_positive is True:
                return sp.S.One, sp.S.Zero
            if inner[0].is_negative is True:
                return sp.S.Zero, sp.S.Zero
            return None
        if expr.func in (sp.Abs, sp.sign):
            inner = leading(expr.args[0])
            if inner is None or inner[0] == 0:
                return inner
            coefficient, order = inner
            if expr.func is sp.Abs:
                return sp.Abs(coefficient), order
            if coefficient.is_positive is True:
                return sp.S.One, sp.S.Zero
            if coefficient.is_negative is True:
                return -sp.S.One, sp.S.Zero
            return None
        if expr.func in (
            sp.sin,
            sp.cos,
            sp.sinh,
            sp.cosh,
            sp.exp,
            sp.log,
            sp.atan,
            sp.asin,
            sp.acos,
            sp.tanh,
            sp.erf,
            sp.tan,
            sp.cot,
            sp.sec,
            sp.csc,
            sp.sinc,
        ):
            argument = expr.args[0]
            inner = leading(argument)
            if inner is None:
                return None
            if inner[1] < 0:
                if expr.func in (sp.atan, sp.tanh, sp.erf):
                    sign = sp.sign(inner[0])
                    return sign * (sp.pi / 2 if expr.func is sp.atan else 1), sp.S.Zero
                return None
            center = sp.S.Zero if inner[0] == 0 or inner[1] > 0 else inner[0]
            if expr.func is sp.log and center.is_positive is not True:
                return None
            value = expr.func(center)
            if value is sp.zoo and expr.func in (sp.tan, sp.cot, sp.sec, sp.csc):
                displacement = leading(argument - center)
                if displacement is None or displacement[0] == 0 or displacement[1] <= 0:
                    return None
                c, order = displacement
                residue = {
                    sp.tan: -sp.S.One,
                    sp.cot: sp.S.One,
                    sp.sec: -sp.sin(center),
                    sp.csc: sp.cos(center),
                }[expr.func]
                return residue / c, -order
            if _real_coefficient(value):
                return value, sp.S.Zero
            if value == 0:
                displacement = leading(argument - center)
                if displacement is None or displacement[0] == 0:
                    return displacement
                if displacement[1] <= 0:
                    return None
                derivative = {
                    sp.sin: sp.cos(center),
                    sp.cos: -sp.sin(center),
                    sp.sinh: sp.cosh(center),
                    sp.cosh: sp.sinh(center),
                    sp.exp: sp.exp(center),
                    sp.log: sp.S.One / center if center != 0 else None,
                    sp.atan: 1 / (1 + center**2),
                    sp.asin: 1 / sp.sqrt(1 - center**2)
                    if center not in (-1, 1)
                    else None,
                    sp.acos: -1 / sp.sqrt(1 - center**2)
                    if center not in (-1, 1)
                    else None,
                    sp.tanh: 1 / sp.cosh(center) ** 2,
                    sp.erf: 2 * sp.exp(-(center**2)) / sp.sqrt(sp.pi),
                    sp.tan: sp.sec(center) ** 2,
                    sp.cot: -(sp.csc(center) ** 2),
                    sp.sec: sp.sec(center) * sp.tan(center),
                    sp.csc: -sp.csc(center) * sp.cot(center),
                    sp.sinc: sp.diff(sp.sinc(parameter), parameter).subs(
                        parameter, center
                    ),
                }[expr.func]
                if derivative is None:
                    return None
                coefficient = derivative * displacement[0]
                return (
                    (coefficient, displacement[1])
                    if _real_coefficient(coefficient)
                    else None
                )
        return None

    return leading(expression)


def nonzero_logarithmic_ray(expression, radius):
    """Prove non-vanishing from a surviving real power-log leading term.

    On a positive radius chart, a positive algebraic germ c*t**q gives
    log(c*t**q*(1+o(1))) = q*log(t)+O(1) when q is nonzero. Only
    multiplicative, nonnegative integral powers of such logarithms enter
    the leading-term comparison. If the top terms cancel, the bounded
    remainders may matter and this proof declines.
    """
    if (
        expression.free_symbols != {radius}
        or not expression.has(sp.log)
        or expression.has(sp.Float)
        or sp.count_ops(expression) > 70
        or bounded_expansion_width(expression, 256) > 256
    ):
        return False
    orders = {}
    for logarithm in expression.atoms(sp.log):
        data = ray_leading_term(logarithm.args[0], radius)
        if (
            data is not None
            and data[0].is_positive is True
            and data[1].is_zero is False
        ):
            orders[logarithm] = data[1]
    if not orders:
        return False

    weights = {}
    for term in sp.Add.make_args(sp.expand(expression)):
        powers = term.as_powers_dict()
        logarithms = [logarithm for logarithm in orders if logarithm in powers]
        degree = sum(powers[logarithm] for logarithm in logarithms)
        if any(
            powers[logarithm].is_Integer is not True or powers[logarithm] < 0
            for logarithm in logarithms
        ):
            return False
        residual = term.xreplace(dict.fromkeys(logarithms, sp.S.One))
        data = ray_leading_term(residual, radius)
        if data is None:
            return False
        coefficient, order = data
        if coefficient == 0:
            continue
        weight = (order, -degree)
        multiplier = sp.Mul(
            *(orders[logarithm] ** powers[logarithm] for logarithm in logarithms)
        )
        weights[weight] = weights.get(weight, sp.S.Zero) + coefficient * multiplier
    return bool(weights) and weights[min(weights)].is_zero is False


def logarithmic_ray_value(expression, parameter):
    """Evaluate an exact rational germ in t and log(t) on t=1/j.

    Every logarithm must have an exactly positive monomial argument. Leading
    powers of t dominate all log powers; at equal t order, the largest log
    power dominates. This certifies a single attained path, never a joint limit.
    """
    logarithms = expression.atoms(sp.log)
    if (
        not logarithms
        or len(logarithms) > 4
        or bounded_expansion_width(expression, 64) > 64
    ):
        return None
    logarithm = sp.Dummy("ray_logarithm", real=True)
    replacements = {}
    for atom in logarithms:
        argument = atom.args[0]
        if bounded_degree(argument, (parameter,), 64) is None:
            return None
        polynomial = sp.Poly(argument, parameter, domain=sp.EX)
        if len(polynomial.terms()) != 1:
            return None
        powers, coefficient = polynomial.terms()[0]
        if coefficient.is_positive is not True or coefficient.is_finite is not True:
            return None
        replacements[atom] = sp.log(coefficient) + powers[0] * logarithm
    translated = expression.xreplace(replacements)
    numerator, denominator = translated.as_numer_denom()
    leading = []
    for part in (numerator, denominator):
        if bounded_degree(part, (parameter, logarithm), 64) is None:
            return None
        polynomial = sp.Poly(part, parameter, logarithm, domain=sp.EX)
        if polynomial.is_zero:
            return sp.S.Zero if part == numerator else None
        powers, coefficient = min(
            polynomial.terms(), key=lambda term: (term[0][0], -term[0][1])
        )
        if not _real_coefficient(coefficient):
            return None
        leading.append((coefficient, powers))
    coefficient = leading[0][0] / leading[1][0]
    power = leading[0][1][0] - leading[1][1][0]
    log_power = leading[0][1][1] - leading[1][1][1]
    if power > 0 or (power == 0 and log_power < 0):
        return sp.S.Zero
    if power == 0 and log_power == 0:
        return coefficient
    signed = coefficient * (-1) ** log_power
    if signed.is_positive is True:
        return sp.oo
    if signed.is_negative is True:
        return -sp.oo
    return None


def bounded_ray_value(expression, parameter):
    """Evaluate a ray after bounding oscillatory terms that vanish uniformly."""
    from .uniform_radial_bounds import _upper_order

    value = sp.S.Zero
    for term in sp.Add.make_args(expression):
        leading = ray_leading_term(term, parameter)
        if leading is not None and leading[1] >= 0:
            if leading[1] == 0:
                value += leading[0]
            continue
        estimate = _upper_order(term, (parameter,))
        if estimate is None or not (
            estimate[2]
            or estimate[0].is_positive is True
            or (estimate[0] == 0 and estimate[1] < 0)
        ):
            return None
    return value


def _different(a, b):
    if a == b:
        return False
    if a in (sp.oo, -sp.oo) or b in (sp.oo, -sp.oo):
        return True
    difference = a - b
    if difference.is_algebraic is True and difference.is_zero is False:
        return True
    # The exact monotone comparison survives transcendental output values.
    for head in (sp.atan, sp.tanh):
        if all(value == 0 or value.func is head for value in (a, b)):
            arguments = [sp.S.Zero if value == 0 else value.args[0] for value in (a, b)]
            if all(value.is_real is True for value in arguments):
                return (arguments[0] - arguments[1]).is_zero is False
    # A nonzero rational phase cannot be a multiple of 2*pi.
    for constant, oscillatory in ((a, b), (b, a)):
        if (
            constant == 1
            and oscillatory.func is sp.cos
            and oscillatory.args[0].is_Rational is True
            and oscillatory.args[0] != 0
        ):
            return True
    return False


def affine_phase_at_infinity(expr, variables, target, domain, assumptions):
    """Attain two periodic values while all infinite coordinates follow their ends."""
    if (
        not isinstance(expr, sp.Expr)
        or expr.func not in (sp.sin, sp.cos)
        or len(variables) < 2
        or domain is not sp.true
        or assumptions is not sp.true
        or any(
            v.assumptions0 != sp.Symbol(v.name, real=True).assumptions0
            for v in variables
        )
        or not all(t in (sp.oo, -sp.oo) for t in target)
        or bounded_degree(expr.args[0], variables, 1) is None
    ):
        return None
    poly = sp.Poly(expr.args[0], *variables)
    if any(c.is_real is not True or c.is_finite is not True for c in poly.coeffs()):
        return None
    slopes = [1 if p is sp.oo else -1 for p in target]
    terms = [c * poly.coeff_monomial(v) for c, v in zip(slopes, variables, strict=True)]
    rate = sp.Add(*terms)
    if rate.is_zero:
        for index, term in enumerate(terms):
            if term.is_zero is False:
                slopes[index] *= 2
                rate = term
                break
    sign = sp.sign(rate)
    if sign not in (-1, 1):
        return None
    j = sp.Dummy("infinite_phase_index", positive=True, integer=True)
    phases = (0, sp.pi / 2) if expr.func is sp.sin else (0, sp.pi)
    evidence = []
    for phase in phases:
        radius = (2 * sp.pi * j + sign * (phase - poly.TC())) / sp.Abs(rate)
        path = tuple(
            (v, slope * radius) for v, slope in zip(variables, slopes, strict=True)
        )
        evidence.append(
            LimitEvidence(
                "attained_affine_phase_at_infinity",
                "The affine phase equals a signed integer multiple of 2*pi plus the chosen angle on the displayed sequence. Every coordinate tends to its requested end.",
                path,
                expr.func(phase),
            )
        )
    return LimitStatus.DOES_NOT_EXIST, None, tuple(evidence)


def elementary_ray_conflict(expr, variables, target, domain, assumptions):
    """Prove nonexistence with two explicit, eventually defined real rays.

    Leading-term calculus certifies each attained value and the nonvanishing
    of every original denominator and logarithm argument. Piecewise branches
    must resolve exactly on the ray. Failure of this bounded search remains
    unresolved; equal ray limits never prove a joint limit.
    """
    if (
        not isinstance(expr, sp.Expr)
        or len(variables) not in (2, 3)
        or assumptions is not sp.S.true
        or expr.free_symbols - set(variables)
        or domain.free_symbols - set(variables)
        or sp.count_ops(domain) > 12
        or expr.has(sp.Float)
        or sp.count_ops(expr) > 80
        or any(
            v.assumptions0 != sp.Symbol(v.name, real=True).assumptions0
            for v in variables
        )
        or any(
            p.free_symbols or p.is_real is not True or p.is_finite is not True
            for p in target
        )
    ):
        return None
    allowed = {
        sp.sin,
        sp.cos,
        sp.sinh,
        sp.cosh,
        sp.exp,
        sp.log,
        sp.atan,
        sp.asin,
        sp.acos,
        sp.tanh,
        sp.erf,
        sp.Abs,
        sp.sign,
        sp.Piecewise,
        sp.Heaviside,
        sp.tan,
        sp.cot,
        sp.sec,
        sp.csc,
        sp.sinc,
    }
    if any(atom.func not in allowed for atom in expr.atoms(sp.Function)):
        return None
    if any(
        p.exp.is_Rational is not True or abs(p.exp) > 64 or p.exp.q > 64
        for p in expr.atoms(sp.Pow)
    ):
        return None
    guards = [p.base for p in expr.atoms(sp.Pow) if p.exp.is_negative is True]
    guards.extend(1 + a.args[0] ** 2 for a in expr.atoms(sp.atan))
    guards.extend(sp.cos(a.args[0]) for a in expr.atoms(sp.tan, sp.sec))
    guards.extend(sp.sin(a.args[0]) for a in expr.atoms(sp.cot, sp.csc))
    logarithms = [a.args[0] for a in expr.atoms(sp.log)]
    directions = [
        tuple(sp.S.One if i == k else sp.S.Zero for i in range(len(variables)))
        for k in range(len(variables))
    ]
    directions.append((sp.S.One,) * len(variables))
    t = sp.Dummy("ray_germ_parameter", positive=True)
    j = sp.Dummy("attained_ray_index", positive=True, integer=True)
    witnessed = []
    paths = [tuple(c * t for c in direction) for direction in directions]
    paths.extend(tuple(-c * t for c in direction) for direction in directions)
    if len(variables) == 2:
        paths.extend(((t, t**2), (t**2, t), (t, -t), (-t, t), (t, -(t**2)), (t**2, -t)))
        if target == (0, 0):
            x, y = variables
            for guard in guards:
                if bounded_degree(guard, variables, 16) is None:
                    continue
                terms = sp.Poly(guard, *variables).terms()
                if len(terms) != 2 or any(
                    sum(k > 0 for k in power) != 1 for power, _ in terms
                ):
                    continue
                powers = tuple(sum(index[j] for index, _ in terms) for j in range(2))
                if min(powers) > 0:
                    common = sp.igcd(*powers)
                    paths.append(
                        (t ** (powers[1] // common), t ** (powers[0] // common))
                    )
            for guard in guards:
                if guard.func is not sp.Abs:
                    continue
                inner = guard.args[0]
                if (
                    bounded_degree(inner, variables, 8) is not None
                    and inner.subs(y, -x).expand() == 0
                ):
                    # Test paths near the excluded antidiagonal at a
                    # shrinking transverse distance of order t**2.
                    paths.extend(((t, -t + t**2), (-t + t**2, t)))
                    break
    if not any(target):
        for guard in guards:
            if bounded_degree(guard, variables, 18) is not None:
                terms = sp.Poly(guard, *variables).terms()
                if len(terms) == len(variables) and all(
                    sum(k > 0 for k in exponents) == 1
                    and coefficient.is_positive is True
                    for exponents, coefficient in terms
                ):
                    degrees = [
                        sum(exponents[i] for exponents, _ in terms)
                        for i in range(len(variables))
                    ]
                    if all(degree > 0 for degree in degrees):
                        lcm = sp.ilcm(*degrees)
                        if lcm <= 48:
                            paths.append(
                                tuple(t ** (lcm // degree) for degree in degrees)
                            )
            if len(variables) != 2:
                continue
            for x, y in (variables, variables[::-1]):
                if bounded_degree(guard, variables, 18) is None:
                    continue
                poly = sp.Poly(guard, y)
                if (
                    poly.degree() != 2
                    or poly.LC().is_positive is not True
                    or poly.LC().has(x)
                ):
                    continue
                center = sp.cancel(-poly.nth(1) / (2 * poly.LC()))
                if not center.is_polynomial(x) or center.subs(x, 0) != 0:
                    continue
                width_squared = sp.cancel(guard.subs(y, center) / poly.LC())
                coefficient, degree = width_squared.as_coeff_exponent(x)
                if (
                    coefficient.is_positive is not True
                    or coefficient.has(x)
                    or degree.is_even is not True
                    or degree.is_positive is not True
                ):
                    continue
                axis = center.subs(x, t)
                width = sp.sqrt(coefficient) * t ** (degree / 2)
                paths.extend(
                    tuple(axis_value if var == y else t for var in variables)
                    for axis_value in (axis, axis + width)
                )
    for path in paths:
        mapping = dict(
            zip(
                variables,
                (p + delta for p, delta in zip(target, path, strict=True)),
                strict=True,
            )
        )
        if (
            domain is not sp.true
            and domain.subs(mapping, simultaneous=True) is not sp.true
        ):
            continue
        original_guards = [
            ray_leading_term(g.subs(mapping, simultaneous=True), t) for g in guards
        ]
        if any(g is None or g[0] == 0 for g in original_guards):
            continue
        log_guards = [
            ray_leading_term(g.subs(mapping, simultaneous=True), t) for g in logarithms
        ]
        if any(g is None or g[0].is_positive is not True for g in log_guards):
            continue
        along = expr.subs(mapping, simultaneous=True)
        if along.has(sp.nan, sp.zoo, sp.oo, -sp.oo):
            continue
        term = ray_leading_term(along, t)
        if term is None:
            value = logarithmic_ray_value(along, t)
            if value is None:
                value = bounded_ray_value(along, t)
            if value is None:
                continue
        else:
            coefficient, order = term
            if coefficient == 0 or order > 0:
                value = sp.S.Zero
            elif order == 0:
                value = coefficient
            elif coefficient.is_positive is True:
                value = sp.oo
            elif coefficient.is_negative is True:
                value = -sp.oo
            else:
                continue
        sequence = tuple((v, mapping[v].subs(t, 1 / j)) for v in variables)
        evidence = LimitEvidence(
            "attained_elementary_ray",
            "Every coordinate follows the displayed t=1/j ray. Exact polynomial/Puiseux or rational logarithmic leading terms and local analytic transfer give the stated limit, and nonzero leading original denominator terms exclude poles for all sufficiently large j. Every original logarithm argument is positive eventually. Piecewise conditions resolve exactly on this ray. Distinct attained limits prove nonexistence; no agreement of rays is used to prove existence.",
            sequence,
            value,
        )
        for previous in witnessed:
            if _different(previous.value, value):
                return LimitStatus.DOES_NOT_EXIST, None, (previous, evidence)
        witnessed.append(evidence)
    return None


def _logarithmic_chart_admits(domain, mapping, t, s, *, exponential):
    """Replay polynomial restrictions on an ordinary or exponential path."""
    from sympy.core.relational import Relational

    from .local_tail_germs import rational_order

    for clause in sp.And.make_args(domain):
        if clause is sp.S.true:
            continue
        if not isinstance(clause, Relational):
            return False
        difference = clause.lhs - clause.rhs
        if bounded_degree(difference, tuple(mapping), 8) is None:
            return False
        pulled = difference.subs(mapping, simultaneous=True)
        if not exponential:
            pulled = pulled.subs(s, t)
        numerator, denominator = sp.fraction(sp.cancel(pulled))
        if denominator.has(s):
            return False
        if numerator == 0:
            sign = sp.S.Zero
        else:
            # The smallest transverse power dominates every later term on an
            # exponential path, even when their rational coefficients have poles.
            _, coefficient = min(sp.Poly(numerator, s).terms())
            data = rational_order(coefficient / denominator, t)
            if data is None:
                return False
            sign = sp.sign(data[1])
        if clause.func(sign, 0) is not sp.S.true:
            return False
    return True


def logarithmic_level_conflict(expr, variables, target, domain, assumptions):
    """Lift distinct log levels through a chart affine in one coordinate.

    A rational vanishing multiplier fixes the transverse exponential scale.
    Polynomial domain conditions are checked via leading signs on both paths.
    """
    from .elementary_limit_germs import rational_value
    from .local_tail_germs import rational_order
    from .special_function_limit_germs import linear_in

    if (
        len(variables) != 2
        or assumptions is not sp.S.true
        or not expr.has(sp.log)
        or expr.has(sp.Float)
        or domain.has(sp.Float)
        or sp.count_ops(expr) + sp.count_ops(domain) > 70
        or (expr.free_symbols | domain.free_symbols) - set(variables)
        or any(p.is_Rational is not True for p in target)
        or any(
            v.assumptions0
            not in (
                sp.Symbol(v.name).assumptions0,
                sp.Symbol(v.name, real=True).assumptions0,
            )
            for v in variables
        )
    ):
        return None
    logs = expr.atoms(sp.log)
    if len(logs) != 1:
        return None
    log = next(iter(logs))
    argument = log.args[0]
    base, power = argument.as_base_exp() if argument.is_Pow else (argument, sp.S.One)
    if (
        power.is_Integer is not True
        or not 1 <= power <= 12
        or bounded_degree(base, variables, 6) is None
        or base.subs(dict(zip(variables, target, strict=True))) != 0
    ):
        return None
    if any(
        c.is_real is not True or c.is_finite is not True
        for c in sp.Poly(base, *variables).coeffs()
    ):
        return None
    parts = linear_in(expr, log)
    if parts is None:
        return None
    multiplier, offset = parts
    t, s = (sp.Dummy(name, positive=True) for name in ("log_tangent", "log_transverse"))
    index = sp.Dummy("log_level_index", positive=True, integer=True)
    for i, transverse in enumerate(variables):
        tangent = variables[1 - i]
        if multiplier.has(transverse) or offset.has(transverse):
            continue
        polynomial = sp.Poly(base, transverse)
        if (
            polynomial.degree() != 1
            or polynomial.nth(1).subs(tangent, target[1 - i]).is_zero is not False
        ):
            continue
        for direction in (1, -1):
            path = target[1 - i] + direction * t
            amplitude = (power * multiplier).subs(tangent, path)
            baseline = offset.subs(tangent, path)
            if any(
                bounded_degree(part, (t,), 12) is None
                for form in (amplitude, baseline)
                for part in form.as_numer_denom()
            ):
                continue
            leading = rational_order(amplitude, t)
            value = rational_value(baseline, t, 0)
            if (
                leading is None
                or leading[0] <= 0
                or value is None
                or value.is_finite is not True
            ):
                continue
            mapping = {
                tangent: path,
                transverse: ((s - polynomial.nth(0)) / polynomial.nth(1)).subs(
                    tangent, path
                ),
            }
            if not all(
                _logarithmic_chart_admits(
                    domain, mapping, t, s, exponential=exponential
                )
                for exponential in (False, True)
            ):
                continue
            exponential_path = sp.exp(-1 / (sp.sign(leading[1]) * amplitude))
            return (
                LimitStatus.DOES_NOT_EXIST,
                None,
                tuple(
                    LimitEvidence(
                        "attained_logarithmic_level",
                        "The affine chart makes the log base strictly positive and "
                        "approaches the prescribed target. Leading polynomial signs "
                        "check the original domain. The ordinary path gives a "
                        "vanishing power-log product, and the exponential path "
                        "attains a distinct constant log level exactly.",
                        tuple(
                            (v, mapping[v].subs(s, distance).subs(t, 1 / index))
                            for v in variables
                        ),
                        level,
                    )
                    for distance, level in (
                        (t, value),
                        (exponential_path, value - sp.sign(leading[1])),
                    )
                ),
            )
    return None


def exponential_linear_pole_conflict(expr, variables, target, domain, assumptions):
    """Separate growth and decay rays of an exponential at an odd linear pole.

    For a nonzero rational alpha and an odd m, alpha/L**m changes sign
    across the real linear form L=0. Exact rational cofactor germs survive
    neither exponential growth nor decay. Original polynomial denominator
    guards prove that both displayed subsequences are eventually defined.
    """
    if (
        not isinstance(expr, sp.Expr)
        or len(variables) not in (2, 3)
        or domain is not sp.S.true
        or assumptions is not sp.S.true
        or expr.free_symbols - set(variables)
        or expr.has(sp.Float)
        or sp.count_ops(expr) > 45
        or any(
            v.assumptions0 != sp.Symbol(v.name, real=True).assumptions0
            for v in variables
        )
        or any(p.is_Rational is not True for p in target)
    ):
        return None
    atoms = expr.atoms(sp.exp)
    if len(atoms) != 1:
        return None
    exponential = next(iter(atoms))
    factors = sp.Mul.make_args(expr)
    if exponential not in factors:
        return None
    coefficient, denominator = exponential.args[0].as_numer_denom()
    linear, power = denominator.as_base_exp()
    if (
        coefficient.is_Rational is not True
        or coefficient == 0
        or power.is_Integer is not True
        or not 1 <= power <= 9
        or power.is_even
    ):
        return None
    if bounded_degree(linear, variables, 1) is None:
        return None
    cofactor = sp.Mul(*(factor for factor in factors if factor != exponential))
    numerator, denominator = cofactor.as_numer_denom()
    if any(bounded_degree(p, variables, 32) is None for p in (numerator, denominator)):
        return None
    try:
        form = sp.Poly(linear, *variables, domain=sp.QQ)
        sp.Poly(numerator, *variables, domain=sp.QQ)
        sp.Poly(denominator, *variables, domain=sp.QQ)
    except (sp.PolynomialError, sp.polys.polyerrors.CoercionFailed):
        return None
    point = dict(zip(variables, target, strict=True))
    if form.total_degree() != 1 or form.as_expr().subs(point) != 0:
        return None
    directions = [
        tuple(sp.S.One if i == k else sp.S.Zero for i in range(len(variables)))
        for k in range(len(variables))
    ]
    directions.append((sp.S.One,) * len(variables))
    directions.extend(
        tuple(sp.S.One + (i == k) for i in range(len(variables)))
        for k in range(len(variables))
    )
    guards = [p.base for p in expr.atoms(sp.Pow) if p.exp.is_negative is True]
    t = sp.Dummy("exponential_ray_parameter", positive=True)
    j = sp.Dummy("attained_exponential_index", positive=True, integer=True)
    for direction in directions:
        slope = sum(
            form.coeff_monomial(v) * c
            for v, c in zip(variables, direction, strict=True)
        )
        if slope == 0:
            continue
        evidence = []
        for orientation in (sp.S.One, -sp.S.One):
            mapping = dict(
                zip(
                    variables,
                    (
                        p + orientation * c * t
                        for p, c in zip(target, direction, strict=True)
                    ),
                    strict=True,
                )
            )
            terms = [
                ray_leading_term(g.subs(mapping, simultaneous=True), t) for g in guards
            ]
            if any(term is None or term[0] == 0 for term in terms):
                break
            term = ray_leading_term(cofactor.subs(mapping, simultaneous=True), t)
            if term is None or term[0] == 0:
                break
            rate = coefficient / (orientation * slope) ** power
            if rate < 0:
                value = sp.S.Zero
            elif term[0].is_positive is True:
                value = sp.oo
            elif term[0].is_negative is True:
                value = -sp.oo
            else:
                break
            sequence = tuple((v, mapping[v].subs(t, 1 / j)) for v in variables)
            evidence.append(
                LimitEvidence(
                    "attained_exponential_pole_ray",
                    "The linear pole equals orientation*slope/j, nonzero for every positive integer j. Its odd power gives opposite exponential rates on the two rays. A certified nonzero rational cofactor germ and all original denominator guards remain defined eventually. Exponential decay dominates every cofactor power, while growth dominates it with the displayed cofactor sign.",
                    sequence,
                    value,
                )
            )
        if len(evidence) == 2:
            return LimitStatus.DOES_NOT_EXIST, None, tuple(evidence)
    return None
