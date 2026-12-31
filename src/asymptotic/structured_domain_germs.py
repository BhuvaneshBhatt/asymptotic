"""Exact local graph and interval charts for restricted real approaches."""

import sympy as sp
from sympy.core.relational import (
    GreaterThan,
    LessThan,
    StrictGreaterThan,
    StrictLessThan,
)

from ._polynomial_bounds import bounded_degree
from .compact_limit_germs import answer
from .limit_models import LimitEvidence, LimitStatus
from .local_tail_germs import rational_order


def _tube_interval(clauses, x, y, t):
    """Intersect eventually ordered bounds on one transverse coordinate."""
    lowers, uppers = [], []
    for condition in clauses:
        if condition == (x > 0):
            continue
        if (
            isinstance(condition, sp.Equality)
            and condition.lhs == y
            and not condition.rhs.has(y)
        ):
            lowers.append(condition.rhs)
            uppers.append(condition.rhs)
        elif isinstance(
            condition, (StrictLessThan, LessThan, StrictGreaterThan, GreaterThan)
        ):
            lhs, rhs = (
                (condition.lhs, condition.rhs)
                if isinstance(condition, (StrictLessThan, LessThan))
                else (condition.rhs, condition.lhs)
            )
            if lhs == y and not rhs.has(y):
                uppers.append(rhs)
            elif rhs == y and not lhs.has(y):
                lowers.append(lhs)
            elif not rhs.has(y):
                if lhs.func is sp.Abs:
                    inner, width = lhs.args[0], rhs.subs(x, t)
                elif lhs.is_Pow and lhs.exp == 2:
                    inner, width = lhs.base, sp.sqrt(rhs.subs(x, t))
                else:
                    return None
                inner = sp.expand(inner)
                slope = inner.coeff(y)
                offset = inner - slope * y
                if (
                    slope.has(x, y)
                    or slope.is_real is not True
                    or slope.is_zero is not False
                    or offset.has(y)
                ):
                    return None
                center = (-offset / slope).subs(x, t)
                width /= sp.Abs(slope)
                lowers.append(center - width)
                uppers.append(center + width)
            else:
                return None
        else:
            return None
    if not lowers or not uppers:
        return None

    def extreme(bounds, direction):
        bounds = [bound.subs(x, t) for bound in bounds]
        if any(bounded_degree(bound, (t,), 12) is None for bound in bounds):
            return None
        result = bounds[0]
        for value in bounds[1:]:
            difference = sp.expand(value - result)
            if difference == 0:
                continue
            leading = rational_order(difference, t)
            if leading is None:
                return None
            if (direction * leading[1]).is_positive is True:
                result = value
        return result

    lo, hi = extreme(lowers, 1), extreme(uppers, -1)
    return None if lo is None or hi is None else (lo, hi)


def _tube_quotient(expr, t, u):
    """Uniform leading quotient in a bounded interval chart."""
    if expr == 0:
        return sp.S.Zero
    numerator, denominator = expr.as_numer_denom()
    if any(
        bounded_degree(part, (t, u), 18) is None for part in (numerator, denominator)
    ):
        return None
    p, q = [sp.Poly(part, t) for part in sp.fraction(sp.cancel(expr))]
    if p.is_zero and not q.is_zero:
        return sp.S.Zero
    if q.is_zero:
        return None
    (i,), a = min(p.terms())
    (j,), b = min(q.terms())
    if b.has(u) or b.is_zero is not False or i < j:
        return None
    return sp.S.Zero if i > j else a / b


def tube_limit_certificate(expr, variables, target, domain, assumptions):
    """Uniformly evaluate, or witness disagreement in, a polynomial tube."""
    if (
        len(variables) != 2
        or target != (0, 0)
        or domain in (sp.true, sp.false)
        or assumptions is not sp.true
        or expr.has(sp.Float)
        or domain.has(sp.Float)
        or (expr.free_symbols | domain.free_symbols) - set(variables)
        or any(
            v.assumptions0 != sp.Symbol(v.name, real=True).assumptions0
            for v in variables
        )
        or sp.count_ops(expr) + sp.count_ops(domain) > 65
    ):
        return None
    clauses = sp.And.make_args(domain)
    t = sp.Dummy("tube_distance", positive=True)
    u = sp.Dummy("tube_fraction", real=True)
    for x, y in (variables, variables[::-1]):
        if (x > 0) not in clauses:
            continue
        endpoints = _tube_interval(clauses, x, y, t)
        if endpoints is None:
            continue
        lo, hi = endpoints
        if any(
            bounded_degree(v, (t,), 12) is None or v.subs(t, 0) != 0 for v in endpoints
        ):
            continue
        width = rational_order(hi - lo, t)
        if lo != hi and (width is None or width[1].is_positive is not True):
            continue
        path = lo + (hi - lo) * u
        mapping = {x: t, y: path}
        # Interior points have no endpoint-seam ambiguity; verify the exact
        # source hypotheses after substituting a rational interior fraction.
        sample = {x: t, y: path.subs(u, sp.S.Half)}
        if not _eventually_in_domain(domain, sample, t):
            continue
        if not _eventually_defined(expr, sample, t):
            continue
        head = (
            expr.func
            if expr.func in (sp.sin, sp.cos, sp.atan, sp.exp, sp.floor, sp.ceiling)
            else None
        )
        base = expr if head is None else expr.args[0]
        for absolute in base.atoms(sp.Abs):
            if absolute.args[0] != y:
                continue
            lower_sign = rational_order(lo, t) if lo else (0, sp.S.Zero)
            upper_sign = rational_order(hi, t) if hi else (0, sp.S.Zero)
            if lower_sign is not None and lower_sign[1].is_nonnegative is True:
                base = base.xreplace({absolute: y})
            elif upper_sign is not None and upper_sign[1].is_nonpositive is True:
                base = base.xreplace({absolute: -y})
        if head is None:
            # On positive t, sqrt(F)/t**k = sqrt(F/t**(2*k)).
            # This identity holds on the principal branch even for F<0.
            for factor in sp.Mul.make_args(base):
                if factor.is_Pow and factor.exp == sp.S.Half:
                    rest = (base / factor).subs(mapping, simultaneous=True)
                    coefficient, degree = rest.as_coeff_exponent(t)
                    if coefficient == 1 and degree.is_Integer is True:
                        model = _tube_quotient(
                            factor.base.subs(mapping, simultaneous=True)
                            * t ** (2 * degree),
                            t,
                            u,
                        )
                        if model is not None and not model.has(u):
                            return answer(
                                sp.sqrt(model),
                                "uniform_polynomial_tube_radical",
                                "The positive chart coordinate moves the exterior monomial "
                                "under the root. The squared quotient converges uniformly.",
                            )
        model = _tube_quotient(base.subs(mapping, simultaneous=True), t, u)
        if model is None:
            continue
        if not model.has(u) and head not in (sp.floor, sp.ceiling):
            return answer(
                model if head is None else head(model),
                "uniform_polynomial_tube",
                "The graph-interval chart has a bounded transverse coordinate. "
                "Its scaled denominator has a nonzero constant leading term, "
                "so the leading quotient is uniform over the whole interval.",
            )
        n = sp.Dummy("tube_sequence_index", positive=True, integer=True)
        first = None
        for fraction in (
            sp.Rational(1, 4),
            sp.Rational(3, 4),
            sp.Rational(1, 3),
            sp.Rational(2, 3),
        ):
            coordinate = path.subs(u, fraction)
            sample = {x: t, y: coordinate}
            if not _eventually_in_domain(domain, sample, t) or not _eventually_defined(
                expr, sample, t
            ):
                continue
            value = model.subs(u, fraction)
            if head in (sp.floor, sp.ceiling) and value.is_integer is not False:
                continue
            if head is not None:
                value = head(value)
            witness = LimitEvidence(
                "attained_polynomial_tube",
                "A fixed interior fraction satisfies the original constraints "
                "and pole guards. The leading chart quotient gives its limit.",
                tuple((v, sample[v].subs(t, 1 / n)) for v in variables),
                value,
            )
            if first is None:
                first = witness
            elif (value - first.value).is_zero is False:
                return LimitStatus.DOES_NOT_EXIST, None, (first, witness)
    return None


def _eventually_in_domain(domain, mapping, t):
    for clause in sp.And.make_args(domain):
        if clause is sp.true:
            continue
        if not clause.is_Relational:
            return False
        difference = sp.cancel(
            (clause.lhs - clause.rhs).subs(mapping, simultaneous=True)
        )
        if difference == 0:
            sign = 0
        else:
            data = rational_order(difference, t)
            if data is None:
                return False
            sign = sp.sign(data[1])
        if clause.func(sign, 0) is not sp.true:
            return False
    return True


def _eventually_defined(expr, mapping, t):
    from .attained_ray_germs import ray_leading_term

    for power in expr.atoms(sp.Pow):
        if power.exp.is_negative is True:
            leading = ray_leading_term(power.base.subs(mapping, simultaneous=True), t)
            if leading is None or leading[0] == 0:
                return False
    return True


def radial_equality_certificate(expr, variables, target, domain, assumptions):
    """Use a single algebraic equality before certifying a radial quotient."""
    if (
        not isinstance(domain, sp.Equality)
        or assumptions is not sp.true
        or not (2 <= len(variables) <= 3)
        or any(target)
        or (expr.free_symbols | domain.free_symbols) - set(variables)
        or any(
            v.assumptions0 != sp.Symbol(v.name, real=True).assumptions0
            for v in variables
        )
        or sp.count_ops(expr) + sp.count_ops(domain) > 55
    ):
        return None
    numerator, denominator = expr.as_numer_denom()
    base, power = denominator.as_base_exp()
    if power.is_Rational is not True or power <= 0:
        return None
    if bounded_degree(base, variables, 16) is None:
        return None
    degrees = dict()
    for exponents, coefficient in sp.Poly(base, *variables).terms():
        active = [i for i, degree in enumerate(exponents) if degree]
        if (
            len(active) != 1
            or coefficient.is_positive is not True
            or exponents[active[0]] % 2
        ):
            return None
        key = active[0]
        degrees[key] = min(exponents[key], degrees.get(key, exponents[key]))
    if len(degrees) != len(variables):
        return None
    weights = tuple(sp.Rational(1, degrees[i]) for i in range(len(variables)))
    relation = domain.lhs - domain.rhs
    if any(
        bounded_degree(term, variables, 12) is None for term in (relation, numerator)
    ):
        return None
    t = sp.Dummy("equality_distance", positive=True)
    for v in variables:
        poly = sp.Poly(relation, v)
        if (
            poly.degree() == 1
            and not poly.LC().has(*variables)
            and poly.LC().is_zero is False
        ):
            chart = -poly.nth(0) / poly.LC()
            if (
                chart.is_real is True
                and chart.subs(dict.fromkeys(variables, 0)) == 0
                and sp.expand(numerator.subs(v, chart)) == 0
            ):
                return answer(
                    sp.S.Zero,
                    "radial_equality_graph",
                    "The affine-in-one-coordinate equation parameterizes a punctured "
                    "graph through the target and annihilates the numerator there.",
                )
    # Subtract a constant multiple of the equality to expose higher-weight terms.
    try:
        quotient, _ = sp.div(numerator, relation, *variables)
    except sp.PolynomialError:
        return None
    candidates = (
        [numerator - quotient * relation]
        if not quotient.has(*variables) and quotient != 0
        else []
    )
    candidates.extend((numerator - relation, numerator + relation))
    for replacement in candidates:
        polynomial = sp.Poly(replacement, *variables)
        if any(
            sum(k * w for k, w in zip(m, weights, strict=True)) <= power
            for m, c in polynomial.terms()
            if c != 0
        ):
            continue
        for v in variables:
            poly = sp.Poly(
                relation.subs({w: t for w in variables if w != v}, simultaneous=True), v
            )
            if poly.degree() != 2 or poly.nth(1) != 0:
                continue
            square = sp.cancel(-poly.nth(0) / poly.nth(2))
            data = rational_order(square, t)
            if data is not None and data[0] > 0 and data[1].is_positive is True:
                return answer(
                    sp.S.Zero,
                    "radial_equality_order",
                    "On the equality the replacement numerator has strictly "
                    "higher radial order. A positive quadratic graph branch "
                    "certifies punctured accumulation.",
                )
    return None


def monomial_graph_certificate(expr, variables, target, domain, assumptions):
    """Pull a real odd-power graph back to its unique positive chart."""
    from .attained_ray_germs import ray_leading_term

    if (
        len(variables) != 2
        or target != (0, 0)
        or assumptions is not sp.true
        or (expr.free_symbols | domain.free_symbols) - set(variables)
        or expr.has(sp.Float)
        or domain.has(sp.Float)
        or any(
            v.assumptions0 != sp.Symbol(v.name, real=True).assumptions0
            for v in variables
        )
        or sp.count_ops(expr) + sp.count_ops(domain) > 55
    ):
        return None
    clauses = sp.And.make_args(domain)
    if len(clauses) != 2:
        return None
    for x, y in (variables, variables[::-1]):
        if (x > 0) not in clauses:
            continue
        equality = next(clause for clause in clauses if clause != (x > 0))
        if not isinstance(equality, sp.Equality):
            continue
        for left, right in ((equality.lhs, equality.rhs), (equality.rhs, equality.lhs)):
            p = left.as_powers_dict().get(y, 0)
            factor, q = right.as_coeff_exponent(x)
            if (
                not isinstance(p, sp.Integer)
                or p.is_odd is not True
                or not 1 <= p <= 9
                or q.is_Integer is not True
                or not 1 <= q <= 9
                or left != y**p
                or factor.has(x, y)
                or factor.is_real is not True
                or factor.is_finite is not True
                or factor.is_zero is not False
            ):
                continue
            t = sp.Dummy("monomial_graph_distance", positive=True)
            gcd = sp.igcd(p, q)
            ordinate = sp.real_root(factor, p) * t ** (q // gcd)
            chart = {x: t ** (p // gcd), y: ordinate}
            if not _eventually_defined(expr, chart, t):
                continue
            data = ray_leading_term(expr.subs(chart, simultaneous=True), t)
            if data is None or data[1] < 0:
                continue
            return answer(
                data[0] if data[1] == 0 else sp.S.Zero,
                "odd_monomial_graph",
                "The odd real root gives the unique ordinate over each positive "
                "abscissa. The scalar chart covers the whole punctured germ.",
            )
    return None
