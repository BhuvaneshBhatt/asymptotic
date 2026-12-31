"""Bounded asymptotic corrections for matched special-function tails."""

import sympy as sp

from .compact_limit_germs import answer
from .elementary_limit_germs import rational_value
from .local_tail_germs import budget, rational_order, real_endpoint_charts
from .special_function_limit_germs import linear_in


def gamma_product_tail_correction(expr, x, point, domain, assumptions):
    """Transfer Stirling log coefficients through a balanced gamma product."""
    if (
        point is not sp.oo
        or domain is not sp.true
        or assumptions is not sp.true
        or not expr.has(sp.gamma, sp.beta)
        or expr.has(sp.Float)
        or not budget(expr, 75)
    ):
        return None
    h = sp.Dummy("reciprocal_gamma_tail", positive=True)
    n = sp.Dummy("gamma_tail_coordinate", positive=True)
    chart = expr.subs(x, n)
    chart = chart.xreplace({b: b.rewrite(sp.gamma) for b in chart.atoms(sp.beta)})
    terms = sp.Add.make_args(sp.expand_mul(chart))
    special = [term for term in terms if any(g.has(n) for g in term.atoms(sp.gamma))]
    if len(special) != 1:
        return None
    gamma_term = special[0]
    atoms = [g for g in gamma_term.atoms(sp.gamma) if g.has(n)]
    shifts = [sp.expand_mul(g.args[0] - n) for g in atoms]
    if len(atoms) > 5 or any(a.is_Rational is not True for a in shifts):
        return None
    powers = [gamma_term.as_powers_dict().get(atom, 0) for atom in atoms]
    if (
        any(not isinstance(k, sp.Integer) or abs(k) > 6 for k in powers)
        or sum(powers) != 0
    ):
        return None
    scale = gamma_term / sp.Mul(*(g**k for g, k in zip(atoms, powers, strict=True)))
    power = sum(k * a for k, a in zip(powers, shifts, strict=True))
    scale = sp.powsimp(scale * n**power).subs(n, 1 / h)
    data = rational_order(scale, h)
    if data is None:
        return None
    order = max(0, -data[0])
    if order > 4:
        return None
    log_series = sum(
        (-1) ** (j + 1)
        * sum(k * sp.bernoulli(j + 1, a) for k, a in zip(powers, shifts, strict=True))
        * h**j
        / (j * (j + 1))
        for j in range(1, order + 1)
    )
    expansion = sp.exp(log_series).series(h, 0, order + 1).removeO()
    offset = sp.Add(*(t for t in terms if t != gamma_term)).subs(n, 1 / h)
    value = rational_value(scale * expansion + offset, h, 0)
    if value is None:
        return None
    return answer(
        value,
        "balanced_gamma_stirling_jet",
        "Fixed-shift Stirling logarithms cancel their common growth. "
        "Bernoulli-polynomial differences give the required terms through "
        f"order {order}, leaving an error that vanishes after scaling.",
    )


def lambert_branch_correction(expr, x, point, domain, assumptions):
    """Evaluate both real Lambert W branches at their common quadratic seam."""
    if (
        point.is_finite is not True
        or not expr.has(sp.LambertW)
        or assumptions is not sp.true
        or expr.has(sp.Float)
        or not budget(expr, 60)
    ):
        return None
    atoms = [atom for atom in expr.atoms(sp.LambertW) if atom.has(x)]
    if len(atoms) != 1:
        return None
    atom = next(iter(atoms))
    branch = atom.args[1] if len(atom.args) > 1 else 0
    if branch not in (0, -1):
        return None
    data = linear_in(expr, atom)
    if data is None:
        return None
    h = sp.Dummy("lambert_branch_radius", positive=True)
    charts = real_endpoint_charts(x, point, domain, h)
    values = []
    for chart in charts:
        chart = chart.subs(h, h**2)
        delta = sp.expand_mul(1 + sp.E * atom.args[0].subs(x, chart))
        strength, order = delta.as_coeff_exponent(h)
        if (
            strength.has(h)
            or strength.is_positive is not True
            or order.is_positive is not True
        ):
            return None
        p = sp.sqrt(2 * delta)
        multiplier, offset = (term.subs(x, chart) for term in data)
        scale = rational_order(multiplier, h)
        if scale is None or 3 * order / 2 + scale[0] <= 0:
            return None
        model = offset + multiplier * (-1 + (p if branch == 0 else -p) - p**2 / 3)
        value = rational_value(model, h, 0)
        if value is None:
            return None
        values.append(value)
    if not values or any(value != values[0] for value in values):
        return None
    return answer(
        values[0],
        "lambert_quadratic_branch_jet",
        "Inverting the double zero of w*exp(w)+1/e gives W=-1±p-p**2/3+O(p**3), "
        "where p=sqrt(2*(1+e*z)). The selected branch fixes the sign, and the "
        "scaled remainder vanishes on every admitted chart.",
    )


def lambert_regular_correction(expr, x, point, domain, assumptions):
    """Evaluate a scaled Taylor defect on a regular real Lambert W branch.

    The inverse derivative is W/(z*(1+W)); differentiating this rational
    function along the inverse gives the Taylor jet at a nonzero center.
    Decline at a branch endpoint, beyond the work bounds, or if the scaled
    remainder cannot be shown to vanish.
    """
    if (
        point.is_finite is not True
        or not expr.has(sp.LambertW)
        or assumptions is not sp.true
        or expr.has(sp.Float)
        or not budget(expr, 60)
    ):
        return None
    atoms = [atom for atom in expr.atoms(sp.LambertW) if atom.has(x)]
    if len(atoms) != 1:
        return None
    atom = atoms[0]
    z = atom.args[0]
    branch = atom.args[1] if len(atom.args) == 2 else sp.S.Zero
    center = z.subs(x, point)
    if not (
        center.is_real is True
        and center.is_finite is True
        and center.is_zero is False
        and (center + 1 / sp.E).is_positive is True
        and (branch == 0 or (branch == -1 and center.is_negative is True))
    ):
        return None
    data = linear_in(expr, atom)
    if data is None:
        return None
    h = sp.Dummy("lambert_regular_radius", positive=True)
    values = []
    for chart in real_endpoint_charts(x, point, domain, h):
        delta = sp.cancel(z.subs(x, chart) - center)
        movement = rational_order(delta, h)
        multiplier, offset = (term.subs(x, chart) for term in data)
        scale = rational_order(multiplier, h)
        if movement is None or movement[0] <= 0 or scale is None:
            return None
        degree = max(0, -scale[0] // movement[0])
        if degree > 4:
            return None
        w0 = sp.LambertW(center, branch)
        model = w0
        zvar, wvar = sp.Dummy("lambert_input"), sp.Dummy("lambert_output")
        slope = wvar / (zvar * (1 + wvar))
        derivative = wvar
        for order in range(1, degree + 1):
            derivative = sp.factor(
                sp.diff(derivative, zvar) + slope * sp.diff(derivative, wvar)
            )
            coefficient = derivative.xreplace({zvar: center, wvar: w0})
            model += coefficient * delta**order / sp.factorial(order)
        value = rational_value(multiplier * model + offset, h, 0)
        if value is None:
            return None
        values.append(value)
    if not values or any(
        (value - values[0]).is_zero is not True and value != values[0]
        for value in values
    ):
        return None
    return answer(
        values[0],
        "lambert_regular_inverse_jet",
        "The inverse of w*exp(w) is analytic on this branch near the center. "
        "The retained Taylor jet makes the scaled error vanish.",
    )


def negative_dilogarithm_tail_correction(expr, x, point, domain, assumptions):
    """Keep reciprocal dilogarithm terms exposed by cancellation at infinity."""
    if (
        point is not sp.oo
        or domain is not sp.true
        or assumptions is not sp.true
        or not budget(expr, 70)
    ):
        return None
    atoms = expr.atoms(sp.polylog)
    if len(atoms) != 1:
        return None
    atom = next(iter(atoms))
    order, z = atom.args
    c = -sp.cancel(z / x)
    if order != 2 or c.has(x) or c.is_positive is not True:
        return None
    data = linear_in(expr, atom)
    if data is None:
        return None
    scale, offset = data
    h = sp.Dummy("dilogarithm_reciprocal", positive=True)
    scale = scale.subs(x, 1 / h)
    data = rational_order(scale, h)
    if data is None:
        return None
    degree = max(0, -data[0])
    if degree > 5:
        return None
    inverse = sum((-h / c) ** j / sp.Integer(j) ** 2 for j in range(1, degree + 1))
    model = offset.subs(x, 1 / h) - scale * (
        sp.pi**2 / 6 + sp.log(c / h) ** 2 / 2 + inverse
    )
    model = sp.expand_mul(sp.expand_log(model))
    value = rational_value(model, h, 0)
    if value is None:
        return None
    return answer(
        value,
        "negative_dilogarithm_reciprocal_jet",
        "Principal dilogarithm inversion on the negative real ray removes the "
        "quadratic logarithm. The convergent Taylor remainder at the reciprocal "
        "argument goes to zero after multiplication by the scale.",
    )


def _bessel_k_tail(expr, x):
    """Match the normalized fixed-real-order K expansion on a positive tail."""
    atoms = expr.atoms(sp.besselk)
    if len(atoms) != 1:
        return None
    atom = next(iter(atoms))
    nu, argument = atom.args
    if nu.has(x) or nu.is_real is not True or nu.is_finite is not True:
        return None
    data = linear_in(expr, atom)
    if data is None:
        return None
    scale, offset = data
    h = sp.Dummy("bessel_reciprocal", positive=True)
    positive = sp.Dummy("bessel_tail", positive=True)
    z = argument.subs(x, positive)
    inverse = (1 / z).subs(positive, 1 / h)
    movement = rational_order(inverse, h)
    if movement is None or movement[0] <= 0 or movement[1].is_positive is not True:
        return None
    scale = scale.subs(x, positive) * sp.sqrt(sp.pi / (2 * z)) * sp.exp(-z)
    scale = sp.powsimp(scale).subs(positive, 1 / h)
    strength = rational_order(scale, h)
    if strength is None:
        return None
    degree = max(0, -strength[0] // movement[0])
    if degree > 6:
        return None
    coefficient = jet = sp.S.One
    for j in range(1, degree + 1):
        coefficient *= (4 * nu**2 - (2 * j - 1) ** 2) / (8 * sp.Integer(j))
        jet += coefficient * inverse**j
    result = rational_value(scale * jet + offset.subs(x, 1 / h), h, 0)
    if result is None:
        return None
    return answer(
        result,
        "normalized_bessel_k_jet",
        "On the positive real ray the fixed-order K expansion has remainder "
        "O(z**(-degree-1)) after removal of sqrt(pi/(2*z))*exp(-z). "
        "The reciprocal and multiplier orders make that remainder vanish.",
    )


def _harmonic_tail(expr, x):
    """Transfer fixed-order Euler–Maclaurin jets through harmonic cancellations."""
    atoms = expr.atoms(sp.harmonic)
    if not atoms or len(atoms) > 4:
        return None
    h = sp.Dummy("harmonic_reciprocal", positive=True)
    positive = sp.Dummy("harmonic_tail", positive=True)
    remainder = expr
    model = sp.S.Zero
    for atom in sorted(atoms, key=sp.default_sort_key):
        if len(atom.args) != 1:
            return None
        data = linear_in(remainder, atom)
        if data is None:
            return None
        scale, remainder = data
        arg = atom.args[0].subs(x, positive)
        inverse = (1 / arg).subs(positive, 1 / h)
        movement = rational_order(inverse, h)
        if movement is None or movement[0] <= 0 or movement[1].is_positive is not True:
            return None
        scale = scale.subs(x, 1 / h)
        strength = rational_order(scale, h)
        if strength is None:
            return None
        degree = max(0, -strength[0] // movement[0] // 2)
        if degree > 4:
            return None
        approximation = sp.log(arg).subs(positive, 1 / h) + sp.EulerGamma + inverse / 2
        approximation -= sum(
            sp.bernoulli(2 * j) * inverse ** (2 * j) / (2 * j)
            for j in range(1, degree + 1)
        )
        model += scale * approximation
    result = rational_value(
        sp.expand_mul(sp.expand_log(model + remainder.subs(x, 1 / h))), h, 0
    )
    if result is None:
        return None
    return answer(
        result,
        "harmonic_euler_maclaurin_jet",
        "The digamma expansion for H(z)=psi(z+1)+gamma has a remainder "
        "of the next even reciprocal order on the positive real tail.",
    )


def _lambert_relative_tail(expr, x):
    """Linearize W around a known inverse on the positive real branch."""
    atoms = expr.atoms(sp.LambertW)
    if len(atoms) != 1:
        return None
    atom = next(iter(atoms))
    if len(atom.args) != 1:
        return None
    data = linear_in(expr, atom)
    if data is None:
        return None
    scale, offset = data
    h = sp.Dummy("lambert_reciprocal", positive=True)
    for factor in sp.Mul.make_args(atom.args[0]):
        if factor.func is not sp.exp:
            continue
        base = factor.args[0]
        inverse = rational_order((1 / base).subs(x, 1 / h), h)
        if inverse is None or inverse[0] <= 0 or inverse[1].is_positive is not True:
            continue
        relative = sp.cancel(atom.args[0] / (base * factor) - 1)
        delta = relative.subs(x, 1 / h)
        shape = rational_order(delta, h)
        strength = rational_order(scale.subs(x, 1 / h), h)
        if shape is None or shape[0] <= 0 or strength is None:
            continue
        if min(shape[0], inverse[0]) + shape[0] + strength[0] <= 0:
            continue
        model = (offset + scale * (base + relative)).subs(x, 1 / h)
        value = rational_value(model, h, 0)
        if value is not None:
            return answer(
                value,
                "lambert_relative_inverse",
                "For large positive A, write W(A*exp(A)*(1+u))=A+d. "
                "The inverse equation is d+log(1+d/A)=log(1+u), giving "
                "d=u+O(u**2+abs(u)/A). Both error scales vanish after weighting.",
            )
    return None


def _dilogarithm_endpoint(expr, x, point, domain):
    """Use the principal dilogarithm reflection identity at its real endpoint."""
    atoms = expr.atoms(sp.polylog)
    if len(atoms) != 1:
        return None
    atom = next(iter(atoms))
    if atom.args[0] != 2:
        return None
    data = linear_in(expr, atom)
    if data is None:
        return None
    scale, offset = data
    delta = 1 - atom.args[1]
    regular = offset + sp.pi**2 / 6 * scale
    logs = scale.atoms(sp.log)
    if len(logs) != 1:
        return None
    log = next(iter(logs))
    h = sp.Dummy("dilogarithm_endpoint_distance", positive=True)
    values = []
    for chart in real_endpoint_charts(x, point, domain, h):
        local_delta = delta.subs(x, chart)
        order = rational_order(local_delta, h)
        log_order = rational_order(log.args[0].subs(x, chart), h)
        if (
            order is None
            or order[0] <= 0
            or order[1].is_positive is not True
            or log_order is None
            or log_order[0] == 0
            or log_order[1].is_positive is not True
        ):
            return None
        multiplier = (scale * log).subs(x, chart)
        weighted = rational_value(multiplier * local_delta, h, 0)
        regular_value = rational_value(regular.subs(x, chart), h, 0)
        if any(
            value is None or value.is_finite is not True
            for value in (weighted, regular_value)
        ):
            return None
        values.append(regular_value + weighted * order[0] / log_order[0])
    if not values or any(value != values[0] for value in values):
        return None
    return answer(
        values[0],
        "real_dilogarithm_reflection",
        "For a positive vanishing delta, reflection gives Li2(1-delta) "
        "= pi**2/6 + delta*log(delta) + O(delta). "
        "The quotient of the two logarithms tends to the ratio of their orders.",
    )


def matched_special_function_correction(expr, x, point, domain, assumptions):
    """Evaluate supported special-function defects before generic series."""
    if not expr.has(sp.besselk, sp.harmonic, sp.LambertW, sp.polylog):
        return None
    if assumptions is not sp.true or not budget(expr, 75):
        return None

    from .sympy_limit_contracts import represented_numbers, restore_inexact

    expr, point, precision = represented_numbers(expr, point)
    if (
        point is sp.oo
        and domain is sp.true
        and x.is_real is not False
        and x.is_nonpositive is not True
    ):
        result = None
        for head, provider in (
            (sp.besselk, _bessel_k_tail),
            (sp.harmonic, _harmonic_tail),
            (sp.LambertW, _lambert_relative_tail),
        ):
            if expr.has(head):
                result = provider(expr, x)
                if result is not None:
                    break
    elif point.is_finite is True and expr.has(sp.polylog):
        result = _dilogarithm_endpoint(expr, x, point, domain)
    else:
        result = None
    if result is None:
        return None
    status, value, evidence = result
    if precision:
        from dataclasses import replace

        value = restore_inexact(value, precision)
        evidence = replace(evidence, value=value)
    return status, value, evidence


def requires_lambert_series(expr, variable, point):
    """Detect centers where the principal Maclaurin hook is inapplicable."""
    for atom in expr.atoms(sp.LambertW):
        if not atom.has(variable):
            continue
        center = atom.args[0].subs(variable, point)
        if center.is_finite is True and (
            center.is_zero is not True or len(atom.args) == 2
        ):
            return True
    return False


def lambert_series_model(expr, radius, depth):
    """Replace moving W atoms by certified local inverse jets.

    The input chart has a positive radius tending to zero. Regular real
    centers use analytic inversion. At the quadratic seam, formal series
    reversion in the signed square-root coordinate determines the jet.
    An outer pole is accepted only when its known rational order can be
    included in the jet budget.
    """
    from .complex_limits import _regular_germ

    if not budget(expr, 65):
        return None
    atoms = [atom for atom in expr.atoms(sp.LambertW) if atom.has(radius)]
    if not atoms or len(atoms) > 3:
        return None
    numerator, denominator = expr.as_numer_denom()
    if any(denominator.has(atom) for atom in atoms):
        return None
    denominator_order = rational_order(denominator, radius)
    if denominator_order is None:
        return None
    precision = max(1, depth + denominator_order[0])
    if precision > 8:
        return None
    markers = {atom: sp.Dummy("lambert_value", finite=True) for atom in atoms}
    if not _regular_germ(numerator.xreplace(markers), radius):
        return None
    # A Laurent denominator in the coordinate is covered by the order above.
    # Every operation in the remaining holomorphic numerator is regular.
    node = sp.Dummy("inverse_jet_argument")
    inverse = sp.Dummy("lambert_value")
    derivative = inverse / (node * (1 + inverse))
    replacements = {}
    for atom in atoms:
        argument = atom.args[0]
        branch = atom.args[1] if len(atom.args) > 1 else sp.S.Zero
        center = argument.subs(radius, 0)
        delta = argument - center
        movement = rational_order(delta, radius)
        if movement is None or movement[0] <= 0 or branch not in (0, -1):
            return None
        if center == -1 / sp.E:
            if movement[1].is_positive is not True:
                return None
            degree = int(sp.ceiling(2 * precision / movement[0])) - 1
            if degree > 8:
                return None
            p = sp.Dummy("lambert_branch_parameter")
            jet = p
            # 2*(1+(u-1)*exp(u)) = u**2 + O(u**3). At step j, the
            # unknown coefficient of p**j enters the p**(j+1) equation
            # only through the quadratic term, with coefficient 2.
            for j in range(2, degree + 1):
                energy = sum(
                    2 * (k - 1) * jet**k / sp.factorial(k) for k in range(2, j + 2)
                )
                term = sp.series(energy, p, 0, j + 2).removeO().coeff(p, j + 1)
                jet -= term * p**j / 2
            if degree == 0:
                jet = sp.S.Zero
            signed_radius = sp.sqrt(2 * sp.E * delta) * (1 if branch == 0 else -1)
            replacements[atom] = -1 + jet.subs(p, signed_radius)
        elif (
            center.is_real is True
            and (center + 1 / sp.E).is_positive is True
            and center.is_zero is False
            and (branch == 0 or center.is_negative is True)
        ):
            w0 = sp.LambertW(center, branch)
            jet = w0
            differential = inverse
            degree = (precision - 1) // movement[0]
            for j in range(1, degree + 1):
                differential = sp.factor(
                    sp.diff(differential, node)
                    + derivative * sp.diff(differential, inverse)
                )
                coefficient = differential.xreplace({node: center, inverse: w0})
                jet += coefficient * delta**j / sp.factorial(j)
            replacements[atom] = jet
        elif center == 0 and branch == 0:
            # This is the actual Maclaurin center. Its expansion is valid.
            replacements[atom] = sp.series(atom, radius, 0, precision).removeO()
        else:
            return None
    return expr.xreplace(replacements)
