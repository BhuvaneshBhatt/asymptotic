"""Exact finite lattice reductions before continuous asymptotic dispatch."""

import sympy as sp

from ._polynomial_bounds import bounded_degree
from .compact_limit_germs import answer
from .local_tail_germs import budget
from .special_function_limit_germs import linear_in


def finite_lattice_formula(atom, variable):
    """Close a small finite polynomial or exponential lattice sum exactly."""
    if not budget(atom, 60) or len(atom.limits) != 1 or len(atom.limits[0]) != 3:
        return None
    k, lower, upper = atom.limits[0]
    if k == variable or any(p.has(k) for p in (lower, upper)):
        return None
    integer = sp.Dummy("integer_lattice_endpoint", integer=True)
    if any(p.subs(variable, integer).is_integer is not True for p in (lower, upper)):
        return None
    term = atom.function
    if bounded_degree(term, (k,), 8) is not None:
        p = sp.Poly(term, k)
        return sp.Add(
            *(
                c
                * (sp.bernoulli(j + 1, upper + 1) - sp.bernoulli(j + 1, lower))
                / (j + 1)
                for (j,), c in p.terms()
            )
        )
    constant, kernel = term.as_independent(k, as_Add=False)
    if kernel.func is sp.exp:
        phase = kernel.args[0]
        if bounded_degree(phase, (k,), 1) is None:
            return None
        p = sp.Poly(phase, k)
        slope, offset = p.nth(1), p.nth(0)
        # A real nonzero step precludes roots of unity and division by zero.
        pos = sp.Dummy("positive_lattice_coordinate", positive=True)
        sampled_slope = slope.subs(variable, pos)
        if sampled_slope.is_real is not True or sampled_slope.is_zero is not False:
            return None
        return (
            constant
            * sp.exp(offset + lower * slope)
            * (1 - sp.exp((upper - lower + 1) * slope))
            / (1 - sp.exp(slope))
        )
    return None


def finite_sum_tail_certificate(expr, x, point, domain, assumptions):
    """Prove a lattice tail using closed sums followed by an analytic jet."""
    if (
        point is not sp.oo
        or domain is not sp.true
        or not expr.has(sp.Sum)
        or expr.has(sp.Float)
        or not budget(expr, 75)
        or not (
            x.is_integer is True or sp.Q.integer(x) in sp.And.make_args(assumptions)
        )
        or x.is_nonpositive is True
        or any(c.has(x) and c != sp.Q.integer(x) for c in sp.And.make_args(assumptions))
    ):
        return None
    sums = expr.atoms(sp.Sum)
    if len(sums) > 3:
        return None
    if len(sums) == 1:
        atom = next(iter(sums))
        if len(atom.limits) == 1 and len(atom.limits[0]) == 3:
            k, start, stop = atom.limits[0]
            if start == 1 and stop == x and atom.function == (-1) ** k / k:
                data = linear_in(expr, atom)
                if data is not None:
                    multiplier, offset = data
                    if sp.expand(offset - multiplier * sp.log(2)) == 0:
                        from .elementary_limit_germs import rational_value

                        scale = sp.cancel(multiplier / ((-1) ** x * x))
                        limit = rational_value(scale, x, sp.oo)
                        if limit is not None and limit.is_finite is True:
                            return answer(
                                limit / 2,
                                "alternating_lattice_endpoint",
                                "The signed partial-sum error is the integral of "
                                "t**n/(1+t) on [0,1]. The normalized measure "
                                "concentrates at one, giving the factor 1/2.",
                            )
    replacements = {atom: finite_lattice_formula(atom, x) for atom in sums}
    if any(value is None for value in replacements.values()):
        return None
    h = sp.Dummy("lattice_reciprocal", positive=True)
    from .complex_limits import meromorphic_valuation
    from .fixed_ray_branch_germs import DirectionalInfinity

    model = sp.expand_mul(expr.xreplace(replacements).subs(x, 1 / h))
    if model == 0:
        value = sp.S.Zero
    else:
        valuation = meromorphic_valuation(model, h, sp.S.Zero)
        if valuation is None:
            return None
        order, coefficient = valuation
        value = (
            sp.S.Zero
            if order > 0
            else coefficient
            if order == 0
            else DirectionalInfinity(coefficient)
        )
    return answer(
        value,
        "finite_lattice_exact_reduction",
        "Bernoulli polynomials or the finite geometric identity evaluate the "
        "lattice sums before the reciprocal Taylor quotient is taken.",
    )
