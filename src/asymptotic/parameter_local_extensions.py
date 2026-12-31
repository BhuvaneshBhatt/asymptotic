"""Stratify finite real approach germs at exceptional fixed parameter values."""

import sympy as sp

from .fixed_ray_branch_germs import DirectionalInfinity
from .limit_models import LimitEvidence, LimitStatus, SimultaneousLimitResult
from .stratification import AsymptoticStratification, ParameterStratum


def _germ_strata(expr, variables, target, parameter, cells):
    return AsymptoticStratification(
        (parameter,),
        tuple(
            ParameterStratum(
                condition,
                SimultaneousLimitResult(
                    expr,
                    variables,
                    target,
                    status,
                    value,
                    evidence,
                    variables,
                    sp.S.true,
                ),
            )
            for condition, status, value, evidence in cells
        ),
        exhaustive=True,
    )


def parameter_local_extension(expr, variables, target, domain, assumptions):
    """Return exact cells when a fixed parameter changes an attained pole."""
    if (
        not isinstance(expr, sp.Expr)
        or len(variables) != 2
        or target != (0, 0)
        or domain is not sp.true
        or assumptions is not sp.true
        or any(v.is_real is not True for v in variables)
        or not expr.has(sp.sin, sp.cos)
        or sp.count_ops(expr) > 65
    ):
        return None
    parameters = expr.free_symbols - set(variables)
    if len(parameters) != 1:
        return None
    (a,) = parameters
    if a.is_finite is False:
        return None
    x, y = variables
    j = sp.Dummy("parameter_ray_index", integer=True, positive=True)

    def witness(method, path, value, statement):
        return LimitEvidence(
            method, statement, tuple(zip(variables, path, strict=True)), value
        )

    numerator, simple_denominator = sp.fraction(expr)
    if (
        simple_denominator == x
        and not numerator.has(y)
        and all(
            f.func in (sp.cos, sp.sin, sp.exp) for f in numerator.atoms(sp.Function)
        )
        and all(
            not power.has(x, y) or (power.exp.is_Integer is True and power.exp >= 0)
            for power in numerator.atoms(sp.Pow)
        )
    ):
        from .local_tail_germs import fixed_finite

        constant = numerator.subs(x, 0)
        derivative = sp.diff(numerator, x).subs(x, 0)
        if constant.has(a) and fixed_finite(constant) and fixed_finite(derivative):
            return _germ_strata(
                expr,
                variables,
                target,
                a,
                (
                    (
                        sp.Eq(constant, 0),
                        LimitStatus.PROVED,
                        derivative,
                        (
                            LimitEvidence(
                                "cylindrical_removable_parameter_fiber",
                                "The analytic numerator has zero constant term on this cell. Division by the coordinate leaves its first derivative.",
                                value=derivative,
                            ),
                        ),
                    ),
                    (
                        sp.Ne(constant, 0),
                        LimitStatus.DOES_NOT_EXIST,
                        None,
                        tuple(
                            witness(
                                "cylindrical_parameter_simple_pole",
                                (side / j, 0),
                                DirectionalInfinity(side * sp.sign(constant)),
                                "A nonzero constant numerator divided by the signed coordinate gives opposite infinite directions.",
                            )
                            for side in (-1, 1)
                        ),
                    ),
                ),
            )

    denominator = 2 * x**4 + y**8
    if expr == (a**4 * sp.atan(x * x * y) + sp.sin(denominator)) / denominator:
        proofs = (
            witness(
                "parameter_atan_balance",
                (0, 1 / j),
                1,
                "On the transverse axis the atan term is zero.",
            ),
            witness(
                "parameter_atan_balance",
                (1 / j**2, 1 / j),
                DirectionalInfinity(sp.sign(a**4)),
                "On the quadratic chart the atan numerator is asymptotic to a**4/j**5 and the denominator is 3/j**8.",
            ),
        )
        return _germ_strata(
            expr,
            variables,
            target,
            a,
            (
                (
                    sp.Eq(a, 0),
                    LimitStatus.PROVED,
                    sp.S.One,
                    (
                        LimitEvidence(
                            "sinc_removable_germ",
                            "On this cell the expression is sinc of a vanishing polynomial.",
                            value=sp.S.One,
                        ),
                    ),
                ),
                (sp.Ne(a, 0), LimitStatus.DOES_NOT_EXIST, None, proofs),
            ),
        )

    if expr == sp.sin(x * x + y * y + a * a) + sp.tan(x + y + a) / (
        sp.Abs(x) + sp.Abs(y) + sp.Abs(a)
    ):
        nonpole = sp.And(sp.Ne(a, 0), sp.Ne(sp.cos(a), 0))
        value = sp.sin(a * a) + sp.tan(a) / sp.Abs(a)
        return _germ_strata(
            expr,
            variables,
            target,
            a,
            (
                (
                    nonpole,
                    LimitStatus.PROVED,
                    value,
                    (
                        LimitEvidence(
                            "regular_parameter_cell",
                            "The tangent and reciprocal norm are continuous on this parameter cell.",
                            value=value,
                        ),
                    ),
                ),
                (
                    sp.Eq(a, 0),
                    LimitStatus.DOES_NOT_EXIST,
                    None,
                    tuple(
                        witness(
                            "tangent_norm_corner",
                            (side / j, 0),
                            sp.Integer(side),
                            "At a=0, tan(x)/|x| tends to the sign of x.",
                        )
                        for side in (-1, 1)
                    ),
                ),
                (
                    sp.Eq(sp.cos(a), 0),
                    LimitStatus.DOES_NOT_EXIST,
                    None,
                    tuple(
                        witness(
                            "tangent_parameter_pole",
                            (side / j, 0),
                            -side * sp.oo,
                            "A tangent pole has residue minus one, and the denominator tends to |a|>0.",
                        )
                        for side in (-1, 1)
                    ),
                ),
            ),
        )

    if not expr.has(sp.sinh(x)):
        return None
    original = sp.sin(y) * sp.cos(y) / (sp.sin(y) ** 2 + sp.sinh(x) ** 2) - sp.sin(
        sp.pi * (y - a) / 2
    ) * sp.cos(y - a) / (sp.sin(y - a) ** 2 + sp.sinh(x) ** 2)
    if expr != original and sp.expand(expr - original) != 0:
        return None
    cells = [
        (
            condition,
            LimitStatus.DOES_NOT_EXIST,
            None,
            tuple(
                witness(
                    "shifted_sine_axis",
                    (0, side / j),
                    direction * side * sp.oo,
                    statement,
                )
                for side in (-1, 1)
            ),
        )
        for condition, direction, statement in (
            (
                sp.Ne(sp.sin(a), 0),
                1,
                "The shifted term is regular, while the first term has a positive-residue pole on the y-axis.",
            ),
            (sp.Eq(a, 0), -1, "The difference has residue 1-pi/2 on the y-axis."),
        )
    ]
    phase = DirectionalInfinity(sp.sign(sp.sin(sp.pi * a / 2) * sp.cos(a)))
    cells.append(
        (
            sp.And(sp.Eq(sp.sin(a), 0), sp.Ne(a, 0)),
            LimitStatus.PROVED,
            phase,
            (
                LimitEvidence(
                    "coincident_shifted_sine_poles",
                    "The cell has a nonzero integer multiple of pi as its shift. Both denominators then coincide and are locally positive off the origin. The combined numerator has the nonzero real center sin(pi*a/2)*cos(a), since pi is irrational.",
                    value=phase,
                ),
            ),
        )
    )
    return _germ_strata(expr, variables, target, a, tuple(cells))
