"""Budgeted limits, coefficient extraction, and uniform transition profiles."""

import sympy as sp

from asymptotic import (
    EvaluationBudget,
    coefficient_asymptotic,
    finite_part,
    limit,
    residue,
)
from asymptotic.uniform_transitions import (
    gaussian_endpoint_transition,
    quartic_saddle_transition,
)


def main():
    x = sp.Symbol("x", real=True)
    n = sp.Symbol("n", positive=True, integer=True)
    control = sp.Symbol("control", real=True)

    report = limit(sp.sin(x) / x, x, 0, budget=EvaluationBudget(max_steps=120))
    assert report.status == "completed" and report.value.value == 1
    assert report.stages[0].name == "limit"

    assert finite_part(sp.exp(x) / x + sp.log(x), x) == 1
    assert residue(sp.log(1 + x) / x**2, x) == 1

    coefficients = coefficient_asymptotic(
        1 / sp.sqrt(1 - 4 * x), x, n, terms=2, return_result=True
    )
    expected = 4**n * (1 - 1 / (8 * n)) / sp.sqrt(sp.pi * n)
    assert (
        coefficients.certified and sp.simplify(coefficients.expression - expected) == 0
    )

    gaussian = gaussian_endpoint_transition(1, x, 0, parameter=n, center=control)
    assert gaussian.status == "EXACT"
    assert gaussian.expression.subs(control, 0) == sp.sqrt(sp.pi) / (2 * sp.sqrt(n))

    quartic = quartic_saddle_transition(
        1 + x**2,
        x,
        parameter=n,
        quadratic_control=control,
        higher_phase=x**6,
    )
    assert quartic.status == "CERTIFIED"
    assert quartic.error_bound.at(
        64, substitutions={control: sp.Rational(1, 8)}
    ).is_positive


if __name__ == "__main__":
    main()
