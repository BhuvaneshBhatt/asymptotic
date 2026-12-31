"""Exactness and scope checks for scalar and multidimensional summation."""

import pytest
import sympy as sp

from asymptotic import sum as asymptotic_sum

i, j = sp.symbols("i j", integer=True)
n = sp.Symbol("n", positive=True, integer=True)


def test_nested_limits_are_not_factored_as_a_box():
    result = asymptotic_sum(
        i * j, (i, j), (1, 1), (j, n), parameter=n, method="exact", return_result=True
    )
    exact = n * (n + 1) * (n + 2) * (3 * n + 1) / 24
    assert result.status == "EXACT"
    assert sp.expand(result.expression - exact) == 0


def test_exact_tensor_product_keeps_exactness():
    result = asymptotic_sum(
        i * j, (i, j), (1, 1), (n, n), parameter=n, method="exact", return_result=True
    )
    assert result.status == "EXACT"
    assert sp.expand(result.expression - (n * (n + 1) / 2) ** 2) == 0


def test_coupled_finite_box_supports_exact_summation():
    result = asymptotic_sum(
        i + j, (i, j), (1, 1), (n, 2), parameter=n, method="exact", return_result=True
    )
    assert result.status == "EXACT"
    assert sp.expand(result.expression - n * (n + 4)) == 0


@pytest.mark.parametrize("variables", [(i, i), (i, n), n])
def test_bound_and_free_summation_variables_are_distinct(variables):
    bound = 2 if variables == n else (2, 2)
    with pytest.raises(ValueError, match="variable|parameter"):
        asymptotic_sum(
            i, variables, bound, bound, parameter=n, method="exact", return_result=True
        )


@pytest.mark.parametrize("factor, value", [(sp.S.Half, 0), (2, sp.oo)])
def test_infinite_product_does_not_certify_undefined_relative_error(factor, value):
    from asymptotic.products import product

    result = product(factor, i, 1, sp.oo, parameter=n)
    assert result.certified
    assert result.expression == value
    assert result.relative_remainder is None
