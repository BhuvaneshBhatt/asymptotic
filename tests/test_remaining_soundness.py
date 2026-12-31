"""Regressions for lattice domains, removable sum poles, and complex sectors."""

import pytest
import sympy as sp

from asymptotic import discrete_limit, limit, minimize, sum
from asymptotic.complex_domain import ComplexBranchMetadata, ComplexSector
from asymptotic.sectorial_transseries import (
    SectorialDominance,
    branch_aware_rewrite,
    compare_sectorial_exponentials,
)
from asymptotic.stokes_transseries import (
    certify_beyond_all_orders,
    dominance_sector_atlas,
)


@pytest.mark.parametrize("integer", [True, None])
def test_sequence_tail_preserves_typed_sign(integer):
    n = sp.Symbol("n", positive=True, integer=integer)
    result = discrete_limit(n, n, -sp.oo, return_result=True)
    assert not result.certified and result.value is None
    even = discrete_limit(1, n, -sp.oo, assumptions=sp.Q.even(n), return_result=True)
    assert not even.certified and even.value is None


def test_sequence_has_no_tail_at_fixed_index():
    n = sp.Symbol("n", integer=True)
    result = discrete_limit(1, n, assumptions=sp.Eq(n, 2), return_result=True)
    assert not result.certified and result.value is None


def test_parity_tail_respects_upper_cutoff():
    n = sp.Symbol("n", integer=True)
    result = discrete_limit(
        1, n, assumptions=sp.Q.even(n) & (n < 5), return_result=True
    )
    assert not result.certified and result.value is None
    admitted = discrete_limit(
        (-1) ** n, n, assumptions=sp.Q.even(n) & (n > 5), return_result=True
    )
    assert admitted.certified and admitted.value == 1


def test_oscillatory_finite_sum_includes_resonance():
    k, n = sp.symbols("k n", integer=True, nonnegative=True)
    q = sp.Symbol("q", positive=True)
    result = sum(q**k, k, 0, n, parameter=n, method="oscillatory", return_result=True)
    assert result.status == "EXACT"
    assert result.expression.subs(q, 1) == n + 1
    assert sp.simplify(result.expression.subs(q, 2) - (2 ** (n + 1) - 1)) == 0


def test_infinite_oscillatory_sum_is_not_an_accumulation_interval():
    k, n = sp.symbols("k n", integer=True)
    result = sum(sp.cos(k), k, 0, sp.oo, parameter=n, return_result=True)
    assert result.status == "UNKNOWN"
    assert result.expression == sp.Sum(sp.cos(k), (k, 0, sp.oo))


def test_decay_on_open_sector_is_not_uniform_at_its_edges():
    z = sp.Symbol("z")
    scale = sp.exp(-1 / z)
    sector = ComplexSector(0, sp.pi)
    comparison = compare_sectorial_exponentials(scale, 1, z, sector=sector)
    assert comparison.certified and comparison.relation is SectorialDominance.SMALLER
    assert not certify_beyond_all_orders(scale, z, sector=sector).certified


def test_exponential_prefactor_can_cancel_decay():
    z = sp.Symbol("z")
    sector = ComplexSector(0, sp.pi / 2)
    scale = sp.exp(-1 / z)
    assert not certify_beyond_all_orders(
        scale, z, sector=sector, coefficient=sp.exp(1 / z)
    ).certified
    correction = certify_beyond_all_orders(
        scale, z, sector=sector, coefficient=1 / z**3
    )
    assert correction.certified and correction.coefficient == 1 / z**3


@pytest.mark.parametrize(
    "expr,center", [(sp.log(sp.Symbol("z")), sp.pi), (sp.sqrt(-sp.Symbol("z")), 0)]
)
def test_sector_rewrite_detects_principal_cut(expr, center):
    z = sp.Symbol("z")
    result = branch_aware_rewrite(
        expr, z, sector=ComplexSector(center, sp.pi / 4), branch=ComplexBranchMetadata()
    )
    assert not result.certified


def test_atlas_has_exact_cyclic_adjacency():
    z = sp.Symbol("z")
    atlas = dominance_sector_atlas(sp.exp((1 + 2 * sp.I) / z**3), 1, z)
    assert atlas.coverage.certified
    assert len(atlas.connections) == len(atlas.sectors) == 6
    for connection in atlas.connections:
        left = atlas.sectors[connection.left_index]
        right = atlas.sectors[connection.right_index]
        ray = connection.boundary.angle
        assert left.relation != right.relation
        assert left.sector.opening == right.sector.opening == sp.pi / 3
        assert sp.simplify(sp.exp(sp.I * (ray - left.sector.upper_angle))) == 1
        assert sp.simplify(sp.exp(sp.I * (ray - right.sector.lower_angle))) == 1


@pytest.mark.parametrize("sign", [-1, 1])
def test_saturation_of_algebraic_pole(sign):
    x = sp.Symbol("x", real=True)
    q = sp.sqrt(1 + sign * x**2)
    expression = sp.tanh((1 + q) / (1 - q))
    result = limit(expression, x, 0, return_result=True)
    assert result.value == -sign
    assert {item.method for item in result.evidence} == {"real_germ_saturation"}


def test_optimizer_compares_exact_small_differences():
    x, t = sp.symbols("x t", real=True)
    result = minimize(
        x * t**10, x, parameter=t, point=0, domain=sp.Interval(0, 1), return_result=True
    )
    assert result.certified and result.optimizers == (0,)
    assert result.optimum_value == 0 and result.certificate.replay() is True


def test_optimizer_keeps_small_exact_optimum():
    x, t = sp.symbols("x t", positive=True)
    result = minimize((x - t) ** 2 + t**10, x, parameter=t, point=0, return_result=True)
    assert result.certified and result.optimum_value == t**10
    assert result.optimizers == (t,) and result.certificate.replay() is True


def test_optimizer_does_not_certify_across_interior_pole():
    x, n = sp.symbols("x n", real=True)
    result = minimize(
        1 / x, x, parameter=n, domain=sp.Interval(-1, 1), return_result=True
    )
    assert not result.certified and result.certificate is None


def test_optimizer_requires_real_objective():
    x, n = sp.symbols("x n", real=True)
    objective = x + sp.I * x * (1 - x)
    result = minimize(
        objective, x, parameter=n, domain=sp.Interval(0, 1), return_result=True
    )
    assert not result.certified
