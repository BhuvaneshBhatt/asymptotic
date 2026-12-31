"""Fast CI guard for catastrophic one-process benchmark degradation."""

import subprocess
import sys
import textwrap
from pathlib import Path


def test_stateful_benchmark_smoke_has_and_fallbacks():
    script = textwrap.dedent(
        """
        from pathlib import Path
        import tomllib

        from benchmarks.stateful import run_stateful_benchmark

        thresholds = tomllib.loads(Path("benchmarks/thresholds.toml").read_text())["stateful_smoke"]
        result = run_stateful_benchmark(4, measure_memory=False)
        assert result.degradation_ratio <= thresholds["max_degradation_ratio"]
        for cycle in result.cycles:
            assert cycle.metrics["general_solve_calls"] <= thresholds["max_general_solve_calls"]
            assert cycle.metrics["general_limit_calls"] <= thresholds["max_general_limit_calls"]
            assert cycle.metrics["general_integrate_calls"] <= thresholds["max_general_integrate_calls"]
            assert cycle.metrics["stat_degenerate_saddles"] >= 1
            assert cycle.metrics["stat_laplace_certs"] >= 1
            assert cycle.metrics["sum_saddles"] >= 1
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path.cwd(),
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_expansion_benchmark_values():
    import sympy as sp

    from benchmarks import workloads

    x = sp.Symbol("x", positive=True)
    h = sp.Symbol("h")
    for terms in (5, 8, 10, 20):
        exact = (sp.exp(h) * (1 + sp.log(1 + h))).series(h, 0, terms).removeO()
        assert (
            sp.expand(workloads.elementary_multiseries(terms) - exact.subs(h, 1 / x))
            == 0
        )

    nested = workloads.nested_logexp()
    expected = sp.exp(1 / x)
    for form in nested.forms:
        assert sp.simplify(form.reconstruct() - expected) == 0
        expected = form.terminal_remainder

    conversion = workloads.transseries_conversion()
    assert conversion.reconstruct() == 1 + 1 / x + sp.log(x) / x**2 + sp.exp(-x)
    for size in (4, 8, 12):
        left = sp.Add(*(sp.Rational(1, i + 1) / x**i for i in range(1, size + 1)))
        right = sp.Add(
            *(sp.Rational(1, i + 2) / x ** (2 * i - 1) for i in range(1, size + 1))
        )
        assert (
            sp.expand(
                workloads.transseries_product_workload(size).expression - left * right
            )
            == 0
        )

    for terms in (4, 6, 7, 8):
        inverse = workloads.reversion_workload(terms)
        y = inverse.inverse_variable
        prefix = inverse.truncate()
        defect = sp.Poly(prefix * (1 + prefix) ** 2 - y, y)
        assert all(defect.nth(power) == 0 for power in range(terms + 1))
    for terms in (3, 4, 5):
        assert set(workloads.implicit_workload(terms)) == {-sp.sqrt(x), sp.sqrt(x)}


def test_geometry_and_certificate_benchmark_values():
    import sympy as sp

    from benchmarks import workloads

    strata = workloads.parameter_strata_workload()
    a, b = strata.parameters
    assert strata.exhaustive
    assert {case.condition for case in strata.strata} == {
        sp.Eq(a + b, 0),
        sp.Ne(a + b, 0),
    }

    regimes = workloads.multivariate_weight_cones()
    for weights in ((1, 1), (2, 1), (3, 1)):
        expected = sp.Rational(min(weights[0], 2 * weights[1]), 2)
        matching = [regime for regime in regimes if regime.cone.contains(weights)]
        assert matching and all(
            regime.cone.dependent_weight.subs(
                dict(zip(regime.cone.weight_symbols, weights))
            )
            == expected
            for regime in matching
        )
    branches = workloads.nonlinear_ode_workload()
    for branch in branches:
        x = branch.local_parameter
        value = branch.series
        defect = x * sp.diff(value, x) - value + value**2
        assert sp.series(defect, x, 0, 3).removeO() == 0
    assert any(branch.series == 1 for branch in branches)
    green = workloads.green_certificate_workload()
    assert green.particular == sp.Rational(4, 3) * green.forcing
    assert green.replay_asymptotic() is True
    reciprocal = workloads.remainder_certificate_workload()
    assert reciprocal.conclusion.is_certified


def test_statistical_benchmark_values():
    import sympy as sp

    from benchmarks import workloads

    n, a = sp.symbols("n a", positive=True)
    leading = sp.exp(-(a**2) * n / 2) / (a * sp.sqrt(2 * sp.pi * n))
    assert (
        sp.simplify(
            workloads.probability_tail_workload()
            - leading * (1 - 1 / (a**2 * n) + 3 / (a**4 * n**2))
        )
        == 0
    )
    moment = workloads.saddle_expectation_workload()
    assert moment.expression == 1 + 1 / (2 * n) + 1 / (8 * n**2)
    quartic = workloads.degenerate_saddle_workload()
    assert quartic.expression == sp.gamma(sp.Rational(1, 4)) / (
        2 * n ** sp.Rational(1, 4)
    )
    assert quartic.certified
    assert (
        sp.simplify(workloads.discrete_saddle_workload() - sp.sqrt(2 * sp.pi * n)) == 0
    )
