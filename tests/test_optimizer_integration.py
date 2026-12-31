"""Exercise the optional optimizer's installed constraint contract."""

from unittest.mock import patch

import pytest
import sympy as sp
from semialg.errors import ExactComputationUnavailable

from asymptotic.angular_extrema import _certified_extremum


@pytest.mark.parametrize(
    "kind, degree, expected",
    [("max", 1, 1), ("min", 1, -1), ("max", 2, 1), ("min", 2, 0)],
)
def test_installed_optimizer(kind, degree, expected):
    pytest.importorskip("symbopt")
    x = sp.Symbol("x", real=True)
    backend = "semialgebraic_maximize" if kind == "max" else "semialgebraic_minimize"
    # Simulate an unavailable preferred route while retaining the actual
    # optional provider and its exact certification machinery.
    with patch("semialg." + backend, side_effect=ExactComputationUnavailable):
        result = _certified_extremum(
            x**degree, sp.And(x >= -1, x <= 1), (x,), kind=kind
        )
    assert result == (sp.Integer(expected), "symbopt")


def test_optimizer_rejects_disjunction():
    x = sp.Symbol("x", real=True)
    with patch("semialg.semialgebraic_maximize", side_effect=NotImplementedError):
        assert _certified_extremum(x, sp.Or(x < -1, x > 1), (x,), kind="max") is None


def test_semialg_portable_groebner_retry():
    from asymptotic._semialg_backend import call_semialg

    algroots = pytest.importorskip("algroots")
    if not hasattr(algroots, "GroebnerBackendUnavailable"):
        pytest.skip("this algroots release uses portable Gröbner construction")
    x = sp.Symbol("x")
    invocations = []

    def operation(*, groebner_backend="native"):
        invocations.append(groebner_backend)
        if groebner_backend == "native":
            raise algroots.GroebnerBackendUnavailable("native F4 unavailable")
        return algroots.groebner_basis([x**2 - 1], (x,), backend=groebner_backend).exprs

    assert call_semialg(operation) == [x**2 - 1]
    assert invocations == ["native", "sympy"]


def test_semialg_invariants_propagate():
    from semialg.errors import InternalInvariantError

    from asymptotic._semialg_backend import call_semialg

    def broken():
        raise InternalInvariantError("certificate mismatch")

    with pytest.raises(InternalInvariantError, match="certificate mismatch"):
        call_semialg(broken)
