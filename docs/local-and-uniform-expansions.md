# Budgeted evaluation and coefficient workflows

Use these operations when you need to extract a particular term, connect a generating function to a sequence, or keep an approximation valid as a parameter crosses a transition. The [executable example](../examples/coefficients_and_transitions.py) illustrates all four workflows.

## Budget and inspect one call

```python
import sympy as sp
from asymptotic import EvaluationBudget, analyze, limit, multiseries

x = sp.Symbol("x", real=True)
report = limit(sp.sin(x) / x, x, 0, budget=EvaluationBudget(max_steps=120))
assert report.status == "completed"
assert report.value.value == 1
assert report.stages[0].name == "limit"

series_report = analyze(multiseries, sp.exp(x), x, point=0, order=2)
assert series_report.value == 1 + x + x**2/2
```

Use `limit(..., diagnostics=True)` for a trace without a budget. Its value is the ordinary structured limit result, including proof evidence. `analyze` works with other public operations and preserves their own result conventions. For example, pass `return_result=True` to `analyze` when the inner operation uses that option. The outer execution status describes whether the operation completed or exhausted its budget. The inner mathematical status describes whether it proved a result.

`max_steps` counts instrumented stage entries and symbolic operations. It is independent of CPU speed and is local to the call. `timeout` is measured in elapsed seconds and checked at the same cooperative boundaries. A single backend operation can run past an elapsed deadline. If a budget is exhausted, the report has no mathematical value and records the stage and reason. Nested analysis contributes to the enclosing budget. Regular calls keep their existing return conventions.

## Finite parts and residues

```python
from asymptotic import finite_part, residue

assert finite_part(sp.exp(x)/x + sp.log(x), x) == 1
assert finite_part(sp.Abs(x)/x, x, direction="-") == -1
assert residue(sp.log(1 + x)/x**2, x) == 1
```

`finite_part` selects the term of degree zero in both the positive distance to a finite real point and the logarithm of that distance. The choice of side is part of the query. It uses the inclusive Laurent–log series engine and requires a complete order-zero expansion. `residue` uses the signed complex displacement and extracts the coefficient of its inverse power from a verified meromorphic quotient. Branch points, essential singularities and unresolved parameter fibers may yield an unknown result. Use `return_result=True` for the method and conditions.

## Generating-function coefficients

The input is an ordinary generating function analytic at the origin. Use `coefficient_asymptotic(F, z, n)` to expand its coefficient of `z**n` as `n` tends to infinity through positive integers.

```python
from asymptotic import coefficient_asymptotic

z = sp.Symbol("z")
n = sp.Symbol("n", positive=True, integer=True)
central = coefficient_asymptotic((1 - 4*z)**(-sp.S.Half), z, n, terms=2)
assert sp.simplify(central - 4**n * (1 - 1/(8*n))/sp.sqrt(sp.pi*n)) == 0

alternating = coefficient_asymptotic(1/(1-z**2), z, n)
assert alternating.subs(n, 11) == 0
```

Small exact rational functions use all verified poles and return an exact eventual formula. A polynomial part affects only finitely many coefficients. The algebraic-logarithmic route handles finite sums of polynomial amplitudes times powers of one normalized linear factor and its logarithm per summand. It uses the gamma-ratio expansion and derivatives with respect to the exponent. It also handles removable monomial factors at the origin and exact substitutions of the form `z**m`, with zero coefficients on the unused index classes. The full record gives the singularities, the eventual index range and the remainder scale. The method declines when it cannot account for the whole generating function. Floating-point input retains inexact coefficients and the algebraic-logarithmic route labels that result formal.

## Uniform saddle and endpoint expansions

The specialist module `asymptotic.uniform_transitions` provides three integral models. The transition box belongs to the approximation contract. The bounds below use exact chart constants and a large parameter at least one.

| Model | Scaling and support |
| --- | --- |
| `gaussian_endpoint_transition` | A Gaussian saddle crosses the lower or upper endpoint of a half-line. The scaled distance is proportional to `sqrt(n)*(center-endpoint)`. Polynomial amplitudes use exact Gaussian moments and retain the erfc transition. |
| `quartic_saddle_transition` | A full-line quartic well has a quadratic control of order `n**(-1/2)` and an optional linear control of order `n**(-3/4)`. Polynomial amplitudes and fixed nonnegative higher even phase powers give certified integral profiles and finite uniform error bounds. |
| `cubic_saddle_transition` | A full-line real cubic phase with an affine amplitude has an exact Airy and Airy-prime expression. Completing the cubic keeps the entire parameter dependence in the transition argument. |

```python
from asymptotic.uniform_transitions import gaussian_endpoint_transition

center = sp.Symbol("center", real=True)
transition = gaussian_endpoint_transition(
    1 + x**2, x, 0, parameter=n, center=center, terms=2,
)
assert transition.certified
assert transition.error_bound.at(64, substitutions={center: sp.Rational(1, 8)}).is_positive
```

`coalescing_saddle_asymptotic(..., transition_bound=1)` also uses the certified quartic theorem for its supported global polynomial phase. `airy_uniform_saddle_asymptotic(..., terms=2)` accepts the full cubic phase and affine amplitude model. The original local saddle workflows remain available for expressions outside these global theorem classes. Inexact model inputs produce inexact formal profiles. No uniform numerical bound is inferred from their rounded coefficients.
