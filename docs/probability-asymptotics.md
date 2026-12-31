# Probability and expectation asymptotics

`expectation()` and `probability()` use a four-stage
strategy instead of treating probability objects as opaque special functions.

## Expectation expressions and probability spaces

The first argument of `expectation(expr, ...)` is always the
expression being averaged. For example, `expectation(X**2 + 3*X,
parameter=n)` computes the expectation of the entire expression, not merely of
`X`. Exact SymPy expectation is attempted before a random symbol is resolved,
so exact expressions involving several random variables can succeed.

The current structural density/PMF, moving-domain, and saddle fallbacks are
one-dimensional. The optional second argument is therefore a `RandomSymbol`
used to disambiguate that fallback; it is not the expression being averaged.
For explicit symbolic assignments, `bindings={x: X, y: Y}` substitutes
ordinary symbols by SymPy `RandomSymbol` objects before expectation reduction.
The binding value may also be a raw SymPy `Distribution`; the package creates a
single-variable probability space for the bound symbol.
For a SymPy joint random variable or `JointDistribution`, a tuple key such as
`bindings={(x, y): Z}` binds the ordinary symbols to the indexed components
`Z[0]`, `Z[1]`. Exact joint reduction is then attempted; an unresolved joint
problem remains `UNKNOWN` because the custom asymptotic fallback is still
one-dimensional.
`condition=pred` forms a scalar conditional expectation on the original probability space. The numerator is the observable integrated or summed over the event, and the denominator is the event probability. A zero or unresolved conditioning probability yields `UNKNOWN`.

`probability(event, ...)` follows the same convention. The first
argument is always the event predicate. `bindings=` maps ordinary symbols to
SymPy random variables and `condition=` requests conditional probability:

```python
x, y = sp.symbols("x y")
X = Normal("X", 0, 1 / sp.sqrt(n))
Y = Normal("Y", 0, 2 / sp.sqrt(n))

joint = probability(x + y > 0, parameter=n, bindings={x: X, y: Y}, return_result=True)

conditional = probability(
    x > 1, parameter=n, bindings={x: X}, condition=x > 0, return_result=True
)
```

Scalar affine events are reduced on the original distribution's support.
This includes moving one-sided bounds, intervals, atoms, and Boolean combinations of these events.
A negative affine slope reverses the comparison. If its sign cannot be established, the result can be `UNKNOWN`.
Conditional probability uses the joint event divided by the conditioning probability once that probability is proved positive.
Fixed affine comparisons of independent Gaussian variables can use SymPy's joint reduction.

For a rate-2 exponential observation, an interval with both endpoints moving toward zero retains its exact probability.

```python
import sympy as sp
from sympy.stats import Exponential
from asymptotic import probability

n = sp.Symbol("n", positive=True)
X = Exponential("X", 2)
window = probability((X > 1 / n) & (X < 2 / n), parameter=n, method="exact")
assert window == sp.exp(-2 / n) - sp.exp(-4 / n)
```

Unresolved endpoint ordering is represented by a guard that assigns zero to an empty interval or integer range.
For count laws an open endpoint excludes any atom at that boundary.

## Strategy pipeline

1. **Exact reduction.** Try SymPy's exact expectation machinery or a support-aware exact probability reduction.
   If the result can be represented by the package's finite asymptotic algebra,
   retain the exact expression and expose its expansion through `.truncate()`.
   In `auto` mode, an exact special-function result that still hides the
   asymptotic scale falls through to the next stage.
2. **Density or PMF reduction.** Replace a continuous expectation/probability by
   its defining integral, or a discrete problem by its defining sum. Exact
   integral/sum evaluation is accepted when available. An unresolved discrete
   sum is returned with status `UNKNOWN`; the package does not pretend that an
   unevaluated sum is an asymptotic result.
3. **Moving-domain normalization.** For a continuous interval whose endpoint
   grows with the asymptotic parameter, discover an exact leading
   multiplicative scale and substitute `x = scale*y` when this makes all finite
   endpoints parameter-free.
4. **Laplace/saddle expansion.** Recognize `A(x,p) exp(-p phi(x))` at
   `p -> +oo`. The engine handles nondegenerate saddles, even-order degenerate
   saddles, monotone endpoints, stationary degenerate endpoints, multiple
   co-dominant minima, and a quartic coalescing-saddle transition normal form.

For real polynomial phases, `laplace_asymptotic_integral()` can certify a
narrow global theorem class. The certificate enumerates stationary points,
checks the dominant minima and their local orders, proves polynomially coercive
infinite tails, and attaches an explicit asymptotic remainder. Such results are
`CERTIFIED`. Analytic cases outside that theorem class remain `FORMAL`, and
unsupported reductions remain `UNKNOWN`.

## Directed limits and error bounds

At a finite point, specify `direction="+"` or `direction="-"` to select the approach. The right-hand approach is the default for existing calls. A finite limit requires a non-lattice parameter. For a real finite limit, the dispatcher expands in a positive reciprocal coordinate and reports results in the original parameter. The result records its `point`, `direction`, and any validity `conditions`.

`result.expression` and `result.remainder` describe the same approximation. Use `result.truncation(k)` when taking a shorter prefix. It returns the prefix, its own remainder, and any finite-input bound after adding the discarded terms. `truncate(k)` returns the expression alone. A big-O scale is an eventual bound. When a proof provides a constant and cutoff, `result.error_bound.at(value)` evaluates the absolute error envelope at a point that satisfies the recorded conditions. The envelope covers mathematical truncation error. Roundoff from evaluating its expression numerically requires separate control.

## Conditional tails and expectations

Conditional queries first establish positive conditioning mass on the declared approach. Exact reductions remain available. Where the two reductions support asymptotic analysis, the quotient cancels their common scales and bounds the propagated error using an eventual lower bound for the denominator.

```python
import sympy as sp
from sympy.stats import Normal
from asymptotic import probability

n = sp.Symbol("n", positive=True)
z = Normal("Z", 0, 1)
tail = probability(
    z > sp.sqrt(n) + 1 / sp.sqrt(n),
    condition=z > sp.sqrt(n),
    parameter=n,
    terms=2,
    return_result=True,
)
assert tail.certified
assert sp.limit(tail.expression, n, sp.oo) == sp.exp(-1)
```

`log_probability` proves positivity and propagates the relative probability error through the logarithm before truncating. Its status and remainder apply to the returned logarithm. Similarly, `laplace_ratio_asymptotic` certifies division only when its denominator stays away from zero relative to its error scale.

## Shrinking intervals and moving count windows

A shrinking Gaussian or exponential window can be mapped to a fixed unit interval. The same method handles polynomial densities and densities of the form polynomial times an exponential of a polynomial when the phase variation is proved to vanish uniformly. The engine integrates the Taylor polynomial and bounds its error uniformly over that interval. `method="series"` requests this route. Bounded shrinking Gaussian probability windows can select it automatically. Conditional expectations can use the same route for polynomial observables.

```python
import sympy as sp
from sympy.stats import Normal, Poisson
from asymptotic import probability

n = sp.Symbol("n", positive=True, integer=True)
z = Normal("Z", 0, 1)
window = probability(
    (z > 1 / sp.sqrt(n)) & (z < 2 / sp.sqrt(n)),
    parameter=n, terms=2, return_result=True,
)
assert window.certified
assert sp.simplify(window.expression - (1 - 7 / (6*n)) / sp.sqrt(2*sp.pi*n)) == 0
assert sp.simplify(window.error_bound.at(1) - 31 / (40*sp.sqrt(2*sp.pi))) == 0

k = Poisson("K", n)
counts = probability(
    (k > n - sp.S.Half) & (k <= n + 1),
    parameter=n, method="series", terms=2, return_result=True,
)
assert counts.certified
assert counts.error_bound.at(20) > 0
```

The count-window route uses a bounded number of integer offsets around an integer Poisson mean and retains the exact lattice endpoints. A strict lower endpoint becomes its floor plus one, and a strict upper endpoint becomes its ceiling minus one. The error envelope sums explicit log-factorial bounds over the selected counts. Other count laws continue through the existing PMF routes.

## Moving Gaussian tail

```python
import sympy as sp
from sympy.stats import Normal
from asymptotic import probability

n, a = sp.symbols("n a", positive=True)
X = Normal("X", 0, sp.sqrt(n))

result = probability(X > a * n, X, parameter=n, terms=3, return_result=True)
print(result.method)
print(result.truncate())
```

The moving boundary is normalized by `x = n*y`. The density becomes a
Laplace integral with phase `phi(y)=y**2/2` on `(a, oo)`, producing

```text
exp(-a**2*n/2)/(a*sqrt(2*pi*n))
    * (1 - 1/(a**2*n) + 3/(a**4*n**2))
```

for positive `a`.

## Interior saddle expectation

```python
Y = Normal("Y", 0, 1 / sp.sqrt(n))
result = expectation(sp.exp(Y), Y, parameter=n, terms=3, method="laplace", return_result=True)
print(result.truncate())
```

The density is proportional to `exp(-n*x**2/2)`, with a nondegenerate interior
minimum of the phase at zero. Local Gaussian moment integration gives

```text
1 + 1/(2*n) + 1/(8*n**2)
```

which agrees with the expansion of the exact moment-generating function.

## Generic Laplace integral

The lower-level API can be used independently of probability distributions:

```python
from asymptotic.probability import laplace_asymptotic_integral

x = sp.symbols("x", real=True)
result = laplace_asymptotic_integral(
    sp.exp(-n * x**2 / 2),
    x,
    (-sp.oo, sp.oo),
    parameter=n,
    terms=3,
)
```

It returns `sqrt(2*pi/n)` through the interior-saddle route.

## Degenerate and coalescing saddles

An even-order strict minimum of order `m` is expanded with the local scale
`p**(-1/m)` and generalized Gamma moments. For example,

```python
result = laplace_asymptotic_integral(sp.exp(-n * x**4), x, (-sp.oo, sp.oo), parameter=n)
```

returns

```text
gamma(1/4)/(2*n**(1/4))
```

through the order-4 degenerate-saddle route.

`coalescing_saddle_asymptotic()` implements the symmetric quartic transition
normal form. For

```text
exp(-n*(x**4/4 + mu*x**2/2))
```

it uses `x=n**(-1/4)u` and the uniform transition parameter
`tau = mu*sqrt(n)`, retaining the canonical quartic profile integral. The
local transition result is `FORMAL`. Supply `transition_bound` to use the global polynomial quartic theorem when its hypotheses hold. The [coefficient and transition guide](local-and-uniform-expansions.md#uniform-saddle-and-endpoint-expansions) describes the explicit bound and the two-control specialist model.

### Airy uniform saddle workflow

`airy_uniform_saddle_asymptotic()` handles the complementary cubic turning-point
regime in which two simple oscillatory stationary points coalesce.  At a
coalescence `(x0, mu0)` the supported local hypotheses are

$$
\phi_x=\phi_{xx}=0,\qquad \phi_{xxx}\ne0,\qquad \phi_{x\mu}\ne0.
$$

After local cubic normalization, the transition variable is of size
`parameter**(2/3) * (mu-mu0)` and the integral has the characteristic
`parameter**(-1/3)` Airy scale.  The canonical example is exact at leading
order:

```python
import sympy as sp
from asymptotic.probability import airy_uniform_saddle_asymptotic

n = sp.symbols("n", positive=True)
mu = sp.symbols("mu", real=True)
x = sp.symbols("x", real=True)
result = airy_uniform_saddle_asymptotic(
    sp.exp(sp.I * n * (x**3 / 3 + mu * x)),
    x,
    (-sp.oo, sp.oo),
    parameter=n,
    control_parameter=mu,
)
assert (
    sp.simplify(
        result.expression
        - 2 * sp.pi * n ** (-sp.Rational(1, 3)) * sp.airyai(mu * n ** sp.Rational(2, 3))
    )
    == 0
)
```

The returned status is **FORMAL**.  The routine proves the supported local cubic
normal form, but it does not certify the global contour deformation, absence
of competing remote saddles, or Stokes-sector dominance needed for a global
uniform remainder theorem. `terms=1` is the supported transport order. Higher
Airy/Airy-prime correction coefficients are outside this API contract.

## Discrete probability

Discrete PMF reductions delegate unresolved integer sums to
`sum()`. Users can request `method="series"`,
`method="summation-by-parts"`, `method="zeilberger"`, `method="poisson"`, `method="oscillatory"`, `method="euler-maclaurin"`, `method="mellin"`,
`method="riemann"`, or
`method="saddle"` explicitly. Exact finite/point PMF sums are still preferred.
See [Asymptotic sums](asymptotic-sums.md).

## Current scope

Structural probability and expectation expansion currently uses one scalar SymPy random variable. Scalar affine events can include intervals, singletons, and Boolean combinations. Exact joint reductions are available for supported models. Global Laplace certification requires proof of the phase geometry and control of the amplitude. The general complex steepest-descent problem and arbitrary PMF normalizations can remain formal or unresolved.

## Multivariate Laplace and normalized local measures

For a real vector ``x = (x1, ..., xd)``, the generic multivariate interface
expands integrals of the form

```text
Integral(a(x, n) * exp(-n * phi(x)), x in D).
```

`multivariate_laplace_integral` exactly enumerates polynomial stationary points
inside a bounded symbolic-complexity class, or accepts exact points supplied by
the caller.  Interior points require a provably positive-definite Hessian.
Equal co-dominant minima are summed instead of selecting one branch.
Higher coefficients are generated by Taylor expansion in ``n**(-1/2)`` and
multivariate Gaussian moment contraction, so third/fourth and higher derivative
terms do not require hard-coded tensor formulas.

`laplace_ratio_asymptotic` expands two integrals with one common phase and is the
preferred primitive for normalized expectations and moments.
`log_laplace_asymptotic` returns the corresponding log-domain expansion, avoiding
the need for downstream code to manipulate exponentially small or large raw
integrals.  `local_gaussian_form` introduces

```text
x = x_hat + z / sqrt(n)
```

and returns the normalized local density together with the Hessian and
``H**(-1) / n`` covariance scale.

Product-domain constraints have an explicit boundary route.  At an active lower
or upper bound the normal coordinate uses ``n**(-1)`` scaling while unconstrained
tangent coordinates retain Gaussian ``n**(-1/2)`` scaling.  This route requires
axis-aligned intervals, nonzero inward phase gradient on active coordinates, and
a positive-definite tangent Hessian.  Curved constraints and degenerate active
gradients are not converted into an interior Gaussian approximation.

Certification distinguishes local geometry from global dominance.  Exact
stationarity and Hessian conditions may be replayed even when a result is only
formal.  Global certification is provided for strictly convex quadratic phases
and separable coercive polynomial phases on product intervals; other phases keep
formal status unless stronger global evidence is available.
