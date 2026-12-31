# Statistical transforms, local limits, and asymptotic solving

The high-level statistical APIs reuse the probability, expectation, summation, Stirling-normalization, inversion, and transseries machinery instead of defining a separate symbolic algebra.

## Moments and transforms

- `moment` reduces through exact expectation when possible and otherwise uses the density/PMF engine. Central moments, variance, and covariance evaluate centered observables with guard terms before the final truncation, so cancellation of large raw moments does not erase smaller requested scales. Exact centered results are preserved without truncation.
- `factorial_moment` exposes falling-factorial moments, with exact Binomial and Poisson fast paths.
- `mgf`, `cgf`, `cumulant`, `characteristic_function`, and `pgf` build transform asymptotics.
- `entropy`, `cross_entropy`, and `kl_divergence` reuse the expectation/log-PMF machinery; exact distribution identities are preferred when available. Cross-entropy and KL divergence require the reference support to be contained in the target support. A disproved inclusion gives exact infinity; an undecided inclusion is retained as the set-theoretic obligation `support(reference) - support(target) = EmptySet`.

## Probabilities, rates, hazards, and modes

- `cdf` and `survival` specialize one-sided probability problems, with `F(x)=P(X <= x)` and `S(x)=P(X > x)` for both continuous and discrete distributions. Their complementary boundary identities are regression-tested on integer and noninteger thresholds.
- `log_probability` separates an exponentially small probability into its large-deviation rate and logarithmic prefactor instead of constructing a tiny floating expression.
- `rate_function` extracts an exponential rate from an existing probability asymptotic.
- `hazard` and `cumulative_hazard` distinguish two standard boundary conventions explicitly. Discrete point hazard uses `P(X >= k)` in its denominator, while cumulative hazard is exactly `-log S(k)` for the package survival convention `S(k)=P(X > k)`.
- `mode` and `map` expose the continuous saddle together with exact lattice candidates and the retained rounding correction.

## Quantiles and atoms

`quantile` uses the generalized inverse

```text
Q(p) = inf { x : F(x) >= p }.
```

At probability zero or one the API returns the lower or upper support endpoint. Finite atomic laws use cumulative masses and retain the first point that reaches the requested probability. For other lattice laws, the result is `UNKNOWN` if the generalized inverse cannot be established. Continuous inversion checks support membership and the CDF equation. Exact inversion also requires strict monotonicity. Inverting an approximate CDF yields at most a formal result without a separate bound in quantile coordinates.

## Certification replay

A result with status `CERTIFIED` is expected to have replayable theorem evidence. Laplace, Euler–Maclaurin, optimization, lattice-tail, and certified local-limit paths are covered by a common replay contract in the test suite. Exact results require no theorem replay. A fabricated `CERTIFIED` result without evidence fails the contract, preventing status strings from replacing proof objects.

## Certified Binomial lattice asymptotics

Positive factorial/Gamma PMFs are first normalized with `normalize_positive_pmf`, which carries the positive-real Stieltjes log-Gamma remainder. For Binomial masses the normalized log PMF exposes the entropy/rate phase directly. Interior lattice saddles use the resulting Gaussian saddle. One-sided large-deviation endpoints are handled discretely: exact adjacent-mass ratios are expanded about the moving boundary and summed as geometric-polynomial series. The leading lattice factor is therefore `1/(1-rho)`, not the continuous Watson endpoint factor. Bounded `floor`/`ceiling` offsets are retained.

`local_limit` distinguishes two local regimes. Locations `np+O(1)` use the ordinary `1/n` local Stirling expansion. Locations `np+s*sqrt(n)` use a separate `1/sqrt(n)` expansion and retain the Gaussian factor and half-power corrections. A top-level `floor` or `ceiling` is split into a smooth moving center plus a bounded lattice correction before expansion. Pointwise Stirling certification is propagated together with the analytic truncation remainder; uniform claims over growing windows are not inferred unless separately proved.

## Asymptotic relations

The relation API has two naming layers. `equivalent(f,g,...)` means `f/g -> 1`. `equal(f,g,...)` is the coarser Theta relation: each magnitude is eventually bounded by a constant multiple of the other. `less` is little-o, `less_equal` is big-O, `greater` is little-omega, and `greater_equal` is big-Omega. The aliases `little_o`, `big_o`, and `same_order` remain available.

At a finite univariate real point, two-sided real relations are certified only when both directed germs agree. At finite multivariate points, deterministic coordinate and seeded rays are a falsification mechanism: a failing ray certifies `False`, but agreement on finitely many rays is returned as undecided instead of as a proof.

## Algebraic systems

`solve` accepts parameter-dependent algebraic equations together with inequalities. For transcendental coefficient fields it first tries the MRV/Hardy polynomial backend: coefficient valuations determine the lower Newton polygon, characteristic equations determine leading balances, and recursive translated lifting supplies corrections. Identically zero roots are extracted with multiplicity. For real-domain problems, an asymptotic Sturm sequence can independently certify the number and multiplicities of eventual real roots.

When the MRV backend does not apply, exact algebraic branches remain a useful fallback. Domain constraints, requested dependent-variable limits, explicit assumptions, and eventual inequalities are tested on exact branches before truncation. The local implicit/Puiseux backend remains available for singular branches and prescribed dependent-variable limits.

### Directed limits and error domains

`cdf`, `survival`, `hazard`, and `cumulative_hazard` accept the same `direction` and `assumptions` options as `probability`. At a finite point, `direction="-"` approaches from below and `direction="+"` approaches from above. A finite error bound applies only at values accepted by its `at` method, including any restrictions on auxiliary parameters supplied through `substitutions`.

A discrete hazard at an atom uses the mass at that atom divided by the probability of reaching or exceeding that value. Cumulative hazard uses strict survival. A large-deviation rate accepts a positive custom `speed`. Certification requires the logarithmic error divided by that speed to tend to zero.

On a finite support, entropy and divergence sum over atom masses. A zero reference mass contributes zero, and positive reference mass at an atom with zero target mass gives infinite divergence. Continuous laws ignore support differences of Lebesgue measure zero, such as a single endpoint.
