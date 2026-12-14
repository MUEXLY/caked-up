# IB kappa hyperpriors: units, transformations, and elicitation

This note describes what happens to configured kappa GP hyperpriors from JSON
parsing through initialization and sampling. The key normalization fact is
that the application-domain inputs are min–max scaled to $[0,1]$ before the
kappa GP kernel is evaluated. A configured ρ is therefore in normalized
domain units; IB does not automatically convert a physical correlation length
to normalized units.

## 1. Configuration and parsing

IB reads priors from
`hyperprior_settings.kappa_fields.kappaK` in the configuration. Each parameter
field may specify:

```json
"kappa1": {
  "rho": {"log_mu": -1.6, "log_sigma": 0.35},
  "sigma": {"log_mu": -2.3, "log_sigma": 0.5},
  "step_size": 0.15,
  "hyperparameter_step_sizes": {
    "log_rho": 0.1,
    "log_sigma": 0.1
  }
}
```

`build_kappa_hyperpriors()` in `frameworks/integrated_delta/functs.py`
resolves these values. Missing entries use the historical defaults:

| Setting | Default | Role |
| --- | ---: | --- |
| `rho.log_mu`, `rho.log_sigma` | $(-1,1)$ | Prior for the log GP length scale. |
| `sigma.log_mu`, `sigma.log_sigma` | $(-1,1)$ | Prior for the log GP standard-deviation amplitude. |
| `step_size` | $0.15$ | Scale of the kappa-field random-walk proposal. |
| `hyperparameter_step_sizes.log_rho` | $0.1$ | Standard deviation of the random walk in $\log\rho$. |
| `hyperparameter_step_sizes.log_sigma` | $0.1$ | Standard deviation of the random walk in $\log v$, where $v=\sigma^2$. Despite its config name, this controls the variance parameter proposal. |

There must be one prior entry per calibrated parameter. A dictionary keyed by
`kappa1`, `kappa2`, … or a list in parameter order is accepted. If
`hyperprior_settings.kappa_fields` is absent, the calibration code falls back
to `validation_options.kappa_hyperpriors`; if both are absent, the defaults
above are used. The builder requires positive `log_sigma` values and positive
proposal scales.

In the prior fields, `log_mu` and `log_sigma` are the mean and standard
deviation of the **logarithm** of the positive hyperparameter:

\[
\log\rho_k\sim\mathcal N(\mu_{\rho,k},\omega_{\rho,k}^2),\qquad
\log\sigma_k\sim\mathcal N(\mu_{\sigma,k},\omega_{\sigma,k}^2).
\]

Thus `exp(log_mu)` is the lognormal median, not its arithmetic mean. For a
lognormal variable $X$ with log parameters $(\mu,\omega)$:

\[
\operatorname{median}(X)=e^\mu,\quad
\mathbb E[X]=e^{\mu+\omega^2/2},\quad
\operatorname{mode}(X)=e^{\mu-\omega^2},\quad
Q_{0.025},Q_{0.975}=e^{\mu\mp1.96\omega}.
\]

The helpers `hyperprior_mean()` and `hyperprior_square_mean()` implement
\(\mathbb E[X]\) and \(\mathbb E[X^2]\), respectively.

## 2. What units does ρ use?

In `main.py`, every simulator `x_` input is normalized with its simulator
minimum and maximum. Observation-domain values use the same transformation.
For coordinate $j$:

\[
x_{ij}^{\mathrm{norm}}=
\frac{x_{ij}^{\mathrm{phys}}-x_{j,\min}^{\mathrm{sim}}}
     {x_{j,\max}^{\mathrm{sim}}-x_{j,\min}^{\mathrm{sim}}}.
\]

The RBF covariance used by `rbf_kernel()` is

\[
K_k(x_i,x_j)=v_k\exp\!\left(
-\frac{\lVert x_i^{\mathrm{norm}}-x_j^{\mathrm{norm}}\rVert^2}
        {2\rho_k^2}\right),\qquad v_k=\sigma_k^2.
\]

The same scalar ρ is used in every normalized domain dimension (an isotropic
kernel). There is no later multiplication or division of ρ by the physical
domain range. If the physical range of coordinate $j$ is $R_j$, then a
normalized length scale ρ corresponds to physical length $\rho R_j$ along
that coordinate. Consequently, a single isotropic normalized ρ corresponds
to different physical lengths when the coordinates have different ranges.
Independent physical length scales require an anisotropic kernel; the current
IB kernel does not provide one.

The RBF correlation falls to $e^{-1/2}\approx0.607$ at separation ρ and
to $0.5$ at separation
\(\rho\sqrt{2\log 2}\approx1.177\rho\), in normalized Euclidean distance.
For a one-dimensional domain, ρ is a fraction of the simulator's full input
range. For example, ρ=0.2 means that points 20% of the simulator-domain
width apart have prior correlation about 0.607.

The kappa amplitude is also normalized. Theta inputs are min–max scaled, and
the latent kappa fields are represented in this normalized parameter scale.
Thus σ is a prior pointwise standard deviation as a fraction of the
simulator parameter range. The plotted physical kappa is recovered by
multiplying the normalized field by that range. Orthogonalization can further
change the marginal variance of the reported projected field.

## 3. Standard GP and non-split orthogonalization methods

For the standard GP sampler, including basis projection and weighted
sensitivity projection when no λ split is selected, each kappa parameter
gets its own ρ and σ hyperparameters. The latent GP prior for a field is
\(\kappa_k\mid\rho_k,\sigma_k\sim
\mathcal N(0,\sigma_k^2 K_{\rho_k})\), with a small numerical jitter added to
the covariance matrix.

The initial kernel settings use arithmetic prior expectations:

\[
\rho_{k,0}=\mathbb E[\rho_k]
=e^{\mu_{\rho,k}+\omega_{\rho,k}^2/2},\qquad
v_{k,0}=\mathbb E[\sigma_k^2]
=e^{2\mu_{\sigma,k}+2\omega_{\sigma,k}^2}.
\]

For independent chains configured to initialize fields from their prior,
these same initial settings define the covariance used for the initial field
draw. The hyperparameters themselves start at these expectation-based values;
they are not first drawn from their configured lognormal distributions.
Single-chain initialization normally starts fields at zero unless the
multichain prior-initialization option is active.

During MCMC, each field's ρ and variance $v=\sigma^2$ are updated by
random walks in log coordinates. The ρ hyperprior is
\(\log\rho\sim\mathcal N(\mu_\rho,\omega_\rho^2)\). The amplitude prior is
prescribed on σ, so the implied prior used for the variance is

\[
\log v=2\log\sigma\sim
\mathcal N(2\mu_\sigma,4\omega_\sigma^2).
\]

`_prior_for_kappa()` constructs those log-coordinate priors, and
`mh_update_delta_hyperparams()` evaluates the GP density and configured
hyperprior at proposed ρ and $v$. In weighted projection mode, the update
also accounts for the likelihood change caused by the hyperparameter-dependent
projection. The configured values are not rescaled by the number or spacing
of observation points.

## 4. Sensitivity-split method with fixed λ

When `weighted_sensitivity_projection` is enabled and a fixed `lambda` is
provided, IB uses the sensitivity-split sampler. It does not separately sample
the configured ρₖ and σₖ pairs. Initially, it summarizes the per-field prior
arithmetic means using geometric averages:

\[
\ell_0=\exp\!\left(\frac1d\sum_k\log\mathbb E[\rho_k]\right),\qquad
s_0=\exp\!\left(\frac1d\sum_k\log\mathbb E[\sigma_k]\right),\qquad
\tau_0=s_0/\sqrt\lambda.
\]

The shared $\ell$ and $s$ are then sampled. Their log-prior means are the
averages of the configured log means; their log-prior standard deviations are
the root-mean-square configured log standard deviations. The unseen-field
scale remains tied to the seen scale by \(\tau=s/\sqrt\lambda\). See
[`method.md`](method.md#sensitivity-split-weighted-prior-ib) for the joint
covariance and projection equations. In this branch, the original per-field
hyperpriors are inputs used to construct the shared priors, not separately
sampled field-specific hyperparameters.

## 5. How to prescribe useful priors

### Choose ρ in normalized units

Start from a plausible physical correlation distance $L_j$ for each
application coordinate and divide it by that coordinate's simulator range:

\[
\rho_j^{\mathrm{norm}}=\frac{L_j}{R_j}.
\]

If the ratios are similar, use their common scale as the scalar ρ. If the
ratios differ substantially, an isotropic kernel is imposing a physical
assumption you may not intend; consider changing the kernel to use one length
scale per coordinate. Do not enter a physical length directly unless the
physical domain range happens to be one.

Set `rho.log_mu` from the desired median: `log_mu = log(rho_median)`. Specify
the prior's 95% interval with `log_sigma = (log(rho_upper) -
log(rho_lower)) / 3.92`. For example, a normalized median 0.2 and approximate
95% interval [0.1, 0.4] gives:

```json
"rho": {"log_mu": -1.6094, "log_sigma": 0.3536}
```

This corresponds to a fairly smooth field at distances much smaller than
0.2 of the normalized domain and substantial decorrelation over distances
larger than that. Check the prior against the observation spacing as well as
the full domain: if ρ is far below typical point spacing, data may provide
little information about short-scale variation; if it is far above the domain
width, the field will be nearly constant over the observed domain.

### Choose σ from plausible correction magnitudes

Think of σ as a prior pointwise standard deviation of kappa in normalized
parameter units. If a typical correction should be about 10% of the simulator
parameter range, a prior median near 0.1 is a natural starting point for
`sigma.log_mu = log(0.1)`. Set `sigma.log_sigma` to express uncertainty around
that scale. Because initialization uses \(\mathbb E[\sigma^2]\), a broad
lognormal can imply an initial GP variance much larger than the square of its
median; for example, σ prior log SD 1 multiplies
\(\mathbb E[\sigma^2]\) relative to median-squared by $e^2\approx7.39$.

### Keep prior uncertainty and proposal tuning separate

`rho.log_sigma` and `sigma.log_sigma` control prior uncertainty. The
`hyperparameter_step_sizes` control MCMC exploration and do not change the
prior. `step_size` controls field proposals, not the GP prior. First choose
plausible prior quantiles; then inspect `mcmc_diagnostics.png` to see whether
the hyperparameter chains explore those ranges. Use
`kappa_hyperprior_sensitivity` when you want a controlled assessment of how
reasonable changes in the prior affect posterior fields or predictions.

## 6. Useful checks

1. Compute the expected ρ in normalized input units and compare it with both
   simulator range and typical observation spacing.
2. Convert the intended physical kappa amplitude to a fraction of each
   parameter's simulator range before setting the σ prior.
3. Plot the implied lognormal median and 95% interval; `log_mu` is not the
   arithmetic mean.
4. Inspect initial values and posterior traces in `mcmc_diagnostics.png`.
5. Compare prior sensitivities in the posterior kappa fields and predictive
   fit, especially when posterior traces remain near their starting values or
   have not mixed across much of the configured range.

## Implementation pointers

- Input and theta normalization, prior resolution, and initial hyperparameters:
  [`main.py`](../../frameworks/integrated_delta/main.py).
- Prior defaults, lognormal moment helpers, hyperprior conversion, GP kernel,
  and MH updates: [`functs.py`](../../frameworks/integrated_delta/functs.py).
- Sensitivity-split shared prior construction and updates:
  [`sensitivity_split.py`](../../frameworks/integrated_delta/sensitivity_split.py).
- Hyperparameter traces and prior interval plots:
  [`plottingFuncts.py`](../../frameworks/integrated_delta/plottingFuncts.py).
