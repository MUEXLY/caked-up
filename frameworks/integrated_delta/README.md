# Integrated Delta Calibration (IB)

For a catalog of IB plots and result tables, see
[`docs/ib/outputs.md`](../../docs/ib/outputs.md).
For kappa ρ/σ hyperprior units and prescription guidance, see
[`docs/ib/hyperpriors.md`](../../docs/ib/hyperpriors.md).

This directory contains the local predecessor framework copied into the
CAKED-UP repository so both methods can be selected and run from the same
application. Its Python sources, config template, plotting utilities, and
validation helper originated in the local `integratedDelta_calibration`
repository.

The only execution-interface change is in `main.py`: it accepts an optional
config path argument, defaulting to `config.json`, so the GUI can pass a
run-specific config without overwriting this framework's template. Data paths
and output paths are supplied by the GUI's run config. The source project's
datasets and historical result folders are not copied here.

## Physical constraints

`calibration_settings.physical_constraints` defines monotonic prediction rules.
The GUI has a dedicated constraints page. A config row can look like:

```json
"physical_constraints": {
  "enabled": true,
  "mode": "soft",
  "strength": 1.0,
  "relationships": [
    {
      "predictor_type": "appdomain",
      "predictor": "x",
      "response_type": "observable",
      "response": "response",
      "direction": "decreasing"
    }
  ]
}
```

`predictor_type` is `appdomain` or `inputparam`; `response_type` can also be
`appdomain`, `inputparam`, or `observable`. Hard mode rejects violating
candidate states. Soft mode adds a quadratic log-posterior penalty, with larger
positive `strength` applying a stronger penalty. Observable responses use
emulator derivatives; predictor-to-predictor rules use values across adjacent
observation locations ordered by the selected predictor. The same settings
apply in IBFU, including its GP, lasso, fused-lasso, spike-slab, and horseshoe
kappa priors.

## Kappa orthogonalization

Standalone IB has no additive response-discrepancy field: its sampled kappa
fields are parameter corrections, and the simulator response is evaluated at
$\theta^*(x)=\theta^0+\kappa(x)$. Only the `kappa` block under
`calibration_settings.orthogonalization_settings` applies to IB. IBFU also
supports a separate additive `delta_eta` component.
IB observations are normalized using the simulator's domain bounds and output
mean and standard deviation so the likelihood compares data and emulator
predictions in the same coordinates.

Residual-noise prior values are specified in physical response units by
default. If $y_{norm}=(y_{phys}-\mu_y)/s_y$, then
$\sigma^2_{norm}=\sigma^2_{phys}/s_y^2$. The inverse-gamma shape `a` is
unchanged, while its scale `b` and the initial noise variance are divided by
$s_y^2$. Set `calibration_settings.sigma2_prior_units` to `normalized` only when
the configured prior values are already on the standardized response scale.
The prior scale is configured by `sigma2_prior_vals` and the initial noise
standard deviation by `sigma2_prior_val`.

```json
"orthogonalization_settings": {
  "kappa": {
    "method": "basis_projection",
    "settings": {
      "enabled": true,
      "theta_epsilon": 1e-4,
      "pinv_rcond": 1e-10
    }
  }
}
```

Set `kappa.method` to `weighted_sensitivity_projection` and
`kappa.settings.enabled` to true to apply the covariance-weighted projection
against other theta sensitivities. Its sensitivity basis is fixed at the
initial theta. The sampler saves before/after overlap norms in
`kappa_orthogonality_diagnostics.png`. Each run saves the off-diagonal
confounding traces \(B_{jk} = (\operatorname{pinv}(G)D_k\kappa_k)_j\) in
`kappa_confounding_trace.csv` and, by default, `kappa_confounding_trace.png`. Set
`output_settings.figure_options.kappa_confounding_trace` to `false` to disable
the plot; the CSV trace is still written.

### Sensitivity-split weighted prior (IB)

For two-parameter IB runs, adding a fixed `lambda` to the weighted projection
settings selects the sensitivity-split prior. The sensitivity basis and joint
covariance are fixed at the initial calibration theta. Parameter corrections
are nondimensionalized by the simulator parameter ranges (the internal
min-max-normalized scale is one); the shared GP length scale and seen-field
amplitude are geometric averages of the configured kappa rho and sigma prior
means, respectively. The constant-shift prior standard deviation is \(s_c=s\),
and the unseen-field scale is \(\tau=s/\sqrt{\lambda}\). Without `lambda`, IB
retains the existing weighted-projection sampler.

```json
"orthogonalization_settings": {
  "kappa": {
    "method": "weighted_sensitivity_projection",
    "settings": {
      "enabled": true,
      "lambda": 10,
      "proposal_step_size": 0.15,
      "theta_epsilon": 1e-4,
      "pinv_rcond": 1e-10
    }
  }
}
```

The sampler uses pCN updates for the constant, sensitivity-aligned seen field,
and sensitivity-orthogonal unseen field. It applies the existing kappa-theta
constraint using the joint covariance and reports only projected
\(\kappa_\perp\). `results/sensitivity_split_posterior_summary.csv` contains
the posterior \( \hat n(x)=q(x)^T(\kappa_\perp(x)-c) \) summary, while
`sensitivity_split_summary.json` records \(\lambda\), \(s\), \(\tau\), and the
maximum off-diagonal \(B_{jk}\). The existing `kappa_confounding_trace.csv`
contains the full \(B_{jk}\) traces.

The split sampler starts its whitened (c,m,n) coordinates randomly by default.
Set `calibration_settings.sensitivity_split_settings.initial_state` to `zero`
to initialize all three at zero; use `random` to retain independent standard
normal starts. During burn-in, the ordinary kappa sampler adapts from the
acceptance rate in only the most recent `adapt_interval` iterations, with a
diminishing gain `step_size_adaptation_gain / sqrt(batch_number)`. The split
sampler also uses recent-interval acceptance and has its own configurable
`sensitivity_split_settings.adaptation_gain`.

To compare fixed values \(\lambda=1,10,100\) using an IB config:

```bash
python tests/sensitivity_split_sampler/run_ib_sensitivity_split_lambda.py \
  --lambdas none 1 10 100 --n-mcmc 12000 --burn-in 2000
```

The runner writes isolated per-\(\lambda\) configs/results and compares
posterior responses across all runs. The `none` entry removes `lambda` from
the weighted orthogonalization settings, so it runs the existing weighted
projection sampler without the sensitivity-split prior; the unseen-component
plot includes only numeric \(\lambda\) runs. Both experiment runners
accept `--n-mcmc`, `--burn-in`, and paired `--rho-log-mu`,
`--rho-log-sigma`, `--sigma-log-mu`, and `--sigma-log-sigma` values to override
the first two kappa priors in `hyperprior_settings.kappa_fields` order. For
example, `--rho-log-mu -1.0 -0.5` sets the two rho prior log-means. The split
sampler prints log-target, noise variance, maximum absolute kappa, constant
shift, recent block acceptance rates, and proposal step sizes every 50
iterations by default; set `--progress-interval` to change the cadence.
Use `--baseline-config`, `--output-dir`, `--lambdas`, or `--prepare-only` to
customize the experiment.

## MCMC diagnostics

Before calibration, IB also writes `emulator_prior_predictive.png` and
`emulator_prior_predictive.csv`. They show the emulator mean and ±2 predictive
standard deviations at the fixed reference \(\theta^0\), overlaid with the
simulator design runs and observations in physical units. For multivariate
application domains, separate emulator curves are drawn at each observed level
of the additional domain coordinates. This isolates emulator uncertainty at
the reference parameter from the later calibration posterior. Disable it with
`output_settings.figure_options.emulator_prior_predictive: false`; customize
the image name with `emulator_prior_predictive_filename`.

IB writes `mcmc_diagnostics.png` by default, combining kappa-field hyperparameter
traces with their configured hyperprior ranges, rolling field-acceptance rates,
and adaptive proposal step sizes. The burn-in interval is shaded and its end is
marked on each panel. Set `output_settings.figure_options.mcmc_diagnostics` to
`false` to disable the combined figure, or configure
`mcmc_diagnostics_filename` to change its filename.
IB also writes `noise_update_diagnostic.png` by default. Its upper panel
compares the residual-noise SD with the observation residual RMS and emulator
predictive SD (evaluated on a thinned set of posterior draws); the lower panel
shows the RMS of each kappa field. Read these together to see whether noise
scale rises while kappa fields remain small or contract. Set
`output_settings.figure_options.noise_update_diagnostic` to `false` to disable
it, or set `noise_update_diagnostic_filename` to change the image name.
Calibration also prints a concise state/acceptance diagnostic every 50
iterations. Configure `calibration_settings.orthogonalization_settings.kappa.settings.progress_interval`
to change the interval for both the legacy and sensitivity-split samplers.

## Independent MCMC chains

`calibration_settings.multi_chain_settings` enables three independent chains
by default. Each chain starts from a separate draw using the configured kappa
prior covariance and receives its own random seed while sharing the same
emulator fit. Set `n_chains` to change the number of chains, or set `enabled`
to `false` to retain a single-chain run. Results are saved in separate
`results/chains/chain_NN/results/` directories. The parent figures directory contains
overlaid kappa-field, kappa-trace, posterior-predictive, and
kappa-confounding-trace plots for comparing the chains.

For IB runs with exactly two application-domain coordinates, multichain output
also includes one 3D surface figure per kappa field and one for the posterior
predictive response. Each figure shows the pooled surface, chain overlays, and
the configured number of translucent coordinate cut planes (default three
per dimension), labeled \(x_1\), \(x_2\), … and \(z_1\), \(z_2\), …, with
matching cross-sections below. Individual-chain figures are also generated by
default under `figures/chains/chain_NN/`. Configure these with
`output_settings.multivariate_surface_settings`; `enabled`,
`individual_chain_plots`, `show_true_kappa`, and `show_true_response` default
to true,
`grid_points_per_dimension` to 40, and `cutout_planes_per_dimension` to 3.
Known kappa surfaces are drawn only when cross-validation is enabled and its
`known_theta_form` describes the benchmark truth. Configured LaTeX math labels
are rendered with Matplotlib mathtext.
Chain-specific surface summaries and observed/simulation coordinates are saved
as `multivariate_surface_posterior_summary.csv` and
`multivariate_surface_observations.csv` in each chain's results directory.
Kappa surfaces are now evaluated from the sampled GP representation at the
surface-grid coordinates, including the configured parameter basis or
sensitivity-split construction. They no longer use linear interpolation with
nearest-neighbor fill, which could produce edge plateaus. The posterior
predictive surface uses the evaluated kappa means and includes a first-order
contribution from conditional kappa GP uncertainty in its pointwise SD.
An exact true response surface is overlaid on pooled and individual-chain
posterior-predictive figures when cross-validation is enabled and
`cross_validation_settings.true_response_surface_path` points to a CSV with
the two application-coordinate columns and a `true_response` column.

See [`docs/ib/outputs.md`](../../docs/ib/outputs.md) for the full plot catalog,
configuration switches, chain array shapes, and CSV/JSON field descriptions.

### Fixed reference \(\theta_0\)

IB uses the simulator-design mean for its fixed reference parameter by default.
To choose a physical reference explicitly, set
`calibration_settings.theta_settings.fixed_settings.use_mean` to `false` and
provide one physical value per calibrated parameter in `fixed_values`. The
legacy `calibration_settings.theta_initialization: "fixed"` setting remains
supported. For the sensitivity-split benchmark runner, `--theta0 THETA1 THETA2`
sets these values in every generated case config. The multivariate surface
benchmark config uses shorter kappa correlation-length priors
(`rho.log_mu: -2`, `rho.log_sigma: 0.75`) than the general template to allow
more local spatial variation.
# Vector-valued simulator responses

IB accepts one or more simulator response columns (`y_*` in `modelPredictions.txt`)
and the same number of observation response columns (`xi_*` in
`observationData.txt`). Columns are paired by their file order; theta remains a
vector of scalar calibration parameters shared by all response channels. The
simulator and observation domain columns must also have matching dimensions.

For each response channel $r$, IB fits an independent GP
$\eta_r(x,\theta)$, standardizing the observed response with the simulator
channel's mean and standard deviation. All channels share the same theta and
kappa state. Their independent Gaussian observation likelihoods are summed,
and residual-noise variances are updated separately by channel. The current
likelihood does not include cross-channel noise covariance.

Raw-data and posterior-predictive figures are emitted per channel. For
backward compatibility, the first channel keeps the unsuffixed posterior
predictive filename; subsequent channels include their simulator response
name. Theta columns and kappa fields are unchanged by the number of response
channels. External validation and some optional scalar-only sensitivity
summaries may still require a single response channel.
