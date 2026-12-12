# IB outputs: plots and data

This page describes the figures produced by `frameworks/integrated_delta/main.py`,
the in-memory chains that feed them, and the main CSV/JSON result files. Output
locations come from `output_settings.figures_path` and
`output_settings.results_options.results_path`. Figure switches live under
`output_settings.figure_options`; the two-dimensional surface resolution and
chain-level surface behavior are controlled by
`output_settings.multivariate_surface_settings`.

## Chain quantities and units

The main calibration arrays have these shapes and meanings:

| Quantity | Shape | Meaning |
| --- | --- | --- |
| `x_obs` | `(n_observations, n_domain)` | Observation locations normalized to simulator domain bounds. |
| `y_obs` | `(n_observations,)` | Responses centered and scaled using simulator response mean and SD. |
| `theta_fixed` | `(n_parameters,)` | Fixed reference parameter θ⁰ in simulator-normalized coordinates. |
| `delta_chain` | `(n_iterations, n_parameters, n_observations)` | Projected kappa correction draws at observed locations, normalized by each parameter's simulator range. |
| `delta_chain_phys` | Same as `delta_chain` | Kappa draws converted to physical parameter units by multiplying parameter ranges. |
| `delta_z_chain` | Same as `delta_chain` | Latent, pre-projection GP fields; used to evaluate kappa GPs away from observations. This internal array is not written as a standalone file. |
| `sigma2_chain` | `(n_iterations,)` | Residual-noise variance draws on normalized response scale. |
| `hyperparameter_trace` | `(n_iterations + 1, n_parameters, 2)` for ordinary IB | Per-kappa GP length scale and marginal variance; row zero is the initial state and row `i+1` aligns with iteration `i`. |

For the sensitivity-split method, `hyperparameter_trace` instead has shape
`(n_iterations + 1, 1, 3)` and stores shared ℓ, (s^2), and τ². The
sampler also stores `c_chain` `(iterations, 2)`, `m_chain` and `n_chain`
`(iterations, n_observations)`, plus projected component draws in
`component_kappa_chain` `(iterations, 4, 2, n_observations)`. The four
component slots are constant, seen, unseen, and their sum.

All posterior summaries omit iterations before `calibration_settings.burn_in`.
The GP emulator is fitted to normalized simulator responses. Reported
physical-response figures multiply response means and standard deviations by
the simulator response SD and add its mean where appropriate.

## Kappa surface evaluation

Previously, two-dimensional kappa surfaces were built by linearly interpolating
the kappa values saved at observation sites and filling outside their convex
hull with nearest-neighbor values. The nearest-neighbor fill can create flat
plateaus.

The surface summary now evaluates the sampled GP representation at every
surface-grid point. For ordinary and weighted-projection runs, each saved
latent field is conditioned on its observed-site values using that iteration's
GP hyperparameters; the configured parameter-space basis and weighted
projection are then applied. For sensitivity-split runs, the (m) and (n)
GP components are conditioned on their observed-site states, combined with
(c) and the emulator sensitivity directions, then passed through the same
projection used by the sampler. This produces smooth conditional GP means
across the grid rather than straight-line interpolation or nearest-neighbor
extension.

Kappa surface SDs combine variation between posterior draws with conditional
GP variance between observed sites. Posterior predictive surface SDs include
between-draw variation, emulator uncertainty, residual noise, and a first-order
delta-method contribution from conditional kappa GP variance. This is a
pointwise summary; it does not construct a joint random surface draw over all
grid points.

## Figure inventory

| Figure | Config switch / condition | Source data and interpretation |
| --- | --- | --- |
| `rawData_theta_parameters.png` | `figure_options.data_priors` | Raw model `x_`, `theta_`, and `y_` columns plus raw `x_`/`xi_` observations. Model runs are colored by one calibration parameter per panel. |
| `emulator_prior_predictive.png` | `emulator_prior_predictive` | Emulator mean and predictive SD at fixed θ⁰, with simulator runs and observations. Evaluated before the kappa correction. A matching CSV contains grid coordinates, predictive moments, and source-point markers. |
| `emulator_sensitivity_profiles.png` | `emulator_sensitivity_profiles` | Finite-difference emulator derivatives over domain and parameter grids; optional reference sensitivity values are overlaid. Matching CSV contains the evaluated profiles. |
| `emulator_sensitivity_pca.png` | `emulator_sensitivity_pca` | Principal directions of standardized emulator sensitivity vectors over simulator design inputs `Z_sim = [x_sim, theta_sim]`. |
| `emulator_sensitivity_boxplot.png` | `emulator_sensitivity_boxplot` | Distribution of absolute emulator sensitivities by calibrated parameter over `Z_sim`. |
| `posterior_predictive_check_normalized.png` | `posterior_predict_normalized` | Observations, simulator runs, and posterior predictive mean ± 2 SD in normalized response units. |
| `posterior_predictive_check_physical.png` | `posterior_predict_physical` | Same comparison in physical response units. |
| `delta_posterior_normalized.png` | `delta_posterior_normalized` | Kappa posterior means, ± 2 posterior SD, and five sampled field traces at observation sites, sorted by the first domain coordinate. These panels show the stored site draws, not the two-dimensional GP surface. |
| `delta_posterior_physical.png` | `delta_posterior_physical` | Physical kappa means and ± 2 SD at observation sites, prior parameter-range bounds relative to θ⁰, and known truth if cross-validation is configured. |
| `prior_posterior_densities.png` | `prior_posterior_density` | Prior simulator parameter draws and posterior θ⁰ + κ draws. |
| `mcmc_diagnostics.png` | `mcmc_diagnostics` (default on) | Hyperparameter traces and configured priors, rolling acceptance rates, proposal step sizes, and burn-in marker. Ordinary IB uses per-field GP hyperparameters; split IB uses shared ℓ, (s^2), and τ². |
| `hyperparameter_density_live.png` | `live_hyperparameter_updates` or `hyperprior_density_animation` | Snapshot of the current hyperparameter states on their configured prior densities. Rewritten at the configured animation stride during sampling. |
| `noise_update_diagnostic.png` | `noise_update_diagnostic` (default on) | Noise SD, residual RMS, emulator predictive SD, combined response uncertainty, and kappa-field RMS traces. Residual quantities are evaluated on a thinned subset of posterior iterations. |
| `delta_acceptance_trajectory.png` | `acceptance_trajectory` | Rolling MH acceptance indicators from `accept_trace`: ordinary kappa-field updates or sensitivity-split hyperparameter blocks, depending on the active sampler. |
| `delta_jump_sizes.png` | `step_size_plot` | Consecutive kappa field differences derived from `delta_chain`; shows realized jump magnitudes over observation sites. |
| `kappa_confounding_trace.png` | `kappa_confounding_trace` | Off-diagonal (B_{jk}) overlap traces computed from emulator sensitivities and `delta_chain`; the source CSV is `kappa_confounding_trace.csv`. |
| `kappa_orthogonality_diagnostics.png` | Weighted projection enabled | Norm of each kappa field's overlap with its confounding basis before and after each projection operation. |
| `holdout_predictions.png` | `holdout_predictions` | Refit posterior predictions at withheld observation locations, compared with the full-data fit and observations. |
| `holdout_nrmse_sensitivity.png` | `holdout_nrmse_sensitivity` | Holdout NRMSE and its change from full-data NRMSE across holdout fractions. |
| `kappa_hyperprior_sensitivity.png` | `kappa_hyperprior_sensitivity` | Changes in posterior kappa, calibrated parameter, and predictive fit under configured kappa hyperprior perturbations. |
| `external_validation.png` | External validation enabled | Calibrated predictive response compared with an external validation dataset after configured column mapping and unit conversion. |
| `multichain_kappaN_surface.png` | 2D domain, multichain surface output enabled | Conditional GP posterior mean surface for each kappa parameter. Includes pooled chain surface, individual-chain wireframes, optional known truth, coordinate cut planes, and slice comparisons. Grid size is `grid_points_per_dimension`. |
| `multichain_posterior_predictive_surface.png` | Same | Posterior predictive mean on the surface grid, with observations, simulator runs, optional known truth, and predictive uncertainty envelope. |
| `multichain_kappa_field_overlay.png` | Multichain output | Per-chain physical kappa means and ± 2 SD over the one-dimensional observation coordinate, plus prior range and optional truth. |
| `multichain_kappa_trace_overlay.png` | Multichain output | Per-chain traces of each normalized kappa field's spatial mean from `kappa_trace_summary.csv`. |
| `multichain_posterior_predictive_overlay.png` | Multichain output | Per-chain posterior predictive mean and ± 2 SD at observation sites, with observed responses. |
| `multichain_kappa_confounding_trace_overlay.png` | Multichain output | Off-diagonal confounding traces overlaid across chains. |

`radar_plot` and `radar_animation` remain legacy config keys; the current IB
entry point does not generate those figures.

## Result tables and JSON

| File | Rows / fields |
| --- | --- |
| `multivariate_surface_posterior_summary.csv` | One row per physical surface-grid point. Contains domain coordinates, `kappaN_mean`/`kappaN_std`, posterior predictive mean/SD, and optional truth columns. Kappa fields are now evaluated by conditional GP prediction. |
| `multivariate_surface_observations.csv` | Observation and simulator coordinates with `observed` and `simulation` marker columns for surface plots. |
| `posterior_predictive_chain_summary.csv` | Observation-site x, observed response, posterior predictive mean, and SD for one chain. |
| `kappa_trace_summary.csv` | Iteration and spatial mean of each kappa field, used by chain trace overlays. |
| `kappa_field_posterior_summary.csv` | Long-form one-dimensional per-parameter site summary: x, parameter labels, posterior mean/SD, prior bounds, θ⁰, and optional true kappa. Written for the orthogonality comparison diagnostic. |
| `sensitivity_split_posterior_summary.csv` | Site-wise (\hat n(x)) and (m(x)) mean/SD plus global constant component (c) mean/SD. |
| `sensitivity_split_component_reconstruction.csv` | Site-wise physical constant, seen, unseen, and component-sum contributions, compared with posterior kappa mean and reconstruction error. |
| `sensitivity_split_diagnostic_trace.csv` | Per-iteration target, noise, split hyperparameters, (c), component norms, kappa summaries, acceptance, step sizes, slice work, and observed-site kappa draws. |
| `sensitivity_split_summary.json` | Split method, λ, projection strength, implied λ estimate, shared prior scales, posterior count, and reported kappa convention. |
| `orthogonality_overlap_summary.json` | Posterior quantiles of per-parameter confounding overlap for the configured orthogonality method. |
| `cross_validation_metrics.json` | Parameter recovery and predictive validation metrics when a known truth form is configured. |
| `holdout_sensitivity_metrics.json` | Holdout fractions, repetitions, predictive errors, and sensitivity relative to full fit. |
| `kappa_hyperprior_sensitivity_metrics.json` | Scenario-level metrics for each perturbed kappa hyperprior and repeat. |
| `model_data.csv` / `model_data.json` | Raw simulator training table exported as CSV or pandas table-oriented JSON, when `save_model_csv` / `save_model_json` are enabled. |
| `multichain_manifest.json` | Chain seeds, chain result paths, initialization setting, and generated overlay figure paths for a multichain run. |

Multichain runs place per-chain tables under the chain results directories and
pooled figures under the configured figure directory. Surface figures can also
be written per chain under `figures/chains/chain_NN/`.
