# Integrated Delta Calibration (IB)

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

## MCMC diagnostics

IB writes `mcmc_diagnostics.png` by default, combining kappa-field hyperparameter
traces with their configured hyperprior ranges, rolling field-acceptance rates,
and adaptive proposal step sizes. The burn-in interval is shaded and its end is
marked on each panel. Set `output_settings.figure_options.mcmc_diagnostics` to
`false` to disable the combined figure, or configure
`mcmc_diagnostics_filename` to change its filename.

## Independent MCMC chains

`calibration_settings.multi_chain_settings` enables three independent chains
by default. Each chain starts from a separate draw using the configured kappa
prior covariance and receives its own random seed while sharing the same
emulator fit. Set `n_chains` to change the number of chains, or set `enabled`
to `false` to retain a single-chain run. Results are saved in separate
`results/chains/chain_NN/results/` directories. The parent figures directory contains
overlaid kappa-field, kappa-trace, posterior-predictive, and
kappa-confounding-trace plots for comparing the chains.
