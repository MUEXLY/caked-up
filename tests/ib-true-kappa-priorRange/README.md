# IB true kappa versus sampled theta range

This study reuses the x-z dependent kappa benchmark at
`synthetic_datasets/ib_multivariate_surface_truth/x_z_dependent_kappa/` and
compares three truth magnitudes against the unchanged simulator theta design:

| Case | Kappa truth multiplier | Intended relationship |
| --- | ---: | --- |
| `within_theta_range` | 1.0 | Existing kappa truth remains well inside the sampled theta range. |
| `bordering_theta_range` | 3.5 | The largest positive kappa value approaches the sampled theta maximum. |
| `outside_theta_range` | 4.5 | Kappa exceeds the sampled theta maximum. |

The sampled model theta values are copied without modification. Each case
scales the configured true theta field, then regenerates `known_kappa.csv`,
the synthetic observations, and the known response surface from that field.
The original observation noise realization is held fixed. Thus the cases
change the truth magnitude while keeping the simulator design and noise
realization comparable.

Run all three IB calibrations and produce the comparison figure:

```bash
python tests/ib-true-kappa-priorRange/run_ib_true_kappa_prior_range.py
```

The source config uses 20,000 MCMC iterations and 3 chains. For a shorter
smoke run, override the iteration counts, for example:

```bash
python tests/ib-true-kappa-priorRange/run_ib_true_kappa_prior_range.py \
  --n-mcmc 500 --burn-in 250 --output-dir results/ib_true_kappa_prior_range_smoke
```

The runner first prepares isolated case configs under the output directory,
then runs `frameworks/integrated_delta/main.py` once for each case. It pools
the per-chain multivariate surface summaries and writes:

- `true_kappa_prior_range_comparison.png`: a 2-by-3 figure. The top row compares
  posterior predictive means to the known response surface. The bottom row
  compares recovered posterior mean kappa to known kappa for both fields.
  Error bars show one posterior SD, and each row shares the same x and y scales
  across all three case columns.
- `true_kappa_prior_range_physical_surfaces.png`: a 3-by-3 figure with physical
  `x` and `z` domain axes. Rows show posterior predictive response, kappa1, and
  kappa2; columns show the three cases. The colored surface is truth and the
  black wireframe is the recovered posterior mean. The vertical scale is shared
  across the three cases within each row.
- `comparison_metrics.csv`: normalized RMSE for each kappa field and the
  posterior predictive response in each case.
- `manifest.json`: source data, sampled theta ranges, truth multipliers, and
  case config locations.

To regenerate the figure after runs already exist, use `--plot-only`. To
prepare configs without launching MCMC, use `--prepare-only`. The case
generation and plot aggregation are covered by
`test_ib_true_kappa_prior_range.py`.
