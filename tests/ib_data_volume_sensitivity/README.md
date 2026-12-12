# IB data-volume kappa-recovery study

This study now uses only the multivariate surface truth dataset at
`synthetic_datasets/ib_multivariate_surface_truth/x_z_dependent_kappa/`. It
extends that dataset with nested observation and simulator designs while
holding the x-z-dependent kappa truth, physical theta baseline, and original
noise realization fixed.

The default method set includes the weighted sensitivity projection with
split-prior \(\lambda=10\), plus three reference configurations: original
priors without orthogonalization, split-prior \(\lambda=1\) without
projection, and legacy weighted orthogonalization without the split prior.
Additional lambda values can be requested with `--lambdas`.

Run the study locally with:

```bash
python tests/ib_data_volume_sensitivity/run_ib_data_volume_sensitivity.py
```

The default data sizes are `(N_obs, N_sim) = (10, 50), (20, 65), (35, 80),
(50, 100)`. Each design retains the original observations and simulator runs
as prefixes, then adds a deterministic space-filling extension. Generated
data are stored under
`synthetic_datasets/ib_data_volume_sensitivity/x_z_dependent_kappa/seed_2028/`;
method configs, chain outputs, logs, metrics, and figures are stored under
`results/ib_data_volume_sensitivity/x_z_dependent_kappa/seed_2028/`.

The summary reports per-field and combined posterior-mean RMSE, MAE, bias,
mean posterior standard deviation, and nominal 95% pointwise coverage. The
recovery plot compares combined kappa RMSE across data sizes. Since observation
and simulation counts increase together, the study measures their combined
effect.

Use `--prepare-only` to generate nested data and method configs without running
MCMC. Override the MCMC length, burn-in, chain count, lambda set, or projection
strength with `--n-mcmc`, `--burn-in`, `--n-chains`, `--lambdas`, and
`--projection-strength`. For example:

```bash
python tests/ib_data_volume_sensitivity/run_ib_data_volume_sensitivity.py \
  --prepare-only --n-mcmc 12000 --burn-in 2000 --lambdas 1 10 100
```

Use `--postprocess-only` to regenerate the recovery summary from completed
results. The default full run launches 16 calibrations: four sample sizes
crossed with the four default methods. It uses 20,000 MCMC iterations and
three chains per config. `--overwrite-results` permits replacing completed
runs, while `--overwrite-data` regenerates nested datasets.

## HPC pipeline

Submit the dependency-managed pipeline from the repository root:

```bash
bash tests/ib_data_volume_sensitivity/submit_all.sh [seed [n_mcmc [burn_in [n_chains]]]]
```

The submitter schedules preparation, one 16-task Slurm array for the x-z
dependent dataset, then post-processing after the array succeeds. The array
crosses four data sizes with the four default methods. Defaults are seed
`2028`, 20,000 MCMC iterations, 1,000 burn-in iterations, and three chains.
Array jobs request 16 CPUs and 16 GB; adjust the `#SBATCH` resources in
`x_z_dependent_kappa/run.sbatch` for the target cluster.
