# IB split-lambda hyperprior sweep

Submit the full Slurm workflow from the repository root:

```bash
bash tests/split-lambda-hyperparam-sweep/submit_all.sh
```

The workflow prepares one config for every Cartesian combination of split-prior
lambda, rho log-mean, and kappa-amplitude sigma log-mean; submits one array task
per configuration; then ranks completed cases after the array ends. The
post-processing job uses `afterany`, so it can report successful cases even if
some array tasks fail. Incomplete cases remain in the ranking CSV with an
`incomplete` status and no rank.

Default grids create 27 jobs: lambda `1 10 100`, rho log-mean
`-2.5 -2.0 -1.5`, and sigma log-mean `-0.5 0.0 0.5`. The corresponding
log-standard deviations default to `0.75`. Each case uses the weighted
sensitivity projection with the specified lambda and applies the same rho and
sigma hyperpriors to both kappa fields. The baseline benchmark must provide
known kappa truth for the ranking metric.

The submit script accepts optional positional values
`N_MCMC BURN_IN N_CHAINS SEED MAX_CONCURRENT`, defaulting to
`20000 1000 3 2025 8`. Override grids and paths with environment variables:

```bash
IB_SWEEP_LAMBDAS="1 10 100 1000" \
IB_SWEEP_RHO_LOG_MU_VALUES="-3 -2.5 -2" \
IB_SWEEP_SIGMA_LOG_MU_VALUES="-1 -0.5 0" \
IB_SWEEP_RHO_LOG_SIGMA=0.75 \
IB_SWEEP_SIGMA_LOG_SIGMA=0.75 \
IB_SWEEP_OUTPUT_DIR=results/my_hyperprior_sweep \
bash tests/split-lambda-hyperparam-sweep/submit_all.sh 20000 1000 3 2025 12
```

`IB_SWEEP_CONFIG` can select another baseline config. `prepare.sbatch` and
`postprocess.sbatch` request one CPU; `case.sbatch` requests 16 CPUs and 16 GB
for up to 24 hours. Adjust those `#SBATCH` resources for the target cluster.
The output contains generated configs, a sweep manifest, per-case results, the
ranked CSV, and a plot of the top kappa-recovery cases under
`results/ib_split_lambda_hyperparam_sweep/` by default.

The ranking metric is mean normalized RMSE of posterior-mean kappa surfaces
against benchmark truth, averaged over chains and fields. Lower is better;
posterior-predictive surface NRMSE breaks ties. This ranking is specific to the
selected benchmark and should be interpreted alongside the per-case diagnostics.
