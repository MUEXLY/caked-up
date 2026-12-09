# Test and experiment directory

Runnable experiment scripts and their directly related `test_*.py` modules are
grouped by subject. Run the unittest suites recursively with
`python -m unittest discover -s tests`. Function-style tests can be run with
`python -m pytest tests` when pytest is installed; the full calibration
experiments are opt-in and are not started by test discovery.

| Directory | Contents |
|---|---|
| `emulator_prior_predictive/` | Emulator prior-predictive plot tests |
| `emulator_sensitivity_profiles/` | Emulator sensitivity-profile tests |
| `ib_data_volume_sensitivity/` | Nested data-volume study, tests, and HPC pipeline |
| `ib_kappa_confounding_benchmark/` | Confounding benchmark tests |
| `ib_kappa_orthogonality_comparison/` | Orthogonality comparison runner and tests |
| `ib_kappa_zero_b_drifting/` | Drifting zero-\(B\) benchmark tests |
| `ib_multivariate_exponential_sine/` | Exponential-sine benchmark tests |
| `generate_ib_multivariate_surface_benchmark.py` | Generator for the known x-z kappa surface benchmark |
| `ib_posterior_consistency/` | Posterior consistency tests |
| `integrated_delta/` | Integrated-delta diagnostic and normalization tests |
| `multichain_tests/` | Multi-chain sampler tests |
| `multivariate_persistent_sensitivity/` | Persistent-sensitivity benchmark tests |
| `orthogonality/` | Kappa orthogonalization and config migration tests |
| `sensitivity_split_sampler/` | Sensitivity-split runners and tests |
| `split-lambda-hyperparam-sweep/` | IB lambda and kappa-hyperprior sweep with Slurm pipeline |
| `synthetic_problem_generation_tests/` | Synthetic-data generator tests |

Benchmark generator helpers remain at the `tests/` root because multiple
benchmark tests import them directly.

Generate the compact 10-observation/50-simulation benchmark with known kappa
variation in both application coordinates using:

```bash
python tests/generate_ib_multivariate_surface_benchmark.py
```

The generated config enables cross-validation and true-kappa surface overlays.
The known fields and exact equations are recorded in
`synthetic_datasets/ib_multivariate_surface_truth/x_z_dependent_kappa/`.
Its `known_response_surface.csv` provides the exact simulator response surface
for overlaying on the multichain and per-chain posterior-predictive surfaces.

Submit the two other full calibration experiments to Slurm from the repository
root with:

```bash
sbatch tests/ib_kappa_orthogonality_comparison/run.sbatch
sbatch tests/sensitivity_split_sampler/run_ib_sensitivity_split_lambda.sbatch
```

The sensitivity-split compatibility entry point has its own matching
`run_ib_sensitivity_split.sbatch`. Pass runner options after the sbatch script
path when needed, for example
`sbatch tests/sensitivity_split_sampler/run_ib_sensitivity_split_lambda.sbatch --n-mcmc 12000 --burn-in 2000`.
These scripts request 16 CPUs and 16 GB; adjust their `#SBATCH` settings to
match the HPC site.

## Standalone orthogonality experiments

Run the IB comparison from the repository root with:

```bash
python tests/ib_kappa_orthogonality_comparison/run_ib_kappa_orthogonality_comparison.py
```

The runner uses `frameworks/integrated_delta/config.json` as its baseline,
disables the runtime-heavy sensitivity analyses, and creates isolated configs
and outputs under `results/ib_orthogonality_comparison/`. It runs three cases:
no kappa orthogonality, the baseline basis projection, and weighted sensitivity
projection. The final `orthogonality_method_comparison.png` compares posterior
overlap norms in the same fixed sensitivity-derived basis across the cases.
Each case runs three independently initialized chains by default, controlled
by `calibration_settings.multi_chain_settings` in the generated configs.
`kappa_field_method_comparison.png` places each physical kappa field side by
side across the three methods, including its posterior mean, ±2 standard
deviation band, prior range, zero baseline, and cross-validation truth. All
panels share identical y-axis limits for direct comparison.
`kappa_field_chain_method_comparison.png` overlays the individual chains in
each method panel.
`theta_star_field_chain_method_comparison.png` shows the true and recovered
physical $\theta^*(x)$ fields, with the same chain overlays and shared
y-axis scale; `theta_star_field_chain_summary.csv` contains the plotted values.

Use `--prepare-only` to generate configs without running MCMC. Override the
baseline or output location with `--baseline-config` or `--output-dir`.
Both experiment runners also accept `--n-mcmc` and `--burn-in`; prior options
override the first two `hyperprior_settings.kappa_fields` entries in order:
`--rho-log-mu`, `--rho-log-sigma`, `--sigma-log-mu`, and
`--sigma-log-sigma`, each taking two values (kappa 1, then kappa 2). For
example:

```bash
python tests/ib_kappa_orthogonality_comparison/run_ib_kappa_orthogonality_comparison.py \
  --n-mcmc 12000 --burn-in 2000 \
  --rho-log-mu -1.0 -0.5 --rho-log-sigma 0.8 1.0 \
  --sigma-log-mu -0.7 -0.4 --sigma-log-sigma 0.6 0.9
```

Both runners also accept `--progress-interval` to control how often
calibration diagnostics are printed.

Compare fixed sensitivity-split strengths with:

```bash
python tests/sensitivity_split_sampler/run_ib_sensitivity_split_lambda.py \
  --lambdas none 1 10 100 --n-mcmc 12000 --burn-in 2000
```

Use `--theta0 THETA1 THETA2` to prescribe a fixed physical reference theta
instead of the simulator-design mean; for example, add `--theta0 0 0` to
compare each method from a zero reference. Use `--prepare-only` to inspect the
generated configs without launching MCMC.

Two unorthogonalized references are added automatically. `No orthogonality
(original priors)` disables all configured orthogonality methods and uses the
baseline config's original kappa hyperpriors and sampler. `Split prior, no projection
(lambda=1)` keeps the split sampler and prior, but disables its projection.
`none` remains the legacy weighted-orthogonality run without the split prior.
All three references and numeric-lambda cases appear in the response,
kappa-field, and uncertainty figures; split-sampler traces, component plots,
and mixing diagnostics include the split-prior cases only.

Use `--projection-strength` from 0 to 1 to relax the projection for
numeric-lambda cases: 1 enforces the full constraint, 0 disables it, and
intermediate values apply a fractional projection. The default is 1; the split
prior, no-projection reference is always fixed at 0. For a raw field
$\kappa$, the implementation uses
$P_\alpha\kappa=(I-\alpha\Sigma C(C^\top\Sigma C)^+C^\top)\kappa$, where
$\Sigma$ is the joint kappa prior covariance and $C$ contains the
confounding directions. Intermediate strengths leave $1-\alpha$ of each
confounding component; only $\alpha=1$ is an exact projection. The
unseen-component plot includes the split-prior
no-projection reference and numeric lambda runs. For example, compare full and
partial projection using:

```bash
python tests/sensitivity_split_sampler/run_ib_sensitivity_split_lambda.py \
  --lambdas none 1 10 100 --projection-strength 0.5
```
The runner also writes `lambda_uncertainty_comparison.png` by default. Its six
panels compare predictive fit and intervals, predictive standard deviation
relative to the original-prior no-orthogonality reference, marginal kappa
standard deviations relative to that reference, the projected unseen component
SD, constant latent component SD by parameter, and seen latent field SD over
the application domain. The original-prior reference uses the legacy sampler;
the split-prior references and numeric-lambda cases use the split sampler.
Relative plots are descriptive method comparisons rather than a monotone
lambda-path guarantee. The `c` and
`m(x)` panels require the updated sensitivity-split sampler, which writes their
posterior summaries per chain.
The runner also writes `lambda_kappa_field_comparison.png`: each row is a
method/lambda case and each column is a kappa field. Each panel shows the
pooled posterior mean, ±2 SD, configured prior range, zero baseline, and known
cross-validation truth when available. Y-axis limits are shared down each
parameter column so that field uncertainty and magnitude can be compared
across methods without putting every curve in one panel.
For numeric lambda cases and the no-orthogonality reference, sampler
diagnostics are also written by default:
`lambda_sensitivity_split_diagnostics.png` overlays independent-chain traces
for the log target, hyperparameters, latent-field norms, projected
physical-scale kappa component norms, observation variance, elliptical-slice
bracket shrinkages, hyperparameter acceptance and proposal widths, and the
maximum component-sum reconstruction residual.
`lambda_kappa_component_reconstruction.png` shows, for each split-prior case
and kappa field, the posterior mean of the projected constant, seen, and unseen
contributions, their sum, and the sampled orthogonalized kappa posterior mean.
The sum and sampled-kappa curves should overlap; the annotated maximum residual
checks this at machine precision. These plots use split-prior runs because the
legacy `none` sampler does not instantiate the `(c,m,n)` decomposition.
The split sampler uses a joint elliptical-slice update over whitened `c`, `m`,
and `n` latent variables; log-scale proposals for the shared length and
amplitude scales adapt during burn-in and are frozen afterward. The runner also
writes `lambda_chain_mixing_diagnostics.png` and
`lambda_chain_mixing_diagnostics.csv`, reporting post-burn-in rank-normalized
split-\(\hat R\) and bulk ESS for hyperparameters, projected kappa summaries,
and each observed-point kappa value. The displayed \(\hat R \le 1.01\) and ESS
\(\ge 400\) values are screening thresholds, not proof of convergence.

## Persistent-Sensitivity IB Benchmark

Generate two IB cases for the weighted sensitivity projection with
non-vanishing sensitivities across the domain:

```bash
python tests/generate_ib_weighted_orthogonality_datasets.py
```

Outputs are written under `synthetic_datasets/ib_persistent_sensitivity/`;
the earlier decaying-sensitivity dataset under
`synthetic_datasets/ib_weighted_orthogonality/` is preserved.
The cases are `separable_kappa` and `jacobian_confounded_kappa`; each includes
IB simulation/observation tables, `known_kappa.csv`, a ready-to-run `config.json`,
and metadata. The simulator is
$\eta(x,\theta)=\theta_1J_1(x)+\theta_2J_2(x)+0.2x$, where
$J_1(x)=1+0.6\sin(2\pi x/10)$ and
$J_2(x)=1-0.6\sin(2\pi x/10)$. Both sensitivities stay in $[0.4,1.6]$.
The shared `jacobian_sensitivities.png` and
`jacobian_sensitivities.csv` show the analytic \(J_1\), \(J_2\), and \(J_2/J_1\)
over \(x \in [0,10]\).

Run either config from the repository root, for example:

```bash
python frameworks/integrated_delta/main.py \
  synthetic_datasets/ib_persistent_sensitivity/separable_kappa/config.json
```

The generated configs enable `weighted_sensitivity_projection` and cross
validation with `known_theta_form: "custom"`. In the custom config block,
`baseline` is the simulator-design mean theta, `fields` specify the true kappa
functions, and `jacobians` define the analytic simulator sensitivities. The
field format is an offset plus a list of terms:

- `function: "sin"` or `"cos"` terms use `coefficient`, `frequency`, and
  optional `phase`.
- `function: "jacobian_ratio"` terms use a coefficient and one-based
  `numerator` and `denominator` indices into `jacobians`.
- A constant field uses an `offset` and an empty `terms` list.

The generator writes these values into each case's
`cross_validation_settings.known_theta_form_params.custom` block. For example,
the confounded kappa fields are configured as:

```json
{
  "baseline": [0.0, 0.0],
  "fields": [
    {
      "offset": 0.5,
      "terms": [
        {
          "coefficient": 0.3,
          "function": "jacobian_ratio",
          "numerator": 2,
          "denominator": 1
        }
      ]
    },
    {"offset": 0.75, "terms": []}
  ],
  "jacobians": [
    {"function": "exp", "scale": 1.0, "rate": -0.3},
    {"function": "sin", "frequency": 0.6283185307179586}
  ]
}
```

This specifies kappa truth. Cross-validation adds `baseline[k]` to each field
to obtain the true theta input passed to the simulator.

## Multivariate Persistent-Sensitivity IB Benchmark

Generate the two-dimensional extension without replacing the existing
one-dimensional benchmark:

```bash
python tests/generate_ib_multivariate_persistent_sensitivity.py
```

Outputs are written under
`synthetic_datasets/ib_multivariate_persistent_sensitivity/`. The simulator is
\(\eta(x,z,\theta)=\theta_1J_1(x)+\theta_2J_2(x,z)+0.2x\), with
\(J_1(x)=1+0.6\sin(2\pi x/10)\) and
\(J_2(x,z)=z[1-0.6\sin(2\pi x/10)]\). Simulation runs span
\(x\in[0,10]\), \(z\in[0.5,1.5]\), and the same theta bounds as the 1D
benchmark. Observations use ten x locations paired with exactly five sampled
z levels, each repeated twice. Each case saves its known kappa fields, and the
shared `jacobian_sensitivities.png`/`.csv` show both sensitivities and their
ratio at those five z levels.

The separable case keeps
\(\kappa_1(x)=0.5+0.8\sin(x)\) and
\(\kappa_2(x)=0.75-0.6\cos(0.7x)\). The confounded case keeps
\(\kappa_1(x,z)=0.5+0.3J_2(x,z)/J_1(x)\) and \(\kappa_2=0.75\).
Coordinate-aware custom Jacobians and kappa fields are stored in each
`config.json`, so cross-validation evaluates the truth at each observed
\((x,z)\) pair.

## Multivariate Exponential-Sine IB Benchmark

Generate a separate two-dimensional benchmark with:

```bash
python tests/generate_ib_multivariate_exponential_sine.py
```

Outputs are written under
`synthetic_datasets/ib_multivariate_exponential_sine/`. The simulator is
\(\eta(x,z,\theta)=\theta_1e^{-0.3x}+\theta_2z\sin(2\pi x/10)+0.2x\), with
\(J_1(x,z)=e^{-0.3x}\) and \(J_2(x,z)=z\sin(2\pi x/10)\). Both simulator runs
and observations use only \(z\in\{0.9,1.1\}\) and span \(x\in[0,6]\), including
both x endpoints. The shared `jacobian_sensitivities.png` and `.csv` show
\(J_1\), \(J_2\), and \(J_2/J_1\) for the two z levels.

The generator preserves the separable and Jacobian-confounded kappa cases
from the previous multivariate benchmark. The confounded case uses the new
ratio \(J_2(x,z)/J_1(x)\). Each case includes ready-to-run IB config,
simulation and observation tables, known kappa/observation CSVs, and metadata.

## IB Data-Volume Kappa-Recovery Study

Run the standalone nested-data comparison with:

```bash
python tests/ib_data_volume_sensitivity/run_ib_data_volume_sensitivity.py
```

The study extends the existing `strongly_confounded`,
`orthogonal_control`, and `drifting_zero_offdiagonal_b` benchmarks without
changing their source files. Each size retains the original 10 observations
and 50 simulator runs as its prefix, then adds a deterministic space-filling
extension. The default pairs are `(N_obs, N_sim) = (10, 50), (20, 65),
(35, 80), (50, 100)`. The truth, theta baseline, and original observation
noise remain fixed across sizes. Generated data are stored under
`synthetic_datasets/ib_data_volume_sensitivity/seed_2028/`; per-method configs,
chain outputs, logs, recovery metrics, and figures are stored under
`results/ib_data_volume_sensitivity/seed_2028/`.

The method comparison includes the original-prior no-orthogonality baseline,
the split-prior \(\lambda=1\) no-projection reference, legacy weighted
orthogonality (`none`), and the split-prior \(\lambda=1,10,100,1000\) cases.
The summary CSV reports per-field and combined posterior-mean RMSE, MAE, bias,
mean posterior standard deviation, and nominal 95% pointwise coverage. The
recovery plot compares combined kappa RMSE across data sizes. Observation and
simulation counts increase together, so the study measures their combined
effect rather than isolating either source of data.

The strongly-confounded benchmark is not pointwise-identifiable: its kappa
correction is equivalent to a constant theta shift, so field RMSE is
descriptive rather than a guaranteed attainable target. The drifting
zero-\(B\) coefficients and truth are held at their original 10/50 values;
the realized off-diagonal \(B\) values for each expanded observation design
are recorded in each generated dataset's metadata.

Use `--prepare-only` to generate the nested data and method configs without
running MCMC. Override the MCMC length, burn-in, chain count, lambda set, or
projection strength with `--n-mcmc`, `--burn-in`, `--n-chains`, `--lambdas`,
and `--projection-strength`. For example:

```bash
python tests/ib_data_volume_sensitivity/run_ib_data_volume_sensitivity.py \
  --prepare-only --n-mcmc 12000 --burn-in 2000 \
  --lambdas none 1 10 100 --projection-strength 0.5
```

Use `--postprocess-only` to regenerate the recovery summary from completed
results. The default full run launches 84 calibrations using the source
configs' 20,000 MCMC iterations and three chains each; use `--prepare-only`
first to inspect the generated matrix. Matching completed results are reused;
if a saved run config differs, use `--overwrite-results` or a new output
directory. Generated data are reused when their study manifest matches, and
`--overwrite-data` permits regenerating those data.

For HPC, submit the complete dependency-managed pipeline from the repository
root:

```bash
bash tests/ib_data_volume_sensitivity/submit_all.sh [seed [n_mcmc [burn_in [n_chains]]]]
```

The submitter schedules one preparation job, then three independent 28-task
Slurm arrays (one under each case subdirectory), and one post-processing job
with an `afterok` dependency on all three arrays. Each array task runs one
data-size/method calibration; the post-processing job runs only after every
calibration succeeds. Defaults are seed `2028`, 20,000 MCMC iterations, 1,000
burn-in iterations, and three chains. Array jobs request 16 CPUs and 16 GB;
adjust the `#SBATCH` resource lines in the case scripts for local cluster
limits. Slurm logs are saved under
`tests/ib_data_volume_sensitivity/<case>/logs/`, with preparation and
post-processing logs under `tests/ib_data_volume_sensitivity/logs/`.
