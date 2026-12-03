# Standalone orthogonality experiments

Run the IB comparison from the repository root with:

```bash
python tests/run_ib_kappa_orthogonality_comparison.py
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
python tests/run_ib_kappa_orthogonality_comparison.py \
  --n-mcmc 12000 --burn-in 2000 \
  --rho-log-mu -1.0 -0.5 --rho-log-sigma 0.8 1.0 \
  --sigma-log-mu -0.7 -0.4 --sigma-log-sigma 0.6 0.9
```

Both runners also accept `--progress-interval` to control how often
calibration diagnostics are printed.

Compare fixed sensitivity-split strengths with:

```bash
python tests/run_ib_sensitivity_split.py \
  --lambdas none 1 10 100 --n-mcmc 12000 --burn-in 2000
```

`none` runs weighted sensitivity orthogonalization without the sensitivity-split
prior and appears alongside numeric lambda runs in the posterior response
comparison. The unseen-component plot is limited to numeric lambda runs.
The runner also writes `lambda_uncertainty_comparison.png` by default. Its four
panels compare predictive fit and intervals, predictive standard deviation
relative to `none`, marginal kappa standard deviations relative to `none`, and
the posterior standard deviation of the projected unseen component. The
`none` and numeric-lambda cases use different samplers and priors, so the
relative plots are descriptive method comparisons rather than a monotone
lambda-path guarantee.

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
