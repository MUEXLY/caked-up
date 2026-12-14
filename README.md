# CAKED-UP


[![arXiv](https://img.shields.io/badge/arXiv-2605.30492-b31b1b.svg)](https://arxiv.org/abs/2605.30492)
[![Citation](https://img.shields.io/badge/Citation-CFF-brightgreen.svg)](./CITATION.cff)



**Calibration Addressing Kappa Embedded Discrepancy with Uncertainty Propagation (CAKED-UP)** is a Bayesian calibration framework for inexact computer models. The method combines Gaussian Process (GP) emulation, Bayesian inference, and orthogonal discrepancy projections to quantify:

- Calibration parameter uncertainty
- Model-form inadequacy
- Embedded input discrepancies
- Predictive uncertainty propagation

CAKED-UP is designed to streamline calibration workflows for simulation-based scientific and engineering models while supporting scalable workflows on both local machines and SLURM-based HPC systems.

---

# Features

- Bayesian calibration of computational models
- Gaussian Process emulators for simulations and discrepancies
- Orthogonalization between parameter discrepancy (`\kappa`) and model discrepancy (`\delta`)
- Cross-validation utilities
- Hyperparameter grid search with SLURM arrays
- Optuna-based hyperparameter optimization
- Automated post-processing and sensitivity analysis
- HPC-ready execution scripts

---

# Repository Structure

```text
caked-up/
├── main.py
├── config.json
├── calibration_gui.py
├── logos/
├── frameworks/
│   └── integrated_delta/    # IB predecessor, included in this repository
├── requirements.txt
├── sweep.py
├── post_process_sweep.py
├── submit_single.sbatch
├── run_array.sbatch
├── modelData/
├── observationData/
├── sensitivity_analysis/
├── optuna_hyperparameters/
└── ...
```

---

# Installation

## 1. Clone the Repository

```bash
git clone <your-repo-url>
cd caked-up
```

---

## 2. Create a Python Virtual Environment

It is recommended to use a dedicated virtual environment.

```bash
python3 -m venv venv
```

Activate the environment:

### Linux / macOS

```bash
source venv/bin/activate
```

### Windows

```bash
venv\Scripts\activate
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

# HPC Setup (SLURM)

If running on a SLURM-based cluster:

## Allocate an Interactive Node

```bash
salloc ...
```

## Load Anaconda

```bash
module load anaconda3
```

Then proceed with the virtual environment setup described above.

---

# Configuration Files

The `config.json` file provides the primary interface for configuring a calibration study.
Plot labels are configured in the `plot_settings` object in `config.json` and
edited in the GUI's Plot Labels settings tab.

It includes settings for:

## Calibration Settings

- Number of MCMC samples (`N_mcmc`)
- GP hyperparameter priors
- Orthogonalization settings
- Noise assumptions
- Sampling controls
- Embedded discrepancy configuration
- Optional hard or soft monotonic prediction constraints

Physical constraints are configured under
`calibration_settings.physical_constraints`. The GUI has a dedicated workflow
page where each row specifies a predictor and observable response. For
example, to require predictions to decrease as an application-domain variable
increases:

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

`predictor_type` may be `appdomain` or `inputparam`; `response_type` may be
`appdomain`, `inputparam`, or `observable`. Names match the imported table
headers. Thus rows can describe predictor-to-observable monotonicity, relations
between input parameters, or app-domain-to-input-parameter trends. Hard mode
rejects candidate calibrated states that violate a row. Soft mode adds a
quadratic log-posterior penalty; larger positive `strength` applies a stronger
penalty. Observable responses use local emulator derivatives at observation
locations. Predictor-to-predictor relationships are checked across adjacent
observation locations ordered by the selected predictor. The rules support GP,
lasso, fused-lasso, spike-slab, and horseshoe kappa priors in IBFU, and GP
discrepancy fields in IB.

## Input Settings

- Simulation/model data paths
- Observation/experimental data paths

## Cross-Validation Settings

- Known `\kappa` (input discrepancy) forms
- Known `\delta` (model discrepancy) forms
- Validation controls

## Output Settings

- Diagnostic plots
- Saved posterior data
- Trained emulator models

## Plot Settings

The `plot_settings` object supports formatted labels for observed data, simulator
data, posterior predictions, each application-domain coordinate, and each
calibration parameter. Domain and parameter labels are selected by zero-based
index:

```json
{
  "observation_data_label": "Observed measurements",
  "simulation_data_label": "Simulator runs",
  "application_domain_labels": {
    "0": "$T$ (K)",
    "1": "$P$ (MPa)"
  },
  "calibration_parameter_labels": {
    "0": "$\\theta_1$",
    "1": "$\\theta_2$"
  }
}
```

The plotting code retains its existing labels when individual settings are
omitted.

Set `prior_posterior_comparison` to create a two-row comparison figure. The
top row overlays the physical simulator-input distributions with the posterior
distribution of \(\theta^0+\kappa\). The bottom row overlays each configured
hyperprior with its sampled posterior for GP, lasso, fused-lasso, horseshoe,
and spike-slab shrinkage priors.
The horseshoe panel uses the sampler's actual half-Cauchy global scale with
scale 1.0; the current horseshoe `tau_prior` setting is not used by the
sampler.

Kappa diagnostic panels shade each parameter's simulator prior range relative
to the utilized $\theta^0$ value, identify the corresponding $\theta$ parameter,
and annotate the physical $\theta^0$ used for initialization. Normalized
diagnostics show the same range in normalized coordinates.

The emulator sensitivity profile is written by default for both IB and IBFU as
`emulator_sensitivity_profiles.png`, with sampled values in the adjacent CSV.
It shows finite-difference derivatives of the fitted emulator with respect to
each physical calibration parameter, along each application-domain coordinate,
evaluated at the simulator-design center. Set
`output_settings.figure_options.emulator_sensitivity_profiles` to `false` to
disable it. Optional analytical curves can be overlaid by setting
`output_settings.emulator_sensitivity_reference` to one function specification
per calibration parameter; supported functions are `exp`, `sin`, and `cos`.

The other emulator sensitivity diagnostics remain optional:
`emulator_sensitivity_boxplot` ranks absolute local sensitivities by median
magnitude, while `emulator_sensitivity_pca` shows principal directions of
standardized sensitivity vectors.

The GP hyperparameter diagnostics can be enabled with
`hyperprior_updates`. The resulting figure overlays each MCMC trace with the
configured log-scale hyperprior's 95% interval, median, and initial value.
`hyperprior_updates_animation` additionally writes a GIF showing the updates
as the chain progresses. Hyperparameter states are printed every 50 MCMC
iterations.

`hyperprior_density_animation` adds a second GIF in which each current
hyperparameter state is shown on its configured hyperprior density. It supports
GP (`ell` and `var`), lasso and fused-lasso (`lambda`), and spike-slab (`pi`)
shrinkage priors. The displayed density is the configured hyperprior; the
highlighted point is the current Gibbs/MCMC state.

Set `calibration_prediction_animation` to create a calibration-progress GIF.
Each frame shows the cumulative posterior mean and uncertainty for every
`\kappa` field, the additive discrepancy `\delta_\eta`, and the full posterior
predictive response against the observations. Use
`calibration_prediction_animation_space` to select `"physical"` or
`"normalized"` units.

### Residual-noise prior units

IB and IBFU standardize simulator and observation responses before fitting.
The `sigma2_prior_val` initial noise standard deviation and inverse-gamma
`sigma2_prior_vals.b` are interpreted in physical response units by default;
the sampler converts both variance quantities using the simulator response
standard deviation $s_y$. For $y_{norm}=(y_{phys}-\mu_y)/s_y$,
$\sigma^2_{norm}=\sigma^2_{phys}/s_y^2$, so `a` is unchanged and `b` is
divided by $s_y^2$. Set `calibration_settings.sigma2_prior_units` to
`"normalized"` only when the supplied prior values already use standardized
response units.

## Independent MCMC chains

Both standalone frameworks use
`calibration_settings.multi_chain_settings` to control repeatability runs.
The defaults enable three independently seeded chains, each initialized with
discrepancy fields drawn using the configured prior covariance (exact for GP
fields and covariance-scaled for other shrinkage priors). Set
`n_chains` to change the number of runs, or set `enabled` to `false` for a
single-chain calibration. Set `random_seed` to reproduce the chain starts;
the emulator fit uses the same seed across chains so differences reflect
starting states and MCMC variability.

Each chain writes results under `results/chains/chain_NN/results/` and figures
under `figures/chains/chain_NN/`. The parent output directory also receives
`multichain_kappa_field_overlay.png`,
`multichain_kappa_trace_overlay.png`, and
`multichain_posterior_predictive_overlay.png`, plus
`multichain_kappa_confounding_trace_overlay.png`, together with a manifest of
chain seeds and output paths. Each chain saves `kappa_confounding_trace.csv`
and, by default, `kappa_confounding_trace.png`. These record the off-diagonal entries
\(B_{jk} = (\operatorname{pinv}(G) D_k \kappa_k)_j\) at each MCMC iteration;
the plot can be disabled with
`output_settings.figure_options.kappa_confounding_trace`. The orthogonality
comparison test also overlays the individual chains in its method-by-method
kappa field figure.

## External Validation

An IB-style external-validation figure can be enabled with
`validation_options.external_validation`. The CSV must contain one column for
each application-domain coordinate, one observation column, and one column for
each calibration parameter. The figure shows the calibration posterior
predictive interval, external observations, corrected parameter values, and
external predictions formed from the corrected parameters **plus the learned
additive discrepancy**. Each parameter panel includes the calibration prior,
the calibration posterior prediction, and the parameter value supplied by the
external validation file.

For multivariate domains, set `domain_columns` in model-coordinate order and
choose the coordinate shown on the x-axis with `plot_domain_index`. The
additive discrepancy and parameter corrections are interpolated along that
displayed coordinate. Use `y_scale` to convert external response values into
the calibration response units; for example, use `1.0e-6` when the external
response is in Pa and calibration is in MPa.
- Post-processing outputs

---

# Input Data Format

CAKED-UP expects column-wise text files with one sample per row.

`appDomain.txt` may contain any number of application-domain columns. Each
header defines one coordinate (for example, `temperature,pressure`), and the
same columns must appear in the model and observation files. Domain rows are
kept as vectors throughout emulator training, discrepancy sampling, holdout
prediction, and result files; they are not flattened into a single coordinate.
The posterior correction is therefore inferred at each observed domain vector.
Diagnostic plots that use an x-axis are emitted once per domain coordinate
(`*_x0.png`, `*_x1.png`, ...), so the inferred parameter correction can be
examined against every coordinate independently.

Example directory structure:

```text
modelData/
├── appDomain.txt
├── modelPredictions.txt
└── thetaVals.txt

observationData/
├── appDomain.txt
└── observationData.txt
```

## Model Data

| File | Description |
|---|---|
| `appDomain.txt` | Physical input parameters |
| `modelPredictions.txt` | Simulation/model outputs |
| `thetaVals.txt` | Calibration parameter values |

## Observation Data

| File | Description |
|---|---|
| `appDomain.txt` | Experimental physical inputs |
| `observationData.txt` | Experimental measurements |

Example datasets are included in the repository.

---

# Running a Calibration

After configuring `config.json` and preparing the input datasets:

```bash
python3 main.py config.json
```

---

# Running on SLURM

To submit a single calibration case:

```bash
sbatch submit_single.sbatch
```

# Desktop GUI

Launch the local desktop workflow for either calibration framework:

```bash
python3 calibration_gui.py
```

The GUI provides framework selection, typed config controls, live calibration
output, and a scrollable gallery of all generated figures. Boolean settings use
checkboxes; numeric and string settings use text fields. Select five headered
tables for simulator domain, simulator parameters, simulator outputs,
observation domain, and observations. CSV, TSV, whitespace text, and XLSX are
accepted; the GUI detects separators and stages a consistent tab-delimited
copy for either framework. During MCMC it renders a live normalized prediction
pane beside the terminal for either method. Analyze provides a selectable list
of figures and result files with a single preview at a time. The IB
predecessor is included under `frameworks/integrated_delta/` and
uses the shared root requirements. The GUI writes run configs and outputs
under the ignored `gui_runs/` directory and does not overwrite either source
config.

---

# Hyperparameter Grid Search

CAKED-UP includes a grid search workflow for studying the effects of GP shrinkage priors and discrepancy hyperparameters.

## Step 1 — Define the Parameter Grid

Modify `sweep.py`:

```python
param_grid = {
    "kappa_var": [0.01, 0.05, 0.1],
    "kappa_ell": [0.2, 0.5],
    "eta_var": [0.005, 0.01],
    "eta_ell": [0.5, 1.0],
}
```

## Step 2 — Generate Configuration Files

```bash
python3 sweep.py
```

This creates a `configs/` directory containing all generated calibration cases.

## Step 3 — Submit the SLURM Array

```bash
sbatch run_array.sbatch
```

## Step 4 — Post-Process Results

```bash
python3 post_process_sweep.py
```

## Step 5 — Run Sensitivity Analysis

```bash
python3 sensitivity_analysis/sensitivity_analysis.py
```

## Orthogonality Sensitivity Study

The dedicated orthogonality sweep compares full orthogonality, no
orthogonality, kappa-only orthogonality, and delta-only orthogonality.

```bash
python3 sensitivity_analysis/generate_orthogonality_sensitivity.py
sbatch configs/orthogonality_sensitivity/run_orthogonality_sensitivity.generated.sbatch
python3 sensitivity_analysis/post_process_orthogonality_sensitivity.py
```

Edit `sensitivity_analysis/orthogonality_sensitivity_config.json` to change the
base config, study definitions, or array concurrency. The generated configs
explicitly set the `enabled` flags in the `kappa` and `delta_eta` method
blocks for each study/case, while preserving all other calibration settings.

## Synthetic Orthogonality Data

Run `synthetic_problem_generator.ipynb` to create paired IB and IBFU cases
under `synthetic_datasets/theta_contribution_overlap/` at contribution
correlations 0, 0.25, 0.5, 0.75, and 1. Each case uses 50 simulator runs,
10 noisy observations across one complete `x` period (`[0, 2π)`), and
`sin(x)` / `cos(x)` kappa fields centered on the equally spaced observation
grid, so each field has zero mean. Cross-validation configs include the
matching theta offsets from the simulator baseline. The total simulator
response equation is unchanged; only the kappa fields are guaranteed
zero-mean. The notebook summarizes target versus realized correlation; each
case also includes `known_kappa.csv`.

The overlap is the Pearson correlation between the additive theta-specific
simulator contributions across LHS runs; the theta interaction term is
excluded. Each theta marginal remains LHS-stratified, while theta2 values are
paired with theta1 to control the contribution correlation. To generate one
case from the CLI, pass `--contribution-overlap` with a value from 0 to 1.

## Sequential Calibration

Sequential runs carry each run's post-burn-in shrinkage hyperparameter
posterior into the next run. This supports GP, lasso, fused lasso, and
spike-slab priors for the kappa fields. Edit `sequential_config.json` to choose
`run_count`, the base calibration config, output directory, and
`kappa_prior_types`, then submit the four-task SLURM array (keep its index range
in `run_sequential.sbatch` aligned with that list):

```bash
sbatch run_sequential.sbatch
```

The GP, lasso, fused-lasso, and spike-slab chains run as separate parallel array
tasks. Within each chain, runs remain sequential: each run is saved under its
own numbered directory and passes its posterior to the next run. The first run
initializes each supported hyperparameter at the mean of its configured prior;
later runs fit the corresponding prior family to the previous run's posterior
samples and start at the fitted distribution's mean. Results are grouped under
`results/sequential/<prior>/`.

---

# Optuna Hyperparameter Optimization

For automated hyperparameter tuning, CAKED-UP supports optimization using the Optuna framework.

## Configure the Optimization

Edit:

```text
optuna_hyperparameters/config_optuna.json
```

## Run the Optimization

```bash
python3 optuna_hyperparameters/optuna_hyperparam.py
```

This workflow calls the main calibration routine internally and assumes cross-validation is enabled in the global `config.json`.

---

# Methodology Overview

The CAKED-UP framework:

1. Constructs GP emulators for simulation outputs
2. Represents embedded parameter discrepancies using `\kappa`
3. Represents model-form discrepancies using `\delta`
4. Orthogonalizes discrepancy spaces to reduce identifiability issues
5. Performs Bayesian inference using MCMC sampling
6. Propagates uncertainty through posterior predictive distributions

The orthogonalization procedure includes:
- Projection between discrepancy subspaces
- Jacobian evaluation across the application domain
- PCA-based dimensionality reduction and decorrelation
- Independent `delta_eta` and `kappa` method selectors and settings

Orthogonalization methods and their settings are configured separately for
`delta_eta` and `kappa`. This avoids using the same method key for two
independent components and leaves room for future method-specific settings.
To test weighted sensitivity projection, set `kappa.method` to
`weighted_sensitivity_projection` and enable it in that component's `settings`.
Its fixed sensitivity basis is evaluated once at the initial theta, and
`pinv_rcond` controls the pseudoinverses used in the projection. The diagnostic
`kappa_orthogonality_diagnostics.png` compares `||A_k^T kappa_k||` before and
after each projection.

The weighted projection uses each prior's current covariance: GP kernel
covariance, Laplace variance for lasso, a ridge-regularized Gaussian
approximation to the fused-lasso graph precision, and conditional diagonal
variances for horseshoe and spike-slab.
Existing flat-format configs remain readable; new configs should use the
component-specific format shown below.

```json
"orthogonalization_settings": {
  "delta_eta": {
    "method": "basis_projection",
    "settings": {
      "enabled": true,
      "theta_epsilon": 1e-2
    }
  },
  "kappa": {
    "method": "weighted_sensitivity_projection",
    "settings": {
      "enabled": true,
      "theta_epsilon": 1e-2,
      "pinv_rcond": 1e-10
    }
  }
}
```

---

# Output

Typical outputs include:

- Posterior parameter distributions
- GP emulator diagnostics
- Predictive uncertainty bands
- Orthogonal basis diagnostics
- Cross-validation statistics
- Sensitivity analysis figures
- Hyperparameter sweep summaries

## Overlay posterior predictions from multiple runs

Use `post_processing/plot_consolidated_results.py` to compare physical-space
posterior predictions from several calibration result directories. Repeat
`--run` once per result directory and provide the legend label after the path:

```bash
python post_processing/plot_consolidated_results.py \
  --run gui_runs/run_a/results "Baseline" \
  --run gui_runs/run_b/results "Alternative prior" \
  --output post_processing/comparison.png
```

The consolidated figure uses the same publication-style layout as
`posterior_predictive_check_physical.png`: emulator prior and prescribed
hyperprior panels across the top, a full-width additive discrepancy panel above
the kappa fields, and the full posterior prediction on the bottom. The
hyperprior panel plots the prescribed distributions for GP, lasso,
fused-lasso, horseshoe, and spike-slab priors. Curves and 95% intervals
(`mean ± 1.96 × std`) use a distinct color per run. Cross-validation known
forms are overlaid, and holdout observations,
predictions, and intervals are included when saved. The run legend contains
only the provided label and its saved NRMSE.
For archives with multiple application-domain or observation columns, select
the arrays with `--x-key` and `--observation-key`. Axis titles can be changed
with `--x-label`, `--emulator-y-label`, `--posterior-y-label`, `--delta-y-label`,
and `--kappa-y-label`.

---

# Recommended Workflow

1. Prepare simulation and observation datasets
2. Configure `config.json`
3. Run a baseline calibration
4. Validate with cross-validation studies
5. Perform hyperparameter sweeps or Optuna optimization
6. Analyze posterior predictions and discrepancy structure

---

# Future Development

Planned improvements include:

- Expanded Optuna automation utilities
- Improved visualization tools
- Additional discrepancy kernels
- Multi-fidelity model support
- Enhanced HPC scalability
- Improved documentation and tutorials

---
# Citation

If you use CAKED-UP in your research, please cite the associated methodology paper:

```bibtex
@article{myhill2026cakedup,
  title={Shrinkage-Constrained Functional Calibration for Complex Computer Models},
  author={Myhill, Liam and Martinez, Enrique and Russcher, Sez},
  journal={arXiv preprint arXiv:2605.30492},
  year={2026},
  url={https://arxiv.org/abs/2605.30492}
}
```

A machine-readable citation is also provided via the repository's `CITATION.cff` file. GitHub will automatically expose a **"Cite this repository"** button in the repository sidebar when the file is present.

## Related Publication

**Liam Myhill, Enrique Martinez, and Sez Russcher.**

*Shrinkage-Constrained Functional Calibration for Complex Computer Models.*

arXiv:2605.30492 (2026)

https://arxiv.org/abs/2605.30492

---

# License

Add your preferred license information here (MIT, BSD, GPL, etc.).

---

# Contact

For questions, issues, or contributions, please open an issue or pull request on the repository.
