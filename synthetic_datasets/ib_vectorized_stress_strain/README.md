# IB vector-response stress–strain diagnostic

This dataset contains full, paired stress–strain vectors over a two-coordinate
application domain. It tests IB with 12 conditions (3 strain rates × 4
temperatures). Each condition has 8 simulator curves over the hardening
exponent range and one noisy observation curve. Each curve has 16 paired
samples.

- Application domain: `strain_rate` (s$^{-1}$) and `temperature` (°C).
- Scalar theta: `hardening_exponent`.
- Vector outputs: 16 true-stress channels and 16 true-strain channels. Pair
  columns by suffix, from `point_01` through `point_16`.

The true-strain sample coordinates vary slightly by condition and exponent.
This keeps strain a genuine varying response for the emulator, while
preserving the ordering of samples along each curve. The [curve plot](stress_strain_curves_by_condition.png)
overlays all simulator curves at each condition, noise-free observation truth,
and noisy measurements:

![Stress–strain curves by condition](stress_strain_curves_by_condition.png)

The response functions are smooth and hardening-like, but intentionally do not
encode a physical constitutive law. A small known kappa field perturbs the
baseline exponent for observation curves. IB treats the 32 outputs as
independent GP channels that share theta and kappa; it does not model
cross-channel covariance.

The known synthetic kappa correction over strain rate and temperature is shown
in [known_kappa_surface.png](known_kappa_surface.png). Black points mark the
12 observation conditions. The correction is defined as
`0.035 sin(2π u_rate) cos(π u_temperature)`, where both coordinates are scaled
to `[0, 1]` over their configured ranges.

Calibration also writes `figures/kappa_recovered_surface.png` by default. It
shows the posterior-mean kappa field evaluated over the full domain, with the
posterior mean at observation locations marked on the surface. The grid
resolution and number of posterior draws used to form the mean are configurable
under `output_settings.figure_options.kappa_recovered_surface_*`.

Input files follow the IB convention:

- `modelData/appDomain.txt`
- `modelData/thetaVals.txt`
- `modelData/modelPredictions.txt` (96 rows × 32 response channels)
- `observationData/appDomain.txt`
- `observationData/observationData.txt` (12 rows × 32 paired channels)

`known_observations.csv` is long format with one row per observation curve
sample and includes clean/noisy stress and strain values. The dense synthetic
truth is in `known_response_surface.csv`. The ready-to-run config is
`config.json`; run it from the repository root. Regenerate with
`python tests/generate_ib_vectorized_stress_strain.py --overwrite`.
