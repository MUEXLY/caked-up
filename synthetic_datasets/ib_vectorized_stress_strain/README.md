# IB ragged stress–strain diagnostic

This dataset exercises IB with vector-valued observations and simulations whose
curves can have different native sample counts. It contains 12 observation
conditions (3 strain rates × 4 temperatures) and 96 simulator curves (8
hardening-exponent values per condition). Each individual curve has paired
`true_strain` and `true_stress` samples, but its sample count varies from 9 to
16. No interpolation onto a common grid is used by the calibration input.

The application domain is `(strain_rate, temperature)` and the scalar simulator
parameter is `hardening_exponent`. The smooth response and kappa truth are
diagnostic constructions, not a physical constitutive model. Strain rate,
temperature, and the hardening exponent affect the curve shape; a known kappa
field perturbs the exponent for the synthetic observations.

## Input format

The ready-to-run [`config.json`](config.json) selects
`input_format: "stress_strain_curves_long"` and reads:

- `modelData/curves.csv`: `curve_id`, both domain columns, theta, strain, and
  stress;
- `observationData/curves.csv`: `curve_id`, both domain columns, strain, and
  stress.

Each `curve_id` is one curve. Its domain and (for simulations) theta values
must remain constant across rows. Samples are sorted by true strain and that
coordinate must be strictly increasing. Stress and strain are paired on each
row. Different curve IDs may have different row counts. Curves sharing the
same application-domain coordinate share one latent kappa value, while every
stress sample contributes a likelihood term to the emulator fit and
calibration.

The reader also accepts one CSV row per curve when `true_strain` and
`true_stress` are quoted JSON arrays (for example, `"[0.02, 0.08, 0.15]"` and
`"[120.0, 180.0, 240.0]"`). The two arrays must have equal lengths within a
curve; their lengths may differ between curves. Domain and theta fields remain
scalar. This avoids passing serialized vectors to the legacy `float()` parser.

The curve-mode IB path supports basis projection and weighted sensitivity
projection without the sensitivity-split `lambda` option. It currently fixes
theta at the configured fixed value, as the existing vector-response workflow
does. Directional physical constraints and multi-chain orchestration are not
implemented in this specialized path yet.

Calibration writes `results/posterior_curve_predictions.csv`,
`results/curve_calibration_trace.csv`, and
`results/curve_calibration_summary.json`. By default it also writes
`figures/posterior_stress_strain_curves.png`, showing observations and
posterior predictive mean ±2 SD at each curve's native sample coordinates, and
`figures/kappa_recovered_surface.png`, showing recovered kappa over strain
rate and temperature. The known kappa surface and synthetic curve overview are
provided as dataset files.

Run from the repository root with:

```bash
python frameworks/integrated_delta/main.py synthetic_datasets/ib_vectorized_stress_strain/config.json
```

Regenerate the data with:

```bash
python tests/generate_ib_vectorized_stress_strain.py --overwrite
```
