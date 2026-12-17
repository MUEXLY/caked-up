# Synthetic PTW curves with functional hardening rate

This dataset is a diagnostic calibration problem for the reduced
thermal-activation branch of the Preston–Tonks–Wallace (PTW) flow-stress
model. It uses 25 application-domain conditions over strain rate and
temperature. Each curve retains its native number of strain/stress samples
(17–24), and the curve CSV stores one numeric stress sample per row.

The calibration estimates six material constants globally,
\(q=(p,s_0,s_\infty,k,\gamma,y_0)\), and estimates the initial hardening rate
\(r(\dot\epsilon,T)\) as a GP field over the two-dimensional application
domain. In standard PTW notation, the initial hardening rate is commonly
written \(\theta\); PTW_Mod1 uses \(r\) for a different quantity, its
strain-rate transition width. This synthetic reduced model uses \(r\) for the
initial hardening rate as requested.

## Forward model

The synthetic fixed constants are \(y_\infty=0.001\), \(T_m=1600\,K\),
\(G_0=80{,}000\,MPa\), \(\alpha=0.25\), and
\(\dot\xi=10^5\,s^{-1}\). For temperature \(T_C\),
\(\widehat T=(T_C+273.15)/T_m\) and
\(G(T)=G_0(1-\alpha\widehat T)\). The thermal activation argument is

\[
a = k\widehat T\log\left(\frac{\gamma\dot\xi}{\dot\epsilon}\right),
\qquad
\widehat\tau_y=y_0-(y_0-y_\infty)\operatorname{erf}(a),
\qquad
\widehat\tau_s=s_0-(s_0-s_\infty)\operatorname{erf}(a).
\]

With \(R=(\widehat\tau_s-\widehat\tau_y)/(s_0-\widehat\tau_y)\), flow stress
at strain \(\epsilon\) is

\[
\widehat\tau = \widehat\tau_s + \frac{s_0-\widehat\tau_y}{p}
\log\!\left[1-(1-e^{-pR})\exp\!\left(-\frac{p r\epsilon}
{(s_0-\widehat\tau_y)(e^{pR}-1)}\right)\right],
\qquad \sigma=2G(T)\widehat\tau.
\]

The implementation uses the Voce limit as \(p\to0\) to avoid numerical loss
of precision. The chosen rate range (\(10^{-3}\) to \(10^3\,s^{-1}\)) stays
below the fixed transition scale \(\gamma\dot\xi\) at the true \(\gamma\).
The high-rate phonon-drag terms are therefore omitted. Other PTW terms are
held fixed as listed above and in `dataset_metadata.json`.

## Bayesian calibration

For observed sample \(j\) in curve \(i\),

\[
y_{ij}=\sigma(\epsilon_{ij},\dot\epsilon_i,T_i;
r(\dot\epsilon_i,T_i),q)+e_{ij},
\qquad e_{ij}\sim\mathcal N(0,\sigma_e^2).
\]

The six global constants have bounded uniform priors with PTW inequality
constraints; their bounds and initial values are in `config.json`. The log of
the functional \(r\) field has an RBF GP prior. The sampler updates the six
constants jointly with that field and residual noise. It evaluates the
analytic PTW simulator directly and uses no additive model-discrepancy GP.

Weighted orthogonality constructs the sensitivity directions of all six
global constants at the reference parameter vector, then projects the
functional \(r\) field against directions that can reproduce those global
parameter effects. The configured \(\lambda=10\) scales the projected
log-\(r\) GP standard deviation by \(1/\sqrt{\lambda}\). The projection is
fixed at the initial reference constants, matching the framework's existing
fixed-reference sensitivity construction.

Run from the repository root:

```bash
python frameworks/integrated_delta/main.py synthetic_datasets/ib_vectorized_stress_strain/config.json
```

The run writes global-parameter posterior summaries, the posterior \(r\) field
at observed conditions, calibration traces, posterior predictive curves, and
recovered and true \(r\)-surface figures under the configured `results/` and
`figures/` directories. Regenerate the dataset with:

```bash
python tests/generate_ib_ptw_functional_r.py --overwrite
```

The observation input is `observationData/curves.csv`: `curve_id`, strain rate,
temperature, true strain, and true stress. Different curve IDs may contain
different numbers of rows; stress and strain are paired within each curve.
