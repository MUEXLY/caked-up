# Standalone IB: mathematical method and implementation map

This document describes the **standalone integrated Bayesian (IB) framework** in `frameworks/integrated_delta/` as implemented in the current workspace. It is an implementation reference intended to make assumptions and mismatches inspectable. It does not describe the related IBFU model in the repository root. In particular, IB has parameter-correction fields \(\kappa\), but no additive response-discrepancy field \(\delta_\eta\).

The function pointers below refer to the current source and are intended to be used with editor “go to definition.” Main entry points are [`main.py`](../../frameworks/integrated_delta/main.py), [`functs.py`](../../frameworks/integrated_delta/functs.py), [`sensitivity_split.py`](../../frameworks/integrated_delta/sensitivity_split.py), [`physical_constraints.py`](../../frameworks/integrated_delta/physical_constraints.py), and [`multichain.py`](../../frameworks/integrated_delta/multichain.py).

For prior parameter units, normalization, post-prescription transformations, and practical elicitation guidance, see [`hyperpriors.md`](hyperpriors.md).

## 1. Model and coordinates

Let \(x_i\in\mathbb R^{d_x}\) be application-domain inputs, \(y_i\) the observed response, and \(\theta^0\in\mathbb R^p\) the fixed baseline calibration parameter. The calibrated parameter at observation \(i\) is

\[
\theta_i^*=\theta^0+\kappa_i,\qquad \kappa_i\in\mathbb R^p.
\]

The emulator \(\eta(x,\theta)\) is fit to simulator runs and the likelihood evaluates it at \((x_i,\theta_i^*)\). For a scalar response, the implementation uses the emulator predictive mean and variance:

\[
y_i\mid\kappa_i,\sigma^2,\mathcal D_{sim}
\sim \mathcal N\!\left(\mu_i,\sigma^2+s_i^2\right),
\quad (\mu_i,s_i^2)=\operatorname{predict}(x_i,\theta_i^*).
\]

Thus the log likelihood, up to the exact Gaussian normalization, is

\[
\ell(\kappa,\sigma^2)= -\frac12\sum_i\left[
\log(2\pi(\sigma^2+s_i^2))+
\frac{(y_i-\mu_i)^2}{\sigma^2+s_i^2}\right].
\]

`main()` in [`main.py`](../../frameworks/integrated_delta/main.py) min-max normalizes simulator domain and parameter columns to the unit cube, and standardizes simulator outputs. `normalize_observation_data()` in [`functs.py`](../../frameworks/integrated_delta/functs.py) applies the same simulator-derived transforms to observations. The emulator is a scikit-learn Gaussian process with constant-times-RBF kernel, fitted in these normalized coordinates. The baseline is currently the mean of normalized simulator parameter values (`theta_initialization: "fixed"`); the other branch is not implemented. See `main()` around data preparation, emulator fitting, and baseline initialization.

**Interpretation:** kappa values and sensitivity derivatives are in normalized parameter/output coordinates. A unit of \(\kappa_j\) therefore means a fraction of the simulator range for parameter \(j\), not one physical unit.

## 2. Legacy fieldwise prior and sampler

When `kappa.method` is `basis_projection` or `weighted_sensitivity_projection` **without** `lambda`, IB retains a set of separate fields. Denote the sampler coordinates by \(z_k\in\mathbb R^n\), one field per calibration parameter. Each has a GP covariance

\[
K_k(\rho_k,v_k)_{ij}=v_k
\exp\!\left(-\frac{\lVert x_i-x_j\rVert^2}{2\rho_k^2}\right)
+10^{-8}\mathbf 1(i=j),
\]

where code names the kernel amplitude `var`. Its initial value is `hyperprior_square_mean(sigma_prior)`; the hyperparameter update uses a lognormal prior built from the configured `sigma` log parameters. The range and amplitude hyperparameters are positive and configured through `hyperprior_settings.kappa_fields.kappaK.rho` and `.sigma`, each with `log_mu`, `log_sigma`. Defaults for each are \((-1,1)\). `build_kappa_hyperpriors()` and `hyperprior_mean()` / `hyperprior_square_mean()` in `functs.py` resolve these settings. Since configuration calls the scale `sigma` but the kernel parameter `var`, the precise mapping is part of the implementation contract: initialization uses \(\mathbb E[\sigma^2]\), while the sampled kernel amplitude is the positive `var` parameter.

The legacy conditional target for a field includes the embedded likelihood, its zero-mean Gaussian field density, and physical-constraint score:

\[
\log\pi(z_k\mid\cdots)=\ell(\kappa,\sigma^2)
-\tfrac12 z_k^\mathsf T K_k^{-1}z_k
-\tfrac12\log|K_k| + C + C_{constraint}.
\]

`mh_update_delta_k()` proposes a Gaussian random walk \(z_k'=z_k+a_k L_k\xi\), where \(L_kL_k^\mathsf T=K_k\), and accepts according to target difference. `mh_update_delta_hyperparams()` proposes log-scale changes to \(\rho_k\) and `var` and includes the corresponding hyperpriors. `gibbs_sigma2()` uses slice sampling in \(\log\sigma^2\) for the exact conditional under the heteroskedastic likelihood and inverse-gamma prior (shape and scale arguments are currently 2 and 0.5). The main implementation is in `functs.py` and orchestration is in `main.py`.

The configured hyperpriors therefore control both (i) the hyperparameter target and (ii) the GP covariance used for the field proposal and field density. They are not direct priors on each pointwise kappa value. Since emulator variance \(s_i^2\) is added to \(\sigma^2\), the conditional is not conjugate; the slice update evaluates the full likelihood contribution with variance \(\sigma^2+s_i^2\) at each proposed value.

## 3. Sensitivity calculations shared by methods

At reference parameter \(\theta^0\), `compute_kappa_confounding_bases()` estimates the emulator Jacobian with forward differences:

\[
G_{ij}=\frac{\eta(x_i,\theta^0+\epsilon e_j)-\eta(x_i,\theta^0)}{\epsilon},
\qquad G\in\mathbb R^{n\times p}.
\]

`theta_epsilon` is \(\epsilon\), default \(10^{-4}\). In current IB this sensitivity matrix and its derived bases are evaluated once after the emulator and \(\theta^0\) are fixed. They are not derivatives refreshed at every MCMC state.

## 4. Method A: `basis_projection`

`compute_kappa_basis()` in `functs.py` takes the SVD

\[
G=U S V^\mathsf T
\]

and sets \(W=V\), the matrix of right singular vectors. The sampler represents fields in rotated coordinates and maps them to parameter space by

\[
\kappa_i=W z_i,\qquad Z=(z_1,\ldots,z_n)\in\mathbb R^{p\times n}.
\]

`main()` passes `basis=W` into `mh_update_delta_k()`, and the prediction uses `W @ delta_z`. The implementation requests a full SVD basis; it **rotates but does not truncate** the number of field dimensions. With the method disabled, \(W=I_p\).

The legacy GP priors remain independent over the coordinates \(z_k\). This means the induced prior on \(\kappa\) is the rotation of those priors. If all fields share covariance \(K\), then at observation locations

\[
\operatorname{Cov}(\operatorname{vec}(\kappa))=K\otimes W W^\mathsf T=K\otimes I_p
\]

under the common isotropic case, so the rotation changes coordinates without changing that isotropic joint prior. If the coordinate fields have different covariance matrices \(K_k\), the transformed fields generally have cross-parameter covariance:

\[
\operatorname{Cov}(\kappa_{a,i},\kappa_{b,j})=
\sum_{k=1}^p W_{ak}W_{bk}(K_k)_{ij}.
\]

This is a reparameterization, not a hard condition \(G^\mathsf T\kappa=0\).

**Two-parameter illustration.** If the emulator responds almost equally to \(\theta_1\) and \(\theta_2\), the sensitivity direction is approximately \(v_1=(1,1)^\mathsf T/\sqrt2\), while \(v_2=(1,-1)^\mathsf T/\sqrt2\) is weakly observable. The basis coordinates are the joint shift \((\kappa_1+\kappa_2)/\sqrt2\) and contrast \((\kappa_1-\kappa_2)/\sqrt2\). Both remain present and receive their configured field priors.

## 5. Method B: legacy `weighted_sensitivity_projection`

For each parameter \(k\), the implementation constructs an \(n\times(p-1)\) basis

\[
A_k=\operatorname{diag}(G_{:k})\operatorname{pinv}(G)^\mathsf T
\quad\text{with column }k\text{ deleted}.
\]

`build_kappa_confounding_bases()` in `functs.py` and `compute_kappa_confounding_bases()` in IB's `functs.py` implement this formula. `pinv_rcond` controls pseudoinverse cutoffs. For field covariance \(K_k\), `orthogonalize_kappa_field()` applies

\[
P_k=I-K_kA_k(A_k^\mathsf T K_kA_k)^+A_k^\mathsf T,
\qquad z_k^{proj}=P_k z_k.
\]

When matrices have the expected rank, \(A_k^\mathsf T z_k^{proj}=0\). The projection is idempotent in exact arithmetic. It generally changes the field distribution: if \(z_k\sim\mathcal N(0,K_k)\), the projected field has covariance \(P_kK_kP_k^\mathsf T\), which is singular in removed directions. Therefore this method does **not** leave an ordinary unconstrained GP prior unchanged.

`mh_update_delta_k()` keeps the unprojected GP draw as its latent state, but evaluates the likelihood and physical-constraint score on the candidate after applying \(P_k\). The field prior remains on the raw latent GP state, and accepted states are not overwritten by their projection. Saved \(\kappa\) fields and subsequent noise updates use the projected fields. Because \(P_k\) depends on the field covariance, hyperparameter proposals also include the likelihood and constraint change induced by the candidate projection. This defines a latent-GP model with a deterministic projected field in the forward model, rather than a random-walk chain forced onto a singular constrained subspace.

The projection remains fixed during each field update and is recomputed from the candidate covariance during hyperparameter updates. The pseudoinverse rank and `pinv_rcond` therefore determine which directions are removed; the resulting sampler targets the stated latent-GP prior and projected likelihood, not an ordinary unconstrained-GP likelihood.

### Diagnostics

`compute_kappa_confounding_trace()` in `multichain.py` saves off-diagonal sensitivity attribution values. With \(D_k=\operatorname{diag}(G_{:k})\), the trace is based on

\[
B_{jk}=\left[\operatorname{diag}(\kappa_k)G_{:k}\operatorname{pinv}(G)^\mathsf T\right]_{:j}
=\left[\operatorname{pinv}(G)D_k\kappa_k\right]_j,
\quad j\ne k.
\]

The aggregate field overlap diagnostic records norms \(\lVert A_k^\mathsf T\kappa_k\rVert\) before and after projection. These diagnostics are descriptive; a small value alone does not establish correct MCMC targeting.

## 6. Method C: `weighted_sensitivity_projection` with `lambda`

Adding a positive `lambda` selects a separate sensitivity-split sampler, currently restricted in `main()` to exactly \(p=2\). This is not the legacy fieldwise sampler with a different projection: it replaces the field representation, prior, and update kernel. Implementation: `build_sensitivity_split_model()`, `project_sensitivity_split_state()`, and `run_sensitivity_split_sampler()` in [`sensitivity_split.py`](../../frameworks/integrated_delta/sensitivity_split.py).

### Sensitivity-aligned coordinates

For each observation, normalize the two-component sensitivity row:

\[
r_i=\frac{(G_{i1},G_{i2})}{\lVert(G_{i1},G_{i2})\rVert},
\qquad q_i=(r_{i2},-r_{i1}).
\]

Thus \(r_i\) is the local unit direction of output sensitivity in parameter space and \(q_i\) is its unit orthogonal direction. The raw field is decomposed as

\[
\kappa_i^{raw}=c+ r_i m_i+q_i n_i,
\]

where \(c\in\mathbb R^2\) is a constant shift, and \(m,n\in\mathbb R^n\) are scalar fields. In matrix notation the code stores basis matrices \(C,R,Q\) and computes \(u^{raw}=Cc+Rm+Qn\), where \(u=\operatorname{vec}(\kappa)\) uses parameter-major ordering.

### Constructed Gaussian prior

Configured per-parameter hyperpriors initialize shared quantities. Let \(\bar\rho_k=\mathbb E[\rho_k]\) and \(\bar\sigma_k=\mathbb E[\sigma_k]\) under the configured lognormal hyperprior (the code's helper uses \(\exp(\texttt{log\_mu}+\texttt{log\_sigma}^2/2)\)). The initial values are

\[
\ell=\sqrt{\bar\rho_1\bar\rho_2},\qquad
s=\sqrt{\bar\sigma_1\bar\sigma_2},\qquad
\tau=\frac{s}{\sqrt\lambda}.
\]

The shared spatial kernel is \(K_{ij}=\exp(-\lVert x_i-x_j\rVert^2/(2\ell^2))+10^{-8}I\). The latent prior is

\[
c\sim\mathcal N(0,s^2I_2),\quad
m\sim\mathcal N(0,s^2K),\quad
n\sim\mathcal N(0,\tau^2K),
\]

independently. Equivalently,

\[
\Sigma_{raw}=s^2CC^\mathsf T+s^2RKR^\mathsf T+\tau^2QKQ^\mathsf T.
\]

Thus `lambda` downweights the unseen sensitivity-orthogonal field relative to the seen field: increasing \(\lambda\) shrinks its prior standard deviation as \(1/\sqrt\lambda\). The configured per-parameter hyperpriors are **not** sampled as separate \((\rho_k,\sigma_k)\) hyperparameters in this branch. Their means and log-scale spreads construct shared lognormal priors for \(\ell\) and \(s\), and the initial values use the geometric means above. The shared \(\ell\) and \(s\) are then updated by Metropolis steps during MCMC; \(\tau=s/\sqrt\lambda\) follows \(s\). Accordingly, `hyperparameter_trace` is generally not constant. See [`hyperpriors.md`](hyperpriors.md) for normalization, exact prior conversions, and elicitation guidance.

### Projection and induced covariance

The code reuses the sensitivity-confounding bases \(A_1,A_2\) and embeds them into a block constraint matrix \(H\in\mathbb R^{2n\times2}\). It then defines

\[
P=I-\Sigma_{raw}H(H^\mathsf T\Sigma_{raw}H)^+H^\mathsf T,
\quad \kappa=\operatorname{unvec}(P u^{raw}),
\]

with induced covariance \(P\Sigma_{raw}P^\mathsf T\). In exact arithmetic this makes \(H^\mathsf T\operatorname{vec}(\kappa)=0\) when the projected constraints are full rank. This is the prior construction: the sampler proposes the latent \((c,m,n)\) from their Gaussian priors and evaluates the likelihood and physical constraints on projected \(\kappa\).

### pCN updates and noise variance

Each block \(b\in\{c,m,n\}\) is updated with a preconditioned Crank–Nicolson proposal:

\[
b'=\sqrt{1-\beta_b^2}\,b+\beta_b L_b\xi,
\qquad \xi\sim\mathcal N(0,I),\quad L_bL_b^\mathsf T=\operatorname{Cov}(b).
\]

Because this proposal is reversible with respect to the block's Gaussian prior, its MH ratio uses only the likelihood and physical-constraint score difference. `beta` is controlled by `proposal_step_size` and adapted during burn-in toward acceptance 0.35. After the three blocks, \(\sigma^2\) is updated by the exact log-scale slice conditional in `gibbs_sigma2()` with inverse-gamma prior shape/scale 2 and 0.5. Sensitivities, covariance, projection, and \(\lambda\) stay fixed for the chain.

The output quantity called \(\hat n_i\) is computed as

\[
\hat n_i=q_i^\mathsf T(\kappa_i-c).
\]

Because it is computed from projected \(\kappa\), it need not equal the raw latent \(n_i\) exactly; projection can mix components.

**Illustration.** If \(r_i=(1,0)^\mathsf T\) for all \(i\), then \(q_i=(0,-1)^\mathsf T\). The field \(m_i\) varies along parameter 1, which locally changes the output, while \(n_i\) varies along parameter 2, which locally does not. Their prior standard deviations are \(s\) and \(s/\sqrt\lambda\), respectively. The subsequent global projection additionally removes the specified confounding-basis component.

## 7. Physical constraints

`compile_directional_constraints()` resolves configured labels to normalized-coordinate indices and transforms physical endpoint/sign values. `monotonicity_log_penalty()` adds a score to the log target. For a rule that a response \(f\) increase with predictor \(u\), define the signed margin \(g=df/du\) (or adjacent finite-difference slope). For decreasing rules use \(g=-df/du\). A violation is \(v=\max(-g,0)\).

- **Hard mode:** return \(-\infty\) when a violation exceeds the configured numerical tolerance (or a boundary/sign constraint fails). The legacy path makes feasible starting fields using `initialize_hard_constraint_state()`.
- **Soft mode:** add a negative quadratic violation score. For observable monotonicity the code uses `strength * mean(v**2)`; for nonobservable predictor-response slopes it first scales slope violations by predictor range / response standard deviation. Boundary conditions penalize squared error measured in tolerance units. Parameter-sign rules apply to reconstructed physical parameter values.

For application-domain-to-observable constraints, calibrated parameter trajectories are linearly interpolated and checked on a denser grid. For parameter-to-observable constraints, emulator finite differences perturb the calibrated parameter while holding other inputs fixed. Rules between input/domain coordinates use sorted adjacent slopes. `physical_constraints.py` contains the exact branches and scaling. Hard constraints are support restrictions; soft scores are additional likelihood/prior-like factors and are not automatically normalized probabilities.

## 8. Branch comparison

| Branch | Field coordinates | Field prior used by sampler | Orthogonality action | Hyperparameters |
|---|---|---|---|---|
| No orthogonalization | \(\kappa=z\) | Separate GP per parameter | None | Sampled per field |
| `basis_projection` | \(\kappa=Wz\) | Separate GP priors on rotated \(z_k\) | SVD rotation only; no truncation | Sampled per field |
| Weighted, no `lambda` | \(\kappa=z\) | Separate GP priors on per-parameter fields | Covariance-weighted field projection after accepted updates | Sampled per field |
| Weighted with `lambda` | Latent \((c,m,n)\), then \(\kappa=P(Cc+Rm+Qn)\) | New fixed joint Gaussian prior | Joint covariance-weighted projection | Fixed shared values derived from configured hyperprior means |

In the current selector, one `kappa.method` is active at a time. “Weighted plus basis” is not a combined configurable mode. Sensitivity-split requires weighted method enabled, `lambda > 0`, and exactly two calibration parameters.

## 9. Configuration and defaults

Current component syntax (see [`config.json`](../../frameworks/integrated_delta/config.json)):

```json
"orthogonalization_settings": {
  "kappa": {
    "method": "weighted_sensitivity_projection",
    "settings": {
      "enabled": true,
      "theta_epsilon": 1e-4,
      "pinv_rcond": 1e-10,
      "lambda": 10,
      "proposal_step_size": 0.15
    }
  }
}
```

Omit `lambda` for the legacy weighted projection. The selector in `get_kappa_orthogonalization_settings()` returns method, enable flag, derivative step, pseudoinverse cutoff, lambda, proposal scale, and diagnostic cadence. For `basis_projection`, enabled defaults true in component syntax. Weighted method also defaults enabled true. Legacy flat-format keys remain accepted for compatibility.

## 10. Numerical and statistical caveats to check against intent

1. **Reference sensitivity is local and fixed.** The finite-difference Jacobian is at the fixed simulator-mean baseline and does not adapt to posterior \(\theta^*(x)\).
2. **Pseudoinverse rank matters.** Small singular values in \(G\), \(A_k^\mathsf T K A_k\), or \(H^\mathsf T\Sigma H\) affect the effective constrained subspace; `pinv_rcond` is part of the method definition.
3. **Weighted projection is covariance-dependent.** The field and hyperparameter updates evaluate the likelihood after applying the current or proposed covariance-dependent projection. Sensitivity estimates and the pseudoinverse cutoff remain fixed for each chain.
4. **Noise conditional is nonconjugate.** `gibbs_sigma2()` uses a slice sampler because emulator variance is added to \(\sigma^2\); the exact conditional is not inverse-gamma.
5. **Sensitivity-split scope is narrow.** It currently requires two parameters and positive lambda. It fixes the sensitivity basis and covariance using initial hyperprior means rather than sampling the individual hyperparameters.
6. **Soft constraints change the target.** Their penalty magnitude depends on normalized input/output units and the branch-specific scaling described above.
7. **Emulator uncertainty enters observation likelihood.** The predictive variance \(s_i^2\) is added to \(\sigma^2\); constraints score the emulator mean/trajectory rather than an emulator-uncertainty event.
8. **Initialization and chains.** `run_multichain_if_enabled()` creates separate chain configs/directories and seeds; each child execution fits the emulator in its own process. Sensitivity-split starts from its latent Gaussian initialization. See `multichain.py` and `main.py` for operational details.
9. **Burn-in reporting.** Posterior summaries, field plots, and predictive checks use iterations from `burn_in` onward. Full traces remain available for sampler diagnostics and show burn-in.

## 11. Function map

| Mathematical task | Implementation |
|---|---|
| Normalize observed and simulated data | `normalize_observation_data()` — `functs.py` |
| Resolve field hyperpriors and orthogonality settings | `build_kappa_hyperpriors()`, `get_kappa_orthogonalization_settings()` — `functs.py` |
| Fit emulator, fix baseline, choose sampler branch | `main()` — `main.py` |
| Evaluate embedded likelihood | `log_likelihood_embedded()` — `functs.py` |
| Sample observation-noise variance and summarize posterior predictions | `gibbs_sigma2()`, `posterior_predictive_moments()` — `functs.py` |
| Estimate \(G\) and build SVD basis | `compute_kappa_basis()` — `functs.py` |
| Build sensitivity/confounding bases | `compute_kappa_confounding_bases()` — `functs.py` |
| Apply legacy covariance projection | `orthogonalize_kappa_field()` — `functs.py` |
| Legacy field and hyperparameter transitions | `mh_update_delta_k()`, `mh_update_delta_hyperparams()`, `gibbs_sigma2()` — `functs.py` |
| Build joint sensitivity-split Gaussian prior | `build_sensitivity_split_model()` — `sensitivity_split.py` |
| Project split state and compute \(\hat n\) | `project_sensitivity_split_state()` — `sensitivity_split.py` |
| Split pCN sampler | `run_sensitivity_split_sampler()` — `sensitivity_split.py` |
| Compile and score constraints / find feasible start | `compile_directional_constraints()`, `monotonicity_log_penalty()`, `initialize_hard_constraint_state()` — `physical_constraints.py` |
| Per-sample confounding diagnostics and chain workflow | `compute_kappa_confounding_trace()`, `run_multichain_if_enabled()` — `multichain.py` |

## 12. Worked algebra for weighted projection

For one parameter with a single confounding vector \(a\) and covariance \(K\), the projection simplifies to

\[
z^{proj}=z-Ka\frac{a^\mathsf Tz}{a^\mathsf TKa}.
\]

For \(K=I\), \(a=(1,1,0)^\mathsf T\), and \(z=(2,1,0)^\mathsf T\),

\[
z^{proj}=(2,1,0)^\mathsf T-(1,1,0)^\mathsf T\frac{3}{2}
=(0.5,-0.5,0)^\mathsf T,
\]

and \(a^\mathsf Tz^{proj}=0\). With nonidentity \(K\), the removed adjustment is \(Ka\), not generally parallel to \(a\); the covariance controls which field shape is cheapest to remove. This formula is exactly the deterministic projection implemented by `orthogonalize_kappa_field()`, subject to pseudoinverse handling.
