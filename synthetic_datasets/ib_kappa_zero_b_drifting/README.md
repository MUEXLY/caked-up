# IB drifting-kappa benchmark with zero off-diagonal B

Use the IB config at `drifting_zero_offdiagonal_b/config.json`. It has ten observations across \(x\in[0,10]\) and five z levels, plus 50 simulator runs. Both true parameter fields drift across the domain, and the selected calibration baseline \(\theta_0\) differs from the true baseline \(\theta^*_{base}=(1.0,-0.8)\).

The simulator and sensitivities are
\[
\eta(x,z,\theta)=\theta_1J_1(x,z)+\theta_2J_2(x,z)+0.2x,
\quad J_1=1+0.6\sin(2\pi x/10),\quad J_2=zJ_1.
\]

On the ten observation points, define
\[
\tilde J_2=J_2-J_1\frac{J_1^\mathsf TJ_2}{J_1^\mathsf TJ_1},
\qquad
\alpha=\frac{\sum_i J_{1i}\sin(2\pi x_i/10)\tilde J_{2i}}{\sum_i J_{2i}\tilde J_{2i}},
\qquad
\tilde J_1=J_1-J_2\frac{J_2^\mathsf TJ_1}{J_2^\mathsf TJ_2},
\qquad
\beta=\frac{\sum_i J_{2i}\cos(2\pi x_i/10)\tilde J_{1i}}{\sum_i J_{1i}\tilde J_{1i}}.
\]
Then
\[
\kappa_1(x,z)=1.0+0.45\left[\sin(2\pi x/10)-\alpha J_2/J_1\right],
\]
\[
\kappa_2(x,z)=-0.8+0.35\left[\cos(2\pi x/10)-\beta J_1/J_2\right].
\]
This construction makes \(B_{21}=[G^+D_1\kappa_1]_2=0\) and \(B_{12}=[G^+D_2\kappa_2]_1=0\) (up to floating-point tolerance), using the Jacobian columns residualized against each other as required by the Moore-Penrose inverse, while keeping both fields nonconstant. The coefficients are saved in `dataset_metadata.json`; known pointwise values are in `known_kappa.csv`.

The nonzero true parameter baseline ensures \(\theta_0\ne\theta^*\). Observation output uses \(\theta^*=\theta_0+\kappa\), with a small seeded noise term.
