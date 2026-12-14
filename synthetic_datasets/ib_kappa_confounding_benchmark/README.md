# IB kappa-kappa confounding benchmark

The application domain is \(x\in[0,10]\), \(z\in\{0.8,0.9,1.0,1.1,1.2\}\), with calibration parameters \(\theta_1,\theta_2\in[-4,4]\). The simulator is

\[
\eta(x,z,\theta)=
\theta_1\left(1+0.6\sin(2\pi x/10)\right)
+\theta_2 z\left(1+0.6\sin(2\pi x/10)\right)+0.2x.
\]

Therefore \(J_1=1+0.6\sin(2\pi x/10)\) and \(J_2=zJ_1\). The ten observations span the full x range and assign two observations to each of the five z levels. Across the domain grid the sensitivities have correlation approximately 0.94: they are strongly correlated, but z variation preserves full rank.

**Strongly confounded case:**
\[
\kappa_1(x,z)=0.30z=0.30\frac{J_2}{J_1},\qquad
\kappa_2(x,z)=-\frac{0.25}{z}=-0.25\frac{J_1}{J_2}.
\]
Hence \(J_1\kappa_1=0.30J_2\) and \(J_2\kappa_2=-0.25J_1\). The entire correction is observationally equivalent to shifting \(\theta_1\) by \(-0.25\) and \(\theta_2\) by \(0.30\). Expected off-diagonal attribution is \(B_{21}=0.30\), \(B_{12}=-0.25\). This is intentionally non-identifiable: use it to test whether a method removes kappa-kappa confounding, not whether it recovers the true pointwise fields.

**Orthogonal control:** \(\kappa_1=0.30\), \(\kappa_2=-0.25\). This is a constant parameter shift and has zero off-diagonal \(B\).

Each case contains an IB-ready config, simulator and observation tables, known fields, clean/noisy observation CSVs, and analytic sensitivity plots. `strongly_confounded/dataset_metadata.json` records the design and expected diagnostics.
