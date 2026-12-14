#!/usr/bin/env python3
"""Generate a drifting-kappa IB benchmark with zero off-diagonal B."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from synthetic_problem_generator import _configured_path, _write_table, latin_hypercube
from generate_ib_weighted_orthogonality_datasets import IB_CONFIG

DEFAULT_OUTPUT_DIR = ROOT / "synthetic_datasets" / "ib_kappa_zero_b_drifting"
X_BOUNDS = (0.0, 10.0)
Z_LEVELS = np.linspace(0.8, 1.2, 5)
THETA_BOUNDS = (-4.0, 4.0)
THETA_BASELINE_TRUE = np.array([1.0, -0.8])
X_FREQUENCY = 2.0 * np.pi / 10.0
KAPPA_AMPLITUDES = np.array([0.45, 0.35])


JACOBIAN_CONFIG = [
    {
        "function": "sin",
        "coordinate": "x",
        "offset": 1.0,
        "scale": 0.60,
        "frequency": X_FREQUENCY,
    },
    {
        "function": "sin",
        "coordinate": "x",
        "multiplier_coordinate": "z",
        "offset": 1.0,
        "scale": 0.60,
        "frequency": X_FREQUENCY,
    },
]


def jacobian_sensitivities(domain: np.ndarray) -> np.ndarray:
    domain = np.asarray(domain, dtype=float)
    if domain.ndim != 2 or domain.shape[1] != 2:
        raise ValueError("domain must have columns (x, z)")
    x, z = domain.T
    j1 = 1.0 + 0.60 * np.sin(X_FREQUENCY * x)
    return np.column_stack((j1, z * j1))


def orthogonal_drift_coefficients(domain: np.ndarray) -> tuple[float, float]:
    """Choose ratio terms to make both cross-parameter B projections zero."""
    jacobian = jacobian_sensitivities(domain)
    j1, j2 = jacobian.T
    x = np.asarray(domain, dtype=float)[:, 0]
    sine = np.sin(X_FREQUENCY * x)
    cosine = np.cos(X_FREQUENCY * x)
    j2_orthogonal = j2 - j1 * (np.dot(j1, j2) / np.dot(j1, j1))
    j1_orthogonal = j1 - j2 * (np.dot(j2, j1) / np.dot(j2, j2))
    alpha = float(
        np.dot(j1 * sine, j2_orthogonal)
        / np.dot(j2, j2_orthogonal)
    )
    beta = float(
        np.dot(j2 * cosine, j1_orthogonal)
        / np.dot(j1, j1_orthogonal)
    )
    return alpha, beta


def kappa_truth(
    domain: np.ndarray,
    coefficients: tuple[float, float] | None = None,
) -> np.ndarray:
    """Known drifting corrections relative to the selected theta baseline."""
    domain = np.asarray(domain, dtype=float)
    if domain.ndim != 2 or domain.shape[1] != 2:
        raise ValueError("domain must have columns (x, z)")
    x, z = domain.T
    alpha, beta = (
        orthogonal_drift_coefficients(domain)
        if coefficients is None
        else coefficients
    )
    ratio_21 = jacobian_sensitivities(domain)[:, 1] / (
        jacobian_sensitivities(domain)[:, 0]
    )
    ratio_12 = 1.0 / z
    return np.column_stack((
        THETA_BASELINE_TRUE[0]
        + KAPPA_AMPLITUDES[0]
        * (np.sin(X_FREQUENCY * x) - alpha * ratio_21),
        THETA_BASELINE_TRUE[1]
        + KAPPA_AMPLITUDES[1]
        * (np.cos(X_FREQUENCY * x) - beta * ratio_12),
    ))


def simulator_response(domain: np.ndarray, theta: np.ndarray) -> np.ndarray:
    domain = np.asarray(domain, dtype=float)
    theta = np.asarray(theta, dtype=float)
    if domain.ndim != 2 or domain.shape[1] != 2:
        raise ValueError("domain must have columns (x, z)")
    if theta.shape != (len(domain), 2):
        raise ValueError("theta must have shape (len(domain), 2)")
    jacobian = jacobian_sensitivities(domain)
    return (
        theta[:, 0] * jacobian[:, 0]
        + theta[:, 1] * jacobian[:, 1]
        + 0.2 * domain[:, 0]
    )


def _case_fields(alpha: float, beta: float) -> list[dict]:
    return [
        {
            "offset": float(THETA_BASELINE_TRUE[0]),
            "terms": [
                {
                    "coefficient": float(KAPPA_AMPLITUDES[0]),
                    "function": "sin",
                    "coordinate": "x",
                    "frequency": X_FREQUENCY,
                },
                {
                    "coefficient": float(-KAPPA_AMPLITUDES[0] * alpha),
                    "function": "jacobian_ratio",
                    "numerator": 2,
                    "denominator": 1,
                },
            ],
        },
        {
            "offset": float(THETA_BASELINE_TRUE[1]),
            "terms": [
                {
                    "coefficient": float(KAPPA_AMPLITUDES[1]),
                    "function": "cos",
                    "coordinate": "x",
                    "frequency": X_FREQUENCY,
                },
                {
                    "coefficient": float(-KAPPA_AMPLITUDES[1] * beta),
                    "function": "jacobian_ratio",
                    "numerator": 1,
                    "denominator": 2,
                },
            ],
        },
    ]


def _write_config(
    destination: Path,
    case_dir: Path,
    theta_baseline: np.ndarray,
    fields: list[dict],
    seed: int,
) -> None:
    with IB_CONFIG.open(encoding="utf-8") as stream:
        config = json.load(stream)
    inputs = config["input_settings"]
    inputs["input_delimiter"] = ","
    inputs["input_model_path"] = _configured_path(case_dir / "modelData")
    inputs["input_observations_path"] = _configured_path(
        case_dir / "observationData"
    )
    calibration = config["calibration_settings"]
    calibration["random_seed"] = int(seed)
    orthogonalization = calibration.setdefault(
        "orthogonalization_settings", {}
    ).setdefault("kappa", {})
    orthogonalization["method"] = "weighted_sensitivity_projection"
    orthogonalization.setdefault("settings", {})["enabled"] = True
    calibration["orthogonalization_settings"].pop("delta_eta", None)
    labels = config["label_settings"]
    labels["theta_labels"] = {"theta1": r"\theta_1", "theta2": r"\theta_2"}
    labels["kappa_labels"] = {"kappa1": r"\kappa_1", "kappa2": r"\kappa_2"}
    labels["application_domain_labels"] = {"domain1": "x", "domain2": "z"}
    validation = config["cross_validation_settings"]
    validation["conduct_cross_validation"] = True
    validation["known_theta_form"] = "custom"
    validation["known_theta_form_params"] = {
        "custom": {
            "baseline": np.asarray(theta_baseline, dtype=float).tolist(),
            "domain_labels": ["x", "z"],
            "fields": fields,
            "jacobians": JACOBIAN_CONFIG,
        }
    }
    output = config["output_settings"]
    output["figures_path"] = _configured_path(case_dir / "figures")
    output["emulator_sensitivity_reference"] = JACOBIAN_CONFIG
    output.setdefault("results_options", {})["results_path"] = _configured_path(
        case_dir / "results"
    )
    output.setdefault("validation_options", {}).setdefault(
        "external_validation", {}
    )["enabled"] = False
    figure_options = output.setdefault("figure_options", {})
    for key, value in figure_options.items():
        if isinstance(value, bool):
            figure_options[key] = False
    figure_options["emulator_sensitivity_profiles"] = True
    figure_options["kappa_confounding_trace"] = True
    figure_options["mcmc_diagnostics"] = True
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )


def _plot_truth(
    root: Path,
    observations: np.ndarray,
    coefficients: tuple[float, float],
) -> None:
    x_grid = np.linspace(*X_BOUNDS, 400)
    figure, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    palette = plt.get_cmap("viridis")
    for z_index, z_value in enumerate(Z_LEVELS):
        domain = np.column_stack((x_grid, np.full_like(x_grid, z_value)))
        truth = kappa_truth(domain, coefficients)
        color = palette(z_index / (len(Z_LEVELS) - 1))
        axes[0].plot(x_grid, truth[:, 0], color=color, label=f"z={z_value:.1f}")
        axes[1].plot(x_grid, truth[:, 1], color=color, label=f"z={z_value:.1f}")
        selected = observations[:, 1] == z_value
        if np.any(selected):
            observed_truth = kappa_truth(
                observations[selected], coefficients
            )
            axes[0].scatter(
                observations[selected, 0], observed_truth[:, 0], color=color
            )
            axes[1].scatter(
                observations[selected, 0], observed_truth[:, 1], color=color
            )
    axes[0].set_ylabel(r"$\kappa_1(x,z)$")
    axes[1].set_ylabel(r"$\kappa_2(x,z)$")
    axes[1].set_xlabel("x")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend(ncol=5)
    figure.suptitle("Known drifting kappa fields with zero off-diagonal B")
    figure.tight_layout()
    figure.savefig(root / "known_kappa_fields.png", dpi=180)
    plt.close(figure)


def generate_dataset(
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    n_observations: int = 10,
    n_simulations: int = 50,
    seed: int = 2027,
    noise_fraction: float = 0.01,
    overwrite: bool = False,
) -> Path:
    if n_observations < len(Z_LEVELS):
        raise ValueError(
            f"n_observations must be at least {len(Z_LEVELS)} to cover every z level"
        )
    if n_simulations < 4:
        raise ValueError("n_simulations must be at least four")
    if not np.isfinite(noise_fraction) or noise_fraction < 0:
        raise ValueError("noise_fraction must be finite and non-negative")
    root = Path(output_dir)
    if not root.is_absolute():
        root = ROOT / root
    root = root.resolve()
    if root.exists() and any(root.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Output directory is not empty: {root}; pass overwrite=True "
            "or choose another path"
        )
    root.mkdir(parents=True, exist_ok=True)

    design_seed, observation_seed, noise_seed = np.random.SeedSequence(
        seed
    ).spawn(3)
    design_rng = np.random.default_rng(design_seed)
    observation_rng = np.random.default_rng(observation_seed)
    noise_rng = np.random.default_rng(noise_seed)

    design = latin_hypercube(n_simulations, 4, design_rng)
    domain_sim = np.column_stack((
        X_BOUNDS[0] + np.ptp(X_BOUNDS) * design[:, 0],
        Z_LEVELS[0] + np.ptp(Z_LEVELS) * design[:, 1],
    ))
    theta_sim = THETA_BOUNDS[0] + np.ptp(THETA_BOUNDS) * design[:, 2:]
    theta_baseline = theta_sim.mean(axis=0)

    x_observations = np.linspace(*X_BOUNDS, n_observations)
    z_observations = np.resize(Z_LEVELS, n_observations)
    observation_rng.shuffle(z_observations)
    domain_observations = np.column_stack((x_observations, z_observations))
    observation_rng.shuffle(domain_observations, axis=0)

    alpha, beta = orthogonal_drift_coefficients(domain_observations)
    fields = _case_fields(alpha, beta)
    kappa = kappa_truth(domain_observations)
    theta_true = theta_baseline[None, :] + kappa
    if not np.allclose(theta_baseline, np.zeros(2), atol=1e-12):
        raise RuntimeError("Balanced LHS must center theta0 at the zero vector")

    y_sim = simulator_response(domain_sim, theta_sim)
    y_clean = simulator_response(domain_observations, theta_true)
    noise_sd = noise_fraction * float(np.std(y_clean, ddof=1))
    noise = noise_rng.normal(0.0, noise_sd, n_observations)
    y_observed = y_clean + noise

    case_dir = root / "drifting_zero_offdiagonal_b"
    if case_dir.exists() and any(case_dir.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Case output directory is not empty: {case_dir}; "
            "pass overwrite=True or choose another path"
        )
    model_dir = case_dir / "modelData"
    observation_dir = case_dir / "observationData"
    _write_table(model_dir / "appDomain.txt", ["x", "z"], domain_sim)
    _write_table(model_dir / "thetaVals.txt", ["theta1", "theta2"], theta_sim)
    _write_table(model_dir / "modelPredictions.txt", ["y"], y_sim[:, None])
    _write_table(
        observation_dir / "appDomain.txt", ["x", "z"], domain_observations
    )
    _write_table(
        observation_dir / "observationData.txt", ["y"], y_observed[:, None]
    )
    _write_table(
        case_dir / "known_kappa.csv",
        ["x", "z", "theta0_1", "theta0_2", "theta1_true", "theta2_true", "kappa1", "kappa2"],
        np.column_stack((
            domain_observations,
            np.tile(theta_baseline, (n_observations, 1)),
            theta_true,
            kappa,
        )),
    )
    _write_table(
        case_dir / "known_observations.csv",
        ["x", "z", "y_clean", "y_observed", "noise"],
        np.column_stack((domain_observations, y_clean, y_observed, noise)),
    )
    _write_config(
        case_dir / "config.json",
        case_dir,
        theta_baseline,
        fields,
        seed,
    )
    _plot_truth(root, domain_observations, (alpha, beta))

    jacobian = jacobian_sensitivities(domain_observations)
    inverse = np.linalg.pinv(jacobian)
    b = np.column_stack([
        inverse @ (jacobian[:, parameter] * kappa[:, parameter])
        for parameter in range(2)
    ])
    off_diagonal_b = {
        "B21": float(b[1, 0]),
        "B12": float(b[0, 1]),
    }
    metadata = {
        "case": "drifting_zero_offdiagonal_b",
        "seed": int(seed),
        "n_observations": int(n_observations),
        "observations_per_z": {
            f"{z:.1f}": int(np.count_nonzero(domain_observations[:, 1] == z))
            for z in Z_LEVELS
        },
        "n_simulations": int(n_simulations),
        "domain": {"x": list(X_BOUNDS), "z_levels": Z_LEVELS.tolist()},
        "theta_baseline_selected": theta_baseline.tolist(),
        "theta_true_baseline": THETA_BASELINE_TRUE.tolist(),
        "theta_baseline_offset": (
            THETA_BASELINE_TRUE - theta_baseline
        ).tolist(),
        "noise_fraction_of_clean_observation_sd": float(noise_fraction),
        "noise_sd": noise_sd,
        "simulator": (
            "eta(x,z,theta) = theta1*(1 + 0.6*sin(2*pi*x/10)) "
            "+ theta2*z*(1 + 0.6*sin(2*pi*x/10)) + 0.2*x"
        ),
        "jacobian": [
            "J1(x,z) = 1 + 0.6*sin(2*pi*x/10)",
            "J2(x,z) = z*(1 + 0.6*sin(2*pi*x/10))",
        ],
        "kappa_formula": {
            "alpha": alpha,
            "beta": beta,
            "amplitude1": float(KAPPA_AMPLITUDES[0]),
            "amplitude2": float(KAPPA_AMPLITUDES[1]),
            "kappa1": (
                "theta_true_baseline_1 + 0.45*(sin(2*pi*x/10) "
                "- alpha*J2/J1)"
            ),
            "kappa2": (
                "theta_true_baseline_2 + 0.35*(cos(2*pi*x/10) "
                "- beta*J1/J2)"
            ),
            "construction": (
                "alpha and beta are computed against the opposite Jacobian "
                "column residualized against the target column, matching the "
                "off-diagonal coordinates of the Moore-Penrose inverse."
            ),
        },
        "expected_off_diagonal_B": off_diagonal_b,
        "max_absolute_off_diagonal_B": max(
            abs(off_diagonal_b["B21"]), abs(off_diagonal_b["B12"])
        ),
        "interpretation": (
            "theta0 is the selected simulator-parameter mean, while true "
            "theta* has a distinct baseline and both kappa fields drift over "
            "the application domain. The drift is constructed to have zero "
            "cross-parameter sensitivity attribution on the observation grid."
        ),
    }
    (case_dir / "dataset_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    readme = r"""# IB drifting-kappa benchmark with zero off-diagonal B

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
"""
    (root / "README.md").write_text(readme, encoding="utf-8")
    return case_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--n-observations", type=int, default=10)
    parser.add_argument("--n-simulations", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--noise-fraction", type=float, default=0.01)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    result = generate_dataset(
        args.output_dir,
        n_observations=args.n_observations,
        n_simulations=args.n_simulations,
        seed=args.seed,
        noise_fraction=args.noise_fraction,
        overwrite=args.overwrite,
    )
    print(f"Dataset: {result}")
    print(f"Description: {Path(args.output_dir) / 'README.md'}")


if __name__ == "__main__":
    main()
