#!/usr/bin/env python3
"""Generate IB datasets with persistent, varying theta sensitivities."""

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

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from synthetic_problem_generator import ROOT, _configured_path, _write_table, latin_hypercube


DEFAULT_OUTPUT_DIR = ROOT / "synthetic_datasets" / "ib_persistent_sensitivity"
IB_CONFIG = ROOT / "frameworks" / "integrated_delta" / "config.json"
X_MIN = 0.0
X_MAX = 10.0
THETA_MIN = -4.0
THETA_MAX = 4.0
CASE_FIELDS = {
    "separable_kappa": [
        {
            "offset": 0.5,
            "terms": [{"coefficient": 0.8, "function": "sin", "frequency": 1.0}],
        },
        {
            "offset": 0.75,
            "terms": [{"coefficient": -0.6, "function": "cos", "frequency": 0.7}],
        },
    ],
    "jacobian_confounded_kappa": [
        {
            "offset": 0.5,
            "terms": [
                {
                    "coefficient": 0.3,
                    "function": "jacobian_ratio",
                    "numerator": 2,
                    "denominator": 1,
                }
            ],
        },
        {"offset": 0.75, "terms": []},
    ],
}
JACOBIAN_CONFIG = [
    {
        "function": "sin",
        "scale": 0.6,
        "offset": 1.0,
        "frequency": 2.0 * np.pi / 10.0,
    },
    {
        "function": "sin",
        "scale": -0.6,
        "offset": 1.0,
        "frequency": 2.0 * np.pi / 10.0,
    },
]


def simulator_response(x: np.ndarray, theta: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float).reshape(-1)
    theta = np.asarray(theta, dtype=float)
    if theta.shape != (len(x), 2):
        raise ValueError("theta must have shape (len(x), 2)")
    jacobian = jacobian_sensitivities(x)
    return (
        theta[:, 0] * jacobian[:, 0]
        + theta[:, 1] * jacobian[:, 1]
        + 0.2 * x
    )


def jacobian_sensitivities(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float).reshape(-1)
    return np.column_stack(
        (
            1.0 + 0.6 * np.sin(2.0 * np.pi * x / 10.0),
            1.0 - 0.6 * np.sin(2.0 * np.pi * x / 10.0),
        )
    )


def kappa_truth(case: str, x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float).reshape(-1)
    if case == "separable_kappa":
        return np.column_stack(
            (0.5 + 0.8 * np.sin(x), 0.75 - 0.6 * np.cos(0.7 * x))
        )
    if case == "jacobian_confounded_kappa":
        jacobian = jacobian_sensitivities(x)
        return np.column_stack(
            (0.5 + 0.3 * jacobian[:, 1] / jacobian[:, 0], np.full_like(x, 0.75))
        )
    raise ValueError(f"Unknown synthetic case: {case}")


def _write_config(
    destination: Path,
    case_dir: Path,
    theta_base: np.ndarray,
    seed: int,
) -> None:
    with IB_CONFIG.open(encoding="utf-8") as stream:
        config = json.load(stream)
    input_settings = config["input_settings"]
    input_settings["input_delimiter"] = ","
    input_settings["input_model_path"] = _configured_path(case_dir / "modelData")
    input_settings["input_observations_path"] = _configured_path(
        case_dir / "observationData"
    )

    calibration = config["calibration_settings"]
    calibration["random_seed"] = int(seed)
    orthogonalization_settings = calibration.setdefault(
        "orthogonalization_settings", {}
    )
    orthogonalization_settings.pop("delta_eta", None)
    orthogonalization = orthogonalization_settings.setdefault("kappa", {})
    orthogonalization["method"] = "weighted_sensitivity_projection"
    orthogonalization.setdefault("settings", {})["enabled"] = True

    labels = config["label_settings"]
    labels["theta_labels"] = {"theta1": r"\theta_1", "theta2": r"\theta_2"}
    labels["kappa_labels"] = {"kappa1": r"\kappa_1", "kappa2": r"\kappa_2"}

    cross_validation = config["cross_validation_settings"]
    cross_validation["conduct_cross_validation"] = True
    cross_validation["known_theta_form"] = "custom"
    cross_validation["known_theta_form_params"] = {
        "custom": {
            "baseline": np.asarray(theta_base, dtype=float).tolist(),
            "fields": CASE_FIELDS[destination.parent.name],
            "jacobians": JACOBIAN_CONFIG,
        }
    }

    output = config["output_settings"]
    output["figures_path"] = _configured_path(case_dir / "figures")
    output["emulator_sensitivity_reference"] = JACOBIAN_CONFIG
    results = output.setdefault("results_options", {})
    results["results_path"] = _configured_path(case_dir / "results")
    for option in (
        "emulator_sensitivity_pca",
        "emulator_sensitivity_boxplot",
        "kappa_hyperprior_sensitivity",
        "holdout_sensitivity",
        "holdout_predictions",
        "holdout_nrmse_sensitivity",
    ):
        output.setdefault("figure_options", {})[option] = False
    output["figure_options"]["emulator_sensitivity_profiles"] = True

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def _plot_jacobians(output_dir: Path, x: np.ndarray) -> None:
    jacobian = jacobian_sensitivities(x)
    ratio = jacobian[:, 1] / jacobian[:, 0]
    with (output_dir / "jacobian_sensitivities.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(["x", "J1", "J2", "J2_over_J1"])
        writer.writerows(np.column_stack((x, jacobian, ratio)))

    figure, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
    axes[0].plot(
        x,
        jacobian[:, 0],
        label=r"$J_1(x)=1+0.6\sin(2\pi x/10)$",
    )
    axes[0].set_ylabel(r"$J_1$")
    axes[1].plot(
        x,
        jacobian[:, 1],
        color="tab:orange",
        label=r"$J_2(x)=1-0.6\sin(2\pi x/10)$",
    )
    axes[1].set_ylabel(r"$J_2$")
    axes[2].plot(
        x,
        ratio,
        color="tab:green",
        label=r"$J_2(x)/J_1(x)$",
    )
    axes[2].set_ylabel(r"$J_2/J_1$")
    axes[2].set_xlabel("x")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    figure.suptitle("Analytic emulator sensitivities over the input domain")
    figure.tight_layout()
    figure.savefig(output_dir / "jacobian_sensitivities.png", dpi=180)
    plt.close(figure)


def generate_datasets(
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    n_observations: int = 10,
    n_simulations: int = 100,
    seed: int = 2025,
    noise_fraction: float = 0.03,
    overwrite: bool = False,
) -> dict[str, Path]:
    if n_observations < 3 or n_simulations < 4:
        raise ValueError("Need at least 3 observations and 4 simulations")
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

    design_rng, noise_rng = (
        np.random.default_rng(child)
        for child in np.random.SeedSequence(seed).spawn(2)
    )
    unit_design = latin_hypercube(n_simulations, 3, design_rng)
    x_sim = X_MIN + (X_MAX - X_MIN) * unit_design[:, 0]
    theta_sim = THETA_MIN + (THETA_MAX - THETA_MIN) * unit_design[:, 1:]
    theta_base = theta_sim.mean(axis=0)
    x_observations = np.linspace(X_MIN, X_MAX, n_observations)

    dense_x = np.linspace(X_MIN, X_MAX, 501)
    _plot_jacobians(root, dense_x)
    outputs = {}
    for case in CASE_FIELDS:
        case_dir = root / case
        if case_dir.exists() and any(case_dir.iterdir()) and not overwrite:
            raise FileExistsError(
                f"Case output directory is not empty: {case_dir}; "
                "pass overwrite=True or choose another path"
            )
        case_dir.mkdir(parents=True, exist_ok=True)

        kappa = kappa_truth(case, x_observations)
        theta_observations = theta_base + kappa
        y_sim = simulator_response(x_sim, theta_sim)
        y_clean = simulator_response(x_observations, theta_observations)
        noise_std = noise_fraction * float(np.std(y_clean, ddof=1))
        noise = noise_rng.normal(0.0, noise_std, n_observations)
        y_observations = y_clean + noise

        model = case_dir / "modelData"
        observations = case_dir / "observationData"
        _write_table(model / "appDomain.txt", ["x"], x_sim.reshape(-1, 1))
        _write_table(model / "thetaVals.txt", ["theta1", "theta2"], theta_sim)
        _write_table(
            model / "modelPredictions.txt", ["y"], y_sim.reshape(-1, 1)
        )
        _write_table(
            observations / "appDomain.txt",
            ["x"],
            x_observations.reshape(-1, 1),
        )
        _write_table(
            observations / "observationData.txt",
            ["y"],
            y_observations.reshape(-1, 1),
        )
        _write_table(
            case_dir / "known_kappa.csv",
            ["x", "theta1_true", "theta2_true", "kappa1", "kappa2"],
            np.column_stack((x_observations, theta_observations, kappa)),
        )
        _write_table(
            case_dir / "known_observations.csv",
            ["x", "y_clean", "y_observed", "noise"],
            np.column_stack((x_observations, y_clean, y_observations, noise)),
        )
        _write_config(case_dir / "config.json", case_dir, theta_base, seed)
        metadata = {
            "case": case,
            "seed": int(seed),
            "n_observations": int(n_observations),
            "n_simulations": int(n_simulations),
            "domain": [X_MIN, X_MAX],
            "theta_simulation_bounds": [THETA_MIN, THETA_MAX],
            "theta_baseline": theta_base.tolist(),
            "noise_fraction_of_clean_observation_sd": float(noise_fraction),
            "noise_sd": noise_std,
            "simulator": (
                "theta1*(1 + 0.6*sin(2*pi*x/10)) "
                "+ theta2*(1 - 0.6*sin(2*pi*x/10)) + 0.2*x"
            ),
            "jacobian": [
                "1 + 0.6*sin(2*pi*x/10)",
                "1 - 0.6*sin(2*pi*x/10)",
            ],
            "kappa_truth": CASE_FIELDS[case],
        }
        (case_dir / "dataset_metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        outputs[case] = case_dir
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--n-observations", type=int, default=10)
    parser.add_argument("--n-simulations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--noise-fraction", type=float, default=0.03)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    outputs = generate_datasets(
        args.output_dir,
        n_observations=args.n_observations,
        n_simulations=args.n_simulations,
        seed=args.seed,
        noise_fraction=args.noise_fraction,
        overwrite=args.overwrite,
    )
    for case, path in outputs.items():
        print(f"{case}: {path}")
    print(f"Jacobian plot: {Path(args.output_dir) / 'jacobian_sensitivities.png'}")


if __name__ == "__main__":
    main()
