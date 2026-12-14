#!/usr/bin/env python3
"""Generate multivariate-domain IB benchmarks with persistent sensitivities."""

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
from generate_ib_weighted_orthogonality_datasets import (
    CASE_FIELDS,
    IB_CONFIG,
    THETA_MAX,
    THETA_MIN,
    X_MAX,
    X_MIN,
)

DEFAULT_OUTPUT_DIR = ROOT / "synthetic_datasets" / "ib_multivariate_persistent_sensitivity"
Z_MIN = 0.5
Z_MAX = 1.5
N_EXPERIMENTAL_Z_LEVELS = 5

JACOBIAN_CONFIG = [
    {
        "function": "sin",
        "coordinate": "x",
        "scale": 0.6,
        "offset": 1.0,
        "frequency": 2.0 * np.pi / 10.0,
    },
    {
        "function": "sin",
        "coordinate": "x",
        "multiplier_coordinate": "z",
        "scale": -0.6,
        "offset": 1.0,
        "frequency": 2.0 * np.pi / 10.0,
    },
]


def jacobian_sensitivities(domain: np.ndarray) -> np.ndarray:
    domain = np.asarray(domain, dtype=float)
    if domain.ndim != 2 or domain.shape[1] != 2:
        raise ValueError("domain must have columns (x, z)")
    x, z = domain.T
    return np.column_stack((
        1.0 + 0.6 * np.sin(2.0 * np.pi * x / 10.0),
        z * (1.0 - 0.6 * np.sin(2.0 * np.pi * x / 10.0)),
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


def kappa_truth(case: str, domain: np.ndarray) -> np.ndarray:
    domain = np.asarray(domain, dtype=float)
    if domain.ndim != 2 or domain.shape[1] != 2:
        raise ValueError("domain must have columns (x, z)")
    x = domain[:, 0]
    if case == "separable_kappa":
        return np.column_stack((
            0.5 + 0.8 * np.sin(x),
            0.75 - 0.6 * np.cos(0.7 * x),
        ))
    if case == "jacobian_confounded_kappa":
        jacobian = jacobian_sensitivities(domain)
        return np.column_stack((
            0.5 + 0.3 * jacobian[:, 1] / jacobian[:, 0],
            np.full_like(x, 0.75),
        ))
    raise ValueError(f"Unknown synthetic case: {case}")


def _write_config(
    destination: Path,
    case_dir: Path,
    case: str,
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

    cross_validation = config["cross_validation_settings"]
    cross_validation["conduct_cross_validation"] = True
    cross_validation["known_theta_form"] = "custom"
    cross_validation["known_theta_form_params"] = {
        "custom": {
            "baseline": np.asarray(theta_base, dtype=float).tolist(),
            "domain_labels": ["x", "z"],
            "fields": CASE_FIELDS[case],
            "jacobians": JACOBIAN_CONFIG,
        }
    }

    output = config["output_settings"]
    output["figures_path"] = _configured_path(case_dir / "figures")
    output["emulator_sensitivity_reference"] = JACOBIAN_CONFIG
    results = output.setdefault("results_options", {})
    results["results_path"] = _configured_path(case_dir / "results")
    validation = output.setdefault("validation_options", {})
    validation.setdefault("external_validation", {})["enabled"] = False
    figure_options = output.setdefault("figure_options", {})
    for option, value in figure_options.items():
        if isinstance(value, bool):
            figure_options[option] = False
    figure_options["emulator_sensitivity_profiles"] = True
    figure_options["kappa_confounding_trace"] = True

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(config, indent=2) + "\n",
        encoding="utf-8",
    )


def _plot_jacobians(output_dir: Path, z_levels: np.ndarray) -> None:
    x_grid = np.linspace(X_MIN, X_MAX, 501)
    domains = np.asarray([
        [x_value, z_value]
        for z_value in z_levels
        for x_value in x_grid
    ])
    jacobian = jacobian_sensitivities(domains)
    ratio = jacobian[:, 1] / jacobian[:, 0]
    rows = np.column_stack((domains, jacobian, ratio))
    with (output_dir / "jacobian_sensitivities.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(["x", "z", "J1", "J2", "J2_over_J1"])
        writer.writerows(rows)

    figure, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True)
    axes[0].plot(
        x_grid,
        jacobian[: len(x_grid), 0],
        label=r"$J_1(x)=1+0.6\sin(2\pi x/10)$",
    )
    colors = plt.get_cmap("viridis")
    for z_index, z_value in enumerate(z_levels):
        start = z_index * len(x_grid)
        end = start + len(x_grid)
        color = colors(z_index / max(1, len(z_levels) - 1))
        axes[1].plot(
            x_grid,
            jacobian[start:end, 1],
            color=color,
            label=f"z={z_value:.3f}",
        )
        axes[2].plot(
            x_grid,
            ratio[start:end],
            color=color,
            label=f"z={z_value:.3f}",
        )
    axes[0].set_ylabel(r"$J_1$")
    axes[1].set_ylabel(r"$J_2(x,z)$")
    axes[2].set_ylabel(r"$J_2(x,z)/J_1(x)$")
    axes[2].set_xlabel("x")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    figure.suptitle("Analytic emulator sensitivities at experimental z levels")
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
    if n_observations < N_EXPERIMENTAL_Z_LEVELS:
        raise ValueError(
            f"Need at least {N_EXPERIMENTAL_Z_LEVELS} observations to use all z levels"
        )
    if n_simulations < 4:
        raise ValueError("Need at least 4 simulator runs")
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

    design_seed, z_seed, observation_seed, noise_seed = np.random.SeedSequence(
        seed
    ).spawn(4)
    design_rng = np.random.default_rng(design_seed)
    z_rng = np.random.default_rng(z_seed)
    observation_rng = np.random.default_rng(observation_seed)
    noise_rng = np.random.default_rng(noise_seed)

    design = latin_hypercube(n_simulations, 4, design_rng)
    domain_sim = np.column_stack((
        X_MIN + (X_MAX - X_MIN) * design[:, 0],
        Z_MIN + (Z_MAX - Z_MIN) * design[:, 1],
    ))
    theta_sim = THETA_MIN + (THETA_MAX - THETA_MIN) * design[:, 2:]
    theta_base = theta_sim.mean(axis=0)

    x_observations = np.linspace(
        X_MIN, X_MAX, n_observations, endpoint=False
    )
    z_levels = np.sort(
        Z_MIN
        + (Z_MAX - Z_MIN)
        * latin_hypercube(
            N_EXPERIMENTAL_Z_LEVELS, 1, z_rng
        ).reshape(-1)
    )
    z_observations = np.resize(z_levels, n_observations)
    observation_rng.shuffle(z_observations)
    domain_observations = np.column_stack((x_observations, z_observations))
    _plot_jacobians(root, z_levels)

    outputs = {}
    y_sim = simulator_response(domain_sim, theta_sim)
    for case in CASE_FIELDS:
        case_dir = root / case
        if case_dir.exists() and any(case_dir.iterdir()) and not overwrite:
            raise FileExistsError(
                f"Case output directory is not empty: {case_dir}; "
                "pass overwrite=True or choose another path"
            )
        case_dir.mkdir(parents=True, exist_ok=True)

        kappa = kappa_truth(case, domain_observations)
        theta_observations = theta_base + kappa
        y_clean = simulator_response(domain_observations, theta_observations)
        noise_std = noise_fraction * float(np.std(y_clean, ddof=1))
        noise = noise_rng.normal(0.0, noise_std, n_observations)
        y_observations = y_clean + noise

        model = case_dir / "modelData"
        observations = case_dir / "observationData"
        _write_table(
            model / "appDomain.txt",
            ["x", "z"],
            domain_sim,
        )
        _write_table(
            model / "thetaVals.txt",
            ["theta1", "theta2"],
            theta_sim,
        )
        _write_table(
            model / "modelPredictions.txt",
            ["y"],
            y_sim.reshape(-1, 1),
        )
        _write_table(
            observations / "appDomain.txt",
            ["x", "z"],
            domain_observations,
        )
        _write_table(
            observations / "observationData.txt",
            ["y"],
            y_observations.reshape(-1, 1),
        )
        _write_table(
            case_dir / "known_kappa.csv",
            ["x", "z", "theta1_true", "theta2_true", "kappa1", "kappa2"],
            np.column_stack((domain_observations, theta_observations, kappa)),
        )
        _write_table(
            case_dir / "known_observations.csv",
            ["x", "z", "y_clean", "y_observed", "noise"],
            np.column_stack((
                domain_observations,
                y_clean,
                y_observations,
                noise,
            )),
        )
        _write_config(
            case_dir / "config.json",
            case_dir,
            case,
            theta_base,
            seed,
        )
        metadata = {
            "case": case,
            "seed": int(seed),
            "n_observations": int(n_observations),
            "n_simulations": int(n_simulations),
            "domain": {"x": [X_MIN, X_MAX], "z": [Z_MIN, Z_MAX]},
            "experimental_z_levels": z_levels.tolist(),
            "theta_simulation_bounds": [THETA_MIN, THETA_MAX],
            "theta_baseline": theta_base.tolist(),
            "noise_fraction_of_clean_observation_sd": float(noise_fraction),
            "noise_sd": noise_std,
            "simulator": (
                "theta1*(1 + 0.6*sin(2*pi*x/10)) "
                "+ theta2*z*(1 - 0.6*sin(2*pi*x/10)) + 0.2*x"
            ),
            "jacobian": [
                "J1 = 1 + 0.6*sin(2*pi*x/10)",
                "J2 = z*(1 - 0.6*sin(2*pi*x/10))",
            ],
            "kappa_truth": CASE_FIELDS[case],
        }
        (case_dir / "dataset_metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n",
            encoding="utf-8",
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
