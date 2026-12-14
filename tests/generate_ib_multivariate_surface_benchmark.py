#!/usr/bin/env python3
"""Generate a small cross-validation benchmark with known x-z kappa surfaces."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from synthetic_problem_generator import _configured_path, _write_table, latin_hypercube
from generate_ib_weighted_orthogonality_datasets import IB_CONFIG

DEFAULT_OUTPUT_DIR = ROOT / "synthetic_datasets" / "ib_multivariate_surface_truth"
X_BOUNDS = (0.0, 10.0)
Z_BOUNDS = (0.8, 1.2)
THETA_BOUNDS = (-4.0, 4.0)
THETA_BASELINE_TRUE = np.array([0.8, -0.5])
X_FREQUENCY = 2.0 * np.pi / (X_BOUNDS[1] - X_BOUNDS[0])
Z_FREQUENCY = 2.0 * np.pi / (Z_BOUNDS[1] - Z_BOUNDS[0])


def kappa_truth(domain: np.ndarray) -> np.ndarray:
    """Return two known fields with distinct x and z dependence."""
    domain = np.asarray(domain, dtype=float)
    if domain.ndim != 2 or domain.shape[1] != 2:
        raise ValueError("domain must have columns (x, z)")
    x, z = domain.T
    z_phase = Z_FREQUENCY * (z - Z_BOUNDS[0])
    return np.column_stack((
        THETA_BASELINE_TRUE[0]
        + 0.35 * np.sin(X_FREQUENCY * x)
        + 0.25 * np.sin(z_phase),
        THETA_BASELINE_TRUE[1]
        + 0.30 * np.cos(X_FREQUENCY * x)
        - 0.20 * np.cos(z_phase),
    ))


def simulator_response(domain: np.ndarray, theta: np.ndarray) -> np.ndarray:
    domain = np.asarray(domain, dtype=float)
    theta = np.asarray(theta, dtype=float)
    if domain.ndim != 2 or domain.shape[1] != 2:
        raise ValueError("domain must have columns (x, z)")
    if theta.shape != (len(domain), 2):
        raise ValueError("theta must have shape (len(domain), 2)")
    x, z = domain.T
    j1 = 1.0 + 0.5 * np.sin(X_FREQUENCY * x)
    j2 = z * (1.0 + 0.3 * np.cos(X_FREQUENCY * x))
    return theta[:, 0] * j1 + theta[:, 1] * j2 + 0.2 * x


def known_theta_configuration() -> dict:
    return {
        "baseline": THETA_BASELINE_TRUE.tolist(),
        "domain_labels": ["x", "z"],
        "fields": [
            {
                "offset": 0.0,
                "terms": [
                    {
                        "coefficient": 0.35,
                        "function": "sin",
                        "coordinate": "x",
                        "frequency": float(X_FREQUENCY),
                    },
                    {
                        "coefficient": 0.25,
                        "function": "sin",
                        "coordinate": "z",
                        "frequency": float(Z_FREQUENCY),
                        "phase": float(-Z_FREQUENCY * Z_BOUNDS[0]),
                    },
                ],
            },
            {
                "offset": 0.0,
                "terms": [
                    {
                        "coefficient": 0.30,
                        "function": "cos",
                        "coordinate": "x",
                        "frequency": float(X_FREQUENCY),
                    },
                    {
                        "coefficient": -0.20,
                        "function": "cos",
                        "coordinate": "z",
                        "frequency": float(Z_FREQUENCY),
                        "phase": float(-Z_FREQUENCY * Z_BOUNDS[0]),
                    },
                ],
            },
        ],
    }


def _write_config(path: Path, case_dir: Path, theta_baseline: np.ndarray, seed: int) -> None:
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
    for field in config["hyperprior_settings"]["kappa_fields"].values():
        field["rho"]["log_mu"] = -2.0
        field["rho"]["log_sigma"] = 0.75
    labels = config["label_settings"]
    labels["theta_labels"] = {"theta1": r"\theta_1", "theta2": r"\theta_2"}
    labels["kappa_labels"] = {"kappa1": r"\kappa_1", "kappa2": r"\kappa_2"}
    labels["application_domain_labels"] = {"domain1": "x", "domain2": "z"}
    validation = config["cross_validation_settings"]
    validation["conduct_cross_validation"] = True
    validation["known_theta_form"] = "custom"
    validation["known_theta_form_params"] = {
        "custom": {
            **known_theta_configuration(),
            "baseline": (
                np.asarray(theta_baseline, dtype=float)
                + THETA_BASELINE_TRUE
            ).tolist(),
        }
    }
    validation["true_response_surface_path"] = _configured_path(
        case_dir / "known_response_surface.csv"
    ).rstrip("/")
    output = config["output_settings"]
    output["figures_path"] = _configured_path(case_dir / "figures")
    output.setdefault("results_options", {})["results_path"] = _configured_path(
        case_dir / "results"
    )
    surface_settings = output.setdefault("multivariate_surface_settings", {})
    surface_settings.update({
        "enabled": True,
        "individual_chain_plots": True,
        "show_true_kappa": True,
        "show_true_response": True,
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def generate_dataset(
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    n_observations: int = 10,
    n_simulations: int = 50,
    seed: int = 2028,
    noise_fraction: float = 0.01,
    overwrite: bool = False,
) -> Path:
    if n_observations < 5:
        raise ValueError("n_observations must be at least five to span z")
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
    case_dir = root / "x_z_dependent_kappa"
    if case_dir.exists() and any(case_dir.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Case output directory is not empty: {case_dir}; "
            "pass overwrite=True or choose another path"
        )
    root.mkdir(parents=True, exist_ok=True)
    design_rng, observation_rng, noise_rng = (
        np.random.default_rng(child)
        for child in np.random.SeedSequence(seed).spawn(3)
    )

    design = latin_hypercube(n_simulations, 4, design_rng)
    domain_sim = np.column_stack((
        X_BOUNDS[0] + np.ptp(X_BOUNDS) * design[:, 0],
        Z_BOUNDS[0] + np.ptp(Z_BOUNDS) * design[:, 1],
    ))
    theta_sim = THETA_BOUNDS[0] + np.ptp(THETA_BOUNDS) * design[:, 2:]
    theta_baseline = theta_sim.mean(axis=0)

    x_observation = np.linspace(*X_BOUNDS, n_observations, endpoint=False)
    z_observation = np.resize(np.linspace(*Z_BOUNDS, 5), n_observations)
    observation_rng.shuffle(z_observation)
    domain_observation = np.column_stack((x_observation, z_observation))
    observation_rng.shuffle(domain_observation, axis=0)
    kappa = kappa_truth(domain_observation)
    theta_true = theta_baseline[None, :] + kappa
    y_sim = simulator_response(domain_sim, theta_sim)
    y_clean = simulator_response(domain_observation, theta_true)
    noise_sd = noise_fraction * float(np.std(y_clean, ddof=1))
    noise = noise_rng.normal(0.0, noise_sd, n_observations)
    y_observed = y_clean + noise

    _write_table(case_dir / "modelData" / "appDomain.txt", ["x", "z"], domain_sim)
    _write_table(case_dir / "modelData" / "thetaVals.txt", ["theta1", "theta2"], theta_sim)
    _write_table(
        case_dir / "modelData" / "modelPredictions.txt", ["y"], y_sim[:, None]
    )
    _write_table(
        case_dir / "observationData" / "appDomain.txt",
        ["x", "z"],
        domain_observation,
    )
    _write_table(
        case_dir / "observationData" / "observationData.txt",
        ["y"],
        y_observed[:, None],
    )
    _write_table(
        case_dir / "known_kappa.csv",
        ["x", "z", "theta0_1", "theta0_2", "theta_true_1", "theta_true_2", "kappa1", "kappa2"],
        np.column_stack((
            domain_observation,
            np.tile(theta_baseline, (n_observations, 1)),
            theta_true,
            kappa,
        )),
    )
    _write_table(
        case_dir / "known_observations.csv",
        ["x", "z", "y_clean", "y_observed", "noise"],
        np.column_stack((domain_observation, y_clean, y_observed, noise)),
    )
    truth_x = np.linspace(*X_BOUNDS, 80)
    truth_z = np.linspace(*Z_BOUNDS, 80)
    truth_mesh_x, truth_mesh_z = np.meshgrid(truth_x, truth_z, indexing="ij")
    truth_domain = np.column_stack((
        truth_mesh_x.ravel(), truth_mesh_z.ravel()
    ))
    truth_theta = theta_baseline[None, :] + kappa_truth(truth_domain)
    true_response = simulator_response(truth_domain, truth_theta)
    _write_table(
        case_dir / "known_response_surface.csv",
        ["x", "z", "true_response"],
        np.column_stack((truth_domain, true_response)),
    )
    _write_config(case_dir / "config.json", case_dir, theta_baseline, seed)
    metadata = {
        "case": "x_z_dependent_kappa",
        "seed": int(seed),
        "n_observations": int(n_observations),
        "n_simulations": int(n_simulations),
        "domain": {"x": list(X_BOUNDS), "z": list(Z_BOUNDS)},
        "theta_baseline_selected": theta_baseline.tolist(),
        "theta_baseline_true": THETA_BASELINE_TRUE.tolist(),
        "kappa_formulas": [
            "kappa1(x,z) = 0.8 + 0.35*sin(2*pi*x/10) + 0.25*sin(2*pi*(z-0.8)/0.4)",
            "kappa2(x,z) = -0.5 + 0.30*cos(2*pi*x/10) - 0.20*cos(2*pi*(z-0.8)/0.4)",
        ],
        "simulator": (
            "eta(x,z,theta) = theta1*(1 + 0.5*sin(2*pi*x/10)) "
            "+ theta2*z*(1 + 0.3*cos(2*pi*x/10)) + 0.2*x"
        ),
        "noise_fraction_of_clean_observation_sd": float(noise_fraction),
        "noise_sd": noise_sd,
    }
    (case_dir / "dataset_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return case_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--n-observations", type=int, default=10)
    parser.add_argument("--n-simulations", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2028)
    parser.add_argument("--noise-fraction", type=float, default=0.01)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    print(generate_dataset(
        args.output_dir,
        n_observations=args.n_observations,
        n_simulations=args.n_simulations,
        seed=args.seed,
        noise_fraction=args.noise_fraction,
        overwrite=args.overwrite,
    ))


if __name__ == "__main__":
    main()
