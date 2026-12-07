#!/usr/bin/env python3
"""Generate a paired IB benchmark for detecting kappa-kappa confounding."""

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

DEFAULT_OUTPUT_DIR = ROOT / "synthetic_datasets" / "ib_kappa_confounding_benchmark"
X_BOUNDS = (0.0, 10.0)
Z_LEVELS = np.linspace(0.8, 1.2, 5)
THETA_BOUNDS = (-4.0, 4.0)
X_FREQUENCY = 2.0 * np.pi / 10.0
CASE_NAMES = ("strongly_confounded", "orthogonal_control")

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

CASE_FIELDS = {
    "strongly_confounded": [
        {
            "offset": 0.0,
            "terms": [
                {
                    "coefficient": 0.30,
                    "function": "jacobian_ratio",
                    "numerator": 2,
                    "denominator": 1,
                }
            ],
        },
        {
            "offset": 0.0,
            "terms": [
                {
                    "coefficient": -0.25,
                    "function": "jacobian_ratio",
                    "numerator": 1,
                    "denominator": 2,
                }
            ],
        },
    ],
    "orthogonal_control": [
        {"offset": 0.30, "terms": []},
        {"offset": -0.25, "terms": []},
    ],
}


def jacobian_sensitivities(domain: np.ndarray) -> np.ndarray:
    """Analytic sensitivities for eta with parameter columns theta1 and theta2."""
    domain = np.asarray(domain, dtype=float)
    if domain.ndim != 2 or domain.shape[1] != 2:
        raise ValueError("domain must have columns (x, z)")
    x, z = domain.T
    j1 = 1.0 + 0.60 * np.sin(X_FREQUENCY * x)
    j2 = z * j1
    return np.column_stack((j1, j2))


def simulator_response(domain: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Evaluate eta(x,z,theta) = theta1*J1 + theta2*J2 + 0.2*x."""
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
    """Return known parameter-correction fields for one benchmark case."""
    domain = np.asarray(domain, dtype=float)
    if domain.ndim != 2 or domain.shape[1] != 2:
        raise ValueError("domain must have columns (x, z)")
    if case == "strongly_confounded":
        z = domain[:, 1]
        return np.column_stack((0.30 * z, -0.25 / z))
    if case == "orthogonal_control":
        return np.tile([0.30, -0.25], (len(domain), 1))
    raise ValueError(f"Unknown benchmark case: {case}")


def _write_config(
    destination: Path,
    case_dir: Path,
    case: str,
    theta_baseline: np.ndarray,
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
            "baseline": np.asarray(theta_baseline, dtype=float).tolist(),
            "domain_labels": ["x", "z"],
            "fields": CASE_FIELDS[case],
            "jacobians": JACOBIAN_CONFIG,
        }
    }

    output = config["output_settings"]
    output["figures_path"] = _configured_path(case_dir / "figures")
    output["emulator_sensitivity_reference"] = JACOBIAN_CONFIG
    output.setdefault("results_options", {})["results_path"] = _configured_path(
        case_dir / "results"
    )
    validation = output.setdefault("validation_options", {})
    validation.setdefault("external_validation", {})["enabled"] = False
    figure_options = output.setdefault("figure_options", {})
    for option, value in figure_options.items():
        if isinstance(value, bool):
            figure_options[option] = False
    figure_options["emulator_sensitivity_profiles"] = True
    figure_options["kappa_confounding_trace"] = True
    figure_options["mcmc_diagnostics"] = True

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(config, indent=2) + "\n",
        encoding="utf-8",
    )


def _write_sensitivity_diagnostics(output_dir: Path) -> float:
    x_grid = np.linspace(*X_BOUNDS, 501)
    grid = np.asarray([
        [x, z] for z in Z_LEVELS for x in x_grid
    ])
    jacobian = jacobian_sensitivities(grid)
    correlation = float(np.corrcoef(jacobian.T)[0, 1])
    rows = np.column_stack((grid, jacobian, jacobian[:, 1] / jacobian[:, 0]))
    with (output_dir / "jacobian_sensitivities.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(["x", "z", "J1", "J2", "J2_over_J1"])
        writer.writerows(rows)

    figure, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True)
    colors = plt.get_cmap("viridis")
    for z_index, z_value in enumerate(Z_LEVELS):
        start = z_index * len(x_grid)
        end = start + len(x_grid)
        color = colors(z_index / (len(Z_LEVELS) - 1))
        axes[0].plot(
            x_grid, jacobian[start:end, 0], color=color, label=f"z={z_value:.1f}"
        )
        axes[1].plot(
            x_grid, jacobian[start:end, 1], color=color, label=f"z={z_value:.1f}"
        )
        axes[2].plot(
            x_grid,
            jacobian[start:end, 1] / jacobian[start:end, 0],
            color=color,
            label=f"z={z_value:.1f}",
        )
    axes[0].set_ylabel(r"$J_1(x,z)$")
    axes[1].set_ylabel(r"$J_2(x,z)$")
    axes[2].set_ylabel(r"$J_2/J_1$")
    axes[2].set_xlabel("x")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend(ncol=5)
    figure.suptitle(
        f"Analytic sensitivities (correlation={correlation:.3f})"
    )
    figure.tight_layout()
    figure.savefig(output_dir / "jacobian_sensitivities.png", dpi=180)
    plt.close(figure)
    return correlation


def generate_datasets(
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    n_observations: int = 10,
    n_simulations: int = 50,
    seed: int = 2026,
    noise_fraction: float = 0.01,
    overwrite: bool = False,
) -> dict[str, Path]:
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

    x_observation_levels = np.linspace(
        X_BOUNDS[0], X_BOUNDS[1], n_observations
    )
    z_observations = np.resize(Z_LEVELS, n_observations)
    observation_rng.shuffle(z_observations)
    domain_observations = np.column_stack((
        x_observation_levels,
        z_observations,
    ))
    observation_rng.shuffle(domain_observations, axis=0)

    correlation = _write_sensitivity_diagnostics(root)
    y_sim = simulator_response(domain_sim, theta_sim)
    outputs = {}
    for case in CASE_NAMES:
        case_dir = root / case
        if case_dir.exists() and any(case_dir.iterdir()) and not overwrite:
            raise FileExistsError(
                f"Case output directory is not empty: {case_dir}; "
                "pass overwrite=True or choose another path"
            )
        case_dir.mkdir(parents=True, exist_ok=True)

        kappa = kappa_truth(case, domain_observations)
        theta_observations = theta_baseline + kappa
        y_clean = simulator_response(domain_observations, theta_observations)
        noise_std = noise_fraction * float(np.std(y_clean, ddof=1))
        noise = noise_rng.normal(0.0, noise_std, len(y_clean))
        y_observed = y_clean + noise

        model_dir = case_dir / "modelData"
        observation_dir = case_dir / "observationData"
        _write_table(model_dir / "appDomain.txt", ["x", "z"], domain_sim)
        _write_table(
            model_dir / "thetaVals.txt", ["theta1", "theta2"], theta_sim
        )
        _write_table(
            model_dir / "modelPredictions.txt", ["y"], y_sim[:, None]
        )
        _write_table(
            observation_dir / "appDomain.txt",
            ["x", "z"],
            domain_observations,
        )
        _write_table(
            observation_dir / "observationData.txt", ["y"], y_observed[:, None]
        )
        _write_table(
            case_dir / "known_kappa.csv",
            ["x", "z", "theta1_true", "theta2_true", "kappa1", "kappa2"],
            np.column_stack((domain_observations, theta_observations, kappa)),
        )
        _write_table(
            case_dir / "known_observations.csv",
            ["x", "z", "y_clean", "y_observed", "noise"],
            np.column_stack((domain_observations, y_clean, y_observed, noise)),
        )
        _write_config(
            case_dir / "config.json",
            case_dir,
            case,
            theta_baseline,
            seed,
        )

        expected_b = (
            {"B21": 0.30, "B12": -0.25}
            if case == "strongly_confounded"
            else {"B21": 0.0, "B12": 0.0}
        )
        effective_theta_shift = (
            [-0.25, 0.30]
            if case == "strongly_confounded"
            else [0.30, -0.25]
        )
        metadata = {
            "case": case,
            "seed": int(seed),
            "domain": {
                "x": list(X_BOUNDS),
                "z_levels": Z_LEVELS.tolist(),
            },
            "n_observations": int(len(domain_observations)),
            "observations_per_z": {
                f"{z:.1f}": int(np.count_nonzero(domain_observations[:, 1] == z))
                for z in Z_LEVELS
            },
            "n_simulations": int(n_simulations),
            "theta_simulation_bounds": list(THETA_BOUNDS),
            "theta_baseline": theta_baseline.tolist(),
            "noise_fraction_of_clean_observation_sd": float(noise_fraction),
            "noise_sd": noise_std,
            "jacobian_correlation_on_experimental_grid": correlation,
            "simulator": (
                "eta(x,z,theta) = theta1*(1 + 0.6*sin(2*pi*x/10)) "
                "+ theta2*z*(1 + 0.6*sin(2*pi*x/10)) + 0.2*x"
            ),
            "jacobian": [
                "J1(x,z) = 1 + 0.6*sin(2*pi*x/10)",
                "J2(x,z) = z*(1 + 0.6*sin(2*pi*x/10))",
            ],
            "kappa_truth": CASE_FIELDS[case],
            "expected_off_diagonal_B": expected_b,
            "observation_equivalent_theta_shift": effective_theta_shift,
            "interpretation": (
                "The strongly confounded case is intentionally not "
                "pointwise-identifiable: its kappa effects equal a constant "
                "theta shift. Use it to assess confounding removal, not "
                "pointwise kappa recovery. The control has constant kappa and "
                "zero off-diagonal B."
            ),
        }
        (case_dir / "dataset_metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n",
            encoding="utf-8",
        )
        outputs[case] = case_dir

    (root / "README.md").write_text(
        r"""# IB kappa-kappa confounding benchmark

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
""",
        encoding="utf-8",
    )
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--n-observations", type=int, default=10)
    parser.add_argument("--n-simulations", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--noise-fraction", type=float, default=0.01)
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
    print(f"Benchmark description: {Path(args.output_dir) / 'README.md'}")


if __name__ == "__main__":
    main()
