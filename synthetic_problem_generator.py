"""Generate paired, cross-validation-ready synthetic IB and IBFU datasets."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
IBFU_CONFIG = ROOT / "config.json"
IB_CONFIG = ROOT / "frameworks" / "integrated_delta" / "config.json"
THETA_FUNCTIONS = ("sin", "cos")
X_MIN = 0.0
X_MAX = 2.0 * np.pi
SENSITIVITY_FIGURE_OPTIONS = (
    "emulator_sensitivity_pca",
    "emulator_sensitivity_boxplot",
    "kappa_hyperprior_sensitivity",
    "holdout_sensitivity",
    "holdout_predictions",
    "holdout_nrmse_sensitivity",
)


def latin_hypercube(n_samples: int, n_dimensions: int, rng: np.random.Generator):
    """Return a randomized LHS with centered marginals when sample count is even."""
    if n_samples < 1 or n_dimensions < 1:
        raise ValueError("LHS sample and dimension counts must be positive")

    if n_samples % 2:
        design = np.empty((n_samples, n_dimensions), dtype=float)
        for dimension in range(n_dimensions):
            strata = rng.permutation(n_samples)
            design[:, dimension] = (
                strata + rng.random(n_samples)
            ) / n_samples
        return design

    half = n_samples // 2
    lower = np.empty((half, n_dimensions), dtype=float)
    upper = np.empty_like(lower)
    for dimension in range(n_dimensions):
        strata = rng.permutation(half)
        lower[:, dimension] = (
            strata + rng.random(half)
        ) / n_samples
        upper[:, dimension] = 1.0 - lower[
            rng.permutation(half), dimension
        ]
    design = np.vstack((lower, upper))
    return design[rng.permutation(n_samples)]


def simulator_response(
    x: np.ndarray,
    theta: np.ndarray,
    contribution_overlap: float | None = None,
) -> np.ndarray:
    """Evaluate the two-parameter simulator, optionally mixing theta effects."""
    x = np.asarray(x, dtype=float).reshape(-1)
    theta = np.asarray(theta, dtype=float)
    if theta.shape != (len(x), 2):
        raise ValueError("theta must have shape (len(x), 2)")
    if contribution_overlap is not None and not 0 <= contribution_overlap <= 1:
        raise ValueError("contribution_overlap must be between 0 and 1")
    theta1, theta2 = theta.T
    theta1_effect = 1.0 + 0.8 * x
    theta2_effect = 1.5 - x
    if contribution_overlap is not None:
        theta2_effect = (
            (1.0 - contribution_overlap) * theta2_effect
            + contribution_overlap * theta1_effect
        )
    return (
        theta1_effect * theta1
        + theta2_effect * theta2
        + 0.25 * theta1 * theta2
        + 0.3 * np.sin(2.0 * np.pi * x)
    )


def _pearson_correlation(left: np.ndarray, right: np.ndarray) -> float:
    left_centered = np.asarray(left, dtype=float) - np.mean(left)
    right_centered = np.asarray(right, dtype=float) - np.mean(right)
    denominator = np.linalg.norm(left_centered) * np.linalg.norm(right_centered)
    if denominator <= np.finfo(float).eps:
        raise ValueError("Theta contribution vectors must have nonzero variance")
    return float(np.dot(left_centered, right_centered) / denominator)


def _pair_theta_contributions(
    x: np.ndarray,
    theta: np.ndarray,
    target_overlap: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    """Pair marginal LHS theta values to target additive contribution correlation."""
    x = np.asarray(x, dtype=float).reshape(-1)
    paired_theta = np.asarray(theta, dtype=float).copy()
    theta1 = paired_theta[:, 0]
    theta2_values = paired_theta[:, 1].copy()
    theta1_effect = 1.0 + 0.8 * x
    theta2_effect = (
        (1.0 - target_overlap) * (1.5 - x)
        + target_overlap * theta1_effect
    )
    contribution1 = theta1 * theta1_effect

    if target_overlap == 1.0:
        paired_theta[:, 1] = theta1
        return paired_theta, _pearson_correlation(
            contribution1, paired_theta[:, 1] * theta2_effect
        )

    n = len(x)
    theta_order = np.argsort(theta2_values)
    row_order = np.argsort(contribution1 / theta2_effect)
    aligned = np.empty(n, dtype=int)
    aligned[row_order] = theta_order
    initial_permutations = [aligned, aligned[::-1].copy()]

    best_permutation = None
    best_error = np.inf
    iterations = min(max(6000, 120 * n), 12000)
    restarts = 12

    for restart in range(restarts):
        if restart < len(initial_permutations):
            permutation = initial_permutations[restart].copy()
        else:
            permutation = rng.permutation(n)
        correlation = _pearson_correlation(
            contribution1, theta2_values[permutation] * theta2_effect
        )
        error = abs(correlation - target_overlap)
        if error < best_error:
            best_error = error
            best_permutation = permutation.copy()

        for iteration in range(iterations):
            first, second = rng.integers(n, size=2)
            if first == second:
                continue
            permutation[first], permutation[second] = (
                permutation[second],
                permutation[first],
            )
            proposed_correlation = _pearson_correlation(
                contribution1,
                theta2_values[permutation] * theta2_effect,
            )
            proposed_error = abs(proposed_correlation - target_overlap)
            temperature = 0.15 * (1.0 - iteration / iterations) + 1e-5
            if proposed_error < error or rng.random() < np.exp(
                (error - proposed_error) / temperature
            ):
                correlation = proposed_correlation
                error = proposed_error
                if error < best_error:
                    best_error = error
                    best_permutation = permutation.copy()
            else:
                permutation[first], permutation[second] = (
                    permutation[second],
                    permutation[first],
                )
            if best_error < 1e-6:
                break
        if best_error < 1e-6:
            break

    if best_permutation is None:
        raise RuntimeError("Could not construct a theta contribution pairing")
    paired_theta[:, 1] = theta2_values[best_permutation]
    realized_overlap = _pearson_correlation(
        contribution1, paired_theta[:, 1] * theta2_effect
    )
    return paired_theta, realized_overlap


def _write_table(path: Path, header: list[str], rows: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(
            [format(float(value), ".17g") for value in row]
            for row in np.asarray(rows)
        )


def _cross_validation_settings(config: dict, theta_offsets: np.ndarray) -> None:
    settings = config.setdefault("cross_validation_settings", {})
    settings["conduct_cross_validation"] = True
    settings["known_theta_form"] = "trig_funct"
    settings["known_theta_form_params"] = {
        "trig_funct": {
            "functions": list(THETA_FUNCTIONS),
            "offsets": np.asarray(theta_offsets, dtype=float).tolist(),
        }
    }
    if "known_delta_form" in settings:
        settings["known_delta_form"] = None
        settings["known_delta_form_params"] = {}


def _configured_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(ROOT)
    except ValueError:
        return str(resolved) + "/"
    return "./" + relative.as_posix().rstrip("/") + "/"


def _write_framework_config(
    source: Path,
    destination: Path,
    framework_dir: Path,
    seed: int,
    theta_offsets: np.ndarray,
) -> None:
    with source.open(encoding="utf-8") as stream:
        config = json.load(stream)
    input_settings = config.setdefault("input_settings", {})
    input_settings["input_delimiter"] = ","

    model_path = _configured_path(framework_dir / "modelData")
    observation_path = _configured_path(framework_dir / "observationData")
    if source == IBFU_CONFIG:
        input_settings["model_data_path"] = model_path
        input_settings["obs_data_path"] = observation_path
        config["random_seed"] = int(seed)
        output = config.setdefault("output_settings", {})
        output["figures_path"] = _configured_path(framework_dir / "figures")
        output["results_path"] = _configured_path(framework_dir / "results")
        figure_options = output.setdefault("figure_options", {})
        for option in SENSITIVITY_FIGURE_OPTIONS:
            if option in figure_options:
                figure_options[option] = False
        visualization = config.setdefault("visualization_options", {})
        visualization["calibration_parameter_labels"] = {
            "0": r"$\theta_1$",
            "1": r"$\theta_2$",
        }
    else:
        input_settings["input_model_path"] = model_path
        input_settings["input_observations_path"] = observation_path
        output = config.setdefault("output_settings", {})
        output["figures_path"] = _configured_path(framework_dir / "figures")
        results = output.setdefault("results_options", {})
        results["results_path"] = _configured_path(framework_dir / "results")
        figure_options = output.setdefault("figure_options", {})
        for option in SENSITIVITY_FIGURE_OPTIONS:
            if option in figure_options:
                figure_options[option] = False
        validation = output.setdefault("validation_options", {})
        validation.setdefault("external_validation", {})["enabled"] = False
        labels = config.setdefault("label_settings", {})
        labels["theta_labels"] = {
            "theta1": r"$\theta_1$",
            "theta2": r"$\theta_2$",
        }
        labels["kappa_labels"] = {
            "kappa1": r"$\kappa_1$",
            "kappa2": r"$\kappa_2$",
        }

    _cross_validation_settings(config, theta_offsets)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as stream:
        json.dump(config, stream, indent=2)
        stream.write("\n")


def generate_synthetic_dataset(
    output_dir: str | Path,
    n_observations: int = 10,
    n_simulations: int = 50,
    seed: int = 2025,
    noise_fraction: float = 0.03,
    contribution_overlap: float | None = None,
    overwrite: bool = False,
) -> dict:
    """Write paired IB/IBFU datasets, configs, and exact kappa truth tables."""
    if n_observations < 3:
        raise ValueError("n_observations must be at least 3")
    if n_simulations < 4:
        raise ValueError("n_simulations must be at least 4")
    if not np.isfinite(noise_fraction) or noise_fraction < 0:
        raise ValueError("noise_fraction must be finite and non-negative")
    if contribution_overlap is not None and (
        not np.isfinite(contribution_overlap)
        or not 0 <= contribution_overlap <= 1
    ):
        raise ValueError("contribution_overlap must be between 0 and 1")

    output_root = Path(output_dir)
    if not output_root.is_absolute():
        output_root = ROOT / output_root
    output_root = output_root.resolve()

    if contribution_overlap is None:
        rng = np.random.default_rng(seed)
        design_rng = rng
        pairing_rng = None
        noise_rng = rng
    else:
        design_seed, pairing_seed, noise_seed = np.random.SeedSequence(
            seed
        ).spawn(3)
        design_rng = np.random.default_rng(design_seed)
        pairing_rng = np.random.default_rng(pairing_seed)
        noise_rng = np.random.default_rng(noise_seed)

    unit_design = latin_hypercube(n_simulations, 3, design_rng)
    x_sim = X_MIN + (X_MAX - X_MIN) * unit_design[:, 0]
    theta_sim = 2.0 * unit_design[:, 1:] - 1.0
    realized_contribution_overlap = None
    if contribution_overlap is not None:
        theta_sim, realized_contribution_overlap = _pair_theta_contributions(
            x_sim,
            theta_sim,
            contribution_overlap,
            pairing_rng,
        )

    x_observations = np.linspace(
        X_MIN, X_MAX, n_observations, endpoint=False
    )
    theta_functions = np.column_stack(
        (np.sin(x_observations), np.cos(x_observations))
    )
    theta_base = theta_sim.mean(axis=0)
    theta_function_means = theta_functions.mean(axis=0)
    kappa_true = theta_functions - theta_function_means
    theta_offsets = theta_base - theta_function_means
    theta_true = theta_base + kappa_true

    y_sim = simulator_response(x_sim, theta_sim, contribution_overlap)
    y_clean = simulator_response(
        x_observations, theta_true, contribution_overlap
    )
    noise_std = float(noise_fraction * np.std(y_clean, ddof=1))
    observation_noise = noise_rng.normal(0.0, noise_std, n_observations)
    y_observations = y_clean + observation_noise

    model_table = (
        ["appDomain.txt", ["x"], x_sim.reshape(-1, 1)],
        ["thetaVals.txt", ["theta1", "theta2"], theta_sim],
        ["modelPredictions.txt", ["y"], y_sim.reshape(-1, 1)],
    )
    observation_table = (
        ["appDomain.txt", ["x"], x_observations.reshape(-1, 1)],
        ["observationData.txt", ["y"], y_observations.reshape(-1, 1)],
    )
    target_files = [
        output_root / framework / subdir / filename
        for framework in ("IB", "IBFU")
        for subdir, table in (
            ("modelData", model_table),
            ("observationData", observation_table),
        )
        for filename, _, _ in table
    ]
    target_files.extend(
        output_root / framework / "config.json"
        for framework in ("IB", "IBFU")
    )
    target_files.extend(
        (
            output_root / "known_kappa.csv",
            output_root / "known_observations.csv",
            output_root / "dataset_metadata.json",
        )
    )
    existing = [path for path in target_files if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Generated files already exist; choose a new output directory or "
            "pass overwrite=True. Existing file: "
            f"{existing[0]}"
        )

    output_root.mkdir(parents=True, exist_ok=True)
    for framework in ("IB", "IBFU"):
        framework_root = output_root / framework
        for filename, header, values in model_table:
            _write_table(framework_root / "modelData" / filename, header, values)
        for filename, header, values in observation_table:
            _write_table(
                framework_root / "observationData" / filename,
                header,
                values,
            )
    _write_table(
        output_root / "known_kappa.csv",
        ["x", "theta1_true", "theta2_true", "kappa1", "kappa2"],
        np.column_stack((x_observations, theta_true, kappa_true)),
    )
    _write_table(
        output_root / "known_observations.csv",
        ["x", "y_clean", "y_observed", "noise"],
        np.column_stack(
            (x_observations, y_clean, y_observations, observation_noise)
        ),
    )

    _write_framework_config(
        IB_CONFIG,
        output_root / "IB" / "config.json",
        output_root / "IB",
        seed,
        theta_offsets,
    )
    _write_framework_config(
        IBFU_CONFIG,
        output_root / "IBFU" / "config.json",
        output_root / "IBFU",
        seed,
        theta_offsets,
    )

    metadata = {
        "seed": int(seed),
        "n_observations": int(n_observations),
        "n_simulations": int(n_simulations),
        "noise_fraction_of_clean_observation_sd": float(noise_fraction),
        "observation_noise_sd": noise_std,
        "simulation_design": (
            "Three-dimensional randomized Latin hypercube over x and two "
            "theta parameters; x spans one full 2*pi period and even-sized "
            "designs are marginally symmetric."
        ),
        "domain": {
            "x": [X_MIN, X_MAX],
            "x_periodic": True,
            "theta1": [-1.0, 1.0],
            "theta2": [-1.0, 1.0],
        },
        "theta_base": theta_base.tolist(),
        "theta_kappa_centering": (
            "Each trigonometric kappa field is centered by its mean across "
            "the generated observation grid."
        ),
        "kappa_mean_over_observation_grid": kappa_true.mean(axis=0).tolist(),
        "known_theta_offsets": theta_offsets.tolist(),
        "known_theta_form": "trig_funct",
        "known_theta_functions": list(THETA_FUNCTIONS),
        "simulator": (
            "(1 + 0.8*x)*theta1 + g2(x)*theta2 + "
            "0.25*theta1*theta2 + 0.3*sin(2*pi*x)"
            if contribution_overlap is not None
            else (
                "(1 + 0.8*x)*theta1 + (1.5 - x)*theta2 + "
                "0.25*theta1*theta2 + 0.3*sin(2*pi*x)"
            )
        ),
        "theta_contribution_overlap": (
            {
                "target_pearson_correlation": float(contribution_overlap),
                "realized_pearson_correlation": float(
                    realized_contribution_overlap
                ),
                "definition": (
                    "Pearson correlation across LHS simulator runs between "
                    "theta1*(1 + 0.8*x) and theta2*g2(x); the theta1*theta2 "
                    "interaction is excluded."
                ),
                "theta2_effect": (
                    f"(1 - {contribution_overlap})*(1.5 - x) + "
                    f"{contribution_overlap}*(1 + 0.8*x)"
                ),
                "design_note": (
                    "Each theta marginal retains LHS stratification, while "
                    "theta2 values are paired with theta1 to attain the "
                    "requested contribution correlation."
                ),
            }
            if contribution_overlap is not None
            else None
        ),
    }
    metadata_path = output_root / "dataset_metadata.json"
    with metadata_path.open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2)
        stream.write("\n")

    return {
        "output_dir": output_root,
        "ib_config": output_root / "IB" / "config.json",
        "ibfu_config": output_root / "IBFU" / "config.json",
        "known_kappa": output_root / "known_kappa.csv",
        "metadata": metadata_path,
    }


def generate_synthetic_overlap_suite(
    output_dir: str | Path,
    contribution_overlaps: tuple[float, ...] = (0, 0.25, 0.5, 0.75, 1),
    n_observations: int = 10,
    n_simulations: int = 50,
    seed: int = 2025,
    noise_fraction: float = 0.03,
    overwrite: bool = False,
) -> dict[float, dict]:
    """Generate paired datasets across requested theta-contribution overlaps."""
    output_root = Path(output_dir)
    if not output_root.is_absolute():
        output_root = ROOT / output_root
    output_root = output_root.resolve()

    levels = tuple(float(level) for level in contribution_overlaps)
    if not levels:
        raise ValueError("contribution_overlaps must contain at least one level")
    if any(not np.isfinite(level) or not 0 <= level <= 1 for level in levels):
        raise ValueError("Each contribution overlap must be between 0 and 1")
    case_names = [f"overlap_{level:.2f}" for level in levels]
    if len(set(case_names)) != len(case_names):
        raise ValueError("Contribution overlap levels must be unique")

    datasets = {}
    for level, case_name in zip(levels, case_names):
        datasets[level] = generate_synthetic_dataset(
            output_root / case_name,
            n_observations=n_observations,
            n_simulations=n_simulations,
            seed=seed,
            noise_fraction=noise_fraction,
            contribution_overlap=level,
            overwrite=overwrite,
        )
    return datasets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("synthetic_datasets/orthogonality_demo"),
    )
    parser.add_argument("--n-observations", type=int, default=10)
    parser.add_argument("--n-simulations", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--noise-fraction", type=float, default=0.03)
    parser.add_argument(
        "--contribution-overlap",
        type=float,
        help="Target additive-theta contribution correlation from 0 to 1.",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    paths = generate_synthetic_dataset(
        args.output_dir,
        n_observations=args.n_observations,
        n_simulations=args.n_simulations,
        seed=args.seed,
        noise_fraction=args.noise_fraction,
        contribution_overlap=args.contribution_overlap,
        overwrite=args.overwrite,
    )
    print(f"Generated paired datasets in {paths['output_dir']}")
    print(f"IB config: {paths['ib_config']}")
    print(f"IBFU config: {paths['ibfu_config']}")
    print(f"Known kappa truth: {paths['known_kappa']}")


if __name__ == "__main__":
    main()
