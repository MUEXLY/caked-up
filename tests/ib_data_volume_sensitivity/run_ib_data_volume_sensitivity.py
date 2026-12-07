#!/usr/bin/env python3
"""Compare IB kappa recovery across nested observation/simulation data sizes."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "tests" / "sensitivity_split_sampler"))

import generate_ib_kappa_confounding_benchmark as confounding
import generate_ib_kappa_zero_b_drifting as zero_b
from run_ib_sensitivity_split_lambda import (
    DEFAULT_UNORTHOGONALIZED,
    UNORTHOGONALIZED,
    _lambda_label,
    _lambda_name,
    _parse_lambda,
    build_run_configs,
)
from synthetic_problem_generator import _write_table, latin_hypercube


SAMPLE_SIZES = ((10, 50), (20, 65), (35, 80), (50, 100))
DATASET_SOURCES = {
    "strongly_confounded": (
        ROOT / "synthetic_datasets" / "ib_kappa_confounding_benchmark"
        / "strongly_confounded"
    ),
    "orthogonal_control": (
        ROOT / "synthetic_datasets" / "ib_kappa_confounding_benchmark"
        / "orthogonal_control"
    ),
    "drifting_zero_offdiagonal_b": (
        ROOT / "synthetic_datasets" / "ib_kappa_zero_b_drifting"
        / "drifting_zero_offdiagonal_b"
    ),
}
DEFAULT_DATA_DIR = ROOT / "synthetic_datasets" / "ib_data_volume_sensitivity"
DEFAULT_OUTPUT_DIR = ROOT / "results" / "ib_data_volume_sensitivity"
DEFAULT_LAMBDAS = (None, 1.0, 10.0, 100.0, 1000.0)
FIELD_PARAMETERS = (("kappa1", "theta1"), ("kappa2", "theta2"))


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"No data rows in {path}")
    return rows


def _read_columns(path: Path, columns: tuple[str, ...]) -> np.ndarray:
    rows = _read_rows(path)
    missing = set(columns) - set(rows[0])
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    return np.asarray(
        [[float(row[column]) for column in columns] for row in rows],
        dtype=float,
    )


def _stable_seed(seed: int, name: str) -> int:
    return int(
        seed
        + sum((index + 1) * ord(char) for index, char in enumerate(name))
    )


def _farthest_additions(
    existing: np.ndarray,
    candidates: np.ndarray,
    count: int,
    lower: np.ndarray,
    upper: np.ndarray,
    unique_first_column: bool = False,
) -> np.ndarray:
    """Order candidate additions to improve coverage while retaining a prefix."""
    existing = np.asarray(existing, dtype=float)
    candidates = np.asarray(candidates, dtype=float)
    scale = np.asarray(upper, dtype=float) - np.asarray(lower, dtype=float)
    if (
        existing.ndim != 2
        or candidates.ndim != 2
        or existing.shape[1] != candidates.shape[1]
        or scale.shape != (existing.shape[1],)
        or np.any(scale <= 0)
        or count < 0
    ):
        raise ValueError("Invalid point arrays, bounds, or requested count")
    if count == 0:
        return np.empty((0, existing.shape[1]), dtype=float)

    existing_scaled = (existing - lower) / scale
    candidate_scaled = (candidates - lower) / scale
    nearest_squared = np.full(len(candidates), np.inf)
    for point in existing_scaled:
        nearest_squared = np.minimum(
            nearest_squared, np.sum((candidate_scaled - point) ** 2, axis=1)
        )
    active = np.ones(len(candidates), dtype=bool)
    selected = []
    selected_first_values = existing[:, 0].tolist()
    for _ in range(count):
        scores = np.where(active, nearest_squared, -np.inf)
        index = int(np.argmax(scores))
        if not active[index] or not np.isfinite(scores[index]):
            raise ValueError("Not enough distinct candidates for requested design")
        point = candidates[index]
        selected.append(point)
        selected_scaled = candidate_scaled[index]
        nearest_squared = np.minimum(
            nearest_squared,
            np.sum((candidate_scaled - selected_scaled) ** 2, axis=1),
        )
        active[index] = False
        if unique_first_column:
            selected_first_values.append(float(point[0]))
            active &= ~np.isclose(
                candidates[:, 0, None],
                np.asarray(selected_first_values)[None, :],
                rtol=0.0,
                atol=1e-10,
            ).any(axis=1)
    return np.asarray(selected, dtype=float)


def _load_source_case(case_name: str) -> dict:
    source_dir = DATASET_SOURCES[case_name]
    with (source_dir / "dataset_metadata.json").open(encoding="utf-8") as stream:
        metadata = json.load(stream)
    source = {
        "source_dir": source_dir,
        "metadata": metadata,
        "sim_domain": _read_columns(
            source_dir / "modelData" / "appDomain.txt", ("x", "z")
        ),
        "sim_theta": _read_columns(
            source_dir / "modelData" / "thetaVals.txt", ("theta1", "theta2")
        ),
        "sim_response": _read_columns(
            source_dir / "modelData" / "modelPredictions.txt", ("y",)
        ).reshape(-1),
        "obs_domain": _read_columns(
            source_dir / "observationData" / "appDomain.txt", ("x", "z")
        ),
        "known_observations": _read_rows(source_dir / "known_observations.csv"),
    }
    if source["obs_domain"].shape != (10, 2):
        raise ValueError(
            f"{source_dir} must contain the original ten 2D observations"
        )
    if (
        source["sim_domain"].shape != (50, 2)
        or source["sim_theta"].shape != (50, 2)
        or source["sim_response"].shape != (50,)
    ):
        raise ValueError(
            f"{source_dir} must contain the original 50 two-parameter runs"
        )
    return source


def _make_extension_design(
    source: dict, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    metadata = source["metadata"]
    design_key = source["source_dir"].parent.name
    rng = np.random.default_rng(_stable_seed(seed, design_key))
    design = latin_hypercube(500, 4, rng)
    x_bounds = np.asarray(metadata["domain"]["x"], dtype=float)
    z_levels = np.asarray(metadata["domain"]["z_levels"], dtype=float)
    theta_bounds = np.asarray(
        metadata.get("theta_simulation_bounds", confounding.THETA_BOUNDS),
        dtype=float,
    )
    sim_candidates = np.column_stack((
        x_bounds[0] + np.ptp(x_bounds) * design[:, 0],
        z_levels[0] + np.ptp(z_levels) * design[:, 1],
        theta_bounds[0] + np.ptp(theta_bounds) * design[:, 2],
        theta_bounds[0] + np.ptp(theta_bounds) * design[:, 3],
    ))
    sim_lower = np.array([x_bounds[0], z_levels[0], *([theta_bounds[0]] * 2)])
    sim_upper = np.array([x_bounds[1], z_levels[-1], *([theta_bounds[1]] * 2)])
    extra_sim = _farthest_additions(
        np.column_stack((source["sim_domain"], source["sim_theta"])),
        sim_candidates,
        50,
        sim_lower,
        sim_upper,
    )

    x_candidates = np.linspace(x_bounds[0], x_bounds[1], 2001)[1:-1]
    x_candidates = x_candidates[
        ~np.isclose(
            x_candidates[:, None],
            source["obs_domain"][:, 0][None, :],
            rtol=0.0,
            atol=1e-10,
        ).any(axis=1)
    ]
    obs_candidates = np.asarray(
        [[x, z] for x in x_candidates for z in z_levels], dtype=float
    )
    extra_obs = _farthest_additions(
        source["obs_domain"],
        obs_candidates,
        40,
        np.array([x_bounds[0], z_levels[0]]),
        np.array([x_bounds[1], z_levels[-1]]),
        unique_first_column=True,
    )
    return extra_obs, extra_sim


def _case_kappa(
    case_name: str, domain: np.ndarray, metadata: dict
) -> np.ndarray:
    if case_name == "drifting_zero_offdiagonal_b":
        formula = metadata["kappa_formula"]
        return zero_b.kappa_truth(
            domain, (float(formula["alpha"]), float(formula["beta"]))
        )
    return confounding.kappa_truth(case_name, domain)


def _case_config(
    case_name: str,
    destination: Path,
    case_dir: Path,
    theta_baseline: np.ndarray,
    seed: int,
    metadata: dict,
) -> None:
    if case_name == "drifting_zero_offdiagonal_b":
        formula = metadata["kappa_formula"]
        fields = zero_b._case_fields(
            float(formula["alpha"]), float(formula["beta"])
        )
        zero_b._write_config(
            destination, case_dir, theta_baseline, fields, seed
        )
    else:
        confounding._write_config(
            destination, case_dir, case_name, theta_baseline, seed
        )
    with destination.open(encoding="utf-8") as stream:
        config = json.load(stream)
    calibration = config["calibration_settings"]
    calibration["random_seed"] = int(seed)
    calibration.setdefault("multi_chain_settings", {})["random_seed"] = int(seed)
    with destination.open("w", encoding="utf-8") as stream:
        json.dump(config, stream, indent=2)
        stream.write("\n")


def _off_diagonal_b(
    domain: np.ndarray, kappa: np.ndarray
) -> tuple[float, float]:
    jacobian = confounding.jacobian_sensitivities(domain)
    inverse = np.linalg.pinv(jacobian)
    b = np.column_stack([
        inverse @ (jacobian[:, parameter] * kappa[:, parameter])
        for parameter in range(2)
    ])
    return float(b[1, 0]), float(b[0, 1])


def prepare_study_data(
    data_root: Path,
    seed: int = 2028,
    overwrite: bool = False,
    selected_datasets: tuple[str, ...] | None = None,
) -> dict[str, dict[tuple[int, int], Path]]:
    """Extend the existing benchmark data with nested, fixed-truth designs."""
    selected = tuple(selected_datasets or DATASET_SOURCES)
    unknown = set(selected) - set(DATASET_SOURCES)
    if unknown:
        raise ValueError(f"Unknown benchmark datasets: {sorted(unknown)}")
    data_root = data_root.resolve()
    manifest_path = data_root / "study_manifest.json"
    if manifest_path.is_file() and not overwrite:
        with manifest_path.open(encoding="utf-8") as stream:
            manifest = json.load(stream)
        if (
            manifest.get("seed") != int(seed)
            or manifest.get("sample_sizes") != [list(pair) for pair in SAMPLE_SIZES]
            or manifest.get("datasets") != list(selected)
        ):
            raise FileExistsError(
                f"Study data at {data_root} use different settings; "
                "choose another directory or pass --overwrite-data"
            )
        return {
            case_name: {
                pair: data_root / case_name / f"nobs_{pair[0]}_nsim_{pair[1]}"
                for pair in SAMPLE_SIZES
            }
            for case_name in selected
        }
    if data_root.exists() and any(data_root.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Study data directory is not empty: {data_root}; "
            "pass --overwrite-data or choose another directory"
        )
    data_root.mkdir(parents=True, exist_ok=True)

    generated: dict[str, dict[tuple[int, int], Path]] = {}
    manifest = {
        "seed": int(seed),
        "sample_sizes": [list(pair) for pair in SAMPLE_SIZES],
        "datasets": list(selected),
        "nested_design": True,
        "fixed_truth": True,
    }
    for case_name in selected:
        source = _load_source_case(case_name)
        metadata = source["metadata"]
        extra_obs, extra_sim = _make_extension_design(source, seed)
        sim_domain = np.vstack((source["sim_domain"], extra_sim[:, :2]))
        sim_theta = np.vstack((source["sim_theta"], extra_sim[:, 2:]))
        sim_response_fn = (
            zero_b.simulator_response
            if case_name == "drifting_zero_offdiagonal_b"
            else confounding.simulator_response
        )
        sim_response = np.concatenate((
            source["sim_response"],
            sim_response_fn(extra_sim[:, :2], extra_sim[:, 2:]),
        ))
        obs_domain = np.vstack((source["obs_domain"], extra_obs))
        theta_baseline = np.asarray(
            metadata.get(
                "theta_baseline",
                metadata.get("theta_baseline_selected"),
            ),
            dtype=float,
        )
        kappa = _case_kappa(case_name, obs_domain, metadata)
        theta_true = theta_baseline[None, :] + kappa
        clean_response = sim_response_fn(obs_domain, theta_true)
        noise_sd = float(metadata["noise_sd"])
        extra_noise_rng = np.random.default_rng(
            _stable_seed(seed + 1, case_name)
        )
        extra_noise = extra_noise_rng.normal(0.0, noise_sd, len(extra_obs))
        existing_observations = source["known_observations"]
        if len(existing_observations) != len(source["obs_domain"]):
            raise ValueError(f"Observation truth rows do not match {case_name}")
        observed_response = np.concatenate((
            np.asarray([float(row["y_observed"]) for row in existing_observations]),
            clean_response[len(source["obs_domain"]):] + extra_noise,
        ))
        clean_response[:len(source["obs_domain"])] = [
            float(row["y_clean"]) for row in existing_observations
        ]
        noise = observed_response - clean_response

        per_case = {}
        case_dir_root = data_root / case_name
        for n_observations, n_simulations in SAMPLE_SIZES:
            case_dir = case_dir_root / f"nobs_{n_observations}_nsim_{n_simulations}"
            model_dir = case_dir / "modelData"
            observation_dir = case_dir / "observationData"
            _write_table(
                model_dir / "appDomain.txt",
                ["x", "z"],
                sim_domain[:n_simulations],
            )
            _write_table(
                model_dir / "thetaVals.txt",
                ["theta1", "theta2"],
                sim_theta[:n_simulations],
            )
            _write_table(
                model_dir / "modelPredictions.txt",
                ["y"],
                sim_response[:n_simulations, None],
            )
            _write_table(
                observation_dir / "appDomain.txt",
                ["x", "z"],
                obs_domain[:n_observations],
            )
            _write_table(
                observation_dir / "observationData.txt",
                ["y"],
                observed_response[:n_observations, None],
            )
            _write_table(
                case_dir / "known_kappa.csv",
                [
                    "x", "z", "theta0_1", "theta0_2",
                    "theta1_true", "theta2_true", "kappa1", "kappa2",
                ],
                np.column_stack((
                    obs_domain[:n_observations],
                    np.tile(theta_baseline, (n_observations, 1)),
                    theta_true[:n_observations],
                    kappa[:n_observations],
                )),
            )
            _write_table(
                case_dir / "known_observations.csv",
                ["x", "z", "y_clean", "y_observed", "noise"],
                np.column_stack((
                    obs_domain[:n_observations],
                    clean_response[:n_observations],
                    observed_response[:n_observations],
                    noise[:n_observations],
                )),
            )
            config_path = case_dir / "config.json"
            _case_config(
                case_name,
                config_path,
                case_dir,
                theta_baseline,
                seed,
                metadata,
            )
            b21, b12 = _off_diagonal_b(
                obs_domain[:n_observations], kappa[:n_observations]
            )
            sample_metadata = {
                "source_case": str(source["source_dir"].relative_to(ROOT)),
                "case": case_name,
                "seed": int(seed),
                "n_observations": int(n_observations),
                "n_simulations": int(n_simulations),
                "nested_from_original_10_50": True,
                "fixed_truth_from_source": True,
                "theta_baseline": theta_baseline.tolist(),
                "noise_sd": noise_sd,
                "off_diagonal_B_for_observation_design": {
                    "B21": b21,
                    "B12": b12,
                },
                "zero_b_coefficients": (
                    {
                        "alpha": metadata["kappa_formula"]["alpha"],
                        "beta": metadata["kappa_formula"]["beta"],
                    }
                    if case_name == "drifting_zero_offdiagonal_b"
                    else None
                ),
                "interpretation": (
                    "Strongly confounded kappa is observationally "
                    "non-identifiable from a constant theta shift; field "
                    "RMSE is descriptive and is not an achievable recovery "
                    "target under every method."
                    if case_name == "strongly_confounded"
                    else (
                        "The truth and its coefficients are held fixed at "
                        "their original 10/50 values. B is zero on the "
                        "original 10-point grid; its value on larger nested "
                        "grids is reported because the finite-design "
                        "projection changes with the observations."
                        if case_name == "drifting_zero_offdiagonal_b"
                        else "The constant orthogonal-control truth is fixed "
                        "across all nested sample sizes."
                    )
                ),
            }
            with (case_dir / "dataset_metadata.json").open(
                "w", encoding="utf-8"
            ) as stream:
                json.dump(sample_metadata, stream, indent=2)
                stream.write("\n")
            per_case[(n_observations, n_simulations)] = case_dir
        generated[case_name] = per_case

    with manifest_path.open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
    return generated


def _write_method_configs(
    baseline_path: Path,
    comparison_dir: Path,
    lambda_values: list[float | None | str],
    run_settings: dict,
    n_chains: int,
    seed: int,
) -> dict[float | None | str, Path]:
    with baseline_path.open(encoding="utf-8") as stream:
        baseline = json.load(stream)
    configs = build_run_configs(
        baseline, comparison_dir, lambda_values, run_settings
    )
    config_dir = comparison_dir / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for method, config in configs.items():
        calibration = config["calibration_settings"]
        calibration["random_seed"] = int(seed)
        multi_chain = calibration.setdefault("multi_chain_settings", {})
        multi_chain["enabled"] = True
        multi_chain["n_chains"] = int(n_chains)
        multi_chain["random_seed"] = int(seed)
        path = config_dir / f"{_lambda_name(method)}.json"
        with path.open("w", encoding="utf-8") as stream:
            json.dump(config, stream, indent=2)
            stream.write("\n")
        paths[method] = path
    return paths


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _chain_result_paths(results_dir: Path) -> list[Path]:
    manifest_path = results_dir / "multichain_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing multichain manifest: {manifest_path}")
    manifest = _read_json(manifest_path)
    paths = [Path(path) for path in manifest["chain_results"]]
    if not paths or any(not path.is_dir() for path in paths):
        raise FileNotFoundError(f"Missing chain results listed in {manifest_path}")
    return paths


def _pooled_field_summary(
    chain_dirs: list[Path],
) -> dict[str, dict[str, np.ndarray]]:
    chain_rows = [
        _read_rows(path / "kappa_field_posterior_summary.csv")
        for path in chain_dirs
    ]
    indexed = []
    for rows in chain_rows:
        by_parameter = {
            field_name: [
                row for row in rows if row["parameter"] == parameter_name
            ]
            for field_name, parameter_name in FIELD_PARAMETERS
        }
        indexed.append(by_parameter)
    output = {}
    for field_name, _ in FIELD_PARAMETERS:
        groups = [chain[field_name] for chain in indexed]
        if not groups[0]:
            raise ValueError(
                f"No posterior field rows found for {field_name} in "
                f"{chain_dirs[0]}"
            )
        if any(len(group) != len(groups[0]) for group in groups):
            raise ValueError(f"Chain field lengths differ for {field_name}")
        truth = np.asarray([float(row["true_kappa"]) for row in groups[0]])
        means = np.asarray(
            [
                [float(row["posterior_mean"]) for row in group]
                for group in groups
            ]
        )
        stds = np.asarray(
            [
                [float(row["posterior_std"]) for row in group]
                for group in groups
            ]
        )
        for group in groups[1:]:
            group_truth = np.asarray([float(row["true_kappa"]) for row in group])
            if not np.allclose(group_truth, truth, rtol=0.0, atol=1e-10):
                raise ValueError(f"Chain truth values differ for {field_name}")
        pooled_mean = means.mean(axis=0)
        pooled_variance = np.mean(stds**2 + means**2, axis=0) - pooled_mean**2
        output[field_name] = {
            "truth": truth,
            "mean": pooled_mean,
            "std": np.sqrt(np.maximum(pooled_variance, 0.0)),
        }
    return output


def _recovery_row(
    case_name: str,
    n_observations: int,
    n_simulations: int,
    method: float | None | str,
    summary: dict[str, dict[str, np.ndarray]],
    metadata: dict,
) -> dict:
    row = {
        "dataset": case_name,
        "n_observations": n_observations,
        "n_simulations": n_simulations,
        "method": _lambda_name(method),
        "method_label": _lambda_label(method),
        "B21": metadata["off_diagonal_B_for_observation_design"]["B21"],
        "B12": metadata["off_diagonal_B_for_observation_design"]["B12"],
    }
    squared_errors = []
    for parameter, _ in FIELD_PARAMETERS:
        truth = summary[parameter]["truth"]
        mean = summary[parameter]["mean"]
        std = summary[parameter]["std"]
        errors = mean - truth
        squared_errors.extend((errors**2).tolist())
        row[f"{parameter}_rmse"] = float(np.sqrt(np.mean(errors**2)))
        row[f"{parameter}_mae"] = float(np.mean(np.abs(errors)))
        row[f"{parameter}_bias"] = float(np.mean(errors))
        row[f"{parameter}_mean_posterior_sd"] = float(np.mean(std))
        row[f"{parameter}_coverage_95"] = float(
            np.mean(np.abs(errors) <= 1.96 * std)
        )
    row["combined_rmse"] = float(np.sqrt(np.mean(squared_errors)))
    return row


def _write_recovery_plot(rows: list[dict], destination: Path) -> None:
    present_datasets = {row["dataset"] for row in rows}
    dataset_order = [
        name for name in DATASET_SOURCES if name in present_datasets
    ]
    figure, axes = plt.subplots(
        len(dataset_order), 1, figsize=(12, 4.2 * len(dataset_order)), sharex=True
    )
    axes = np.atleast_1d(axes)
    method_order = []
    for row in rows:
        if row["method"] not in method_order:
            method_order.append(row["method"])
    colors = plt.get_cmap("tab10")
    labels = {
        row["method"]: row["method_label"]
        for row in rows
    }
    for axis, dataset in zip(axes, dataset_order):
        dataset_rows = [row for row in rows if row["dataset"] == dataset]
        for method_index, method in enumerate(method_order):
            method_rows = sorted(
                (row for row in dataset_rows if row["method"] == method),
                key=lambda row: row["n_observations"],
            )
            if not method_rows:
                continue
            axis.plot(
                [row["n_observations"] for row in method_rows],
                [row["combined_rmse"] for row in method_rows],
                marker="o",
                color=colors(method_index % 10),
                label=labels[method],
            )
        title = dataset.replace("_", " ")
        if dataset == "strongly_confounded":
            title += " (non-identifiable field truth)"
        axis.set_title(title)
        axis.set_ylabel("Combined kappa RMSE")
        axis.grid(alpha=0.25)
        axis.legend(ncol=3, fontsize="small")
        axis.set_xticks(
            [n_observations for n_observations, _ in SAMPLE_SIZES],
            [
                f"{n_observations}/{n_simulations}"
                for n_observations, n_simulations in SAMPLE_SIZES
            ],
        )
    axes[-1].set_xlabel("Observations / simulator runs")
    figure.suptitle("Kappa-field recovery as data volume increases", y=1.0)
    figure.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(figure)


def collect_recovery(
    data_root: Path,
    output_root: Path,
    selected_datasets: tuple[str, ...],
    methods: list[float | None | str],
) -> list[dict]:
    rows = []
    for case_name in selected_datasets:
        for n_observations, n_simulations in SAMPLE_SIZES:
            size_name = f"nobs_{n_observations}_nsim_{n_simulations}"
            case_dir = data_root / case_name / size_name
            metadata = _read_json(case_dir / "dataset_metadata.json")
            comparison_dir = output_root / case_name / size_name
            for method in methods:
                results_dir = (
                    comparison_dir / _lambda_name(method) / "results"
                )
                summary = _pooled_field_summary(_chain_result_paths(results_dir))
                rows.append(_recovery_row(
                    case_name,
                    n_observations,
                    n_simulations,
                    method,
                    summary,
                    metadata,
                ))
    summary_path = output_root / "kappa_recovery_by_data_volume.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _write_recovery_plot(rows, output_root / "kappa_recovery_by_data_volume.png")
    return rows


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=2028)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=tuple(DATASET_SOURCES),
        default=list(DATASET_SOURCES),
    )
    parser.add_argument(
        "--lambdas",
        nargs="+",
        type=_parse_lambda,
        default=list(DEFAULT_LAMBDAS),
        help="Split-prior lambda values; use 'none' for legacy weighted orthogonality.",
    )
    parser.add_argument("--projection-strength", type=float, default=1.0)
    parser.add_argument("--n-mcmc", type=int)
    parser.add_argument("--burn-in", type=int)
    parser.add_argument("--n-chains", type=int, default=3)
    parser.add_argument("--progress-interval", type=int)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--postprocess-only", action="store_true")
    parser.add_argument(
        "--run-task",
        type=int,
        metavar="ARRAY_INDEX",
        help="Run one prepared dataset/size/method task from its Slurm array.",
    )
    parser.add_argument("--overwrite-data", action="store_true")
    parser.add_argument("--overwrite-results", action="store_true")
    return parser.parse_args()


def _methods_from_args(
    lambda_values: list[float | None],
) -> list[float | None | str]:
    methods: list[float | None | str] = [
        DEFAULT_UNORTHOGONALIZED,
        UNORTHOGONALIZED,
        None,
    ]
    for value in lambda_values:
        if value not in methods:
            methods.append(value)
    return methods


def _array_task_selection(
    task_index: int, methods: list[float | None | str]
) -> tuple[tuple[int, int], float | None | str]:
    task_count = len(SAMPLE_SIZES) * len(methods)
    if task_index < 0 or task_index >= task_count:
        raise ValueError(f"Array index {task_index} is outside 0..{task_count - 1}")
    size_index, method_index = divmod(task_index, len(methods))
    return SAMPLE_SIZES[size_index], methods[method_index]


def _run_array_task(
    task_index: int,
    case_name: str,
    seed: int,
    output_root: Path,
    methods: list[float | None | str],
    overwrite_results: bool,
) -> None:
    (n_observations, n_simulations), method = _array_task_selection(
        task_index, methods
    )
    size_name = f"nobs_{n_observations}_nsim_{n_simulations}"
    comparison_dir = output_root / case_name / size_name
    config_path = comparison_dir / "configs" / f"{_lambda_name(method)}.json"
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Missing prepared config {config_path}; run the prepare job first"
        )

    run_dir = comparison_dir / _lambda_name(method)
    results_dir = run_dir / "results"
    manifest = results_dir / "multichain_manifest.json"
    if manifest.is_file() and not overwrite_results:
        saved_config = run_dir / "run_config.json"
        if (
            not saved_config.is_file()
            or _read_json(saved_config) != _read_json(config_path)
        ):
            raise FileExistsError(
                f"Existing results have a different or unknown config: "
                f"{results_dir}; use --overwrite-results or a new output directory"
            )
        print(f"Skipping existing results: {case_name}/{size_name}/{_lambda_name(method)}")
        return

    logs_dir = comparison_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / f"{_lambda_name(method)}.log"
    with log_path.open("w", encoding="utf-8") as log:
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "frameworks" / "integrated_delta" / "main.py"),
                str(config_path),
            ],
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "run_config.json").open("w", encoding="utf-8") as stream:
        json.dump(_read_json(config_path), stream, indent=2)
        stream.write("\n")
    print(f"Completed {case_name}/{size_name}/{_lambda_name(method)}")


def main() -> None:
    args = _parse_args()
    if args.n_chains < 1:
        raise ValueError("n_chains must be positive")
    if args.projection_strength < 0 or args.projection_strength > 1:
        raise ValueError("projection_strength must be between 0 and 1")
    selected_modes = sum(
        bool(value)
        for value in (args.prepare_only, args.postprocess_only, args.run_task is not None)
    )
    if selected_modes > 1:
        raise ValueError(
            "--prepare-only, --postprocess-only, and --run-task are exclusive"
        )
    selected_datasets = tuple(args.datasets)
    data_root = args.data_dir.resolve() / f"seed_{args.seed}"
    output_root = args.output_dir.resolve() / f"seed_{args.seed}"
    methods = _methods_from_args(args.lambdas)
    if args.run_task is not None:
        if len(selected_datasets) != 1:
            raise ValueError("--run-task requires exactly one dataset")
        _run_array_task(
            args.run_task,
            selected_datasets[0],
            args.seed,
            output_root,
            methods,
            args.overwrite_results,
        )
        return

    if args.postprocess_only:
        rows = collect_recovery(
            data_root, output_root, selected_datasets, methods
        )
        print(f"Wrote {len(rows)} recovery comparisons to {output_root}")
        return

    data = prepare_study_data(
        data_root,
        seed=args.seed,
        overwrite=args.overwrite_data,
        selected_datasets=selected_datasets,
    )
    run_settings = {
        "projection_strength": args.projection_strength,
        "n_mcmc": args.n_mcmc,
        "burn_in": args.burn_in,
        "progress_interval": args.progress_interval,
    }

    if not args.postprocess_only:
        for case_name, sizes in data.items():
            for (n_observations, n_simulations), case_dir in sizes.items():
                size_name = f"nobs_{n_observations}_nsim_{n_simulations}"
                comparison_dir = output_root / case_name / size_name
                configs = _write_method_configs(
                    case_dir / "config.json",
                    comparison_dir,
                    methods,
                    run_settings,
                    args.n_chains,
                    args.seed,
                )
                if args.prepare_only:
                    continue
                logs_dir = comparison_dir / "logs"
                logs_dir.mkdir(parents=True, exist_ok=True)
                for method, _ in configs.items():
                    _run_array_task(
                        SAMPLE_SIZES.index((n_observations, n_simulations))
                        * len(methods) + methods.index(method),
                        case_name,
                        args.seed,
                        output_root,
                        methods,
                        args.overwrite_results,
                    )
    if args.prepare_only:
        print(f"Prepared nested configs and data under {data_root}")
        return
    rows = collect_recovery(data_root, output_root, selected_datasets, methods)
    print(f"Wrote {len(rows)} recovery comparisons to {output_root}")


if __name__ == "__main__":
    main()
