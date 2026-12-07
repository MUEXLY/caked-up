"""Shared multichain execution and plotting helpers for IB and IBFU."""

from __future__ import annotations

import copy
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np


def sample_gaussian_prior_field(covariance: np.ndarray) -> np.ndarray:
    """Draw a zero-mean field from a positive-semidefinite covariance."""
    covariance = np.asarray(covariance, dtype=float)
    if covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]:
        raise ValueError("Field prior covariance must be a square matrix")
    covariance = (covariance + covariance.T) / 2.0
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    tolerance = 1e-10 * max(1.0, float(np.max(np.abs(eigenvalues))))
    if np.min(eigenvalues) < -tolerance:
        raise ValueError("Field prior covariance is not positive semidefinite")
    standard_normal = np.random.standard_normal(covariance.shape[0])
    return eigenvectors @ (np.sqrt(np.maximum(eigenvalues, 0.0)) * standard_normal)


def sample_prior_fields(priors, x_obs: np.ndarray) -> np.ndarray:
    """Initialize fields using each configured prior's covariance."""
    fields = []
    for index, prior in enumerate(priors):
        fields.append(
            sample_gaussian_prior_field(prior.covariance(index, x_obs))
        )
    return np.asarray(fields)


def write_kappa_trace_summary(
    results_directory: str | Path,
    kappa_chain: np.ndarray,
) -> Path:
    """Save per-iteration spatial means for quick between-chain comparison."""
    kappa_chain = np.asarray(kappa_chain, dtype=float)
    if kappa_chain.ndim != 3:
        raise ValueError("kappa_chain must have shape (iterations, parameters, x)")
    values = {"iteration": np.arange(1, kappa_chain.shape[0] + 1)}
    for index in range(kappa_chain.shape[1]):
        values[f"kappa_{index + 1}_mean"] = kappa_chain[:, index, :].mean(axis=1)
    destination = Path(results_directory) / "kappa_trace_summary.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(values))
        writer.writeheader()
        writer.writerows(
            {name: column[row] for name, column in values.items()}
            for row in range(kappa_chain.shape[0])
        )
    return destination


def compute_kappa_confounding_trace(
    sensitivities: np.ndarray,
    kappa_chain: np.ndarray,
    rcond: float = 1e-10,
) -> tuple[list[str], np.ndarray]:
    """Compute off-diagonal B_jk traces from sensitivity and kappa samples."""
    sensitivities = np.asarray(sensitivities, dtype=float)
    kappa_chain = np.asarray(kappa_chain, dtype=float)
    if sensitivities.ndim != 2:
        raise ValueError("sensitivities must have shape (observations, parameters)")
    if kappa_chain.ndim != 3:
        raise ValueError("kappa_chain must have shape (iterations, parameters, observations)")
    n_observations, n_parameters = sensitivities.shape
    if kappa_chain.shape[1:] != (n_parameters, n_observations):
        raise ValueError("kappa_chain and sensitivities have incompatible shapes")
    if not np.all(np.isfinite(sensitivities)) or not np.all(np.isfinite(kappa_chain)):
        raise ValueError("sensitivities and kappa_chain must contain only finite values")
    if rcond < 0:
        raise ValueError("rcond must be non-negative")

    pinv_sensitivities = np.linalg.pinv(sensitivities, rcond=rcond)
    trace = np.zeros((kappa_chain.shape[0], n_parameters, n_parameters))
    for kappa_index in range(n_parameters):
        weighted_kappa = (
            kappa_chain[:, kappa_index, :]
            * sensitivities[:, kappa_index][None, :]
        )
        trace[:, :, kappa_index] = weighted_kappa @ pinv_sensitivities.T

    columns = [
        f"B_{parameter_index + 1}_{kappa_index + 1}"
        for kappa_index in range(n_parameters)
        for parameter_index in range(n_parameters)
        if parameter_index != kappa_index
    ]
    return columns, trace


def write_kappa_confounding_trace(
    sensitivities: np.ndarray,
    kappa_chain: np.ndarray,
    results_directory: str | Path,
    figures_directory: str | Path,
    *,
    rcond: float = 1e-10,
    make_plot: bool = True,
    filename: str = "kappa_confounding_trace.png",
) -> tuple[Path, Path | None]:
    """Save off-diagonal B_jk values per MCMC iteration and optionally plot them."""
    columns, trace = compute_kappa_confounding_trace(
        sensitivities, kappa_chain, rcond
    )
    results_directory = Path(results_directory)
    results_directory.mkdir(parents=True, exist_ok=True)
    csv_path = results_directory / "kappa_confounding_trace.csv"
    values = {"iteration": np.arange(1, trace.shape[0] + 1)}
    for column in columns:
        _, parameter_index, kappa_index = column.split("_")
        values[column] = trace[:, int(parameter_index) - 1, int(kappa_index) - 1]
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["iteration", *columns])
        writer.writeheader()
        writer.writerows(
            {name: column_values[row] for name, column_values in values.items()}
            for row in range(trace.shape[0])
        )

    if not make_plot or not columns:
        return csv_path, None

    figures_directory = Path(figures_directory)
    figures_directory.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(
        len(columns), 1,
        figsize=(10, max(3.0, 2.8 * len(columns))),
        sharex=True,
        squeeze=False,
    )
    iterations = np.arange(1, trace.shape[0] + 1)
    for axis, column in zip(axes[:, 0], columns):
        _, parameter_index, kappa_index = column.split("_")
        axis.plot(
            iterations,
            trace[:, int(parameter_index) - 1, int(kappa_index) - 1],
            linewidth=0.8,
        )
        axis.set_ylabel(rf"$B_{{{parameter_index},{kappa_index}}}$")
        axis.grid(True, alpha=0.25)
    axes[-1, 0].set_xlabel("MCMC iteration")
    fig.suptitle("Kappa-kappa confounding traces")
    fig.tight_layout()
    plot_path = figures_directory / filename
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)
    return csv_path, plot_path


def write_posterior_predictive_summary(
    results_directory: str | Path,
    x_values: np.ndarray,
    observed: np.ndarray,
    posterior_mean: np.ndarray,
    posterior_std: np.ndarray,
) -> Path:
    destination = Path(results_directory) / "posterior_predictive_chain_summary.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["x", "observed", "posterior_mean", "posterior_std"])
        writer.writerows(zip(
            np.asarray(x_values, dtype=float).reshape(-1),
            np.asarray(observed, dtype=float).reshape(-1),
            np.asarray(posterior_mean, dtype=float).reshape(-1),
            np.asarray(posterior_std, dtype=float).reshape(-1),
        ))
    return destination


def write_kappa_field_summary(
    results_directory: str | Path,
    kappa_chain: np.ndarray,
    x_values: np.ndarray,
    x_label: str,
    parameter_names: list[str],
    parameter_labels: list[str],
    prior_lower: np.ndarray,
    prior_upper: np.ndarray,
    theta0_physical: np.ndarray,
    true_kappa: np.ndarray | None,
    burn_in: int,
) -> Path:
    """Save physical posterior summaries in a common format for both frameworks."""
    kappa_chain = np.asarray(kappa_chain, dtype=float)
    x_values = np.asarray(x_values, dtype=float).reshape(-1)
    if kappa_chain.ndim != 3 or kappa_chain.shape[2] != x_values.size:
        raise ValueError("kappa_chain and x_values have incompatible shapes")
    start = min(max(int(burn_in), 0), kappa_chain.shape[0] - 1)
    posterior = kappa_chain[start:]
    means = posterior.mean(axis=0)
    stds = posterior.std(axis=0)
    n_parameters = kappa_chain.shape[1]
    prior_lower = np.broadcast_to(np.asarray(prior_lower, dtype=float), means.shape)
    prior_upper = np.broadcast_to(np.asarray(prior_upper, dtype=float), means.shape)
    theta0_physical = np.broadcast_to(
        np.asarray(theta0_physical, dtype=float), means.shape
    )
    if true_kappa is None:
        true_kappa = np.full(means.shape, np.nan)
    else:
        true_kappa = np.asarray(true_kappa, dtype=float)
        if true_kappa.shape != means.shape:
            raise ValueError("true_kappa must have shape (parameters, x)")

    destination = Path(results_directory) / "kappa_field_posterior_summary.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "x",
        "x_label",
        "parameter",
        "parameter_label",
        "posterior_mean",
        "posterior_std",
        "prior_lower",
        "prior_upper",
        "theta0_phys",
        "true_kappa",
    ]
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for parameter in range(n_parameters):
            for point, x_value in enumerate(x_values):
                truth = true_kappa[parameter, point]
                writer.writerow({
                    "x": x_value,
                    "x_label": x_label,
                    "parameter": parameter_names[parameter],
                    "parameter_label": parameter_labels[parameter],
                    "posterior_mean": means[parameter, point],
                    "posterior_std": stds[parameter, point],
                    "prior_lower": prior_lower[parameter, point],
                    "prior_upper": prior_upper[parameter, point],
                    "theta0_phys": theta0_physical[parameter, point],
                    "true_kappa": truth if np.isfinite(truth) else "",
                })
    return destination


def _read_field_summary(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"No kappa field summary rows in {path}")
    return rows


def _write_pooled_field_summary(
    chain_summaries: list[list[dict]], destination: Path
) -> None:
    reference = chain_summaries[0]

    def index_rows(rows):
        indexed = {}
        point_indices = {}
        for row in rows:
            parameter = row["parameter"]
            point_index = point_indices.get(parameter, 0)
            indexed[(parameter, point_index)] = row
            point_indices[parameter] = point_index + 1
        return indexed

    rows_by_chain = [index_rows(rows) for rows in chain_summaries]
    if any(set(rows) != set(rows_by_chain[0]) for rows in rows_by_chain[1:]):
        raise ValueError("Kappa field grids differ between chains")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as stream:
        fieldnames = list(reference[0])
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        point_indices = {}
        for row in reference:
            parameter = row["parameter"]
            point_index = point_indices.get(parameter, 0)
            key = (parameter, point_index)
            point_indices[parameter] = point_index + 1
            chain_rows = [rows[key] for rows in rows_by_chain]
            means = np.asarray(
                [float(item["posterior_mean"]) for item in chain_rows]
            )
            stds = np.asarray(
                [float(item["posterior_std"]) for item in chain_rows]
            )
            pooled_mean = float(np.mean(means))
            pooled_std = float(np.sqrt(max(
                0.0, np.mean(stds**2 + means**2) - pooled_mean**2
            )))
            pooled = dict(row)
            pooled["posterior_mean"] = pooled_mean
            pooled["posterior_std"] = pooled_std
            writer.writerow(pooled)


def plot_chain_overlays(
    chain_results: list[Path],
    figures_directory: Path,
) -> tuple[Path, Path, Path]:
    summaries = [
        _read_field_summary(path / "kappa_field_posterior_summary.csv")
        for path in chain_results
    ]
    traces = []
    for path in chain_results:
        with (path / "kappa_trace_summary.csv").open(
            encoding="utf-8", newline=""
        ) as stream:
            traces.append(list(csv.DictReader(stream)))
    if any(not rows for rows in traces):
        raise ValueError("Kappa trace summary is empty for at least one chain")

    parameters = list(dict.fromkeys(row["parameter"] for row in summaries[0]))
    chain_fields = []
    for chain_index, rows in enumerate(summaries, start=1):
        grouped = {parameter: [] for parameter in parameters}
        for row in rows:
            if row["parameter"] not in grouped:
                raise ValueError("Kappa parameter list differs between chains")
            grouped[row["parameter"]].append(row)
        for fields in grouped.values():
            fields.sort(key=lambda row: float(row["x"]))
        chain_fields.append(grouped)

    figures_directory.mkdir(parents=True, exist_ok=True)
    colors = plt.get_cmap("tab10")
    fig, axes = plt.subplots(
        len(parameters), 1,
        figsize=(9, max(3.2, 3.2 * len(parameters))),
        sharex=True,
        squeeze=False,
    )
    for parameter_index, parameter in enumerate(parameters):
        ax = axes[parameter_index, 0]
        for chain_index, grouped in enumerate(chain_fields):
            rows = grouped[parameter]
            x = np.asarray([float(row["x"]) for row in rows])
            mean = np.asarray([float(row["posterior_mean"]) for row in rows])
            std = np.asarray([float(row["posterior_std"]) for row in rows])
            color = colors(chain_index % 10)
            label = rows[0]["parameter_label"]
            ax.plot(x, mean, color=color, label=f"Chain {chain_index + 1} mean")
            ax.fill_between(x, mean - 2 * std, mean + 2 * std, color=color, alpha=0.12)
            if chain_index == 0:
                lower = np.asarray([float(row["prior_lower"]) for row in rows])
                upper = np.asarray([float(row["prior_upper"]) for row in rows])
                ax.fill_between(
                    x, lower, upper, color="tab:orange", alpha=0.08,
                    label="Prior range",
                )
                truth_values = [
                    row.get("true_kappa", "").strip() for row in rows
                ]
                if any(truth_values):
                    truth = np.asarray([
                        float(value) if value else np.nan
                        for value in truth_values
                    ])
                    ax.plot(
                        x, truth, color="black", linestyle="--",
                        label="Known truth",
                    )
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.25)
        ax.legend()
    axes[-1, 0].set_xlabel(summaries[0][0]["x_label"])
    fig.suptitle("Kappa posterior fields by chain")
    fig.tight_layout()
    field_path = figures_directory / "multichain_kappa_field_overlay.png"
    fig.savefig(field_path, dpi=180)
    plt.close(fig)

    trace_columns = [
        key for key in traces[0][0] if key.startswith("kappa_")
    ]
    if any(
        [key for key in rows[0] if key.startswith("kappa_")] != trace_columns
        for rows in traces[1:]
    ):
        raise ValueError("Kappa trace parameters differ between chains")
    fig, axes = plt.subplots(
        len(trace_columns), 1,
        figsize=(10, max(3.0, 2.8 * len(trace_columns))),
        sharex=True,
        squeeze=False,
    )
    for parameter_index, column in enumerate(trace_columns):
        ax = axes[parameter_index, 0]
        for chain_index, rows in enumerate(traces):
            iterations = np.asarray(
                [int(row["iteration"]) for row in rows]
            )
            values = np.asarray([float(row[column]) for row in rows])
            ax.plot(
                iterations,
                values,
                color=colors(chain_index % 10),
                linewidth=0.8,
                alpha=0.8,
                label=f"Chain {chain_index + 1}",
            )
        ax.set_ylabel(column.replace("_mean", ""))
        ax.grid(True, alpha=0.25)
        ax.legend()
    axes[-1, 0].set_xlabel("MCMC iteration")
    fig.suptitle("Kappa field-mean traces by chain")
    fig.tight_layout()
    trace_path = figures_directory / "multichain_kappa_trace_overlay.png"
    fig.savefig(trace_path, dpi=180)
    plt.close(fig)

    predictive = []
    for path in chain_results:
        with (path / "posterior_predictive_chain_summary.csv").open(
            encoding="utf-8", newline=""
        ) as stream:
            rows = list(csv.DictReader(stream))
            rows.sort(key=lambda row: float(row["x"]))
            predictive.append(rows)
    if any(not rows for rows in predictive):
        raise ValueError("Posterior predictive summary is empty for a chain")
    reference_x = np.asarray([float(row["x"]) for row in predictive[0]])
    if any(
        not np.allclose(
            [float(row["x"]) for row in rows], reference_x
        )
        for rows in predictive[1:]
    ):
        raise ValueError("Observation x coordinates differ between chains")
    fig, ax = plt.subplots(figsize=(9, 5))
    for chain_index, rows in enumerate(predictive):
        mean = np.asarray([float(row["posterior_mean"]) for row in rows])
        std = np.asarray([float(row["posterior_std"]) for row in rows])
        color = colors(chain_index % 10)
        ax.plot(
            reference_x, mean, color=color, label=f"Chain {chain_index + 1}"
        )
        ax.fill_between(
            reference_x, mean - 2 * std, mean + 2 * std,
            color=color, alpha=0.12,
        )
    observed = np.asarray([float(row["observed"]) for row in predictive[0]])
    ax.scatter(reference_x, observed, color="black", marker="o", label="Observed")
    ax.set_xlabel("Application domain")
    ax.set_ylabel("Observation")
    ax.set_title("Posterior predictive results by chain")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    predictive_path = figures_directory / "multichain_posterior_predictive_overlay.png"
    fig.savefig(predictive_path, dpi=180)
    plt.close(fig)
    return field_path, trace_path, predictive_path


def plot_kappa_confounding_chain_overlay(
    chain_results: list[Path],
    figures_directory: Path,
) -> Path | None:
    """Overlay off-diagonal B_jk traces from each chain."""
    traces = []
    for path in chain_results:
        with (path / "kappa_confounding_trace.csv").open(
            encoding="utf-8", newline=""
        ) as stream:
            traces.append(list(csv.DictReader(stream)))
    if any(not rows for rows in traces):
        raise ValueError("Kappa confounding trace is empty for at least one chain")

    columns = [key for key in traces[0][0] if key != "iteration"]
    if any(
        [key for key in rows[0] if key != "iteration"] != columns
        for rows in traces[1:]
    ):
        raise ValueError("Kappa confounding trace parameters differ between chains")
    if not columns:
        return None

    figures_directory.mkdir(parents=True, exist_ok=True)
    colors = plt.get_cmap("tab10")
    fig, axes = plt.subplots(
        len(columns), 1,
        figsize=(10, max(3.0, 2.8 * len(columns))),
        sharex=True,
        squeeze=False,
    )
    for axis, column in zip(axes[:, 0], columns):
        for chain_index, rows in enumerate(traces):
            iterations = np.asarray(
                [int(row["iteration"]) for row in rows]
            )
            values = np.asarray([float(row[column]) for row in rows])
            axis.plot(
                iterations,
                values,
                color=colors(chain_index % 10),
                linewidth=0.8,
                alpha=0.8,
                label=f"Chain {chain_index + 1}",
            )
        parameter_index, kappa_index = column.split("_")[1:]
        axis.set_ylabel(rf"$B_{{{parameter_index},{kappa_index}}}$")
        axis.grid(True, alpha=0.25)
        axis.legend()
    axes[-1, 0].set_xlabel("MCMC iteration")
    fig.suptitle("Kappa-kappa confounding traces by chain")
    fig.tight_layout()
    plot_path = figures_directory / "multichain_kappa_confounding_trace_overlay.png"
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)
    return plot_path


def run_multichain_if_enabled(
    config_path: str | Path,
    script_path: str | Path,
    config: dict,
    framework: str,
) -> bool:
    """Run configured independent chains and create chain-overlay outputs."""
    calibration = config.get("calibration_settings", {})
    settings = calibration.get("multi_chain_settings", {})
    if not settings.get("enabled", True) or settings.get("chain_index") is not None:
        return False

    n_chains = int(settings.get("n_chains", 3))
    if n_chains < 1:
        raise ValueError("calibration_settings.multi_chain_settings.n_chains must be positive")

    output = config.get("output_settings", {})
    if framework == "IBFU":
        results_value = output.get("results_path", "results")
    elif framework == "IB":
        results_value = output.get("results_options", {}).get(
            "results_path", "results"
        )
    else:
        raise ValueError(f"Unknown multichain framework: {framework}")
    results_root = Path(results_value).expanduser().resolve()
    figures_root = Path(output.get("figures_path", results_root / "figures"))
    if not figures_root.is_absolute():
        figures_root = Path.cwd() / figures_root
    figures_root = figures_root.resolve()
    results_root.mkdir(parents=True, exist_ok=True)
    config_directory = results_root / "multichain_configs"
    config_directory.mkdir(parents=True, exist_ok=True)

    base_seed = settings.get(
        "random_seed",
        config.get("random_seed", calibration.get("random_seed", 0)),
    )
    base_seed = 0 if base_seed is None else int(base_seed)
    initialize_from_prior = bool(settings.get("initialize_from_prior", True))
    chain_results = []
    chain_seeds = []

    for chain_index in range(n_chains):
        chain_number = chain_index + 1
        chain_name = f"chain_{chain_number:02d}"
        chain_root = results_root / "chains" / chain_name
        chain_result_path = chain_root / "results"
        chain_figure_path = figures_root / "chains" / chain_name
        chain_result_path.mkdir(parents=True, exist_ok=True)
        chain_figure_path.mkdir(parents=True, exist_ok=True)

        chain_config = copy.deepcopy(config)
        chain_calibration = chain_config.setdefault("calibration_settings", {})
        chain_settings = chain_calibration.setdefault("multi_chain_settings", {})
        chain_settings.update({
            "enabled": False,
            "n_chains": n_chains,
            "chain_index": chain_number,
            "initialize_from_prior": initialize_from_prior,
            "random_seed": base_seed,
        })
        chain_seed = base_seed + chain_index
        chain_config["random_seed"] = chain_seed
        chain_config["emulator_random_seed"] = base_seed
        chain_output = chain_config.setdefault("output_settings", {})
        chain_output["figures_path"] = str(chain_figure_path)
        if framework == "IBFU":
            chain_output["results_path"] = str(chain_result_path)
        else:
            chain_results_options = chain_output.setdefault("results_options", {})
            chain_results_options["results_path"] = str(chain_result_path)
            chain_output["orthogonality_comparison_diagnostic"] = True

        chain_config_path = config_directory / f"{chain_name}.json"
        with chain_config_path.open("w", encoding="utf-8") as stream:
            json.dump(chain_config, stream, indent=2)
            stream.write("\n")

        print(
            f"\nRunning {framework} chain {chain_number}/{n_chains} "
            f"(seed {chain_seed})...",
            flush=True,
        )
        subprocess.run(
            [sys.executable, str(Path(script_path).resolve()), str(chain_config_path)],
            cwd=os.getcwd(),
            check=True,
        )
        chain_results.append(chain_result_path)
        chain_seeds.append(chain_seed)

    field_summaries = [
        _read_field_summary(path / "kappa_field_posterior_summary.csv")
        for path in chain_results
    ]
    _write_pooled_field_summary(
        field_summaries,
        results_root / "kappa_field_posterior_summary.csv",
    )
    field_plot, trace_plot, predictive_plot = plot_chain_overlays(
        chain_results, figures_root
    )
    confounding_plot = None
    if output.get("figure_options", {}).get("kappa_confounding_trace", True):
        confounding_plot = plot_kappa_confounding_chain_overlay(
            chain_results, figures_root
        )
    manifest = {
        "framework": framework,
        "n_chains": n_chains,
        "random_seed": base_seed,
        "chain_seeds": chain_seeds,
        "initialize_from_prior": initialize_from_prior,
        "chain_results": [str(path) for path in chain_results],
        "overlay_figures": [
            str(field_plot),
            str(trace_plot),
            str(predictive_plot),
            *([str(confounding_plot)] if confounding_plot else []),
        ],
    }
    with (results_root / "multichain_manifest.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
    print(f"\nSaved multichain field overlay: {field_plot}")
    print(f"Saved multichain trace overlay: {trace_plot}")
    print(f"Saved multichain posterior predictive overlay: {predictive_plot}")
    if confounding_plot:
        print(f"Saved multichain kappa confounding overlay: {confounding_plot}")
    return True
