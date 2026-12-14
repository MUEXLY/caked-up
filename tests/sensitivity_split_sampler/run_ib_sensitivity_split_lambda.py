#!/usr/bin/env python3
"""Run IB sensitivity-split calibrations at fixed lambda values."""

from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = (
    REPO_ROOT
    / "synthetic_datasets"
    / "ib_multivariate_surface_truth"
    / "x_z_dependent_kappa"
    / "config.json"
)
DEFAULT_OUTPUT_DIR = (
    REPO_ROOT / "results" / "ib_sensitivity_split_lambda"
    / "diagnostic_tests" / "x_z_thetaSensitivity" / "surface_test_flexiblePrior_scaledNoise_v3"
)
IB_MAIN = REPO_ROOT / "frameworks" / "integrated_delta" / "main.py"
DISABLED_VALIDATIONS = (
    "kappa_hyperprior_sensitivity",
    "holdout_sensitivity",
    "holdout_predictions",
    "holdout_nrmse_sensitivity",
)
DEFAULT_UNORTHOGONALIZED = "default_unorthogonalized"
UNORTHOGONALIZED = "unorthogonalized"
UNORTHOGONALIZED_LAMBDA = 1.0


def _lambda_name(value: float | None | str) -> str:
    if value == DEFAULT_UNORTHOGONALIZED:
        return DEFAULT_UNORTHOGONALIZED
    if value == UNORTHOGONALIZED:
        return UNORTHOGONALIZED
    if value is None:
        return "lambda_none"
    return f"lambda_{value:g}".replace(".", "p")


def _lambda_label(value: float | None | str) -> str:
    if value == DEFAULT_UNORTHOGONALIZED:
        return "No orthog. (original priors)"
    if value == UNORTHOGONALIZED:
        return rf"Split no projection ($\lambda={UNORTHOGONALIZED_LAMBDA:g}$)"
    if value is None:
        return "Weighted orthogonality (no split prior)"
    return rf"$\lambda={value:g}$"


def _case_label(output_dir: Path, value: float | None | str) -> str:
    label = _lambda_label(value)
    if value is None or value == UNORTHOGONALIZED:
        return label
    config_path = output_dir / "configs" / f"{_lambda_name(value)}.json"
    if not config_path.is_file():
        return label
    with config_path.open(encoding="utf-8") as stream:
        config = json.load(stream)
    strength = float(
        config["calibration_settings"]["orthogonalization_settings"]
        ["kappa"]["settings"].get("projection_strength", 1.0)
    )
    if strength != 1.0:
        return f"{label} (projection={strength:g})"
    return label


def _case_axis_label(value: float | None | str) -> str:
    if value == DEFAULT_UNORTHOGONALIZED:
        return "No orthog.\n(original priors)"
    if value == UNORTHOGONALIZED:
        return "Split no projection\n(lambda=1)"
    if value is None:
        return "Weighted orthog.\n(no split prior)"
    return _lambda_label(value)


def _parse_lambda(value: str) -> float | None:
    if value.lower() == "none":
        return None
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "lambda values must be positive numbers or 'none'"
        ) from exc
    if not np.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError(
            "lambda values must be finite and positive, or 'none'"
        )
    return parsed


def _apply_run_settings(config: dict, run_settings: dict | None) -> None:
    if not run_settings:
        return
    calibration = config.setdefault("calibration_settings", {})
    n_mcmc = run_settings.get("n_mcmc")
    burn_in = run_settings.get("burn_in")
    if n_mcmc is not None:
        if n_mcmc < 1:
            raise ValueError("n_mcmc must be positive")
        calibration["N_mcmc"] = int(n_mcmc)
    if burn_in is not None:
        if burn_in < 0:
            raise ValueError("burn_in must be non-negative")
        calibration["burn_in"] = int(burn_in)
    if calibration.get("burn_in", 0) > calibration.get("N_mcmc", 0):
        raise ValueError("burn_in cannot exceed N_mcmc")

    theta0_values = run_settings.get("theta0")
    if theta0_values is not None:
        theta0_values = np.asarray(theta0_values, dtype=float)
        if theta0_values.shape != (2,) or not np.all(np.isfinite(theta0_values)):
            raise ValueError(
                "theta0 must contain two finite physical values for this benchmark"
            )
        theta_settings = calibration.setdefault("theta_settings", {})
        theta_settings["theta_initialization"] = "fixed"
        theta_settings["fixed_settings"] = {
            "use_mean": False,
            "fixed_values": theta0_values.tolist(),
        }

    prior_overrides = {
        "rho": (
            run_settings.get("rho_log_mu"),
            run_settings.get("rho_log_sigma"),
        ),
        "sigma": (
            run_settings.get("sigma_log_mu"),
            run_settings.get("sigma_log_sigma"),
        ),
    }
    if any(value is not None for pair in prior_overrides.values() for value in pair):
        fields = list(
            config.get("hyperprior_settings", {})
            .get("kappa_fields", {})
            .values()
        )
        if len(fields) < 2:
            raise ValueError("The baseline config must define two kappa priors")
        for index, field in enumerate(fields[:2]):
            for name, (log_mu_values, log_sigma_values) in prior_overrides.items():
                if log_mu_values is None and log_sigma_values is None:
                    continue
                prior = field.setdefault(name, {})
                if log_mu_values is not None:
                    prior["log_mu"] = float(log_mu_values[index])
                if log_sigma_values is not None:
                    log_sigma = float(log_sigma_values[index])
                    if not np.isfinite(log_sigma) or log_sigma <= 0:
                        raise ValueError(f"{name} log_sigma must be positive")
                    prior["log_sigma"] = log_sigma
                if log_mu_values is not None and not np.isfinite(
                    float(log_mu_values[index])
                ):
                    raise ValueError(f"{name} log_mu must be finite")

    progress_interval = run_settings.get("progress_interval")
    if progress_interval is not None:
        if progress_interval < 1:
            raise ValueError("progress_interval must be positive")
        settings = calibration.setdefault(
            "orthogonalization_settings", {}
        ).setdefault("kappa", {}).setdefault("settings", {})
        settings["progress_interval"] = int(progress_interval)
    projection_strength = run_settings.get("projection_strength")
    if projection_strength is not None:
        projection_strength = float(projection_strength)
        if (
            not np.isfinite(projection_strength)
            or not 0.0 <= projection_strength <= 1.0
        ):
            raise ValueError("projection_strength must be between 0 and 1")
        settings = calibration.setdefault(
            "orthogonalization_settings", {}
        ).setdefault("kappa", {}).setdefault("settings", {})
        settings["projection_strength"] = projection_strength


def build_run_configs(
    baseline: dict,
    output_dir: Path,
    lambda_values,
    run_settings: dict | None = None,
):
    configs = {}
    for lambda_value in lambda_values:
        config = copy.deepcopy(baseline)
        _apply_run_settings(config, run_settings)
        calibration = config.setdefault("calibration_settings", {})
        multi_chain = calibration.setdefault("multi_chain_settings", {})
        multi_chain["enabled"] = True
        multi_chain.setdefault("n_chains", 3)

        orthogonalization = calibration.setdefault(
            "orthogonalization_settings", {}
        )
        orthogonalization.pop("delta_eta", None)
        kappa = orthogonalization.setdefault("kappa", {})
        settings = kappa.setdefault("settings", {})
        if lambda_value == DEFAULT_UNORTHOGONALIZED:
            kappa["method"] = "basis_projection"
            settings["enabled"] = False
            settings.pop("lambda", None)
            settings.pop("projection_strength", None)
            settings.pop("proposal_step_size", None)
        else:
            kappa["method"] = "weighted_sensitivity_projection"
            settings["enabled"] = True
        if lambda_value == UNORTHOGONALIZED:
            settings["lambda"] = UNORTHOGONALIZED_LAMBDA
            settings["projection_strength"] = 0.0
        elif lambda_value is None:
            settings.pop("lambda", None)
            settings["projection_strength"] = 1.0
        elif lambda_value != DEFAULT_UNORTHOGONALIZED:
            settings["lambda"] = float(lambda_value)
        if lambda_value != DEFAULT_UNORTHOGONALIZED:
            settings.setdefault("projection_strength", 1.0)
            settings.setdefault("proposal_step_size", 0.15)

        run_name = _lambda_name(lambda_value)
        output = config.setdefault("output_settings", {})
        output["figures_path"] = str(output_dir / run_name / "figures")
        results = output.setdefault("results_options", {})
        results["results_path"] = str(output_dir / run_name / "results")
        figure_options = output.setdefault("figure_options", {})
        figure_options["mcmc_diagnostics"] = True
        figure_options["data_priors"]=True
        figure_options["posterior_predict_physical"] = True
        figure_options["emulator_prior_predictive"] = True
        for option in DISABLED_VALIDATIONS:
            figure_options[option] = False
        validation = output.setdefault("validation_options", {})
        validation.setdefault("external_validation", {})["enabled"] = False
        configs[lambda_value] = config
    return configs


def write_run_configs(
    config_path: Path,
    output_dir: Path,
    lambda_values,
    run_settings: dict | None = None,
):
    with config_path.open(encoding="utf-8") as stream:
        baseline = json.load(stream)
    configs = build_run_configs(
        baseline, output_dir, lambda_values, run_settings
    )
    config_directory = output_dir / "configs"
    config_directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for lambda_value, config in configs.items():
        path = config_directory / f"{_lambda_name(lambda_value)}.json"
        with path.open("w", encoding="utf-8") as stream:
            json.dump(config, stream, indent=2)
            stream.write("\n")
        paths[lambda_value] = path
    return paths


def _chain_result_paths(results_dir: Path):
    manifest_path = results_dir / "multichain_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing multichain manifest at {manifest_path}"
        )
    with manifest_path.open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    return [Path(path) for path in manifest["chain_results"]]


def _read_csv(path: Path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _rank_normalize(values):
    flat = np.asarray(values, dtype=float).reshape(-1)
    ranks = rankdata(flat, method="average")
    probabilities = (ranks - 3.0 / 8.0) / (len(flat) + 1.0 / 4.0)
    return ndtri(probabilities).reshape(np.shape(values))


def _basic_split_rhat(chains):
    n_chains, n_draws = chains.shape
    within = np.mean(np.var(chains, axis=1, ddof=1))
    if not np.isfinite(within) or within <= 0:
        return np.nan
    between = n_draws * np.var(np.mean(chains, axis=1), ddof=1)
    variance = (n_draws - 1.0) / n_draws * within + between / n_draws
    return float(np.sqrt(variance / within))


def _rank_normalized_split_rhat(chains):
    """Return folded rank-normalized split-Rhat across independent chains."""
    chains = np.asarray(chains, dtype=float)
    if (
        chains.ndim != 2
        or chains.shape[0] < 2
        or chains.shape[1] < 4
        or not np.all(np.isfinite(chains))
    ):
        return np.nan
    half = chains.shape[1] // 2
    split = np.concatenate((chains[:, :half], chains[:, -half:]), axis=0)
    ranked = _rank_normalize(split)
    folded = _rank_normalize(np.abs(split - np.median(split)))
    estimates = (_basic_split_rhat(ranked), _basic_split_rhat(folded))
    finite = [value for value in estimates if np.isfinite(value)]
    return max(finite) if finite else np.nan


def _mean_autocovariance(chains):
    n_chains, n_draws = chains.shape
    fft_length = 1 << (2 * n_draws - 1).bit_length()
    centered = chains - np.mean(chains, axis=1, keepdims=True)
    transforms = np.fft.rfft(centered, n=fft_length, axis=1)
    autocovariances = np.fft.irfft(
        transforms * np.conjugate(transforms),
        n=fft_length,
        axis=1,
    )[:, :n_draws] / n_draws
    return np.mean(autocovariances, axis=0)


def _bulk_effective_sample_size(chains):
    """Estimate bulk ESS with rank normalization and Geyer's positive pairs."""
    chains = np.asarray(chains, dtype=float)
    if (
        chains.ndim != 2
        or chains.shape[0] < 2
        or chains.shape[1] < 4
        or not np.all(np.isfinite(chains))
    ):
        return np.nan
    half = chains.shape[1] // 2
    split = np.concatenate((chains[:, :half], chains[:, -half:]), axis=0)
    ranked = _rank_normalize(split)
    n_chains, n_draws = ranked.shape
    within = np.mean(np.var(ranked, axis=1, ddof=1))
    if not np.isfinite(within) or within <= 0:
        return np.nan
    between = n_draws * np.var(np.mean(ranked, axis=1), ddof=1)
    variance = (n_draws - 1.0) / n_draws * within + between / n_draws
    if not np.isfinite(variance) or variance <= 0:
        return np.nan
    rho = 1.0 - (within - _mean_autocovariance(ranked)) / variance
    rho[0] = 1.0
    positive_pair_sum = 0.0
    previous_pair_sum = np.inf
    for lag in range(1, n_draws - 1, 2):
        pair_sum = rho[lag] + rho[lag + 1]
        if not np.isfinite(pair_sum) or pair_sum < 0:
            break
        pair_sum = min(pair_sum, previous_pair_sum)
        positive_pair_sum += pair_sum
        previous_pair_sum = pair_sum
    integrated_time = max(1.0, 1.0 + 2.0 * positive_pair_sum)
    return float(min(n_chains * n_draws, n_chains * n_draws / integrated_time))


def _mixing_metrics(chains, parameter):
    chains = np.asarray(chains, dtype=float)
    return {
        "parameter": parameter,
        "rhat": _rank_normalized_split_rhat(chains),
        "bulk_ess": _bulk_effective_sample_size(chains),
        "chains": int(chains.shape[0]) if chains.ndim == 2 else 0,
        "draws_per_chain": int(chains.shape[1]) if chains.ndim == 2 else 0,
    }


def _write_lambda_mixing_diagnostics(output_dir: Path, lambda_values):
    """Write post-burn-in rank-Rhat/bulk-ESS summaries across split chains."""
    metric_rows = []
    for lambda_value in lambda_values:
        if lambda_value is None or lambda_value == DEFAULT_UNORTHOGONALIZED:
            continue
        case_label = _case_label(output_dir, lambda_value)
        chain_dirs = _chain_result_paths(
            output_dir / _lambda_name(lambda_value) / "results"
        )
        trace_paths = [
            chain_dir / "sensitivity_split_diagnostic_trace.csv"
            for chain_dir in chain_dirs
        ]
        if not trace_paths or not all(path.is_file() for path in trace_paths):
            print(
                f"Skipping mixing diagnostics for {case_label}: "
                "one or more chain traces are missing."
            )
            continue
        traces = [_read_csv(path) for path in trace_paths]
        if len(traces) < 2:
            raise ValueError(
                f"At least two chains are required for {case_label}"
            )
        if any(not rows for rows in traces):
            raise ValueError(
                f"Empty diagnostic trace for {case_label}"
            )
        burn_in_values = {
            int(rows[0]["burn_in"])
            for rows in traces
            if rows and "burn_in" in rows[0]
        }
        if len(burn_in_values) > 1:
            raise ValueError(
                f"Chains disagree on burn-in for {case_label}"
            )
        if burn_in_values:
            burn_in = burn_in_values.pop()
        else:
            config_path = (
                output_dir / "configs"
                / f"{_lambda_name(lambda_value)}.json"
            )
            if config_path.is_file():
                with config_path.open(encoding="utf-8") as stream:
                    run_config = json.load(stream)
                burn_in = int(
                    run_config["calibration_settings"]["burn_in"]
                )
            else:
                raise FileNotFoundError(
                    f"Cannot determine burn-in for {case_label}"
                )
        columns = set(traces[0][0]) - {"iteration", "burn_in"}
        for rows in traces[1:]:
            columns.intersection_update(rows[0])

        primary_order = (
            "ell", "s2", "tau2", "sigma2", "c1", "c2",
            "m_rms", "n_rms", "n_hat_rms",
            "kappa1_mean", "kappa1_rms", "kappa2_mean", "kappa2_rms",
            "kappa_constant_rms", "kappa_seen_rms",
            "kappa_unseen_rms", "kappa_sum_rms",
        )
        spatial_columns = sorted(
            column for column in columns
            if column.startswith(("kappa1_obs_", "kappa2_obs_"))
        )
        parameters = [
            column for column in (*primary_order, *spatial_columns)
            if column in columns
        ]
        for parameter in parameters:
            chain_values = []
            for rows in traces:
                post_burn = [
                    row for row in rows
                    if int(row["iteration"]) > burn_in
                ]
                chain_values.append(
                    [float(row[parameter]) for row in post_burn]
                )
            lengths = {len(values) for values in chain_values}
            if len(lengths) != 1 or not lengths or next(iter(lengths)) < 4:
                raise ValueError(
                    f"Insufficient or inconsistent post-burn-in samples for "
                    f"{parameter} at {case_label}"
                )
            result = _mixing_metrics(chain_values, parameter)
            result["case"] = case_label
            result["lambda"] = (
                UNORTHOGONALIZED_LAMBDA
                if lambda_value == UNORTHOGONALIZED
                else float(lambda_value)
            )
            result["status"] = (
                "meets thresholds"
                if (
                    np.isfinite(result["rhat"])
                    and result["rhat"] <= 1.01
                    and np.isfinite(result["bulk_ess"])
                    and result["bulk_ess"] >= 400
                )
                else "review"
            )
            metric_rows.append(result)

    if not metric_rows:
        return None
    csv_path = output_dir / "lambda_chain_mixing_diagnostics.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "case", "lambda", "parameter", "rhat", "bulk_ess",
                "chains", "draws_per_chain", "status",
            ),
        )
        writer.writeheader()
        writer.writerows(metric_rows)

    parameter_labels = {
        "ell": r"Length scale $\ell$",
        "s2": r"Seen/constant scale $s^2$",
        "tau2": r"Unseen scale $\tau^2$",
        "sigma2": r"Observation variance $\sigma^2$",
        "c1": "Constant shift c1",
        "c2": "Constant shift c2",
        "m_rms": "Latent seen-field RMS",
        "n_rms": "Latent unseen-field RMS",
        "n_hat_rms": "Projected unseen-field RMS",
        "kappa1_mean": "Projected kappa1 mean",
        "kappa1_rms": "Projected kappa1 RMS",
        "kappa2_mean": "Projected kappa2 mean",
        "kappa2_rms": "Projected kappa2 RMS",
        "kappa_constant_rms": "Projected constant component RMS",
        "kappa_seen_rms": "Projected seen component RMS",
        "kappa_unseen_rms": "Projected unseen component RMS",
        "kappa_sum_rms": "Projected total kappa RMS",
    }
    displayed_parameters = [
        name for name in parameter_labels
        if any(row["parameter"] == name for row in metric_rows)
    ]
    figure, axes = plt.subplots(
        1, 2,
        figsize=(13, max(5.5, 0.42 * len(displayed_parameters))),
        sharey=True,
    )
    comparison_cases = list(dict.fromkeys(
        row["case"] for row in metric_rows
    ))
    colors = plt.get_cmap("viridis")(
        np.linspace(0.08, 0.92, len(comparison_cases))
    )
    y_base = np.arange(len(displayed_parameters))
    offsets = (
        np.linspace(-0.15, 0.15, len(comparison_cases))
        if len(comparison_cases) > 1 else np.array([0.0])
    )
    rhat_values = [
        row["rhat"] for row in metric_rows
        if np.isfinite(row["rhat"])
    ]
    rhat_max = max([1.05, *(value * 1.03 for value in rhat_values)])
    for case_index, (case_label, color) in enumerate(
        zip(comparison_cases, colors)
    ):
        rows_by_parameter = {
            row["parameter"]: row for row in metric_rows
            if row["case"] == case_label
        }
        for parameter_index, parameter in enumerate(displayed_parameters):
            row = rows_by_parameter.get(parameter)
            if row is None:
                continue
            y = y_base[parameter_index] + offsets[case_index]
            if np.isfinite(row["rhat"]):
                axes[0].scatter(
                    row["rhat"], y, color=color, s=28,
                    label=case_label
                    if parameter_index == 0 else None,
                )
            if np.isfinite(row["bulk_ess"]):
                axes[1].scatter(
                    row["bulk_ess"], y, color=color, s=28,
                    label=case_label
                    if parameter_index == 0 else None,
                )
    axes[0].axvline(1.01, color="tab:red", linestyle="--", linewidth=1)
    axes[0].set_xlim(min(0.98, min(rhat_values, default=0.98) - 0.01), rhat_max)
    axes[0].set_xlabel("Rank-normalized split-$\\hat R$ (≤ 1.01 target)")
    axes[0].set_title("Between-chain agreement")
    axes[1].axvline(400, color="tab:red", linestyle="--", linewidth=1)
    maximum_ess = max(
        row["chains"] * row["draws_per_chain"] for row in metric_rows
    )
    axes[1].set_xlim(0, max(420, maximum_ess * 1.03))
    axes[1].set_xlabel("Bulk effective sample size (≥ 400 target)")
    axes[1].set_title("Within-chain information")
    axes[1].legend(title="Comparison", loc="best", fontsize=8)
    axes[0].set_yticks(y_base)
    axes[0].set_yticklabels([
        parameter_labels[name] for name in displayed_parameters
    ])
    for axis in axes:
        axis.invert_yaxis()
        axis.grid(axis="x", alpha=0.25)
    figure.suptitle(
        "Post-burn-in mixing diagnostics by comparison case\n"
        "R-hat near 1 and bulk ESS ≥ 400 are common screening targets; "
        "they do not prove convergence",
        fontsize=12,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    figure_path = output_dir / "lambda_chain_mixing_diagnostics.png"
    figure.savefig(figure_path, dpi=180)
    plt.close(figure)
    return csv_path, figure_path


def _pool_mean_std(means, stds):
    """Pool chain-level normal moments using the law of total variance."""
    means = np.asarray(means, dtype=float)
    stds = np.asarray(stds, dtype=float)
    pooled_mean = means.mean(axis=0)
    pooled_variance = np.mean(stds**2 + means**2, axis=0) - pooled_mean**2
    return pooled_mean, np.sqrt(np.maximum(pooled_variance, 0.0))


def _read_kappa_summary(chain_results):
    """Pool marginal kappa summaries across independent chains."""
    by_chain = []
    for chain_dir in chain_results:
        path = chain_dir / "kappa_field_posterior_summary.csv"
        if not path.exists():
            return None
        rows = _read_csv(path)
        parameters = list(dict.fromkeys(row["parameter"] for row in rows))
        first_parameter_rows = [
            row for row in rows if row["parameter"] == parameters[0]
        ]
        first_parameter_rows.sort(key=lambda row: float(row["x"]))
        x_values = np.asarray(
            [float(row["x"]) for row in first_parameter_rows], dtype=float
        )
        chain = {
            "x": x_values,
            "x_label": next(
                (row.get("x_label") for row in rows if row.get("x_label")),
                "Application domain",
            ),
            "parameters": {},
        }
        for parameter in parameters:
            selected = [row for row in rows if row["parameter"] == parameter]
            selected.sort(key=lambda row: float(row["x"]))
            chain["parameters"][parameter] = (
                np.asarray([float(row["posterior_mean"]) for row in selected]),
                np.asarray([float(row["posterior_std"]) for row in selected]),
                selected[0].get("parameter_label", parameter),
                np.asarray([float(row["prior_lower"]) for row in selected]),
                np.asarray([float(row["prior_upper"]) for row in selected]),
                np.asarray([
                    float(row["true_kappa"]) if row.get("true_kappa", "").strip()
                    else np.nan
                    for row in selected
                ]),
            )
        by_chain.append(chain)

    if not by_chain:
        return None
    reference = by_chain[0]
    pooled = {
        "x": reference["x"],
        "x_label": reference["x_label"],
        "parameters": {},
    }
    for chain in by_chain[1:]:
        if not np.allclose(chain["x"], reference["x"]):
            raise ValueError("Kappa summary locations differ across chains")
        if chain["parameters"].keys() != reference["parameters"].keys():
            raise ValueError("Kappa parameter summaries differ across chains")
    for parameter, (first_mean, first_std, label, prior_lower, prior_upper, truth) in reference["parameters"].items():
        means = [chain["parameters"][parameter][0] for chain in by_chain]
        stds = [chain["parameters"][parameter][1] for chain in by_chain]
        pooled["parameters"][parameter] = (
            *_pool_mean_std(means, stds), label,
            prior_lower, prior_upper, truth,
        )
    return pooled


def _plot_lambda_kappa_fields(output_dir, lambda_values, kappa_summaries):
    """Facet pooled kappa posterior fields by method and parameter."""
    available = [value for value in lambda_values if kappa_summaries.get(value)]
    if not available:
        return None
    parameters = list(kappa_summaries[available[0]]["parameters"])
    for value in available[1:]:
        if list(kappa_summaries[value]["parameters"]) != parameters:
            raise ValueError("Kappa parameter summaries differ between lambda cases")

    n_cases = len(available)
    n_parameters = len(parameters)
    figure, axes = plt.subplots(
        n_cases, n_parameters,
        figsize=(5.2 * n_parameters, max(3.0, 2.7 * n_cases)),
        sharex="col", sharey="col", squeeze=False,
    )
    colors = plt.get_cmap("tab10")
    limits = {}
    for parameter in parameters:
        values_for_limits = []
        for case in available:
            mean, std, _, lower, upper, truth = kappa_summaries[case]["parameters"][parameter]
            values_for_limits.extend((mean - 2 * std, mean + 2 * std, lower, upper))
            if np.any(np.isfinite(truth)):
                values_for_limits.append(truth[np.isfinite(truth)])
        finite = np.concatenate([
            np.asarray(values, dtype=float).reshape(-1)
            for values in values_for_limits
        ])
        finite = finite[np.isfinite(finite)]
        low, high = float(np.min(finite)), float(np.max(finite))
        padding = max(0.05 * (high - low), 1e-8)
        limits[parameter] = (low - padding, high + padding)

    for row_index, case in enumerate(available):
        for column_index, parameter in enumerate(parameters):
            axis = axes[row_index, column_index]
            mean, std, label, lower, upper, truth = (
                kappa_summaries[case]["parameters"][parameter]
            )
            x = kappa_summaries[case]["x"]
            color = colors(column_index % 10)
            axis.fill_between(
                x, lower, upper, color="tab:orange", alpha=0.12,
                label="Prior range",
            )
            axis.fill_between(
                x, mean - 2 * std, mean + 2 * std,
                color=color, alpha=0.18, label="Posterior ±2 SD",
            )
            axis.plot(x, mean, color=color, linewidth=1.6, label="Posterior mean")
            axis.axhline(0.0, color="#555555", linewidth=0.9, linestyle=":", label="Zero")
            if np.any(np.isfinite(truth)):
                axis.plot(
                    x, truth, color="black", linestyle="--", linewidth=1.2,
                    label="Known truth",
                )
            axis.set_ylim(*limits[parameter])
            axis.grid(alpha=0.25)
            if row_index == 0:
                axis.set_title(label)
            if column_index == 0:
                axis.set_ylabel(f"{_case_axis_label(case)}\nKappa correction")
            if row_index == n_cases - 1:
                axis.set_xlabel(kappa_summaries[case].get("x_label", "Application domain"))
            if row_index == 0 and column_index == 0:
                axis.legend(fontsize=8, loc="best")

    figure.suptitle(
        "Kappa posterior fields by orthogonality method\n"
        "Shared y-axis limits within each parameter across all cases",
        fontsize=13,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    destination = output_dir / "lambda_kappa_field_comparison.png"
    figure.savefig(destination, dpi=180)
    plt.close(figure)
    return destination


def _plot_sensitivity_split_traces(output_dir, lambda_values):
    """Plot sampler traces and the projected-component reconstruction error."""
    cases = []
    for value in lambda_values:
        if value is None or value == DEFAULT_UNORTHOGONALIZED:
            continue
        result_dir = output_dir / _lambda_name(value) / "results"
        chain_dirs = _chain_result_paths(result_dir)
        chain_rows = []
        for chain_dir in chain_dirs:
            path = chain_dir / "sensitivity_split_diagnostic_trace.csv"
            if not path.exists():
                chain_rows = []
                break
            chain_rows.append(_read_csv(path))
        if chain_rows:
            cases.append((value, chain_rows))
    if not cases:
        return None

    row_specs = [
        ("log_target", "Log target (centered per chain)"),
        ("ell", r"Length scale $\ell$"),
        ("s2", r"Seen/constant scale $s^2$"),
        ("tau2", r"Unseen scale $\tau^2$"),
        ("c", "Constant latent trace (normalized scale)"),
        ("fields", "Latent field RMS"),
        ("kappa_components", "Projected kappa component RMS (physical)"),
        ("sigma2", r"Observation variance $\sigma^2$"),
        ("slice", "Joint elliptical-slice bracket shrinkages"),
        ("accept", "Rolling hyperparameter MH acceptance"),
        ("step", "Log hyperparameter proposal width"),
        ("reconstruction", "log10 max component-sum residual"),
    ]
    n_rows, n_cases = len(row_specs), len(cases)
    figure, axes = plt.subplots(
        n_rows, n_cases,
        figsize=(4.3 * n_cases, 1.9 * n_rows),
        sharex="col", sharey="row", squeeze=False,
    )
    chain_colors = plt.get_cmap("tab10")
    hyperparameter_styles = {"ell": "-", "s": "--"}
    rolling_window = 100

    for case_index, (lambda_value, chains) in enumerate(cases):
        for chain_index, rows in enumerate(chains):
            iterations = np.asarray([int(row["iteration"]) for row in rows])
            color = chain_colors(chain_index % 10)
            values_by_column = {
                column: np.asarray([float(row[column]) for row in rows])
                for column in rows[0]
                if column != "iteration"
            }
            axes[0, case_index].plot(
                iterations,
                values_by_column["log_target"] - np.nanmedian(values_by_column["log_target"]),
                color=color, linewidth=0.8, alpha=0.75,
            )
            for row_index, column in enumerate(("ell", "s2", "tau2"), start=1):
                axes[row_index, case_index].plot(
                    iterations, values_by_column[column], color=color,
                    linewidth=0.8, alpha=0.75,
                )
                axes[row_index, case_index].set_yscale("log")
            axes[4, case_index].plot(
                iterations, values_by_column["c1"], color=color,
                linewidth=0.8, alpha=0.65,
            )
            axes[4, case_index].plot(
                iterations, values_by_column["c2"], color=color,
                linewidth=0.8, alpha=0.65, linestyle="--",
            )
            for column, linestyle, label in (
                ("m_rms", "-", "RMS m"),
                ("n_rms", "--", "RMS n"),
            ):
                axes[5, case_index].plot(
                    iterations, values_by_column[column], color=color,
                    linewidth=0.8, alpha=0.75, linestyle=linestyle,
                )
            for column, linestyle in (
                ("kappa_constant_rms", "-"),
                ("kappa_seen_rms", "--"),
                ("kappa_unseen_rms", ":"),
                ("kappa_sum_rms", "-."),
            ):
                axes[6, case_index].plot(
                    iterations, values_by_column[column], color=color,
                    linewidth=0.8, alpha=0.75, linestyle=linestyle,
                )
            axes[7, case_index].plot(
                iterations, values_by_column["sigma2"], color=color,
                linewidth=0.8, alpha=0.75,
            )
            window = min(rolling_window, len(iterations))
            kernel = np.ones(window, dtype=float) / window
            axes[8, case_index].plot(
                iterations, values_by_column["slice_shrinkages"],
                color=color, linewidth=0.8, alpha=0.75,
            )
            for parameter in ("ell", "s"):
                acceptance = np.convolve(
                    values_by_column[f"accept_{parameter}"],
                    kernel,
                    mode="same",
                )
                axes[9, case_index].plot(
                    iterations, acceptance, color=color,
                    linestyle=hyperparameter_styles[parameter],
                    linewidth=0.9, alpha=0.75,
                )
                axes[10, case_index].plot(
                    iterations, values_by_column[f"step_{parameter}"],
                    color=color,
                    linestyle=hyperparameter_styles[parameter],
                    linewidth=0.9, alpha=0.75,
                )
            error = np.maximum(values_by_column["reconstruction_error_max"], 1e-16)
            axes[11, case_index].plot(
                iterations, np.log10(error), color=color,
                linewidth=0.8, alpha=0.75,
            )

        axes[0, case_index].set_title(_case_label(output_dir, lambda_value))
        axes[8, case_index].set_ylim(bottom=0)
        axes[9, case_index].set_ylim(0, 1)
        axes[-1, case_index].set_xlabel("MCMC iteration")

    for row_index, (_, ylabel) in enumerate(row_specs):
        axes[row_index, 0].set_ylabel(ylabel)
        for axis in axes[row_index]:
            axis.grid(alpha=0.22)
    axes[4, 0].text(
        0.02, 0.97, "solid: c1; dashed: c2",
        transform=axes[4, 0].transAxes, va="top", fontsize=8,
    )
    axes[5, 0].text(
        0.02, 0.97, "solid: m; dashed: n",
        transform=axes[5, 0].transAxes, va="top", fontsize=8,
    )
    axes[6, 0].text(
        0.02, 0.97, "solid: c; dashed: m; dotted: n; dash-dot: sum",
        transform=axes[6, 0].transAxes, va="top", fontsize=8,
    )
    axes[9, 0].text(
        0.02, 0.97, "solid: log length scale; dashed: shared GP scale",
        transform=axes[9, 0].transAxes, va="top", fontsize=8,
    )
    axes[10, 0].text(
        0.02, 0.97, "solid: log length scale; dashed: shared GP scale",
        transform=axes[10, 0].transAxes, va="top", fontsize=8,
    )
    figure.suptitle(
        "Sensitivity-split sampler traces across comparison cases\n"
        "Color identifies chain; hyperparameter acceptance is a 100-iteration rolling rate",
        fontsize=13,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    destination = output_dir / "lambda_sensitivity_split_diagnostics.png"
    figure.savefig(destination, dpi=180)
    plt.close(figure)
    return destination


def _read_component_reconstruction(chain_results):
    """Average posterior mean decomposition summaries over chains."""
    chain_data = []
    for chain_dir in chain_results:
        path = chain_dir / "sensitivity_split_component_reconstruction.csv"
        if not path.exists():
            return None
        rows = _read_csv(path)
        chain_data.append(rows)
    if not chain_data:
        return None
    reference = chain_data[0]
    for rows in chain_data[1:]:
        if len(rows) != len(reference):
            raise ValueError("Component reconstruction grids differ across chains")
        for left, right in zip(reference, rows):
            if left["parameter"] != right["parameter"] or not np.isclose(
                float(left["x"]), float(right["x"])
            ):
                raise ValueError("Component reconstruction grids differ across chains")
    pooled = []
    component_columns = (
        "constant_mean", "seen_mean", "unseen_mean", "component_sum_mean",
        "kappa_posterior_mean", "reconstruction_error",
    )
    for index, row in enumerate(reference):
        pooled_row = dict(row)
        for column in component_columns:
            pooled_row[column] = float(np.mean([
                float(chain[index][column]) for chain in chain_data
            ]))
        pooled.append(pooled_row)
    return pooled


def _plot_kappa_component_reconstruction(output_dir, lambda_values):
    """Show that projected c, m, and n components sum to sampled kappa."""
    cases = []
    for value in lambda_values:
        if value is None or value == DEFAULT_UNORTHOGONALIZED:
            continue
        chain_results = _chain_result_paths(
            output_dir / _lambda_name(value) / "results"
        )
        rows = _read_component_reconstruction(chain_results)
        if rows is not None:
            cases.append((value, rows))
    if not cases:
        return None

    parameters = list(dict.fromkeys(row["parameter"] for row in cases[0][1]))
    figure, axes = plt.subplots(
        len(cases), len(parameters),
        figsize=(6.0 * len(parameters), max(3.0, 2.8 * len(cases))),
        sharex="col", sharey="col", squeeze=False,
    )
    colors = {
        "constant_mean": "#377eb8",
        "seen_mean": "#ff7f00",
        "unseen_mean": "#4daf4a",
        "component_sum_mean": "#222222",
        "kappa_posterior_mean": "#984ea3",
    }
    labels = {
        "constant_mean": "Projected c contribution",
        "seen_mean": "Projected m contribution",
        "unseen_mean": "Projected n contribution",
        "component_sum_mean": "c + m + n sum",
        "kappa_posterior_mean": "Sampled kappa posterior mean",
    }
    y_values = {parameter: [] for parameter in parameters}
    grouped_cases = []
    for lambda_value, rows in cases:
        grouped = {}
        for parameter in parameters:
            selected = [row for row in rows if row["parameter"] == parameter]
            selected.sort(key=lambda row: float(row["x"]))
            grouped[parameter] = selected
            for column in colors:
                y_values[parameter].extend(float(row[column]) for row in selected)
        grouped_cases.append((lambda_value, grouped))

    y_limits = {}
    for parameter, values in y_values.items():
        low, high = min(values), max(values)
        padding = max(0.05 * (high - low), 1e-8)
        y_limits[parameter] = (low - padding, high + padding)

    for row_index, (lambda_value, grouped) in enumerate(grouped_cases):
        for column_index, parameter in enumerate(parameters):
            axis = axes[row_index, column_index]
            rows = grouped[parameter]
            x = np.asarray([float(row["x"]) for row in rows])
            for component in colors:
                linestyle = "--" if component == "kappa_posterior_mean" else "-"
                linewidth = 2.0 if component in {
                    "component_sum_mean", "kappa_posterior_mean"
                } else 1.2
                axis.plot(
                    x,
                    [float(row[component]) for row in rows],
                    color=colors[component], linestyle=linestyle,
                    linewidth=linewidth, label=labels[component],
                )
            max_error = max(abs(float(row["reconstruction_error"])) for row in rows)
            axis.text(
                0.02, 0.97, rf"max $|\sum-kappa|$={max_error:.2e}",
                transform=axis.transAxes, va="top", fontsize=8,
            )
            axis.set_ylim(*y_limits[parameter])
            axis.grid(alpha=0.25)
            if row_index == 0:
                axis.set_title(rows[0]["parameter_label"])
            if column_index == 0:
                label = _case_label(output_dir, lambda_value)
                axis.set_ylabel(f"{label}\nKappa correction")
            if row_index == len(cases) - 1:
                axis.set_xlabel("Application domain")
            if row_index == 0 and column_index == 0:
                axis.legend(fontsize=8, loc="best")

    figure.suptitle(
        "Sensitivity-split kappa reconstruction from c, m, and n components\n"
        "The component sum should overlay the sampled kappa posterior mean",
        fontsize=13,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    destination = output_dir / "lambda_kappa_component_reconstruction.png"
    figure.savefig(destination, dpi=180)
    plt.close(figure)
    return destination


def _plot_uncertainty_comparison(
    output_dir,
    lambda_values,
    x_values,
    observed,
    predictive_summaries,
    kappa_summaries,
    n_hat_summaries,
    split_component_summaries,
):
    """Create a compact comparison of fit and relative uncertainty sources."""
    if None not in predictive_summaries:
        raise ValueError("Include lambda=None to form relative uncertainty ratios")
    baseline_case = next(
        (
            candidate
            for candidate in (
                DEFAULT_UNORTHOGONALIZED,
                UNORTHOGONALIZED,
                None,
            )
            if candidate in predictive_summaries
        ),
        None,
    )
    _, baseline_std = predictive_summaries[baseline_case]
    split_cases = [
        value for value in lambda_values
        if value is not None and value != UNORTHOGONALIZED
    ]
    split_colors = plt.get_cmap("viridis")(
        np.linspace(0.08, 0.92, max(1, len(split_cases)))
    )
    colors = {value: color for value, color in zip(split_cases, split_colors)}
    colors[None] = "#777777"
    if DEFAULT_UNORTHOGONALIZED in lambda_values:
        colors[DEFAULT_UNORTHOGONALIZED] = "#222222"
    if UNORTHOGONALIZED in lambda_values:
        colors[UNORTHOGONALIZED] = "tab:red"
    figure, axes = plt.subplots(3, 2, figsize=(13, 13))
    fit_axis, ratio_axis, field_axis, unseen_axis, constant_axis, seen_axis = axes.flat

    fit_axis.scatter(x_values, observed, color="black", s=24, zorder=5, label="Observed")
    for value in lambda_values:
        mean, std = predictive_summaries[value]
        color = colors[value]
        label = _case_label(output_dir, value)
        fit_axis.plot(x_values, mean, color=color, linewidth=1.8, label=label)
        fit_axis.fill_between(
            x_values, mean - 1.96 * std, mean + 1.96 * std,
            color=color, alpha=0.10,
        )
    fit_axis.set_title("Posterior predictive fit")
    fit_axis.set_ylabel("Response (physical units)")
    fit_axis.grid(alpha=0.25)
    fit_axis.legend(fontsize=8, ncol=2)

    ratio_axis.axhline(1.0, color="#333333", linestyle="--", linewidth=1)
    for value in lambda_values:
        if value == baseline_case:
            continue
        _, std = predictive_summaries[value]
        ratio = np.divide(
            std, baseline_std,
            out=np.full_like(std, np.nan),
            where=baseline_std > np.finfo(float).eps,
        )
        ratio_axis.plot(
            x_values, ratio, color=colors[value], linewidth=1.8,
            label=_case_label(output_dir, value),
        )
    ratio_axis.set_title(
        f"Predictive SD relative to {_case_label(output_dir, baseline_case)}"
    )
    ratio_axis.set_ylabel("SD ratio (1 = equal uncertainty)")
    ratio_axis.grid(alpha=0.25)
    ratio_axis.legend(fontsize=8)

    baseline_kappa = kappa_summaries.get(baseline_case)
    if baseline_kappa is None:
        field_axis.text(
            0.5, 0.5,
            "Kappa summaries unavailable\n(enable orthogonality comparison diagnostics)",
            ha="center", va="center", transform=field_axis.transAxes,
        )
    else:
        for parameter_index, (parameter, (_, base_std, label, *_)) in enumerate(
            baseline_kappa["parameters"].items()
        ):
            linestyle = "-" if parameter_index == 0 else "--"
            for value in lambda_values:
                if value == baseline_case:
                    continue
                current = kappa_summaries.get(value)
                if current is None or parameter not in current["parameters"]:
                    continue
                current_std = current["parameters"][parameter][1]
                ratio = np.divide(
                    current_std, base_std,
                    out=np.full_like(current_std, np.nan),
                    where=base_std > np.finfo(float).eps,
                )
                field_axis.plot(
                    baseline_kappa["x"], ratio,
                    color=colors[value], linestyle=linestyle,
                    alpha=0.9, linewidth=1.2,
                )
        field_axis.axhline(1.0, color="#333333", linestyle=":", linewidth=1)
        lambda_handles = [
            Line2D([0], [0], color=colors[value], linewidth=1.8,
                   label=_case_label(output_dir, value))
            for value in lambda_values if value != baseline_case
        ]
        parameter_handles = [
            Line2D([0], [0], color="#555555",
                   linestyle="-" if index == 0 else "--", label=label)
            for index, (_, (_, _, label, *_)) in enumerate(
                baseline_kappa["parameters"].items()
            )
        ]
        field_axis.set_title(
            f"Marginal kappa SD relative to {_case_label(output_dir, baseline_case)}"
        )
        field_axis.set_ylabel("Kappa SD ratio")
        field_axis.grid(alpha=0.25)
        field_axis.legend(handles=lambda_handles + parameter_handles,
                          fontsize=8, ncol=2)

    if n_hat_summaries:
        for value, (_, std) in n_hat_summaries.items():
            unseen_axis.plot(
                x_values, std, color=colors[value], linewidth=1.8,
                label=_case_label(output_dir, value),
            )
        unseen_axis.set_title("Posterior SD of projected unseen component")
        unseen_axis.set_ylabel(r"SD of $\hat n(x)$")
        unseen_axis.legend(fontsize=8)
    else:
        unseen_axis.text(
            0.5, 0.5, "No numeric lambda runs", ha="center", va="center",
            transform=unseen_axis.transAxes,
        )
        unseen_axis.set_title("Posterior SD of projected unseen component")

    numeric_lambdas = [value for value in lambda_values if value is not None]
    for parameter_index in (1, 2):
        means = []
        stds = []
        labels = []
        for value in numeric_lambdas:
            summary = split_component_summaries.get(value)
            component = None if summary is None else summary["constant"].get(parameter_index)
            if component is None:
                continue
            means.append(component[0])
            stds.append(component[1])
            labels.append(
                "No projection, lambda=1"
                if value == UNORTHOGONALIZED
                else _case_label(output_dir, value)
            )
        if labels:
            x_positions = np.arange(len(labels))
            constant_axis.plot(
                x_positions, stds, marker="o", linewidth=1.5,
                color=plt.get_cmap("tab10")(parameter_index - 1),
                label=rf"$c_{parameter_index}$",
            )
            constant_axis.set_xticks(x_positions)
            constant_axis.set_xticklabels(
                labels, rotation=25, ha="right", fontsize=8
            )
    constant_axis.set_title("Posterior SD of constant latent component")
    constant_axis.set_ylabel("SD of $c_j$ (physical parameter units)")
    constant_axis.grid(alpha=0.25)
    if constant_axis.lines:
        constant_axis.legend(fontsize=8)
    else:
        constant_axis.text(
            0.5, 0.5, "Constant-component summaries unavailable",
            ha="center", va="center", transform=constant_axis.transAxes,
        )

    for value in numeric_lambdas:
        summary = split_component_summaries.get(value)
        if summary is None or summary["seen"] is None:
            continue
        mean, std = summary["seen"]
        seen_axis.plot(
            x_values, std, color=colors[value], linewidth=1.8,
            label=_case_label(output_dir, value),
        )
    seen_axis.set_title("Posterior SD of seen latent field")
    seen_axis.set_ylabel(r"SD of $m(x)$ (normalized parameter scale)")
    seen_axis.set_xlabel("Application domain")
    seen_axis.grid(alpha=0.25)
    if seen_axis.lines:
        seen_axis.legend(fontsize=8)
    else:
        seen_axis.text(
            0.5, 0.5, "Seen-field summaries unavailable\n(rerun with updated sampler)",
            ha="center", va="center", transform=seen_axis.transAxes,
        )

    for axis in (fit_axis, ratio_axis, field_axis, unseen_axis):
        axis.set_xlabel("Application domain")
        axis.grid(alpha=0.25)

    figure.suptitle(
        "IB uncertainty comparison\n"
        "Original-prior no orthog. vs split-prior lambda=1 no projection\n"
        "lambda=None is the legacy weighted method",
        fontsize=13,
    )
    figure.text(
        0.5, 0.015,
        "Predictive SD combines emulator and observation variance with posterior variation in the predicted mean. c and m panels show latent component uncertainty.",
        ha="center", fontsize=9, color="#444444",
    )
    figure.tight_layout(rect=(0, 0.04, 1, 0.94))
    destination = output_dir / "lambda_uncertainty_comparison.png"
    figure.savefig(destination, dpi=180)
    plt.close(figure)
    return destination


def plot_lambda_responses(output_dir: Path, lambda_values):
    """Compare posterior response and unseen-field summaries across lambdas."""
    response_summaries = {}
    n_hat_summaries = {}
    kappa_summaries = {}
    split_component_summaries = {}
    observed_reference = None
    x_reference = None

    for lambda_value in lambda_values:
        run_results = output_dir / _lambda_name(lambda_value) / "results"
        chain_results = _chain_result_paths(run_results)
        predictive_rows = []
        unseen_rows = []
        for chain_dir in chain_results:
            predictive_rows.append(_read_csv(
                chain_dir / "posterior_predictive_chain_summary.csv"
            ))
            if (
                lambda_value is not None
                and lambda_value != DEFAULT_UNORTHOGONALIZED
            ):
                unseen_rows.append(_read_csv(
                    chain_dir / "sensitivity_split_posterior_summary.csv"
                ))
        if not predictive_rows:
            raise ValueError(
                f"No chain summaries found for {_case_label(output_dir, lambda_value)}"
            )

        predictive_rows = [
            sorted(rows, key=lambda row: float(row["x"]))
            for rows in predictive_rows
        ]
        x = np.asarray([float(row["x"]) for row in predictive_rows[0]])
        observed = np.asarray([
            float(row["observed"]) for row in predictive_rows[0]
        ])
        if x_reference is None:
            x_reference = x
            observed_reference = observed
        elif not np.allclose(x, x_reference):
            raise ValueError("Observation locations differ across lambda runs")
        elif not np.allclose(observed, observed_reference):
            raise ValueError("Observed responses differ across lambda runs")

        means = np.asarray([
            [float(row["posterior_mean"]) for row in rows]
            for rows in predictive_rows
        ])
        stds = np.asarray([
            [float(row["posterior_std"]) for row in rows]
            for rows in predictive_rows
        ])
        mean, std = _pool_mean_std(means, stds)
        response_summaries[lambda_value] = (mean, std)
        kappa_summaries[lambda_value] = _read_kappa_summary(chain_results)

        if (
            lambda_value is not None
            and lambda_value != DEFAULT_UNORTHOGONALIZED
        ):
            unseen_rows = [
                sorted(rows, key=lambda row: float(row["x"]))
                for rows in unseen_rows
            ]
            unseen_x = np.asarray([float(row["x"]) for row in unseen_rows[0]])
            if not np.allclose(unseen_x, x_reference):
                raise ValueError("Unseen-field locations differ across lambda runs")
            unseen_means = np.asarray([
                [float(row["n_hat_mean"]) for row in rows]
                for rows in unseen_rows
            ])
            unseen_stds = np.asarray([
                [float(row["n_hat_std"]) for row in rows]
                for rows in unseen_rows
            ])
            unseen_mean, unseen_std = _pool_mean_std(unseen_means, unseen_stds)
            n_hat_summaries[lambda_value] = (unseen_mean, unseen_std)
            first_rows = [rows[0] for rows in unseen_rows]
            constant_components = {}
            for parameter_index in (1, 2):
                mean_key = f"c{parameter_index}_mean"
                std_key = f"c{parameter_index}_std"
                if all(mean_key in row and std_key in row for row in first_rows):
                    constant_components[parameter_index] = _pool_mean_std(
                        [float(row[mean_key]) for row in first_rows],
                        [float(row[std_key]) for row in first_rows],
                    )
            seen_summary = None
            if all("m_mean" in rows[0] and "m_std" in rows[0] for rows in unseen_rows):
                seen_means = np.asarray([
                    [float(row["m_mean"]) for row in rows]
                    for rows in unseen_rows
                ])
                seen_stds = np.asarray([
                    [float(row["m_std"]) for row in rows]
                    for rows in unseen_rows
                ])
                seen_summary = _pool_mean_std(seen_means, seen_stds)
            split_component_summaries[lambda_value] = {
                "constant": constant_components,
                "seen": seen_summary,
            }

    output_dir.mkdir(parents=True, exist_ok=True)
    colors = plt.get_cmap("viridis")
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.scatter(
        x_reference,
        observed_reference,
        color="black",
        marker="o",
        label="Observed",
        zorder=4,
    )
    for index, lambda_value in enumerate(lambda_values):
        mean, std = response_summaries[lambda_value]
        color = colors(index / max(1, len(lambda_values) - 1))
        axis.plot(
            x_reference, mean, color=color,
            label=_case_label(output_dir, lambda_value)
        )
        axis.fill_between(
            x_reference, mean - 2 * std, mean + 2 * std,
            color=color, alpha=0.15,
        )
    axis.set_xlabel("Application domain")
    axis.set_ylabel("Response (physical units)")
    axis.set_title("IB posterior response: orthogonality and prior comparisons")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    response_path = output_dir / "lambda_posterior_predictive_comparison.png"
    figure.savefig(response_path, dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(9, 5))
    split_lambdas = [
        value for value in lambda_values
        if value is not None and value != DEFAULT_UNORTHOGONALIZED
    ]
    for index, lambda_value in enumerate(split_lambdas):
        mean, std = n_hat_summaries[lambda_value]
        color = colors(index / max(1, len(split_lambdas) - 1))
        axis.plot(
            x_reference, mean, color=color,
            label=_case_label(output_dir, lambda_value)
        )
        axis.fill_between(
            x_reference, mean - 2 * std, mean + 2 * std,
            color=color, alpha=0.15,
        )
    axis.axhline(0.0, color="black", linewidth=0.8, linestyle=":")
    axis.set_xlabel("Application domain")
    axis.set_ylabel(r"$\hat n(x)$ (dimensionless)")
    axis.set_title("Posterior unseen component by comparison case")
    axis.grid(alpha=0.25)
    n_hat_path = None
    if split_lambdas:
        axis.legend()
        figure.tight_layout()
        n_hat_path = output_dir / "lambda_unseen_component_comparison.png"
        figure.savefig(n_hat_path, dpi=180)
    plt.close(figure)

    uncertainty_path = _plot_uncertainty_comparison(
        output_dir,
        lambda_values,
        x_reference,
        observed_reference,
        response_summaries,
        kappa_summaries,
        n_hat_summaries,
        split_component_summaries,
    )
    print(f"Uncertainty comparison: {uncertainty_path}")
    kappa_field_path = _plot_lambda_kappa_fields(
        output_dir,
        lambda_values,
        kappa_summaries,
    )
    if kappa_field_path is not None:
        print(f"Kappa field comparison: {kappa_field_path}")
    trace_path = _plot_sensitivity_split_traces(output_dir, lambda_values)
    if trace_path is not None:
        print(f"Sensitivity-split diagnostics: {trace_path}")
    mixing_paths = _write_lambda_mixing_diagnostics(
        output_dir, lambda_values
    )
    if mixing_paths is not None:
        print(f"Chain mixing report: {mixing_paths[0]}")
        print(f"Chain mixing figure: {mixing_paths[1]}")
    reconstruction_path = _plot_kappa_component_reconstruction(
        output_dir, lambda_values
    )
    if reconstruction_path is not None:
        print(f"Kappa component reconstruction: {reconstruction_path}")
    return response_path, n_hat_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--lambdas",
        type=_parse_lambda,
        nargs="+",
        default=[None, 1, 10, 100],
        metavar="LAMBDA",
        help=(
            "Positive split-prior lambda values, or 'none' for the legacy "
            "weighted method. The runner also adds the original-prior "
            "unorthogonalized run and the split-prior lambda=1 no-projection "
            "reference."
        ),
    )
    parser.add_argument("--n-mcmc", type=int, help="Override calibration N_mcmc.")
    parser.add_argument("--burn-in", type=int, help="Override calibration burn_in.")
    parser.add_argument(
        "--theta0",
        type=float,
        nargs=2,
        metavar=("THETA1", "THETA2"),
        help=(
            "Set the fixed physical theta0 for the two calibrated parameters "
            "instead of using the simulator-design mean."
        ),
    )
    parser.add_argument(
        "--rho-log-mu", type=float, nargs=2, metavar=("KAPPA1", "KAPPA2"),
        help="Override log_mu for the two kappa rho lognormal priors.",
    )
    parser.add_argument(
        "--rho-log-sigma", type=float, nargs=2, metavar=("KAPPA1", "KAPPA2"),
        help="Override log_sigma for the two kappa rho lognormal priors.",
    )
    parser.add_argument(
        "--sigma-log-mu", type=float, nargs=2, metavar=("KAPPA1", "KAPPA2"),
        help="Override log_mu for the two kappa sigma lognormal priors.",
    )
    parser.add_argument(
        "--sigma-log-sigma", type=float, nargs=2, metavar=("KAPPA1", "KAPPA2"),
        help="Override log_sigma for the two kappa sigma lognormal priors.",
    )
    parser.add_argument(
        "--progress-interval", type=int,
        help="Print split-sampler diagnostics every N iterations (default: 50).",
    )
    parser.add_argument(
        "--projection-strength",
        type=float,
        default=1.0,
        help=(
            "Fraction of the exact weighted orthogonal projection to apply "
            "(0=no projection, 1=exact orthogonality; default: 1)."
        ),
    )
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    lambda_values = list(args.lambdas)
    if not lambda_values:
        parser.error("--lambdas must contain at least one value")
    if len({_lambda_name(value) for value in lambda_values}) != len(lambda_values):
        parser.error("--lambdas values must be unique")
    if None not in lambda_values:
        parser.error("--lambdas must include 'none' for the legacy-method reference")
    if not 0.0 <= args.projection_strength <= 1.0:
        parser.error("--projection-strength must be between 0 and 1")
    requested_lambdas = [value for value in lambda_values if value is not None]
    lambda_values = [
        None,
        DEFAULT_UNORTHOGONALIZED,
        UNORTHOGONALIZED,
        *requested_lambdas,
    ]

    run_settings = {
        key: getattr(args, key)
        for key in (
            "n_mcmc",
            "burn_in",
            "theta0",
            "rho_log_mu",
            "rho_log_sigma",
            "sigma_log_mu",
            "sigma_log_sigma",
            "progress_interval",
            "projection_strength",
        )
    }
    config_paths = write_run_configs(
        args.baseline_config,
        args.output_dir,
        lambda_values,
        run_settings,
    )
    if args.prepare_only:
        for lambda_value, path in config_paths.items():
            label = _lambda_label(lambda_value)
            print(f"lambda={label}: {path}")
        return

    for lambda_value, config_path in config_paths.items():
        label = _lambda_label(lambda_value)
        print(f"\nRunning IB orthogonality comparison: {label}...")
        subprocess.run(
            [sys.executable, str(IB_MAIN), str(config_path)],
            cwd=REPO_ROOT,
            check=True,
        )
    response_path, n_hat_path = plot_lambda_responses(
        args.output_dir,
        lambda_values,
    )
    print(f"Posterior response comparison: {response_path}")
    if n_hat_path is not None:
        print(f"Unseen-component comparison: {n_hat_path}")


if __name__ == "__main__":
    main()
