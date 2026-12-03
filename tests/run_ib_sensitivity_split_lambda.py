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


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = (
    REPO_ROOT
    / "synthetic_datasets"
    / "ib_multivariate_exponential_sine"
    / "separable_kappa"
    / "config.json"
)
DEFAULT_OUTPUT_DIR = (
    REPO_ROOT / "results" / "ib_sensitivity_split_lambda" / "multivariate_expSine" / "separable"
)
IB_MAIN = REPO_ROOT / "frameworks" / "integrated_delta" / "main.py"
DISABLED_VALIDATIONS = (
    "kappa_hyperprior_sensitivity",
    "holdout_sensitivity",
    "holdout_predictions",
    "holdout_nrmse_sensitivity",
)


def _lambda_name(value: float | None) -> str:
    if value is None:
        return "lambda_none"
    return f"lambda_{value:g}".replace(".", "p")


def _lambda_label(value: float | None) -> str:
    if value is None:
        return "Weighted orthogonality (no split prior)"
    return rf"$\lambda={value:g}$"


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
        kappa["method"] = "weighted_sensitivity_projection"
        settings = kappa.setdefault("settings", {})
        settings["enabled"] = True
        if lambda_value is None:
            settings.pop("lambda", None)
        else:
            settings["lambda"] = float(lambda_value)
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
        x_values = np.asarray(
            [float(row["x"]) for row in rows if row["parameter"] == parameters[0]],
            dtype=float,
        )
        chain = {"x": x_values, "parameters": {}}
        for parameter in parameters:
            selected = [row for row in rows if row["parameter"] == parameter]
            chain["parameters"][parameter] = (
                np.asarray([float(row["posterior_mean"]) for row in selected]),
                np.asarray([float(row["posterior_std"]) for row in selected]),
                selected[0].get("parameter_label", parameter),
            )
        by_chain.append(chain)

    if not by_chain:
        return None
    reference = by_chain[0]
    pooled = {"x": reference["x"], "parameters": {}}
    for chain in by_chain[1:]:
        if not np.allclose(chain["x"], reference["x"]):
            raise ValueError("Kappa summary locations differ across chains")
        if chain["parameters"].keys() != reference["parameters"].keys():
            raise ValueError("Kappa parameter summaries differ across chains")
    for parameter, (first_mean, first_std, label) in reference["parameters"].items():
        means = [chain["parameters"][parameter][0] for chain in by_chain]
        stds = [chain["parameters"][parameter][1] for chain in by_chain]
        pooled["parameters"][parameter] = (*_pool_mean_std(means, stds), label)
    return pooled


def _plot_uncertainty_comparison(
    output_dir,
    lambda_values,
    x_values,
    observed,
    predictive_summaries,
    kappa_summaries,
    n_hat_summaries,
):
    """Create a compact comparison of fit and relative uncertainty sources."""
    if None not in predictive_summaries:
        raise ValueError("Include lambda=None to form relative uncertainty ratios")
    baseline_mean, baseline_std = predictive_summaries[None]
    colors = {
        value: ("#333333" if value is None else plt.get_cmap("viridis")(
            index / max(1, len([v for v in lambda_values if v is not None]) - 1)
        ))
        for index, value in enumerate(
            [v for v in lambda_values if v is not None]
        )
    }
    colors[None] = "#333333"
    figure, axes = plt.subplots(2, 2, figsize=(13, 9), sharex="col")
    fit_axis, ratio_axis, field_axis, unseen_axis = axes.flat

    fit_axis.scatter(x_values, observed, color="black", s=24, zorder=5, label="Observed")
    for value in lambda_values:
        mean, std = predictive_summaries[value]
        color = colors[value]
        label = "Legacy weighted (lambda=None)" if value is None else rf"$\lambda={value:g}$"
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
        if value is None:
            continue
        _, std = predictive_summaries[value]
        ratio = np.divide(
            std, baseline_std,
            out=np.full_like(std, np.nan),
            where=baseline_std > np.finfo(float).eps,
        )
        ratio_axis.plot(
            x_values, ratio, color=colors[value], linewidth=1.8,
            label=rf"$\lambda={value:g}$",
        )
    ratio_axis.set_title("Predictive SD relative to legacy weighted method")
    ratio_axis.set_ylabel("SD ratio (1 = equal uncertainty)")
    ratio_axis.grid(alpha=0.25)
    ratio_axis.legend(fontsize=8)

    baseline_kappa = kappa_summaries.get(None)
    if baseline_kappa is None:
        field_axis.text(
            0.5, 0.5,
            "Kappa summaries unavailable\n(enable orthogonality comparison diagnostics)",
            ha="center", va="center", transform=field_axis.transAxes,
        )
    else:
        for parameter_index, (parameter, (_, base_std, label)) in enumerate(
            baseline_kappa["parameters"].items()
        ):
            linestyle = "-" if parameter_index == 0 else "--"
            for value in lambda_values:
                if value is None:
                    continue
                current = kappa_summaries.get(value)
                if current is None or parameter not in current["parameters"]:
                    continue
                _, current_std, _ = current["parameters"][parameter]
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
                   label=rf"$\lambda={value:g}$")
            for value in lambda_values if value is not None
        ]
        parameter_handles = [
            Line2D([0], [0], color="#555555",
                   linestyle="-" if index == 0 else "--", label=label)
            for index, (_, (_, _, label)) in enumerate(
                baseline_kappa["parameters"].items()
            )
        ]
        field_axis.set_title("Marginal kappa SD relative to legacy method")
        field_axis.set_ylabel("Kappa SD ratio")
        field_axis.grid(alpha=0.25)
        field_axis.legend(handles=lambda_handles + parameter_handles,
                          fontsize=8, ncol=2)

    if n_hat_summaries:
        for value, (_, std) in n_hat_summaries.items():
            unseen_axis.plot(
                x_values, std, color=colors[value], linewidth=1.8,
                label=rf"$\lambda={value:g}$",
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
    for axis in (field_axis, unseen_axis):
        axis.set_xlabel("Application domain")
        axis.grid(alpha=0.25)

    figure.suptitle(
        "IB uncertainty comparison\n"
        "lambda=None is the legacy weighted sampler; numeric lambda uses the sensitivity-split prior",
        fontsize=13,
    )
    figure.text(
        0.5, 0.015,
        "Predictive SD combines emulator and observation variance with posterior variation in the predicted mean.",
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
            if lambda_value is not None:
                unseen_rows.append(_read_csv(
                    chain_dir / "sensitivity_split_posterior_summary.csv"
                ))
        if not predictive_rows:
            label = "none" if lambda_value is None else f"{lambda_value:g}"
            raise ValueError(f"No chain summaries found for lambda={label}")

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

        if lambda_value is not None:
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
            x_reference, mean, color=color, label=_lambda_label(lambda_value)
        )
        axis.fill_between(
            x_reference, mean - 2 * std, mean + 2 * std,
            color=color, alpha=0.15,
        )
    axis.set_xlabel("Application domain")
    axis.set_ylabel("Response (physical units)")
    axis.set_title("IB posterior response: weighted orthogonality methods")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    response_path = output_dir / "lambda_posterior_predictive_comparison.png"
    figure.savefig(response_path, dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(9, 5))
    split_lambdas = [
        value for value in lambda_values if value is not None
    ]
    for index, lambda_value in enumerate(split_lambdas):
        mean, std = n_hat_summaries[lambda_value]
        color = colors(index / max(1, len(split_lambdas) - 1))
        axis.plot(
            x_reference, mean, color=color, label=_lambda_label(lambda_value)
        )
        axis.fill_between(
            x_reference, mean - 2 * std, mean + 2 * std,
            color=color, alpha=0.15,
        )
    axis.axhline(0.0, color="black", linewidth=0.8, linestyle=":")
    axis.set_xlabel("Application domain")
    axis.set_ylabel(r"$\hat n(x)$ (dimensionless)")
    axis.set_title("Posterior unseen component by sensitivity-split lambda")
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
    )
    print(f"Uncertainty comparison: {uncertainty_path}")
    return response_path, n_hat_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--lambdas",
        type=_parse_lambda,
        nargs="+",
        default=[None, 1, 10, 100, 1000],
        metavar="LAMBDA",
        help="Positive split-prior lambda values, or 'none' for weighted orthogonality without the split prior.",
    )
    parser.add_argument("--n-mcmc", type=int, help="Override calibration N_mcmc.")
    parser.add_argument("--burn-in", type=int, help="Override calibration burn_in.")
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
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    lambda_values = args.lambdas
    if not lambda_values:
        parser.error("--lambdas must contain at least one value")
    if len({_lambda_name(value) for value in lambda_values}) != len(lambda_values):
        parser.error("--lambdas values must be unique")
    if None not in lambda_values:
        parser.error("--lambdas must include 'none' for the legacy-method reference")

    run_settings = {
        key: getattr(args, key)
        for key in (
            "n_mcmc",
            "burn_in",
            "rho_log_mu",
            "rho_log_sigma",
            "sigma_log_mu",
            "sigma_log_sigma",
            "progress_interval",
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
            label = "none" if lambda_value is None else f"{lambda_value:g}"
            print(f"lambda={label}: {path}")
        return

    for lambda_value, config_path in config_paths.items():
        label = "none (weighted orthogonality)" if lambda_value is None else f"{lambda_value:g}"
        print(f"\nRunning IB orthogonality comparison lambda={label}...")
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
