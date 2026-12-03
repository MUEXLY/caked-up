#!/usr/bin/env python3
"""Run IB calibrations with three kappa orthogonality configurations."""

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
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = (
    REPO_ROOT / "synthetic_datasets" / "ib_multivariate_exponential_sine" / "jacobian_confounded_kappa" / "config.json"
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "ib_multivariate_exponential_sine" / "confoundingStudy"  /  "confounded" 
IB_MAIN = REPO_ROOT / "frameworks" / "integrated_delta" / "main.py"

CASES = (
    ("no_orthogonality", "No orthogonality"),
    ("basis_projection", "Emulator sensitivity basis projection"),
    ("weighted_sensitivity_projection", "Weighted sensitivity projection"),
)

# CASES = (
#     ("no_orthogonality", "No orthogonality"),
#     ("weighted_sensitivity_projection", "Weighted sensitivity projection"),
# )

SENSITIVITY_FIGURE_TOGGLES = (
    "emulator_sensitivity_pca",
    "emulator_sensitivity_boxplot",
    "kappa_hyperprior_sensitivity",
    "holdout_sensitivity",
    "holdout_predictions",
    "holdout_nrmse_sensitivity",
)


def _apply_run_settings(config, run_settings):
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
                    log_mu = float(log_mu_values[index])
                    if not np.isfinite(log_mu):
                        raise ValueError(f"{name} log_mu must be finite")
                    prior["log_mu"] = log_mu
                if log_sigma_values is not None:
                    log_sigma = float(log_sigma_values[index])
                    if not np.isfinite(log_sigma) or log_sigma <= 0:
                        raise ValueError(f"{name} log_sigma must be positive")
                    prior["log_sigma"] = log_sigma

    progress_interval = run_settings.get("progress_interval")
    if progress_interval is not None:
        if progress_interval < 1:
            raise ValueError("progress_interval must be positive")
        settings = calibration.setdefault(
            "orthogonalization_settings", {}
        ).setdefault("kappa", {}).setdefault("settings", {})
        settings["progress_interval"] = int(progress_interval)


def build_run_configs(baseline, output_dir, run_settings=None):
    """Create isolated configs while preserving the baseline calibration setup."""
    configs = {}
    for case, label in CASES:
        config = copy.deepcopy(baseline)
        _apply_run_settings(config, run_settings)
        output = config["output_settings"]
        figures = output.setdefault("figure_options", {})
        for toggle in SENSITIVITY_FIGURE_TOGGLES:
            figures[toggle] = False
        validation = output.setdefault("validation_options", {})
        external_validation = validation.setdefault("external_validation", {})
        external_validation["enabled"] = False
        output["orthogonality_comparison_diagnostic"] = True
        output["orthogonality_method_label"] = label
        output["figures_path"] = str(output_dir / case / "figures")
        results = output.setdefault("results_options", {})
        results["results_path"] = str(output_dir / case / "results")

        orthogonality = config["calibration_settings"].setdefault(
            "orthogonalization_settings", {}
        )
        orthogonality.pop("delta_eta", None)
        kappa = orthogonality.setdefault("kappa", {})
        kappa_settings = kappa.setdefault("settings", {})
        kappa["method"] = (
            "weighted_sensitivity_projection"
            if case == "weighted_sensitivity_projection"
            else "basis_projection"
        )
        kappa_settings["enabled"] = case != "no_orthogonality"
        kappa["settings"] = kappa_settings

        configs[case] = config
    return configs


def write_run_configs(config_path, output_dir, run_settings=None):
    with config_path.open(encoding="utf-8") as stream:
        baseline = json.load(stream)
    configs = build_run_configs(baseline, output_dir, run_settings)
    config_dir = output_dir / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for case, config in configs.items():
        path = config_dir / f"{case}.json"
        with path.open("w", encoding="utf-8") as stream:
            json.dump(config, stream, indent=2)
            stream.write("\n")
        paths[case] = path
    return paths


def plot_orthogonality_comparison(output_dir):
    summaries = {}
    for case, label in CASES:
        chain_paths = sorted(
            (output_dir / case / "results" / "chains").glob(
                "chain_*/results/orthogonality_overlap_summary.json"
            )
        )
        if chain_paths:
            summaries[case] = []
            for summary_path in chain_paths:
                with summary_path.open(encoding="utf-8") as stream:
                    summaries[case].append(json.load(stream))
        else:
            legacy_path = (
                output_dir / case / "results" / "orthogonality_overlap_summary.json"
            )
            if not legacy_path.exists():
                raise FileNotFoundError(
                    f"No chain orthogonality summaries found for {case}"
                )
            with legacy_path.open(encoding="utf-8") as stream:
                summaries[case] = [json.load(stream)]

    parameter_names = [
        item["parameter"]
        for item in summaries[CASES[0][0]][0]["parameters"]
    ]
    x = np.arange(len(parameter_names))
    width = 0.8 / len(CASES)
    fig, ax = plt.subplots(figsize=(max(8, len(parameter_names) * 2.2), 5))

    for case_index, (case, label) in enumerate(CASES):
        chain_values = []
        for summary in summaries[case]:
            parameters = {
                item["parameter"]: item for item in summary["parameters"]
            }
            if set(parameters) != set(parameter_names):
                raise ValueError(
                    f"Parameter list differs in orthogonality summary for {case}"
                )
            chain_values.append([
                parameters[name]["median"] for name in parameter_names
            ])
        chain_values = np.asarray(chain_values)
        values = np.median(chain_values, axis=0)
        lower = values - np.quantile(chain_values, 0.25, axis=0)
        upper = np.quantile(chain_values, 0.75, axis=0) - values
        offset = (case_index - (len(CASES) - 1) / 2) * width
        ax.bar(
            x + offset,
            values,
            width,
            yerr=np.vstack([lower, upper]),
            capsize=3,
            label=label,
        )
        for chain_index, chain in enumerate(chain_values):
            ax.scatter(
                x + offset,
                chain,
                marker="o",
                s=24,
                color=f"C{chain_index}",
                edgecolor="white",
                linewidth=0.5,
                zorder=3,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(parameter_names)
    ax.set_ylabel(r"Posterior overlap $\|A_k^T\kappa_k\|_2$")
    ax.set_title("IB kappa orthogonality comparison")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    destination = output_dir / "orthogonality_method_comparison.png"
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    return destination


def plot_kappa_field_comparison(output_dir):
    """Plot each method's physical kappa fields on a shared y scale."""
    summaries = {}
    for case, _ in CASES:
        summary_path = (
            output_dir
            / case
            / "results"
            / "kappa_field_posterior_summary.csv"
        )
        with summary_path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if not rows:
            raise ValueError(f"No kappa field summaries found for {case}")

        by_parameter = {}
        for row in rows:
            parameter = row["parameter"]
            values = by_parameter.setdefault(parameter, [])
            truth = row["true_kappa"].strip()
            values.append({
                "x": float(row["x"]),
                "x_label": row["x_label"],
                "parameter_label": row["parameter_label"],
                "mean": float(row["posterior_mean"]),
                "std": float(row["posterior_std"]),
                "prior_lower": float(row["prior_lower"]),
                "prior_upper": float(row["prior_upper"]),
                "theta0_phys": float(row["theta0_phys"]),
                "truth": float(truth) if truth else np.nan,
            })
        for values in by_parameter.values():
            values.sort(key=lambda item: item["x"])
        summaries[case] = by_parameter

    parameter_names = list(summaries[CASES[0][0]])
    reference = summaries[CASES[0][0]]
    for case, _ in CASES[1:]:
        if set(summaries[case]) != set(parameter_names):
            raise ValueError(f"Kappa parameter list differs for {case}")
        for parameter in parameter_names:
            x_reference = [item["x"] for item in reference[parameter]]
            x_case = [item["x"] for item in summaries[case][parameter]]
            if not np.allclose(x_case, x_reference):
                raise ValueError(f"Kappa x coordinates differ for {case}")

    y_values = []
    for case, _ in CASES:
        for fields in summaries[case].values():
            for field in fields:
                y_values.extend(
                    (
                        field["mean"] - 2 * field["std"],
                        field["mean"] + 2 * field["std"],
                        field["prior_lower"],
                        field["prior_upper"],
                    )
                )
                if np.isfinite(field["truth"]):
                    y_values.append(field["truth"])
    y_min, y_max = min(y_values), max(y_values)
    padding = max((y_max - y_min) * 0.05, 0.05)
    y_limits = (y_min - padding, y_max + padding)

    n_parameters = len(parameter_names)
    fig, axes = plt.subplots(
        n_parameters,
        len(CASES),
        figsize=(5 * len(CASES), 3.8 * n_parameters),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for column, (case, method_label) in enumerate(CASES):
        for row, parameter in enumerate(parameter_names):
            ax = axes[row, column]
            fields = summaries[case][parameter]
            x = np.asarray([field["x"] for field in fields])
            mean = np.asarray([field["mean"] for field in fields])
            std = np.asarray([field["std"] for field in fields])
            first = fields[0]
            ax.plot(
                x,
                mean,
                linewidth=2,
                label=f"{first['parameter_label']} posterior mean",
            )
            ax.fill_between(
                x,
                mean - 2 * std,
                mean + 2 * std,
                alpha=0.3,
                label="±2 std",
            )
            ax.axhspan(
                first["prior_lower"],
                first["prior_upper"],
                color="tab:orange",
                alpha=0.12,
                label=r"Theta prior range normalized about $\theta^0$",
            )
            ax.axhline(
                0,
                color="black",
                linestyle="--",
                linewidth=1,
                label=(
                    r"$\delta_\theta=0$ baseline "
                    rf"($\theta^0_{{\rm phys}}={first['theta0_phys']:.4g}$)"
                ),
            )
            ax.text(
                0.98,
                0.96,
                rf"$\theta^0_{{\rm phys}}={first['theta0_phys']:.4g}$",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=9,
                bbox={
                    "boxstyle": "round,pad=0.25",
                    "facecolor": "white",
                    "edgecolor": "0.7",
                    "alpha": 0.85,
                },
            )
            truth = np.asarray([field["truth"] for field in fields])
            if np.isfinite(truth).any():
                ax.plot(
                    x,
                    truth,
                    linestyle="--",
                    linewidth=2,
                    label=r"$\theta^{true}(x)-\theta^0_{\rm phys}$",
                )
            ax.set_title(
                f"{method_label}\nPhysical discrepancy field for: "
                f"{first['parameter_label']}"
            )
            ax.set_ylabel(
                f"{first['parameter_label']} (relative to "
                r"$\theta^0$)"
            )
            ax.set_ylim(*y_limits)
            ax.grid(True)
            ax.legend(fontsize=8)
            if row == n_parameters - 1:
                ax.set_xlabel(first["x_label"])

    fig.suptitle("IB kappa fields by orthogonality method")
    fig.tight_layout()
    destination = output_dir / "kappa_field_method_comparison.png"
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    return destination


def plot_kappa_field_chain_comparison(output_dir):
    """Overlay each chain's physical kappa posterior for every method."""
    summaries = {}
    for case, _ in CASES:
        chain_paths = sorted(
            (output_dir / case / "results" / "chains").glob(
                "chain_*/results/kappa_field_posterior_summary.csv"
            )
        )
        if not chain_paths:
            raise FileNotFoundError(f"No chain field summaries found for {case}")
        summaries[case] = []
        for path in chain_paths:
            with path.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            if not rows:
                raise ValueError(f"No kappa field summaries found in {path}")
            grouped = {}
            for row in rows:
                grouped.setdefault(row["parameter"], []).append({
                    "x": float(row["x"]),
                    "x_label": row["x_label"],
                    "parameter_label": row["parameter_label"],
                    "mean": float(row["posterior_mean"]),
                    "std": float(row["posterior_std"]),
                    "prior_lower": float(row["prior_lower"]),
                    "prior_upper": float(row["prior_upper"]),
                    "truth": (
                        float(row["true_kappa"])
                        if row["true_kappa"].strip()
                        else np.nan
                    ),
                })
            for fields in grouped.values():
                fields.sort(key=lambda item: item["x"])
            summaries[case].append(grouped)

    reference = summaries[CASES[0][0]][0]
    parameter_names = list(reference)
    y_values = []
    for case, _ in CASES:
        for chain in summaries[case]:
            if set(chain) != set(parameter_names):
                raise ValueError(f"Kappa parameter list differs for {case}")
            for parameter in parameter_names:
                fields = chain[parameter]
                y_values.extend(
                    value
                    for field in fields
                    for value in (
                        field["mean"] - 2 * field["std"],
                        field["mean"] + 2 * field["std"],
                        field["prior_lower"],
                        field["prior_upper"],
                    )
                )
                y_values.extend(
                    field["truth"] for field in fields
                    if np.isfinite(field["truth"])
                )
    padding = max((max(y_values) - min(y_values)) * 0.05, 0.05)
    y_limits = (min(y_values) - padding, max(y_values) + padding)

    fig, axes = plt.subplots(
        len(parameter_names),
        len(CASES),
        figsize=(5 * len(CASES), 3.8 * len(parameter_names)),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    colors = plt.get_cmap("tab10")
    for column, (case, method_label) in enumerate(CASES):
        for row, parameter in enumerate(parameter_names):
            ax = axes[row, column]
            for chain_index, chain in enumerate(summaries[case]):
                fields = chain[parameter]
                x = np.asarray([field["x"] for field in fields])
                mean = np.asarray([field["mean"] for field in fields])
                std = np.asarray([field["std"] for field in fields])
                color = colors(chain_index % 10)
                ax.plot(
                    x,
                    mean,
                    color=color,
                    linewidth=1.8,
                    label=f"Chain {chain_index + 1}",
                )
                ax.fill_between(
                    x, mean - 2 * std, mean + 2 * std,
                    color=color, alpha=0.12,
                )
                if chain_index == 0:
                    first = fields[0]
                    ax.axhspan(
                        first["prior_lower"],
                        first["prior_upper"],
                        color="tab:orange",
                        alpha=0.08,
                        label="Prior range",
                    )
                    truth = np.asarray([field["truth"] for field in fields])
                    if np.isfinite(truth).any():
                        ax.plot(
                            x, truth, color="black", linestyle="--",
                            linewidth=1.8, label="Known truth",
                        )
            ax.set_title(
                f"{method_label}\nPhysical discrepancy field: "
                f"{reference[parameter][0]['parameter_label']}"
            )
            ax.set_ylabel("Kappa (relative to theta baseline)")
            ax.set_ylim(*y_limits)
            ax.grid(True, alpha=0.25)
            ax.legend(fontsize=8)
            if row == len(parameter_names) - 1:
                ax.set_xlabel(reference[parameter][0]["x_label"])
    fig.suptitle("IB kappa fields by orthogonality method and chain")
    fig.tight_layout()
    destination = output_dir / "kappa_field_chain_method_comparison.png"
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    return destination


def plot_theta_star_field_chain_comparison(output_dir):
    """Compare true and recovered physical theta-star fields across chains."""
    summaries = {}
    summary_rows = []
    for case, _ in CASES:
        chain_paths = sorted(
            (output_dir / case / "results" / "chains").glob(
                "chain_*/results/kappa_field_posterior_summary.csv"
            )
        )
        if not chain_paths:
            raise FileNotFoundError(f"No chain field summaries found for {case}")
        summaries[case] = []
        for chain_index, path in enumerate(chain_paths, start=1):
            with path.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            if not rows:
                raise ValueError(f"No kappa field summaries found in {path}")
            grouped = {}
            for row in rows:
                theta0 = float(row["theta0_phys"])
                true_kappa = (
                    float(row["true_kappa"])
                    if row["true_kappa"].strip()
                    else np.nan
                )
                field = {
                    "x": float(row["x"]),
                    "x_label": row["x_label"],
                    "parameter_label": row["parameter_label"],
                    "mean": theta0 + float(row["posterior_mean"]),
                    "std": float(row["posterior_std"]),
                    "truth": theta0 + true_kappa,
                }
                grouped.setdefault(row["parameter"], []).append(field)
                summary_rows.append({
                    "case": case,
                    "chain": chain_index,
                    "x": field["x"],
                    "x_label": field["x_label"],
                    "parameter": row["parameter"],
                    "parameter_label": field["parameter_label"],
                    "posterior_theta_star_mean": field["mean"],
                    "posterior_theta_star_std": field["std"],
                    "true_theta_star": field["truth"],
                })
            for fields in grouped.values():
                fields.sort(key=lambda item: item["x"])
            summaries[case].append(grouped)

    reference = summaries[CASES[0][0]][0]
    parameter_names = list(reference)
    y_values = []
    for case, _ in CASES:
        for chain in summaries[case]:
            if set(chain) != set(parameter_names):
                raise ValueError(f"Theta parameter list differs for {case}")
            for parameter in parameter_names:
                y_values.extend(
                    value
                    for field in chain[parameter]
                    for value in (
                        field["mean"] - 2 * field["std"],
                        field["mean"] + 2 * field["std"],
                        field["truth"],
                    )
                    if np.isfinite(value)
                )
    padding = max((max(y_values) - min(y_values)) * 0.05, 0.05)
    y_limits = (min(y_values) - padding, max(y_values) + padding)

    fig, axes = plt.subplots(
        len(parameter_names),
        len(CASES),
        figsize=(5 * len(CASES), 3.8 * len(parameter_names)),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    colors = plt.get_cmap("tab10")
    for column, (case, method_label) in enumerate(CASES):
        for row, parameter in enumerate(parameter_names):
            ax = axes[row, column]
            for chain_index, chain in enumerate(summaries[case]):
                fields = chain[parameter]
                x = np.asarray([field["x"] for field in fields])
                mean = np.asarray([field["mean"] for field in fields])
                std = np.asarray([field["std"] for field in fields])
                color = colors(chain_index % 10)
                ax.plot(
                    x,
                    mean,
                    color=color,
                    linewidth=1.8,
                    label=f"Chain {chain_index + 1}",
                )
                ax.fill_between(
                    x, mean - 2 * std, mean + 2 * std,
                    color=color, alpha=0.12,
                )
                if chain_index == 0:
                    truth = np.asarray([field["truth"] for field in fields])
                    if np.isfinite(truth).any():
                        ax.plot(
                            x, truth, color="black", linestyle="--",
                            linewidth=1.8, label="Known truth",
                        )
            theta_index = parameter.removeprefix("theta")
            theta_label = rf"$\theta^*_{{{theta_index}}}$"
            ax.set_title(f"{method_label}\nCalibrated field: {theta_label}")
            ax.set_ylabel(r"$\theta^*$ (physical units)")
            ax.set_ylim(*y_limits)
            ax.grid(True, alpha=0.25)
            ax.legend(fontsize=8)
            if row == len(parameter_names) - 1:
                ax.set_xlabel(reference[parameter][0]["x_label"])
    fig.suptitle(r"True and recovered $\theta^*$ fields by method and chain")
    fig.tight_layout()
    destination = output_dir / "theta_star_field_chain_method_comparison.png"
    fig.savefig(destination, dpi=180)
    plt.close(fig)

    summary_path = output_dir / "theta_star_field_chain_summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "case",
                "chain",
                "x",
                "x_label",
                "parameter",
                "parameter_label",
                "posterior_theta_star_mean",
                "posterior_theta_star_std",
                "true_theta_star",
            ),
        )
        writer.writeheader()
        writer.writerows(summary_rows)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline-config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=f"Baseline IB config (default: {DEFAULT_CONFIG})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for generated configs and run outputs (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Write the three run configs without starting calibrations.",
    )
    parser.add_argument(
        "--n-mcmc", type=int, help="Override calibration N_mcmc."
    )
    parser.add_argument(
        "--burn-in", type=int, help="Override calibration burn_in."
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
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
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
        args.baseline_config.resolve(),
        output_dir,
        run_settings,
    )

    for case, path in config_paths.items():
        print(f"Prepared {case}: {path}")
    if args.prepare_only:
        return

    for case, _ in CASES:
        print(f"\nRunning IB case: {case}", flush=True)
        subprocess.run(
            [sys.executable, str(IB_MAIN), str(config_paths[case])],
            cwd=REPO_ROOT,
            check=True,
        )

    figure_path = plot_orthogonality_comparison(output_dir)
    print(f"\nSaved orthogonality comparison figure to {figure_path}")
    field_figure_path = plot_kappa_field_comparison(output_dir)
    print(f"Saved kappa field comparison figure to {field_figure_path}")
    chain_field_figure_path = plot_kappa_field_chain_comparison(output_dir)
    print(
        "Saved chain-overlaid kappa field comparison figure to "
        f"{chain_field_figure_path}"
    )
    theta_star_figure_path = plot_theta_star_field_chain_comparison(output_dir)
    print(
        "Saved true and recovered theta-star comparison figure to "
        f"{theta_star_figure_path}"
    )


if __name__ == "__main__":
    main()
