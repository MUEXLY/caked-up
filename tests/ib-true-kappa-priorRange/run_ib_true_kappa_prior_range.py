#!/usr/bin/env python3
"""Compare IB kappa recovery when truth is inside, near, and outside theta range."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "synthetic_datasets/ib_multivariate_surface_truth/x_z_dependent_kappa"
IB_MAIN = ROOT / "frameworks/integrated_delta/main.py"
CASE_SPECS = (
    ("within_theta_range", "Within sampled theta range", 1.0),
    ("bordering_theta_range", "Bordering sampled theta range", 3.5),
    ("outside_theta_range", "Outside sampled theta range", 4.5),
)

sys.path.insert(0, str(ROOT / "frameworks/integrated_delta"))
from functs import build_known_theta_field  # noqa: E402


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader.fieldnames or []), list(reader)


def _write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _simulator_response(domain: np.ndarray, theta: np.ndarray) -> np.ndarray:
    x, z = np.asarray(domain, dtype=float).T
    theta = np.asarray(theta, dtype=float)
    return (
        theta[:, 0] * (1.0 + 0.5 * np.sin(2.0 * np.pi * x / 10.0))
        + theta[:, 1] * z * (1.0 + 0.3 * np.cos(2.0 * np.pi * x / 10.0))
        + 0.2 * x
    )


def prepare_cases(output_dir: Path, config_path: Path = SOURCE / "config.json") -> dict:
    """Copy the source design and scale true kappa while preserving its noise."""
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline_config = json.loads(config_path.read_text(encoding="utf-8"))
    custom = baseline_config["cross_validation_settings"][
        "known_theta_form_params"
    ]["custom"]
    domain_labels = custom["domain_labels"]
    if domain_labels != ["x", "z"]:
        raise ValueError(f"Expected x-z truth, found {domain_labels}")

    outputs = {}
    for case_id, label, scale in CASE_SPECS:
        case_dir = output_dir / case_id
        for folder in ("modelData", "observationData"):
            shutil.copytree(SOURCE / folder, case_dir / folder, dirs_exist_ok=True)
        # Start each run from an isolated config and regenerate all truth files.
        config = json.loads(json.dumps(baseline_config))
        validation = config["cross_validation_settings"]
        truth_spec = validation["known_theta_form_params"]["custom"]
        truth_spec["baseline"] = (np.asarray(truth_spec["baseline"]) * scale).tolist()
        for field in truth_spec["fields"]:
            field["offset"] = float(field.get("offset", 0.0)) * scale
            for term in field["terms"]:
                term["coefficient"] = float(term["coefficient"]) * scale

        kappa_fields, known_rows = _read_csv(SOURCE / "known_kappa.csv")
        observation_domain = np.asarray(
            [[float(row[name]) for name in domain_labels] for row in known_rows]
        )
        true_theta = np.column_stack([
            build_known_theta_field("custom", truth_spec, observation_domain, j)
            for j in range(2)
        ])
        for row_index, row in enumerate(known_rows):
            for j in range(2):
                theta0 = float(row[f"theta0_{j + 1}"])
                row[f"theta_true_{j + 1}"] = f"{true_theta[row_index, j]:.17g}"
                row[f"kappa{j + 1}"] = f"{true_theta[row_index, j] - theta0:.17g}"
        _write_csv(case_dir / "known_kappa.csv", kappa_fields, known_rows)

        obs_fields, known_obs = _read_csv(SOURCE / "known_observations.csv")
        noise = np.asarray([float(row["noise"]) for row in known_obs])
        clean = _simulator_response(observation_domain, true_theta)
        observed = clean + noise
        for i, row in enumerate(known_obs):
            row["y_clean"] = f"{clean[i]:.17g}"
            row["y_observed"] = f"{observed[i]:.17g}"
        _write_csv(case_dir / "known_observations.csv", obs_fields, known_obs)
        observation_values = [{"y": f"{value:.17g}"} for value in observed]
        _write_csv(
            case_dir / "observationData/observationData.txt",
            ["y"],
            observation_values,
        )

        surface_fields, surface_rows = _read_csv(SOURCE / "known_response_surface.csv")
        surface_domain = np.asarray([
            [float(row[name]) for name in domain_labels] for row in surface_rows
        ])
        surface_theta = np.column_stack([
            build_known_theta_field("custom", truth_spec, surface_domain, j)
            for j in range(2)
        ])
        surface_response = _simulator_response(surface_domain, surface_theta)
        for i, row in enumerate(surface_rows):
            row["true_response"] = f"{surface_response[i]:.17g}"
        _write_csv(case_dir / "known_response_surface.csv", surface_fields, surface_rows)

        inputs = config["input_settings"]
        inputs["input_model_path"] = str((case_dir / "modelData").resolve()) + "/"
        inputs["input_observations_path"] = str((case_dir / "observationData").resolve()) + "/"
        validation["true_response_surface_path"] = str(
            (case_dir / "known_response_surface.csv").resolve()
        )
        output = config["output_settings"]
        output["figures_path"] = str((case_dir / "figures").resolve()) + "/"
        output.setdefault("results_options", {})["results_path"] = str(
            (case_dir / "results").resolve()
        ) + "/"
        config["calibration_settings"]["random_seed"] = int(
            config["calibration_settings"].get("random_seed", 2028)
        )
        (case_dir / "config.json").write_text(
            json.dumps(config, indent=2) + "\n", encoding="utf-8"
        )
        outputs[case_id] = {
            "label": label,
            "scale": scale,
            "directory": str(case_dir),
            "config": str(case_dir / "config.json"),
        }

    theta_fields, theta_rows = _read_csv(SOURCE / "modelData/thetaVals.txt")
    theta_ranges = {
        name: [min(float(row[name]) for row in theta_rows), max(float(row[name]) for row in theta_rows)]
        for name in theta_fields
    }
    manifest = {
        "source_dataset": str(SOURCE),
        "theta_sample_ranges": theta_ranges,
        "cases": outputs,
        "scaling_definition": "Multiply the configured true theta/kappa truth functions by the case scale; preserve the simulator theta design and original observation noise realization.",
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def _pooled_surface(results_dir: Path) -> list[dict[str, float]]:
    chain_paths = sorted(results_dir.glob("chains/chain_*/results/multivariate_surface_posterior_summary.csv"))
    if not chain_paths:
        legacy = results_dir / "multivariate_surface_posterior_summary.csv"
        if legacy.is_file():
            chain_paths = [legacy]
    if not chain_paths:
        raise FileNotFoundError(f"No multivariate surface summaries in {results_dir}")
    chain_tables = []
    for path in chain_paths:
        _, rows = _read_csv(path)
        chain_tables.append({(float(row["x"]), float(row["z"])): row for row in rows})
    keys = sorted(chain_tables[0])
    if any(set(table) != set(keys) for table in chain_tables[1:]):
        raise ValueError(f"Chain surface grids differ in {results_dir}")
    pooled = []
    for key in keys:
        out = {"x": key[0], "z": key[1]}
        for quantity in ("kappa1", "kappa2", "posterior_predictive"):
            mean_key, sd_key = f"{quantity}_mean", f"{quantity}_std"
            if mean_key not in chain_tables[0][key]:
                continue
            means = np.asarray([float(t[key][mean_key]) for t in chain_tables])
            sds = np.asarray([float(t[key][sd_key]) for t in chain_tables])
            mean = float(means.mean())
            out[mean_key] = mean
            out[sd_key] = float(np.sqrt(np.mean(sds**2 + means**2) - mean**2))
            truth_key = f"true_{quantity.removesuffix('_mean')}"
            if truth_key in chain_tables[0][key]:
                out[truth_key] = float(chain_tables[0][key][truth_key])
        pooled.append(out)
    return pooled


def _surface_grid(rows: list[dict[str, float]], key: str):
    x_values = np.asarray(sorted({row["x"] for row in rows}), dtype=float)
    z_values = np.asarray(sorted({row["z"] for row in rows}), dtype=float)
    lookup = {(row["x"], row["z"]): row[key] for row in rows if key in row}
    expected = len(x_values) * len(z_values)
    if len(lookup) != expected:
        raise ValueError(f"Surface field {key} has {len(lookup)} of {expected} grid points")
    values = np.asarray([
        [lookup[(x, z)] for z in z_values]
        for x in x_values
    ])
    x_mesh, z_mesh = np.meshgrid(x_values, z_values, indexing="ij")
    return x_mesh, z_mesh, values


def _plot_physical_surface_comparison(output_dir: Path, cases) -> Path:
    """Plot true and recovered surfaces over physical x-z coordinates."""
    quantities = (
        ("posterior_predictive", "Posterior predictive response", "viridis"),
        ("kappa1", "Recovered $\\kappa_1$", "Blues"),
        ("kappa2", "Recovered $\\kappa_2$", "Oranges"),
    )
    grids = {}
    row_limits = {}
    for quantity, _, _ in quantities:
        all_values = []
        for case_id, _, _, rows, _, _ in cases:
            truth_key = f"true_{quantity}"
            mean_key = "posterior_predictive_mean" if quantity == "posterior_predictive" else f"{quantity}_mean"
            x_mesh, z_mesh, truth = _surface_grid(rows, truth_key)
            _, _, mean = _surface_grid(rows, mean_key)
            grids[(case_id, quantity)] = (x_mesh, z_mesh, truth, mean)
            all_values.extend((truth.ravel(), mean.ravel()))
        all_values = np.concatenate(all_values)
        low, high = float(all_values.min()), float(all_values.max())
        margin = 0.06 * max(high - low, 1.0)
        row_limits[quantity] = (low - margin, high + margin)

    fig = plt.figure(figsize=(16, 13))
    for row_index, (quantity, row_label, cmap) in enumerate(quantities):
        for column, (case_id, label, scale, _, _, _) in enumerate(cases):
            ax = fig.add_subplot(3, 3, row_index * 3 + column + 1, projection="3d")
            x_mesh, z_mesh, truth, mean = grids[(case_id, quantity)]
            ax.plot_surface(
                x_mesh, z_mesh, truth, cmap=cmap, alpha=0.62,
                linewidth=0, antialiased=True, rstride=1, cstride=1,
            )
            ax.plot_wireframe(
                x_mesh, z_mesh, mean, color="black", alpha=0.9,
                linewidth=0.55,
                rstride=max(1, len(x_mesh) // 18),
                cstride=max(1, len(z_mesh) // 18),
            )
            ax.set_zlim(*row_limits[quantity])
            ax.set_xlabel("x (physical)", labelpad=3)
            ax.set_ylabel("z (physical)", labelpad=3)
            ax.set_zlabel(row_label, labelpad=5)
            ax.view_init(elev=28, azim=-132)
            ax.set_title(f"{label}\ntruth scale={scale:g}", pad=9)
            if column == 0:
                ax.legend(
                    handles=[
                        Line2D([0], [0], color="#3978a8", linewidth=6, label="Truth surface"),
                        Line2D([0], [0], color="black", linewidth=1.2, label="Posterior mean"),
                    ],
                    loc="upper left", fontsize=8,
                )

    fig.suptitle(
        "Physical x-z surfaces: truth and IB posterior means\n"
        "Vertical scales are shared across cases within each row",
        fontsize=15,
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96), w_pad=0.8, h_pad=1.2)
    path = output_dir / "true_kappa_prior_range_physical_surfaces.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_comparison(output_dir: Path) -> Path:
    output_dir = output_dir.expanduser().resolve()
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    cases = []
    for case_id, label, scale in CASE_SPECS:
        rows = _pooled_surface(output_dir / case_id / "results")
        kappa_rmse = {}
        for field in ("kappa1", "kappa2"):
            error = np.asarray([r[f"{field}_mean"] - r[f"true_{field}"] for r in rows])
            truth = np.asarray([r[f"true_{field}"] for r in rows])
            span = max(float(np.ptp(truth)), np.finfo(float).eps)
            kappa_rmse[field] = float(np.sqrt(np.mean(error**2)) / span)
        response_rmse = np.nan
        if "true_posterior_predictive" in rows[0]:
            error = np.asarray([
                r["posterior_predictive_mean"] - r["true_posterior_predictive"]
                for r in rows
            ])
            truth = np.asarray([r["true_posterior_predictive"] for r in rows])
            response_rmse = float(np.sqrt(np.mean(error**2)) / max(float(np.ptp(truth)), np.finfo(float).eps))
        cases.append((case_id, label, scale, rows, kappa_rmse, response_rmse))

    kappa_values = np.concatenate([
        np.asarray([r[f"true_{field}"] for r in rows] + [r[f"{field}_mean"] for r in rows])
        for _, _, _, rows, _, _ in cases for field in ("kappa1", "kappa2")
    ])
    kappa_lim = (float(kappa_values.min()), float(kappa_values.max()))
    margin = 0.06 * max(np.ptp(kappa_values), 1.0)
    kappa_lim = (kappa_lim[0] - margin, kappa_lim[1] + margin)
    response_values = np.concatenate([
        np.asarray([r[key] for r in rows])
        for _, _, _, rows, _, _ in cases
        for key in ("true_posterior_predictive", "posterior_predictive_mean")
        if key in rows[0]
    ])
    response_lim = (float(response_values.min()), float(response_values.max()))
    response_margin = 0.06 * max(np.ptp(response_values), 1.0)
    response_lim = (response_lim[0] - response_margin, response_lim[1] + response_margin)

    fig, axes = plt.subplots(
        2, 3, figsize=(15, 9), sharex="row", sharey="row"
    )
    colors = {"kappa1": "C0", "kappa2": "C1"}
    for column, (case_id, label, scale, rows, metrics, response_metric) in enumerate(cases):
        ax = axes[0, column]
        if "true_posterior_predictive" in rows[0]:
            truth = np.asarray([r["true_posterior_predictive"] for r in rows])
            mean = np.asarray([r["posterior_predictive_mean"] for r in rows])
            sd = np.asarray([r["posterior_predictive_std"] for r in rows])
            ax.errorbar(
                truth, mean, yerr=sd, fmt=".", ms=3, alpha=0.45,
                color="C2", label="Posterior predictive mean ± 1 SD",
            )
            ax.plot(response_lim, response_lim, "k--", lw=1)
            ax.set(
                xlim=response_lim, ylim=response_lim,
                title=f"{label}\ntruth scale={scale:g}; NRMSE={response_metric:.3f}",
            )
            if column == 0:
                ax.set_ylabel("Posterior predictive mean")
                ax.legend(fontsize=8)
        else:
            ax.text(0.5, 0.5, "No true response column", ha="center", va="center", transform=ax.transAxes)
        ax.set_xlabel("True posterior predictive response")
        ax.grid(alpha=0.2)

        ax = axes[1, column]
        for field in ("kappa1", "kappa2"):
            truth = np.asarray([r[f"true_{field}"] for r in rows])
            mean = np.asarray([r[f"{field}_mean"] for r in rows])
            sd = np.asarray([r[f"{field}_std"] for r in rows])
            ax.errorbar(
                truth, mean, yerr=sd, fmt="o", ms=3, alpha=0.65,
                color=colors[field],
                label=f"{field} mean ± 1 SD (NRMSE {metrics[field]:.3f})",
            )
        ax.plot(kappa_lim, kappa_lim, "k--", lw=1, label="Perfect recovery")
        ax.set(xlim=kappa_lim, ylim=kappa_lim, xlabel="True kappa")
        if column == 0:
            ax.set_ylabel("Recovered posterior mean kappa")
            ax.legend(fontsize=8)
        ax.grid(alpha=0.2)

    fig.suptitle(
        "IB recovery as true kappa approaches and exceeds sampled theta range",
        fontsize=14,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = output_dir / "true_kappa_prior_range_comparison.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    metric_rows = []
    for case_id, label, scale, rows, metrics, response_metric in cases:
        metric_rows.append({
            "case": case_id, "label": label, "truth_scale": scale,
            "kappa1_nrmse": metrics["kappa1"], "kappa2_nrmse": metrics["kappa2"],
            "response_nrmse": response_metric,
        })
    _write_csv(output_dir / "comparison_metrics.csv", list(metric_rows[0]), metric_rows)
    _plot_physical_surface_comparison(output_dir, cases)
    return path


def _run_case(output_dir: Path, case_id: str) -> None:
    config = output_dir / case_id / "config.json"
    subprocess.run([sys.executable, str(IB_MAIN), str(config)], cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/ib_true_kappa_prior_range")
    parser.add_argument("--config", type=Path, default=SOURCE / "config.json")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--n-mcmc", type=int, help="Override the source config iteration count.")
    parser.add_argument("--burn-in", type=int, help="Override the source config burn-in count.")
    args = parser.parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    if not args.plot_only:
        manifest = prepare_cases(output_dir, args.config.expanduser().resolve())
        if args.n_mcmc is not None or args.burn_in is not None:
            for case in manifest["cases"].values():
                path = Path(case["config"])
                config = json.loads(path.read_text(encoding="utf-8"))
                calibration = config["calibration_settings"]
                if args.n_mcmc is not None:
                    calibration["N_mcmc"] = args.n_mcmc
                if args.burn_in is not None:
                    calibration["burn_in"] = args.burn_in
                path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        if not args.prepare_only:
            for case_id, _, _ in CASE_SPECS:
                print(f"Running {case_id}", flush=True)
                _run_case(output_dir, case_id)
    if not args.prepare_only:
        print(f"Saved comparison figure: {plot_comparison(output_dir)}")
        print(
            "Saved physical surface figure: "
            f"{output_dir / 'true_kappa_prior_range_physical_surfaces.png'}"
        )


if __name__ == "__main__":
    main()
