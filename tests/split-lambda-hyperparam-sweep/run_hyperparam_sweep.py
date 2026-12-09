#!/usr/bin/env python3
"""Prepare, execute, and rank a split-lambda kappa hyperprior sweep."""

from __future__ import annotations

import argparse
import copy
import csv
import itertools
import json
from pathlib import Path
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = (
    REPO_ROOT
    / "synthetic_datasets"
    / "ib_multivariate_surface_truth"
    / "x_z_dependent_kappa"
    / "config.json"
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "ib_split_lambda_hyperparam_sweep"
IB_MAIN = REPO_ROOT / "frameworks" / "integrated_delta" / "main.py"
MANIFEST_NAME = "sweep_manifest.json"
RANKING_NAME = "hyperprior_sweep_ranking.csv"


def _number_slug(value: float) -> str:
    return f"{value:g}".replace("-", "m").replace(".", "p")


def _case_id(lambda_value: float, rho_log_mu: float, sigma_log_mu: float) -> str:
    return (
        f"lambda_{_number_slug(lambda_value)}"
        f"_rho_{_number_slug(rho_log_mu)}"
        f"_sigma_{_number_slug(sigma_log_mu)}"
    )


def build_case_specs(
    lambda_values: list[float],
    rho_log_mus: list[float],
    sigma_log_mus: list[float],
    rho_log_sigma: float,
    sigma_log_sigma: float,
) -> list[dict]:
    if not lambda_values or not rho_log_mus or not sigma_log_mus:
        raise ValueError("Lambda and hyperprior grids must not be empty")
    if any(not np.isfinite(value) or value <= 0 for value in lambda_values):
        raise ValueError("Lambda values must be finite and positive")
    if any(not np.isfinite(value) for value in [*rho_log_mus, *sigma_log_mus]):
        raise ValueError("Hyperprior log-means must be finite")
    if (
        not np.isfinite(rho_log_sigma)
        or rho_log_sigma <= 0
        or not np.isfinite(sigma_log_sigma)
        or sigma_log_sigma <= 0
    ):
        raise ValueError("Hyperprior log-standard deviations must be positive")

    specs = []
    for lambda_value, rho_log_mu, sigma_log_mu in itertools.product(
        lambda_values, rho_log_mus, sigma_log_mus
    ):
        specs.append({
            "case_id": _case_id(
                lambda_value, rho_log_mu, sigma_log_mu
            ),
            "lambda": float(lambda_value),
            "rho_log_mu": float(rho_log_mu),
            "rho_log_sigma": float(rho_log_sigma),
            "sigma_log_mu": float(sigma_log_mu),
            "sigma_log_sigma": float(sigma_log_sigma),
        })
    if len({spec["case_id"] for spec in specs}) != len(specs):
        raise ValueError("The sweep grid contains duplicate case identifiers")
    return specs


def build_case_config(
    baseline: dict,
    output_dir: Path,
    spec: dict,
    n_mcmc: int | None = None,
    burn_in: int | None = None,
    n_chains: int | None = None,
    seed: int | None = None,
) -> dict:
    config = copy.deepcopy(baseline)
    calibration = config.setdefault("calibration_settings", {})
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

    chains = calibration.setdefault("multi_chain_settings", {})
    chains["enabled"] = True
    if n_chains is not None:
        if n_chains < 2:
            raise ValueError("n_chains must be at least two for independent chains")
        chains["n_chains"] = int(n_chains)
    else:
        chains.setdefault("n_chains", 3)

    kappa = calibration.setdefault(
        "orthogonalization_settings", {}
    ).setdefault("kappa", {})
    kappa["method"] = "weighted_sensitivity_projection"
    settings = kappa.setdefault("settings", {})
    settings["enabled"] = True
    settings["lambda"] = float(spec["lambda"])
    settings["projection_strength"] = 1.0
    settings.setdefault("proposal_step_size", 0.15)
    if seed is not None:
        calibration["random_seed"] = int(seed)
    else:
        calibration.setdefault("random_seed", 2025)

    fields = list(
        config.get("hyperprior_settings", {}).get("kappa_fields", {}).values()
    )
    if len(fields) < 2:
        raise ValueError("The baseline config must define two kappa field priors")
    for field in fields[:2]:
        field.setdefault("rho", {}).update({
            "log_mu": float(spec["rho_log_mu"]),
            "log_sigma": float(spec["rho_log_sigma"]),
        })
        field.setdefault("sigma", {}).update({
            "log_mu": float(spec["sigma_log_mu"]),
            "log_sigma": float(spec["sigma_log_sigma"]),
        })

    case_dir = output_dir / "cases" / spec["case_id"]
    output = config.setdefault("output_settings", {})
    output["figures_path"] = str(case_dir / "figures")
    results = output.setdefault("results_options", {})
    results["results_path"] = str(case_dir / "results")
    return config


def prepare_sweep(
    config_path: Path,
    output_dir: Path,
    lambda_values: list[float],
    rho_log_mus: list[float],
    sigma_log_mus: list[float],
    rho_log_sigma: float,
    sigma_log_sigma: float,
    n_mcmc: int | None = None,
    burn_in: int | None = None,
    n_chains: int | None = None,
    seed: int | None = None,
) -> Path:
    config_path = config_path.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Baseline config not found: {config_path}")
    baseline = json.loads(config_path.read_text(encoding="utf-8"))
    specs = build_case_specs(
        lambda_values,
        rho_log_mus,
        sigma_log_mus,
        rho_log_sigma,
        sigma_log_sigma,
    )
    config_dir = output_dir / "configs"
    (output_dir / "logs").mkdir(parents=True, exist_ok=True)
    config_dir.mkdir(parents=True, exist_ok=True)
    for spec in specs:
        case_config = build_case_config(
            baseline,
            output_dir,
            spec,
            n_mcmc=n_mcmc,
            burn_in=burn_in,
            n_chains=n_chains,
            seed=seed,
        )
        (config_dir / f"{spec['case_id']}.json").write_text(
            json.dumps(case_config, indent=2) + "\n",
            encoding="utf-8",
        )

    manifest = {
        "baseline_config": str(config_path),
        "output_dir": str(output_dir),
        "n_cases": len(specs),
        "n_chains": int(
            baseline.get("calibration_settings", {})
            .get("multi_chain_settings", {})
            .get("n_chains", 3)
            if n_chains is None
            else n_chains
        ),
        "seed": int(
            baseline.get("calibration_settings", {}).get("random_seed", 2025)
            if seed is None else seed
        ),
        "ranking_metric": (
            "mean normalized RMSE of posterior mean kappa surfaces against "
            "known benchmark truth; posterior predictive surface NRMSE breaks ties"
        ),
        "flexibility_direction": (
            "smaller rho log_mu favors shorter correlation lengths; larger "
            "sigma log_mu favors larger-amplitude fields"
        ),
        "cases": specs,
    }
    manifest_path = output_dir / MANIFEST_NAME
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest_path


def run_case(output_dir: Path, case_index: int) -> None:
    manifest_path = output_dir / MANIFEST_NAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Run prepare first; missing {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases = manifest["cases"]
    if not 0 <= case_index < len(cases):
        raise IndexError(
            f"case index {case_index} is outside 0..{len(cases) - 1}"
        )
    spec = cases[case_index]
    config_path = output_dir / "configs" / f"{spec['case_id']}.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing generated case config: {config_path}")
    print(f"Running hyperprior sweep case {case_index}: {spec}", flush=True)
    subprocess.run(
        [sys.executable, str(IB_MAIN), str(config_path)],
        cwd=REPO_ROOT,
        check=True,
    )


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _surface_metrics(results_dir: Path, n_chains: int) -> dict | None:
    case_root = results_dir / "chains"
    chain_dirs = sorted(case_root.glob("chain_*/results"))
    if len(chain_dirs) != n_chains:
        return None

    chain_kappa_errors = []
    chain_response_errors = []
    parameter_errors: dict[str, list[float]] = {}
    for chain_dir in chain_dirs:
        path = chain_dir / "multivariate_surface_posterior_summary.csv"
        if not path.is_file():
            return None
        rows = _read_csv(path)
        if not rows or "true_kappa1" not in rows[0]:
            raise ValueError(
                f"{path} lacks known kappa truth; enable cross-validation "
                "and true kappa surface output in the baseline config"
            )
        per_parameter = []
        index = 1
        while f"kappa{index}_mean" in rows[0]:
            mean = np.asarray([
                float(row[f"kappa{index}_mean"]) for row in rows
            ])
            truth = np.asarray([
                float(row[f"true_kappa{index}"]) for row in rows
            ])
            scale = float(np.ptp(truth))
            if scale <= np.finfo(float).eps:
                scale = 1.0
            error = float(np.sqrt(np.mean((mean - truth) ** 2)) / scale)
            parameter_errors.setdefault(f"kappa{index}_nrmse", []).append(error)
            per_parameter.append(error)
            index += 1
        if not per_parameter:
            raise ValueError(f"No kappa surfaces found in {path}")
        chain_kappa_errors.append(float(np.mean(per_parameter)))

        if "true_posterior_predictive" in rows[0]:
            mean = np.asarray([
                float(row["posterior_predictive_mean"]) for row in rows
            ])
            truth = np.asarray([
                float(row["true_posterior_predictive"]) for row in rows
            ])
            scale = float(np.ptp(truth))
            if scale <= np.finfo(float).eps:
                scale = 1.0
            chain_response_errors.append(
                float(np.sqrt(np.mean((mean - truth) ** 2)) / scale)
            )

    metrics = {
        "kappa_nrmse_mean": float(np.mean(chain_kappa_errors)),
        "kappa_nrmse_std": float(np.std(chain_kappa_errors)),
    }
    for name, errors in parameter_errors.items():
        metrics[f"{name}_mean"] = float(np.mean(errors))
        metrics[f"{name}_std"] = float(np.std(errors))
    if chain_response_errors:
        metrics["response_nrmse_mean"] = float(np.mean(chain_response_errors))
        metrics["response_nrmse_std"] = float(np.std(chain_response_errors))
    else:
        metrics["response_nrmse_mean"] = np.nan
        metrics["response_nrmse_std"] = np.nan
    return metrics


def postprocess_sweep(output_dir: Path) -> tuple[Path, Path | None]:
    output_dir = output_dir.expanduser().resolve()
    manifest_path = output_dir / MANIFEST_NAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing sweep manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = []
    for spec in manifest["cases"]:
        results_dir = output_dir / "cases" / spec["case_id"] / "results"
        metrics = _surface_metrics(results_dir, int(manifest["n_chains"]))
        row = dict(spec)
        if metrics is None:
            row.update({
                "status": "incomplete",
                "kappa_nrmse_mean": np.nan,
                "kappa_nrmse_std": np.nan,
                "response_nrmse_mean": np.nan,
                "response_nrmse_std": np.nan,
            })
        else:
            row.update({"status": "complete", **metrics})
        rows.append(row)

    complete = [row for row in rows if row["status"] == "complete"]
    complete.sort(key=lambda row: (
        row["kappa_nrmse_mean"],
        row["response_nrmse_mean"]
        if np.isfinite(row["response_nrmse_mean"])
        else np.inf,
    ))
    rank_by_id = {
        row["case_id"]: rank for rank, row in enumerate(complete, start=1)
    }
    for row in rows:
        row["rank"] = rank_by_id.get(row["case_id"], "")
    rows.sort(key=lambda row: (
        0 if row["status"] == "complete" else 1,
        row["rank"] if row["rank"] != "" else np.inf,
        row["case_id"],
    ))

    columns = [
        "rank", "status", "case_id", "lambda",
        "rho_log_mu", "rho_log_sigma", "sigma_log_mu", "sigma_log_sigma",
        "kappa_nrmse_mean", "kappa_nrmse_std",
        "kappa1_nrmse_mean", "kappa1_nrmse_std",
        "kappa2_nrmse_mean", "kappa2_nrmse_std",
        "response_nrmse_mean", "response_nrmse_std",
    ]
    ranking_path = output_dir / RANKING_NAME
    with ranking_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    plot_path = None
    if complete:
        displayed = complete[: min(20, len(complete))]
        displayed.reverse()
        figure, axis = plt.subplots(
            figsize=(10, max(4.0, 0.38 * len(displayed)))
        )
        labels = [
            f"λ={row['lambda']:g}, ρμ={row['rho_log_mu']:g}, "
            f"σμ={row['sigma_log_mu']:g}"
            for row in displayed
        ]
        values = [row["kappa_nrmse_mean"] for row in displayed]
        errors = [row["kappa_nrmse_std"] for row in displayed]
        axis.barh(
            np.arange(len(displayed)),
            values,
            xerr=errors,
            color=plt.get_cmap("viridis")(
                np.linspace(0.15, 0.85, len(displayed))
            ),
            capsize=2,
        )
        axis.set_yticks(np.arange(len(displayed)), labels)
        axis.set_xlabel("Mean normalized kappa surface RMSE (lower is better)")
        axis.set_title("Top hyperprior configurations by known-field recovery")
        axis.grid(axis="x", alpha=0.25)
        figure.tight_layout()
        plot_path = output_dir / "hyperprior_sweep_ranking.png"
        figure.savefig(plot_path, dpi=180, bbox_inches="tight")
        plt.close(figure)
    print(f"Saved hyperprior sweep ranking: {ranking_path}")
    if plot_path:
        print(f"Saved hyperprior sweep plot: {plot_path}")
    if len(complete) < len(rows):
        print(
            f"{len(rows) - len(complete)} case(s) are incomplete and excluded "
            "from ranking."
        )
    return ranking_path, plot_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--case-index", type=int)
    mode.add_argument("--post-process", action="store_true")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--lambdas", type=float, nargs="+", default=[1.0, 10.0, 100.0],
        help="Split-prior lambda values to cross with the hyperprior grid.",
    )
    parser.add_argument(
        "--rho-log-mu", type=float, nargs="+", default=[-2.5, -2.0, -1.5],
        help="Candidate rho log-means; smaller values favor shorter fields.",
    )
    parser.add_argument(
        "--sigma-log-mu", type=float, nargs="+", default=[-0.5, 0.0, 0.5],
        help="Candidate kappa amplitude log-means; larger values allow more drift.",
    )
    parser.add_argument("--rho-log-sigma", type=float, default=0.75)
    parser.add_argument("--sigma-log-sigma", type=float, default=0.75)
    parser.add_argument("--n-mcmc", type=int)
    parser.add_argument("--burn-in", type=int)
    parser.add_argument("--n-chains", type=int)
    parser.add_argument("--seed", type=int)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.prepare_only:
        manifest_path = prepare_sweep(
            args.config,
            args.output_dir,
            args.lambdas,
            args.rho_log_mu,
            args.sigma_log_mu,
            args.rho_log_sigma,
            args.sigma_log_sigma,
            n_mcmc=args.n_mcmc,
            burn_in=args.burn_in,
            n_chains=args.n_chains,
            seed=args.seed,
        )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        print(f"Prepared {manifest['n_cases']} cases: {manifest_path}")
    elif args.case_index is not None:
        run_case(args.output_dir.expanduser().resolve(), args.case_index)
    else:
        postprocess_sweep(args.output_dir)


if __name__ == "__main__":
    main()
