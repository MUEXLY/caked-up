"""Generate a deterministic stress-curve vector-response IB diagnostic."""

from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "synthetic_datasets" / "ib_vectorized_stress_strain"
SEED = 314159
RATE_BOUNDS = (1.0e-3, 1.0e1)
TEMPERATURE_BOUNDS = (20.0, 500.0)
THETA_BOUNDS = (0.12, 0.58)
THETA_BASE = 0.35
N_SIMULATIONS = 96
N_OBSERVATIONS = 12
TRUE_STRAIN_GRID = np.linspace(0.02, 0.62, 16)


def _write_table(path: Path, headers, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(np.asarray(values).tolist())


def _unit_design(rng, n, dimensions):
    """Small Latin hypercube design without a scipy dependency."""
    points = np.empty((n, dimensions), dtype=float)
    for column in range(dimensions):
        points[:, column] = (rng.permutation(n) + rng.random(n)) / n
    return points


def response(domain, hardening_exponent):
    """Return paired stress and strain vectors for each case."""
    domain = np.asarray(domain, dtype=float)
    exponent = np.asarray(hardening_exponent, dtype=float).reshape(-1)
    log_rate = np.log10(domain[:, 0])
    rate = (log_rate - np.log10(RATE_BOUNDS[0])) / np.log10(
        RATE_BOUNDS[1] / RATE_BOUNDS[0]
    )
    temperature = (domain[:, 1] - TEMPERATURE_BOUNDS[0]) / (
        TEMPERATURE_BOUNDS[1] - TEMPERATURE_BOUNDS[0]
    )
    exponent_coordinate = (exponent - THETA_BOUNDS[0]) / np.ptp(THETA_BOUNDS)

    strain = TRUE_STRAIN_GRID[None, :] * (
        0.94 + 0.08 * rate[:, None] + 0.05 * temperature[:, None]
    ) + 0.006 * exponent_coordinate[:, None] * (
        TRUE_STRAIN_GRID[None, :] / TRUE_STRAIN_GRID[-1]
    )
    yield_level = 150.0 + 270.0 * exponent_coordinate
    rate_factor = 0.78 + 0.22 * rate
    thermal_factor = 1.0 - 0.28 * temperature
    stress = (
        yield_level[:, None] + 410.0 * np.power(strain, exponent[:, None])
    ) * rate_factor[:, None] * thermal_factor[:, None]
    stress += (
        14.0 * np.sin(2.0 * np.pi * rate) * np.cos(np.pi * temperature)
    )[:, None]
    return stress, strain


def kappa_truth(domain):
    rate = (np.log10(domain[:, 0]) - np.log10(RATE_BOUNDS[0])) / np.log10(
        RATE_BOUNDS[1] / RATE_BOUNDS[0]
    )
    temperature = (domain[:, 1] - TEMPERATURE_BOUNDS[0]) / (
        TEMPERATURE_BOUNDS[1] - TEMPERATURE_BOUNDS[0]
    )
    return 0.035 * np.sin(2 * np.pi * rate) * np.cos(np.pi * temperature)


def build_config(output: Path):
    rel = output.relative_to(ROOT).as_posix()
    config = json.loads(
        (ROOT / "frameworks" / "integrated_delta" / "config.json").read_text(
            encoding="utf-8"
        )
    )
    template_config = copy.deepcopy(config)
    config.update({
        "input_settings": {
            "input_delimiter": ",",
            "input_format": "stress_strain_curves_long",
            "input_observations_path": f"./{rel}/observationData/",
            "input_model_path": f"./{rel}/modelData/",
            "curve_long_format": {
                "simulation_file": "curves.csv",
                "observation_file": "curves.csv",
                "case_id_column": "curve_id",
                "domain_columns": ["strain_rate", "temperature"],
                "theta_columns": ["hardening_exponent"],
                "sample_coordinate_column": "true_strain",
                "response_column": "true_stress",
            },
        },
        "calibration_settings": {
            "N_mcmc": 1200,
            "burn_in": 600,
            "multi_chain_settings": {"enabled": False},
            "theta_initialization": "fixed",
            "theta_settings": {
                "theta_initialization": "fixed",
                "fixed_settings": {"use_mean": True, "fixed_values": []},
            },
            "sigma2_prior_units": "normalized",
            "sigma2_prior_val": 0.05,
            "sigma2_prior_vals": {"a": 2.0, "b": 0.005},
            "step_size_adaptation_gain": 0.7,
            "posterior_predictive_samples": 250,
            "allow_singular_covariance": True,
            "random_seed": SEED,
            "orthogonalization_settings": {
                "kappa": {
                    "method": "basis_projection",
                    "settings": {
                        "enabled": True,
                        "theta_epsilon": 1e-4,
                        "pinv_rcond": 1e-10,
                    },
                }
            },
            "physical_constraints": {"enabled": False},
        },
        "hyperprior_settings": {
            "kappa_fields": {
                "kappa1": {
                    "rho": {"log_mu": -1.0, "log_sigma": 0.8},
                    "sigma": {"log_mu": -2.0, "log_sigma": 0.6},
                    "step_size": 0.12,
                    "hyperparameter_step_sizes": {
                        "log_rho": 0.1,
                        "log_sigma": 0.1,
                    },
                }
            }
        },
        "label_settings": {
            "custom_labels": True,
            "theta_labels": {"hardening_exponent": "hardening exponent $n$"},
            "kappa_labels": {"kappa1": "$\\kappa_n$"},
            "observation_labels": {
                "true_stress": "True stress (MPa; synthetic scale)",
                **{
                    f"obs{index + 1}": f"True stress sample {index + 1}"
                    for index in range(len(TRUE_STRAIN_GRID))
                },
                **{
                    f"obs{index + 1 + len(TRUE_STRAIN_GRID)}":
                    f"True strain sample {index + 1}"
                    for index in range(len(TRUE_STRAIN_GRID))
                },
            },
            "observation_set_label": "Synthetic observations",
            "simulation_set_label": "Synthetic simulations",
            "application_domain_labels": {
                "domain1": "Strain rate (s$^{-1}$)",
                "domain2": "Temperature (°C)",
            },
        },
        "cross_validation_settings": {"conduct_cross_validation": False},
        "output_settings": {
            "figures_path": f"./{rel}/figures/",
            "figure_options": {
                "data_priors": True,
                "posterior_predict_normalized": True,
                "posterior_predict_physical": True,
                "mcmc_diagnostics": True,
                "kappa_confounding_trace": True,
            },
            "results_options": {
                "results_path": f"./{rel}/results/",
                "save_calibrated_parameters": True,
                "save_model_csv": True,
                "save_model_json": True,
            },
            "validation_options": {"external_validation": {"enabled": False}},
        },
    })
    for section in ("calibration_settings", "hyperprior_settings", "input_settings", "label_settings", "cross_validation_settings", "output_settings"):
        config[section] = {**template_config[section], **config[section]}
    config["output_settings"]["figure_options"] = {
        **template_config["output_settings"]["figure_options"],
        **config["output_settings"]["figure_options"],
    }
    config["output_settings"]["results_options"] = {
        **template_config["output_settings"]["results_options"],
        **config["output_settings"]["results_options"],
    }
    config["output_settings"]["figure_options"].update({
        "holdout_sensitivity": False,
        "holdout_predictions": False,
        "holdout_nrmse_sensitivity": False,
    })
    return config


def plot_observation_curves(
    output, domain, clean_stress, observed_stress, clean_strain, observed_strain,
    sim_domain, sim_theta, sim_stress, sim_strain,
):
    """Save stress-strain curves for every rate-temperature condition."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rates = np.geomspace(*RATE_BOUNDS, 3)
    temperatures = np.linspace(*TEMPERATURE_BOUNDS, 4)
    figure, axes = plt.subplots(
        len(temperatures), len(rates),
        figsize=(15, 12), sharex=True, sharey=True,
        squeeze=False,
    )
    for row, temperature in enumerate(temperatures):
        for column, rate in enumerate(rates):
            index = np.flatnonzero(
                np.isclose(domain[:, 0], rate)
                & np.isclose(domain[:, 1], temperature)
            )[0]
            axis = axes[row, column]
            simulation_indices = np.flatnonzero(
                np.isclose(sim_domain[:, 0], rate)
                & np.isclose(sim_domain[:, 1], temperature)
            )
            theta_order = simulation_indices[np.argsort(sim_theta[simulation_indices])]
            colors = plt.get_cmap("viridis")(
                np.linspace(0.15, 0.85, len(theta_order))
            )
            for curve_index, simulation_index in enumerate(theta_order):
                sample_count = 9 + (simulation_index * 7 % 8)
                native = np.unique(np.rint(np.linspace(
                    0, len(sim_strain[simulation_index]) - 1, sample_count
                )).astype(int))
                axis.plot(
                    sim_strain[simulation_index, native],
                    sim_stress[simulation_index, native],
                    color=colors[curve_index],
                    alpha=0.48,
                    lw=1.0,
                    label=(
                        f"Simulator $n={sim_theta[simulation_index]:.2f}"
                        if row == 0 and column == 0 else None
                    ),
                )
            axis.plot(clean_strain[index], clean_stress[index], color="black", lw=2,
                      label="Noise-free observation truth")
            sample_count = 9 + (index * 7 % 8)
            native = np.unique(np.rint(np.linspace(
                0, len(observed_strain[index]) - 1, sample_count
            )).astype(int))
            axis.scatter(observed_strain[index, native], observed_stress[index, native], color="tab:blue",
                         s=19, alpha=0.8, label="Noisy observations")
            axis.set_title(
                f"Rate = {rate:.3g} s$^{{-1}}$, T = {temperature:.0f} °C"
            )
            axis.grid(True, alpha=0.25)
            axis.set_xlim(0.015, 0.70)
    for axis in axes[-1, :]:
        axis.set_xlabel("True strain")
    for axis in axes[:, 0]:
        axis.set_ylabel("True stress (MPa; synthetic scale)")
    axes[0, 0].legend(fontsize="small", ncol=2)
    figure.suptitle("Synthetic stress–strain curves by application-domain condition")
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    figure.savefig(output / "stress_strain_curves_by_condition.png", dpi=180)
    plt.close(figure)


def plot_kappa_surface(output, observation_domain):
    """Plot known kappa over strain rate and temperature."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from matplotlib import cm
    from matplotlib.colors import Normalize

    rate_grid = np.geomspace(*RATE_BOUNDS, 100)
    temperature_grid = np.linspace(*TEMPERATURE_BOUNDS, 80)
    rate_mesh, temperature_mesh = np.meshgrid(rate_grid, temperature_grid)
    domain_grid = np.column_stack((rate_mesh.ravel(), temperature_mesh.ravel()))
    log_rate_mesh = np.log10(rate_mesh)
    kappa_mesh = kappa_truth(domain_grid).reshape(rate_mesh.shape)

    figure = plt.figure(figsize=(10, 7.2))
    axis = figure.add_subplot(111, projection="3d")
    surface = axis.plot_surface(
        log_rate_mesh,
        temperature_mesh,
        kappa_mesh,
        cmap=cm.coolwarm,
        norm=Normalize(vmin=-0.035, vmax=0.035),
        linewidth=0,
        antialiased=True,
        alpha=0.9,
    )
    observation_kappa = kappa_truth(observation_domain)
    axis.scatter(
        np.log10(observation_domain[:, 0]),
        observation_domain[:, 1],
        observation_kappa,
        color="black",
        s=24,
        depthshade=False,
        label="Observation conditions",
    )
    axis.set_xlim(np.log10(RATE_BOUNDS[0]), np.log10(RATE_BOUNDS[1]))
    axis.set_xticks(np.log10([1e-3, 1e-1, 1e1]))
    axis.set_xticklabels(["0.001", "0.1", "10"])
    axis.set_ylim(*TEMPERATURE_BOUNDS)
    axis.set_zlim(-0.035, 0.035)
    axis.set_xlabel("Strain rate (s$^{-1}$; log scale)", labelpad=10)
    axis.set_ylabel("Temperature (°C)", labelpad=10)
    axis.set_zlabel("Kappa correction to hardening exponent", labelpad=8)
    axis.set_title("Known kappa surface over the application domain")
    axis.view_init(elev=26, azim=-135)
    figure.colorbar(
        surface,
        ax=axis,
        shrink=0.68,
        pad=0.12,
        label="Kappa correction",
    )
    axis.legend(loc="upper left")
    figure.tight_layout()
    figure.savefig(output / "known_kappa_surface.png", dpi=180)
    plt.close(figure)


def generate(output=DEFAULT_OUTPUT, overwrite=False):
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()) and not overwrite:
        raise FileExistsError(f"{output} already contains files; use --overwrite")
    output.mkdir(parents=True, exist_ok=True)
    design_rng, observation_rng, noise_rng = (
        np.random.default_rng(child)
        for child in np.random.SeedSequence(SEED).spawn(3)
    )

    condition_domain = np.asarray([
        (rate, temperature)
        for temperature in np.linspace(*TEMPERATURE_BOUNDS, 4)
        for rate in np.geomspace(*RATE_BOUNDS, 3)
    ])
    theta_design = np.linspace(*THETA_BOUNDS, 8)
    sim_domain = np.repeat(condition_domain, len(theta_design), axis=0)
    sim_theta = np.tile(theta_design, len(condition_domain))
    simulation_order = design_rng.permutation(N_SIMULATIONS)
    sim_domain = sim_domain[simulation_order]
    sim_theta = sim_theta[simulation_order]
    sim_stress, sim_strain = response(sim_domain, sim_theta)

    obs_domain = condition_domain.copy()
    observation_rng.shuffle(obs_domain, axis=0)
    obs_kappa = kappa_truth(obs_domain)
    obs_theta = THETA_BASE + obs_kappa
    clean_stress, clean_strain = response(obs_domain, obs_theta)
    stress_noise_sd = 2.5
    strain_noise_sd = 0.0005
    stress_noise = noise_rng.normal(size=clean_stress.shape) * stress_noise_sd
    strain_noise = noise_rng.normal(size=clean_strain.shape) * strain_noise_sd
    observed_stress = clean_stress + stress_noise
    observed_strain = clean_strain + strain_noise

    model = output / "modelData"
    observations = output / "observationData"
    stress_channel_names = [
        f"true_stress_point_{index + 1:02d}"
        for index in range(len(TRUE_STRAIN_GRID))
    ]
    strain_channel_names = [
        f"true_strain_point_{index + 1:02d}"
        for index in range(len(TRUE_STRAIN_GRID))
    ]
    response_channel_names = stress_channel_names + strain_channel_names
    simulation_response = np.column_stack((sim_stress, sim_strain))
    observation_response = np.column_stack((observed_stress, observed_strain))
    _write_table(model / "appDomain.txt", ["strain_rate", "temperature"], sim_domain)
    _write_table(model / "thetaVals.txt", ["hardening_exponent"], sim_theta[:, None])
    _write_table(
        model / "modelPredictions.txt", response_channel_names, simulation_response
    )
    _write_table(
        observations / "appDomain.txt", ["strain_rate", "temperature"], obs_domain
    )
    _write_table(
        observations / "observationData.txt", response_channel_names, observation_response
    )

    # The active IB input is long format. Each curve retains its own native
    # sample count; stress and strain remain paired on each row.
    def curve_rows(domains, stresses, strains, theta_values=None, prefix="curve"):
        rows = []
        for curve_index, (domain_values, stress_values, strain_values) in enumerate(
            zip(domains, stresses, strains)
        ):
            count = 9 + (curve_index * 7 % 8)  # varying native lengths: 9–16
            selected = np.unique(np.rint(np.linspace(0, len(strain_values) - 1, count)).astype(int))
            for sample_index in selected:
                row = {
                    "curve_id": f"{prefix}_{curve_index + 1:03d}",
                    "strain_rate": float(domain_values[0]),
                    "temperature": float(domain_values[1]),
                    "true_strain": float(strain_values[sample_index]),
                    "true_stress": float(stress_values[sample_index]),
                }
                if theta_values is not None:
                    row["hardening_exponent"] = float(theta_values[curve_index])
                rows.append(row)
        return rows

    model_rows = curve_rows(sim_domain, sim_stress, sim_strain, sim_theta, "sim")
    observation_rows = curve_rows(obs_domain, observed_stress, observed_strain, None, "obs")
    model_table = model / "curves.csv"
    observation_table = observations / "curves.csv"
    for destination, rows in ((model_table, model_rows), (observation_table, observation_rows)):
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    _write_table(
        output / "known_observations.csv",
        ["strain_rate", "temperature", "hardening_exponent_true", "kappa", "sample_index", "true_strain_clean", "true_strain_observed", "true_stress_clean", "true_stress_observed", "strain_noise", "stress_noise"],
        np.column_stack((
            np.repeat(obs_domain, len(TRUE_STRAIN_GRID), axis=0),
            np.repeat(obs_theta, len(TRUE_STRAIN_GRID)),
            np.repeat(obs_kappa, len(TRUE_STRAIN_GRID)),
            np.tile(np.arange(1, len(TRUE_STRAIN_GRID) + 1), N_OBSERVATIONS),
            clean_strain.reshape(-1),
            observed_strain.reshape(-1), clean_stress.reshape(-1),
            observed_stress.reshape(-1), strain_noise.reshape(-1),
            stress_noise.reshape(-1),
        )),
    )

    truth_rate = np.geomspace(*RATE_BOUNDS, 60)
    truth_temperature = np.linspace(*TEMPERATURE_BOUNDS, 60)
    mesh_rate, mesh_temperature = np.meshgrid(truth_rate, truth_temperature)
    truth_domain = np.column_stack((mesh_rate.ravel(), mesh_temperature.ravel()))
    truth_theta = THETA_BASE + kappa_truth(truth_domain)
    truth_stress, truth_strain = response(truth_domain, truth_theta)
    _write_table(
        output / "known_response_surface.csv",
        ["strain_rate", "temperature", "hardening_exponent_true", "sample_index", "true_strain", "true_stress"],
        np.column_stack((
            np.repeat(truth_domain, len(TRUE_STRAIN_GRID), axis=0),
            np.repeat(truth_theta, len(TRUE_STRAIN_GRID)),
            np.tile(np.arange(1, len(TRUE_STRAIN_GRID) + 1), len(truth_domain)),
            truth_strain.reshape(-1),
            truth_stress.reshape(-1),
        )),
    )

    metadata = {
        "dataset": "ib_vectorized_stress_strain",
        "purpose": "Diagnostic test of vector-valued IB inputs where each response vector is a full stress-strain curve; not a physical constitutive model.",
        "seed": SEED,
        "n_simulations": N_SIMULATIONS,
        "n_observations": N_OBSERVATIONS,
        "application_domain": {
            "strain_rate_s-1": list(RATE_BOUNDS),
            "temperature_C": list(TEMPERATURE_BOUNDS),
        },
        "theta": {"name": "hardening_exponent", "bounds": list(THETA_BOUNDS), "observation_baseline": THETA_BASE},
        "active_input_files": {
            "simulations": "modelData/curves.csv",
            "observations": "observationData/curves.csv",
        },
        "curve_sample_columns": {
            "coordinate": "true_strain",
            "response": "true_stress",
        },
        "legacy_fixed_width_channel_names": {
            "true_stress": stress_channel_names,
            "true_strain": strain_channel_names,
        },
        "native_curve_sample_count_range": [9, 16],
        "nominal_true_strain_grid": TRUE_STRAIN_GRID.tolist(),
        "response_definition": "Active IB inputs are long tables with one row per native curve sample. Each row pairs true_strain and true_stress; sample counts vary by curve from 9 to 16. Strain coordinates vary slightly by condition and hardening exponent.",
        "noise_sd": {
            "true_stress_mpa": float(stress_noise_sd),
            "true_strain": float(strain_noise_sd),
        },
        "kappa_truth": "0.035*sin(2*pi*u_rate)*cos(pi*u_temperature), added to the baseline hardening exponent",
        "response_formula": "See tests/generate_ib_vectorized_stress_strain.py::response; smooth, hardening-like diagnostic curves, not physical constitutive behavior.",
    }
    (output / "dataset_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    (output / "config.json").write_text(
        json.dumps(build_config(output), indent=2) + "\n", encoding="utf-8"
    )
    plot_observation_curves(
        output, obs_domain, clean_stress, observed_stress, clean_strain,
        observed_strain, sim_domain, sim_theta, sim_stress, sim_strain,
    )
    plot_kappa_surface(output, obs_domain)
    print(f"Generated diagnostic vector-output dataset under {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    generate(args.output, overwrite=args.overwrite)
