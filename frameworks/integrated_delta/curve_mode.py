"""IB calibration for native-length curve samples in long-table format."""

from __future__ import annotations

import json
import ast
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel as C, RBF

try:
    from .functs import (
        build_kappa_hyperpriors,
        get_kappa_orthogonalization_settings,
        gibbs_sigma2,
        log_likelihood_embedded,
        mh_update_delta_hyperparams,
        mh_update_delta_k,
        orthogonalize_kappa_field,
        rbf_kernel,
        eta_predict,
    )
    from .plottingFuncts import plot_recovered_kappa_surface
    from .multichain import evaluate_gp_kappa_surface_draw
except ImportError:
    from functs import (
        build_kappa_hyperpriors,
        get_kappa_orthogonalization_settings,
        gibbs_sigma2,
        log_likelihood_embedded,
        mh_update_delta_hyperparams,
        mh_update_delta_k,
        orthogonalize_kappa_field,
        rbf_kernel,
        eta_predict,
    )
    from plottingFuncts import plot_recovered_kappa_surface
    from multichain import evaluate_gp_kappa_surface_draw


def _parse_curve_vector(value, path, curve_id, column):
    """Parse a scalar sample or an encoded vector from one CSV cell."""
    if isinstance(value, (list, tuple, np.ndarray)):
        parsed = np.asarray(value, dtype=float).reshape(-1)
    elif pd.isna(value):
        parsed = np.asarray([], dtype=float)
    elif isinstance(value, (int, float, np.number)):
        parsed = np.asarray([value], dtype=float)
    else:
        text = str(value).strip()
        try:
            decoded = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            try:
                decoded = ast.literal_eval(text)
            except (ValueError, SyntaxError):
                decoded = None
        if isinstance(decoded, (list, tuple, np.ndarray)):
            parsed = np.asarray(decoded, dtype=float).reshape(-1)
        else:
            separator = ";" if ";" in text else ("|" if "|" in text else ",")
            parsed = np.fromstring(text, sep=separator, dtype=float)
    if parsed.size == 0 or np.any(~np.isfinite(parsed)):
        raise ValueError(
            f"Could not read finite numeric samples in {path}, curve {curve_id!r}, "
            f"column {column!r}. Use a long table (one numeric sample per row) "
            "or a quoted JSON array such as \"[0.1, 0.2]\"."
        )
    return parsed


def _read_curve_cases(path, delimiter, settings, simulator):
    frame = pd.read_csv(path, sep=delimiter)
    case_column = settings.get("case_id_column", "curve_id")
    domain_columns = settings.get("domain_columns", [])
    theta_columns = settings.get(
        "theta_columns", ["hardening_exponent"] if simulator else []
    )
    strain_column = settings.get("sample_coordinate_column", "true_strain")
    response_column = settings.get("response_column", "true_stress")
    required = [case_column, *domain_columns, strain_column, response_column]
    if simulator:
        required += list(theta_columns)
    missing = [column for column in required if column not in frame]
    if missing:
        raise ValueError(f"Curve table {path} is missing columns: {missing}")
    if not domain_columns:
        raise ValueError("curve_long_format.domain_columns must not be empty")

    cases = []
    for case_id, rows in frame.groupby(case_column, sort=False):
        domain_values = rows[domain_columns].to_numpy(dtype=float)
        if not np.allclose(domain_values, domain_values[0], rtol=1e-10, atol=1e-12):
            raise ValueError(f"Curve {case_id!r} has changing application-domain coordinates")
        theta_values = (
            rows[theta_columns].to_numpy(dtype=float)
            if simulator else np.empty((len(rows), 0))
        )
        if simulator and not np.allclose(theta_values, theta_values[0], rtol=1e-10, atol=1e-12):
            raise ValueError(f"Simulator curve {case_id!r} has changing theta values")
        if len(rows) == 1:
            strain = _parse_curve_vector(
                rows.iloc[0][strain_column], path, case_id, strain_column
            )
            response = _parse_curve_vector(
                rows.iloc[0][response_column], path, case_id, response_column
            )
        else:
            if rows[strain_column].map(
                lambda value: isinstance(value, str) and value.strip().startswith(("[", "("))
            ).any() or rows[response_column].map(
                lambda value: isinstance(value, str) and value.strip().startswith(("[", "("))
            ).any():
                raise ValueError(
                    f"Curve {case_id!r} mixes vector-valued CSV cells with long-table rows"
                )
            rows = rows.sort_values(strain_column, kind="stable")
            strain = pd.to_numeric(rows[strain_column], errors="raise").to_numpy(dtype=float)
            response = pd.to_numeric(rows[response_column], errors="raise").to_numpy(dtype=float)
        if len(strain) != len(response):
            raise ValueError(
                f"Curve {case_id!r} has {len(strain)} {strain_column} samples but "
                f"{len(response)} {response_column} samples"
            )
        if len(strain) < 2:
            raise ValueError(f"Curve {case_id!r} must have at least two samples")
        if np.any(~np.isfinite(strain)) or np.any(~np.isfinite(response)):
            raise ValueError(f"Curve {case_id!r} contains non-finite samples")
        if np.any(np.diff(strain) <= 0):
            raise ValueError(f"Curve {case_id!r} true-strain samples must be strictly increasing")
        cases.append({
            "id": str(case_id),
            "domain": domain_values[0],
            "theta": theta_values[0] if simulator else None,
            "strain": strain,
            "response": response,
        })
    if not cases:
        raise ValueError(f"Curve table {path} is empty")
    return cases, domain_columns, theta_columns, strain_column, response_column


def _labels(config, domain_columns, theta_columns, response_column):
    labels = config.get("label_settings", {})
    domain_settings = labels.get("application_domain_labels", {})
    domain_labels = [
        domain_settings.get(
            column,
            domain_settings.get(
                column.removeprefix("x_"),
                domain_settings.get(f"domain{index + 1}", column),
            ),
        )
        for index, column in enumerate(domain_columns)
    ]
    theta_settings = labels.get("theta_labels", {})
    theta_labels = [
        theta_settings.get(column, theta_settings.get(column.removeprefix("theta_"), column))
        for column in theta_columns
    ]
    kappa_settings = labels.get("kappa_labels", {})
    kappa_labels = [
        kappa_settings.get(f"kappa{index + 1}", r"\delta_{\theta}")
        for index in range(len(theta_columns))
    ]
    response_label = labels.get("observation_labels", {}).get(
        response_column, labels.get("observation_labels", {}).get("obs1", response_column)
    )
    return domain_labels, theta_labels, kappa_labels, response_label


def _plot_curve_predictions(cases, prediction_mean, prediction_std, response_label, path):
    n_cases = len(cases)
    n_columns = min(4, max(1, int(np.ceil(np.sqrt(n_cases)))))
    n_rows = int(np.ceil(n_cases / n_columns))
    figure, axes = plt.subplots(
        n_rows, n_columns,
        figsize=(4.8 * n_columns, 3.8 * n_rows),
        squeeze=False,
        sharex=True,
        sharey=True,
    )
    cursor = 0
    for case_index, case in enumerate(cases):
        axis = axes.flat[case_index]
        count = len(case["strain"])
        sl = slice(cursor, cursor + count)
        mean = prediction_mean[sl]
        std = prediction_std[sl]
        axis.scatter(case["strain"], case["response"], s=18, color="black", label="Observation")
        axis.plot(case["strain"], mean, color="tab:blue", lw=1.8, label="Posterior mean")
        axis.fill_between(
            case["strain"], mean - 2 * std, mean + 2 * std,
            color="tab:blue", alpha=0.2, label="Posterior mean ±2 SD",
        )
        domain_text = ", ".join(f"{value:.4g}" for value in case["domain"])
        axis.set_title(f"Curve {case['id']}\nDomain = ({domain_text})")
        axis.grid(True, alpha=0.25)
        cursor += count
    for axis in axes[-1, :]:
        axis.set_xlabel("True strain")
    for axis in axes[:, 0]:
        axis.set_ylabel(response_label)
    for axis in axes.flat[n_cases:]:
        axis.set_visible(False)
    axes.flat[0].legend(fontsize="small")
    figure.suptitle("IB posterior predictive stress–strain curves")
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(figure)


def run_curve_calibration(config, config_path="config.json"):
    """Run IB where each curve is a group of native-length strain/stress rows."""
    input_settings = config["input_settings"]
    curve_settings = input_settings.get("curve_long_format", {})
    delimiter = input_settings.get("input_delimiter", ",")
    model_path = Path(input_settings["input_model_path"]).expanduser()
    observation_path = Path(input_settings["input_observations_path"]).expanduser()
    if not model_path.is_absolute():
        model_path = Path.cwd() / model_path
    if not observation_path.is_absolute():
        observation_path = Path.cwd() / observation_path
    sim_file = model_path / curve_settings.get("simulation_file", "curves.csv")
    obs_file = observation_path / curve_settings.get("observation_file", "curves.csv")
    sim_cases, domain_columns, theta_columns, strain_column, response_column = _read_curve_cases(
        sim_file, delimiter, curve_settings, simulator=True
    )
    obs_cases, obs_domain_columns, _, _, _ = _read_curve_cases(
        obs_file, delimiter, curve_settings, simulator=False
    )
    if domain_columns != obs_domain_columns:
        raise ValueError("Simulator and observation curve domain columns must match")

    calibration = config["calibration_settings"]
    domain_labels, theta_labels, kappa_labels, response_label = _labels(
        config, domain_columns, theta_columns, response_column
    )
    orth_settings = get_kappa_orthogonalization_settings(calibration)
    if orth_settings["lambda"] is not None:
        raise ValueError(
            "Ragged curve mode currently supports basis and weighted kappa projections; "
            "the sensitivity-split lambda sampler is not yet implemented for grouped samples"
        )
    if calibration.get("physical_constraints", {}).get("enabled"):
        raise ValueError(
            "Physical constraints are not yet supported for ragged curve-mode inputs"
        )

    x_sim_case = np.asarray([case["domain"] for case in sim_cases], dtype=float)
    theta_sim_physical = np.asarray([case["theta"] for case in sim_cases], dtype=float)
    x_obs_case_raw = np.asarray([case["domain"] for case in obs_cases], dtype=float)
    x_obs_case, observation_case_index = np.unique(
        x_obs_case_raw, axis=0, return_inverse=True
    )
    x_min = x_sim_case.min(axis=0)
    x_max = x_sim_case.max(axis=0)
    x_range = x_max - x_min
    theta_min = theta_sim_physical.min(axis=0)
    theta_max = theta_sim_physical.max(axis=0)
    theta_range = theta_max - theta_min
    if np.any(x_range <= 0) or np.any(theta_range <= 0):
        raise ValueError("Simulator domain and theta columns must each vary")
    sim_strain_all = np.concatenate([case["strain"] for case in sim_cases])
    strain_min, strain_max = float(sim_strain_all.min()), float(sim_strain_all.max())
    strain_range = strain_max - strain_min
    if strain_range <= 0:
        raise ValueError("Simulator true-strain samples must have positive range")
    sim_response_all = np.concatenate([case["response"] for case in sim_cases])
    response_mean = float(sim_response_all.mean())
    response_scale = float(sim_response_all.std(ddof=1))
    if response_scale <= 0 or not np.isfinite(response_scale):
        raise ValueError("Simulator stress response must have positive finite scale")

    sim_domain_normalized = (x_sim_case - x_min) / x_range
    theta_sim_normalized = (theta_sim_physical - theta_min) / theta_range
    x_obs_case_normalized = (x_obs_case - x_min) / x_range
    theta_settings = calibration.get("theta_settings", {}).get("fixed_settings", {})
    if theta_settings.get("use_mean", True):
        theta_fixed = theta_sim_normalized.mean(axis=0)
    else:
        theta_fixed_physical = np.asarray(theta_settings.get("fixed_values", []), dtype=float)
        if theta_fixed_physical.shape != (len(theta_columns),):
            raise ValueError("Fixed physical theta values must match simulator theta columns")
        theta_fixed = (theta_fixed_physical - theta_min) / theta_range

    sim_features = []
    sim_responses = []
    for case_index, case in enumerate(sim_cases):
        domain = np.broadcast_to(sim_domain_normalized[case_index], (len(case["strain"]), len(x_min)))
        strain = ((case["strain"] - strain_min) / strain_range)[:, None]
        theta = np.broadcast_to(theta_sim_normalized[case_index], (len(strain), len(theta_min)))
        sim_features.append(np.column_stack((domain, strain, theta)))
        sim_responses.append((case["response"] - response_mean) / response_scale)
    sim_features = np.vstack(sim_features)
    sim_responses = np.concatenate(sim_responses)
    gp_eta = GaussianProcessRegressor(
        kernel=C(1.0, (1e-2, 1e2)) * RBF(
            length_scale=np.ones(sim_features.shape[1]),
            length_scale_bounds=(1e-2, 1e2),
        ),
        alpha=1e-6,
        normalize_y=True,
        n_restarts_optimizer=3,
        random_state=int(calibration.get("random_seed", 0)),
    ).fit(sim_features, sim_responses)

    obs_features = []
    y_obs_physical = []
    sample_case_index = []
    sample_curve_index = []
    sample_strain = []
    for curve_index, case in enumerate(obs_cases):
        domain_index = observation_case_index[curve_index]
        domain = np.broadcast_to(x_obs_case_normalized[domain_index], (len(case["strain"]), len(x_min)))
        strain = ((case["strain"] - strain_min) / strain_range)[:, None]
        obs_features.append(np.column_stack((domain, strain)))
        y_obs_physical.extend(case["response"].tolist())
        sample_case_index.extend([domain_index] * len(case["strain"]))
        sample_curve_index.extend([curve_index] * len(case["strain"]))
        sample_strain.extend(case["strain"].tolist())
    obs_features = np.vstack(obs_features)
    sample_case_index = np.asarray(sample_case_index, dtype=int)
    sample_curve_index = np.asarray(sample_curve_index, dtype=int)
    sample_strain = np.asarray(sample_strain, dtype=float)
    y_obs = (np.asarray(y_obs_physical) - response_mean) / response_scale

    dtheta = len(theta_columns)
    orthogonalize = orth_settings["method"] == "basis_projection" and orth_settings["enabled"]
    weighted_projection = orth_settings["method"] == "weighted_sensitivity_projection" and orth_settings["enabled"]
    jacobian = np.zeros((len(obs_features), dtheta))
    for parameter in range(dtheta):
        for sample_index, features in enumerate(obs_features):
            theta_plus = theta_fixed.copy()
            theta_minus = theta_fixed.copy()
            theta_plus[parameter] += orth_settings["theta_epsilon"]
            theta_minus[parameter] -= orth_settings["theta_epsilon"]
            jacobian[sample_index, parameter] = (
                eta_predict(features, theta_plus, gp_eta)[0]
                - eta_predict(features, theta_minus, gp_eta)[0]
            ) / (2 * orth_settings["theta_epsilon"])
    if orthogonalize:
        _, _, right_vectors = np.linalg.svd(jacobian, full_matrices=True)
        basis = right_vectors.T
    else:
        basis = np.eye(dtheta)

    confounding_bases = None
    if weighted_projection:
        sensitivity = np.zeros((len(x_obs_case), dtheta))
        for case_index in range(len(x_obs_case)):
            mask = sample_case_index == case_index
            if np.any(mask):
                sensitivity[case_index] = jacobian[mask].mean(axis=0)
        pinv_sensitivity_transpose = np.linalg.pinv(
            sensitivity, rcond=orth_settings["pinv_rcond"]
        ).T
        confounding_bases = []
        for parameter in range(dtheta):
            candidate = np.diag(sensitivity[:, parameter]) @ pinv_sensitivity_transpose
            confounding_bases.append(np.delete(candidate, parameter, axis=1))

    hyperprior_config = config.get("hyperprior_settings", {}).get("kappa_fields")
    priors = build_kappa_hyperpriors(hyperprior_config, dtheta)
    ell_delta = np.asarray([np.exp(prior["rho"]["log_mu"] + 0.5 * prior["rho"]["log_sigma"]**2) for prior in priors])
    var_delta = np.asarray([np.exp(2 * prior["sigma"]["log_mu"] + 2 * prior["sigma"]["log_sigma"]**2) for prior in priors])
    proposal_steps = np.asarray([prior["step_size"] for prior in priors], dtype=float)
    hyper_steps = [{
        "log_ell_delta": prior["hyperparameter_step_sizes"]["log_rho"],
        "log_var_delta": prior["hyperparameter_step_sizes"]["log_sigma"],
    } for prior in priors]

    output = config["output_settings"]
    figure_options = output.get("figure_options", {})
    figures_directory = Path(output.get("figures_path", "figures")).expanduser()
    if not figures_directory.is_absolute():
        figures_directory = Path.cwd() / figures_directory
    figures_directory.mkdir(parents=True, exist_ok=True)
    results_directory = Path(output.get("results_options", {}).get("results_path", "results")).expanduser()
    if not results_directory.is_absolute():
        results_directory = Path.cwd() / results_directory
    results_directory.mkdir(parents=True, exist_ok=True)

    noise_units = calibration.get("sigma2_prior_units", "physical")
    noise_scale = response_scale if noise_units == "physical" else 1.0
    sigma_prior_sd = float(calibration.get("sigma2_prior_val", 0.02))
    sigma2 = np.array([(sigma_prior_sd / noise_scale) ** 2])
    sigma_prior = calibration.get("sigma2_prior_vals", {"a": 2.0, "b": 0.5})
    a_sigma = float(sigma_prior["a"])
    b_sigma = np.array([float(sigma_prior["b"]) / noise_scale**2])

    def project(fields, parameter_override=None):
        if not weighted_projection:
            return fields
        projected = []
        for parameter in range(dtheta):
            ell = ell_delta[parameter]
            variance = var_delta[parameter]
            if parameter_override and parameter_override[0] == parameter:
                ell, variance = parameter_override[1:]
            covariance = rbf_kernel(
                x_obs_case_normalized, x_obs_case_normalized,
                ell=ell, var=variance,
            ) + 1e-8 * np.eye(len(x_obs_case_normalized))
            projected.append(orthogonalize_kappa_field(
                fields[parameter], confounding_bases[parameter], covariance,
                orth_settings["pinv_rcond"], orth_settings["projection_strength"],
            ))
        return np.asarray(projected)

    n_mcmc = int(calibration["N_mcmc"])
    burn_in = int(calibration["burn_in"])
    if n_mcmc < 1 or not 0 <= burn_in < n_mcmc:
        raise ValueError("burn_in must leave at least one MCMC iteration")
    rng_seed = calibration.get("random_seed")
    if rng_seed is not None:
        np.random.seed(int(rng_seed))
    latent = np.zeros((dtheta, len(x_obs_case)))
    latent_chain = np.empty((n_mcmc, dtheta, len(x_obs_case)))
    delta_chain = np.empty((n_mcmc, dtheta, len(x_obs_case)))
    sigma_chain = np.empty(n_mcmc)
    hyper_trace = np.empty((n_mcmc + 1, dtheta, 2))
    hyper_trace[0, :, 0] = ell_delta
    hyper_trace[0, :, 1] = var_delta
    accept = np.zeros(dtheta)

    for iteration in range(n_mcmc):
        for parameter in range(dtheta):
            latent, accepted = mh_update_delta_k(
                parameter,
                latent,
                theta_fixed,
                ell_delta[parameter],
                var_delta[parameter],
                x_obs_case_normalized,
                y_obs,
                gp_eta,
                sigma2,
                proposal_steps[parameter],
                basis=basis,
                state_projection=project,
                emulator_x_obs=obs_features,
                observation_case_index=sample_case_index,
            )
            accept[parameter] += accepted
        for parameter in range(dtheta):
            def target_adjustment(ell, variance, index=parameter):
                fields = project(latent, (index, ell, variance))
                fields = basis @ fields
                return float(log_likelihood_embedded(
                    y_obs, x_obs_case_normalized, theta_fixed, fields, gp_eta,
                    sigma2, emulator_x_obs=obs_features,
                    observation_case_index=sample_case_index,
                ))
            prior_ell = {
                "mu": priors[parameter]["rho"]["log_mu"],
                "sigma": priors[parameter]["rho"]["log_sigma"],
            }
            prior_var = {
                "mu": 2 * priors[parameter]["sigma"]["log_mu"],
                "sigma": 2 * priors[parameter]["sigma"]["log_sigma"],
            }
            ell_delta[parameter], var_delta[parameter], _ = mh_update_delta_hyperparams(
                latent[parameter], ell_delta[parameter], var_delta[parameter],
                x_obs_case_normalized, prior_ell, prior_var, hyper_steps[parameter],
                allow_singular_covariance=bool(calibration.get("allow_singular_covariance", False)),
                target_adjustment=target_adjustment if weighted_projection else None,
            )
            hyper_trace[iteration + 1, parameter] = (ell_delta[parameter], var_delta[parameter])
        delta = basis @ project(latent)
        sigma2 = np.asarray(gibbs_sigma2(
            y_obs, x_obs_case_normalized, theta_fixed, delta, gp_eta,
            a_sigma, b_sigma, sigma2,
            emulator_x_obs=obs_features,
            observation_case_index=sample_case_index,
        )).reshape(-1)
        delta_chain[iteration] = delta
        latent_chain[iteration] = latent
        sigma_chain[iteration] = sigma2[0]
        interval = orth_settings["progress_interval"]
        if (iteration + 1) % interval == 0 or iteration + 1 == n_mcmc:
            print(
                f"[CURVE-IB] Iter {iteration + 1}/{n_mcmc} "
                f"sigma={np.sqrt(sigma2[0]) * response_scale:.4g} "
                f"accept={np.array2string(accept / (iteration + 1), precision=2)}",
                flush=True,
            )

    # Posterior prediction at the native observed strain samples.
    posterior_indices = np.arange(burn_in, n_mcmc)
    requested_draws = int(calibration.get("posterior_predictive_samples", 200))
    selected = np.linspace(0, len(posterior_indices) - 1, min(requested_draws, len(posterior_indices))).round().astype(int)
    selected_iterations = posterior_indices[selected]
    conditional_means = np.empty((len(selected_iterations), len(y_obs)))
    conditional_variances = np.empty_like(conditional_means)
    for draw_index, iteration in enumerate(selected_iterations):
        for sample_index in range(len(y_obs)):
            mean, variance = eta_predict(
                obs_features[sample_index],
                theta_fixed + delta_chain[iteration, :, sample_case_index[sample_index]],
                gp_eta,
            )
            conditional_means[draw_index, sample_index] = float(np.asarray(mean).reshape(-1)[0])
            conditional_variances[draw_index, sample_index] = (
                float(np.asarray(variance).reshape(-1)[0]) + sigma_chain[iteration]
            )
    pred_mean = conditional_means.mean(axis=0) * response_scale + response_mean
    pred_var = np.mean(
        conditional_variances + conditional_means**2, axis=0
    ) - conditional_means.mean(axis=0) ** 2
    pred_std = np.sqrt(np.maximum(pred_var, 0.0)) * response_scale

    pred_rows = []
    point_cursor = 0
    for curve_index, case in enumerate(obs_cases):
        for point_index, (strain, stress) in enumerate(zip(case["strain"], case["response"])):
            pred_rows.append({
                "curve_id": case["id"],
                **{column: value for column, value in zip(domain_columns, case["domain"])},
                "true_strain": strain,
                "true_stress_observed": stress,
                "posterior_mean": pred_mean[point_cursor],
                "posterior_std": pred_std[point_cursor],
            })
            point_cursor += 1
    pd.DataFrame(pred_rows).to_csv(results_directory / "posterior_curve_predictions.csv", index=False)
    if figure_options.get("posterior_predict_physical", True):
        _plot_curve_predictions(
            obs_cases,
            pred_mean,
            pred_std,
            response_label,
            figures_directory / "posterior_stress_strain_curves.png",
        )

    posterior_kappa_observed = delta_chain[burn_in:].mean(axis=0) * theta_range[:, None]
    if len(domain_columns) == 2 and figure_options.get("kappa_recovered_surface", True):
        surface_count = int(figure_options.get("kappa_recovered_surface_grid_points", 50))
        coordinates = []
        for dimension in range(2):
            lower, upper = float(x_min[dimension]), float(x_max[dimension])
            if dimension == 0 and lower > 0 and upper / lower >= 10:
                coordinates.append(np.geomspace(lower, upper, surface_count))
            else:
                coordinates.append(np.linspace(lower, upper, surface_count))
        mesh1, mesh2 = np.meshgrid(*coordinates, indexing="xy")
        domain_grid_physical = np.column_stack((mesh1.ravel(), mesh2.ravel()))
        domain_grid_normalized = (domain_grid_physical - x_min) / x_range
        surface_draws = []
        selected_surface_iterations = np.linspace(
            burn_in, n_mcmc - 1,
            min(int(figure_options.get("kappa_recovered_surface_posterior_samples", 100)), n_mcmc - burn_in),
        ).round().astype(int)
        for iteration in selected_surface_iterations:
            surface_mean, _ = evaluate_gp_kappa_surface_draw(
                x_obs_case_normalized,
                domain_grid_normalized,
                latent_chain[iteration],
                hyper_trace[iteration + 1],
                basis,
                confounding_bases if weighted_projection else None,
                orth_settings["projection_strength"],
            )
            surface_draws.append(surface_mean * theta_range[:, None])
        surface_mean_physical = np.mean(surface_draws, axis=0)
        plot_recovered_kappa_surface(
            coordinates[0], coordinates[1], surface_mean_physical,
            x_obs_case, posterior_kappa_observed, domain_labels, kappa_labels,
            figures_directory,
            filename=figure_options.get("kappa_recovered_surface_filename", "kappa_recovered_surface.png"),
            logarithmic_coordinate_1=(coordinates[0][0] > 0 and coordinates[0][-1] / coordinates[0][0] >= 10),
        )

    trace = pd.DataFrame({
        "iteration": np.arange(1, n_mcmc + 1),
        "sigma2_normalized": sigma_chain,
        "kappa_rms_physical": np.sqrt(np.mean((delta_chain * theta_range[None, :, None]) ** 2, axis=(1, 2))),
    })
    for parameter in range(dtheta):
        trace[f"rho_{parameter + 1}"] = hyper_trace[1:, parameter, 0]
        trace[f"kappa_variance_{parameter + 1}"] = hyper_trace[1:, parameter, 1]
        trace[f"acceptance_{parameter + 1}"] = accept[parameter] / np.arange(1, n_mcmc + 1)
    trace.to_csv(results_directory / "curve_calibration_trace.csv", index=False)
    summary = {
        "input_format": "stress_strain_curves_long",
        "simulator_curves": len(sim_cases),
        "observation_curves": len(obs_cases),
        "simulator_samples": int(sum(len(case["strain"]) for case in sim_cases)),
        "observation_samples": int(len(y_obs)),
        "response": response_column,
        "curve_coordinate": strain_column,
        "domain_columns": domain_columns,
        "theta_columns": theta_columns,
        "posterior_mean_sigma_physical": float(np.sqrt(sigma_chain[burn_in:].mean()) * response_scale),
    }
    (results_directory / "curve_calibration_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print("Curve-mode IB calibration complete.")
