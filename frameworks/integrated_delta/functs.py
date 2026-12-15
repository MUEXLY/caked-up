import numpy as np
import copy
from scipy.linalg import cholesky, cho_solve
from scipy.stats import multivariate_normal, norm
import json
import pandas as pd

try:  # package import from the combined application
    from .physical_constraints import (
        compile_directional_constraints,
        initialize_hard_constraint_state,
        monotonicity_log_penalty,
    )
except ImportError:  # direct execution from frameworks/integrated_delta
    from physical_constraints import (
        compile_directional_constraints,
        initialize_hard_constraint_state,
        monotonicity_log_penalty,
    )


def normalize_observation_data(model_data, observation_data):
    """Scale observations with the simulator's input and output transforms."""
    normalized = observation_data.copy()
    model_domains = [
        column for column in model_data.columns if column.startswith("x_")
    ]
    observation_domains = [
        column for column in observation_data.columns if column.startswith("x_")
    ]
    model_outputs = [
        column for column in model_data.columns if column.startswith("y_")
    ]
    observation_outputs = [
        column for column in observation_data.columns if column.startswith("xi_")
    ]
    if len(model_domains) != len(observation_domains):
        raise ValueError("Model and observation domain dimensions differ")
    if len(model_outputs) != len(observation_outputs):
        raise ValueError("Model and observation response dimensions differ")

    for model_column, observation_column in zip(
        model_domains, observation_domains
    ):
        lower = float(model_data[model_column].min())
        scale = float(model_data[model_column].max() - lower)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(
                f"Model domain {model_column} must have a positive finite range"
            )
        normalized[observation_column] = (
            observation_data[observation_column] - lower
        ) / scale

    for model_column, observation_column in zip(
        model_outputs, observation_outputs
    ):
        center = float(model_data[model_column].mean())
        scale = float(model_data[model_column].std())
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(
                f"Model response {model_column} must have a positive finite standard deviation"
            )
        normalized[observation_column] = (
            observation_data[observation_column] - center
        ) / scale
    return normalized


def build_kappa_hyperpriors(configured_priors, dtheta):
    """Build per-kappa log-normal priors for rho and sigma.

    ``log_mu`` and ``log_sigma`` are the mean and standard deviation of the
    corresponding log hyperparameter. A scalar or omitted configuration uses
    the historical sampler defaults.
    """
    defaults = [
        {
            "rho": {"log_mu": -1.0, "log_sigma": 1.0},
            "sigma": {"log_mu": -1.0, "log_sigma": 1.0},
            "step_size": 0.15,
            "hyperparameter_step_sizes": {"log_rho": 0.1, "log_sigma": 0.1},
        }
        for _ in range(dtheta)
    ]
    if configured_priors is None:
        return defaults
    if isinstance(configured_priors, dict):
        configured_priors = [
            configured_priors.get(f"kappa{index + 1}", {})
            for index in range(dtheta)
        ]
    if len(configured_priors) != dtheta:
        raise ValueError("kappa_hyperpriors must contain one entry per kappa")

    result = []
    for index, configured in enumerate(configured_priors):
        prior = defaults[index].copy()
        for name in ("rho", "sigma"):
            values = configured.get(name, {})
            if not isinstance(values, dict):
                raise ValueError(
                    f"kappa {index + 1} {name} prior must be an object"
                )
            prior[name] = {
                "log_mu": float(values.get("log_mu", prior[name]["log_mu"])),
                "log_sigma": float(
                    values.get("log_sigma", prior[name]["log_sigma"])
                ),
            }
            if prior[name]["log_sigma"] <= 0:
                raise ValueError(f"kappa {index + 1} {name} log_sigma must be positive")
        field_step_size = float(configured.get("step_size", 0.15))
        if field_step_size <= 0:
            raise ValueError(f"kappa {index + 1} step_size must be positive")
        proposal_scales = configured.get("hyperparameter_step_sizes", {})
        rho_step = float(proposal_scales.get("log_rho", 0.1))
        sigma_step = float(proposal_scales.get("log_sigma", 0.1))
        if rho_step <= 0 or sigma_step <= 0:
            raise ValueError(
                f"kappa {index + 1} hyperparameter step sizes must be positive"
            )
        result.append({
            **prior,
            "step_size": field_step_size,
            "hyperparameter_step_sizes": {
                "log_rho": rho_step,
                "log_sigma": sigma_step,
            },
        })
    return result


def get_delta_eta_orthogonalization_settings(calibration_settings):
    settings = calibration_settings.get("orthogonalization_settings", {})
    if not isinstance(settings, dict):
        raise ValueError("orthogonalization_settings must be an object")

    component = settings.get("delta_eta")
    if component is not None:
        if not isinstance(component, dict):
            raise ValueError("orthogonalization_settings.delta_eta must be an object")
        method = component.get("method", "basis_projection")
        method_settings = component.get("settings", {})
        if not isinstance(method_settings, dict):
            raise ValueError(
                "orthogonalization_settings.delta_eta.settings must be an object"
            )
        enabled = bool(
            method_settings.get(
                "enabled",
                method_settings.get("orthogonalize_delta_eta", True),
            )
        )
        theta_epsilon = float(method_settings.get("theta_epsilon", 1e-4))
    else:
        method = settings.get("method", "basis_projection")
        method_settings = settings.get("basis_projection_settings", settings)
        if not isinstance(method_settings, dict):
            raise ValueError("basis_projection_settings must be an object")
        enabled = bool(method_settings.get("orthogonalize_delta_eta", False))
        theta_epsilon = float(method_settings.get("theta_epsilon", 1e-4))

    if not isinstance(method, str):
        raise ValueError("delta_eta method must be a string")
    if method != "basis_projection":
        raise ValueError(
            f"Unsupported delta_eta orthogonalization method: {method!r}"
        )
    if theta_epsilon <= 0:
        raise ValueError("delta_eta theta_epsilon must be positive")

    return {
        "method": method,
        "enabled": enabled,
        "orthogonalize_delta_eta": enabled,
        "theta_epsilon": theta_epsilon,
    }


def get_basis_projection_settings(calibration_settings):
    """Compatibility wrapper for callers using the legacy helper name."""
    normalized = get_delta_eta_orthogonalization_settings(calibration_settings)
    orthogonalization = calibration_settings.get(
        "orthogonalization_settings", {}
    )
    if "delta_eta" not in orthogonalization:
        return orthogonalization.get(
            "basis_projection_settings",
            orthogonalization,
        )
    settings = dict(orthogonalization["delta_eta"].get("settings", {}))
    settings["orthogonalize_delta_eta"] = normalized["enabled"]
    return settings

def get_kappa_orthogonalization_settings(calibration_settings):
    settings = calibration_settings.get("orthogonalization_settings", {})
    if not isinstance(settings, dict):
        raise ValueError("orthogonalization_settings must be an object")
    component = settings.get("kappa")
    if component is not None:
        if not isinstance(component, dict):
            raise ValueError("orthogonalization_settings.kappa must be an object")
        method = component.get("method", "basis_projection")
        method_settings = component.get("settings", {})
        basis_enabled = True
        basis_theta_epsilon = 1e-4
    else:
        basis_settings = settings.get(
            "basis_projection_settings",
            settings,
        )
        if not isinstance(basis_settings, dict):
            raise ValueError("basis_projection_settings must be an object")
        method = settings.get("kappa_method", "basis_projection")
        method_settings = settings.get("kappa_method_settings", {})
        basis_enabled = basis_settings.get("orthogonalize_kappa", True)
        basis_theta_epsilon = basis_settings.get("theta_epsilon", 1e-4)
    if not isinstance(method_settings, dict):
        raise ValueError("kappa method settings must be an object")
    if not isinstance(method, str):
        raise ValueError("kappa method must be a string")

    if method == "basis_projection":
        enabled = bool(
            method_settings.get(
                "enabled",
                basis_enabled,
            )
        )
    elif method == "weighted_sensitivity_projection":
        enabled = bool(method_settings.get("enabled", True))
    else:
        raise ValueError(f"Unsupported kappa orthogonalization method: {method!r}")

    theta_epsilon = float(
        method_settings.get("theta_epsilon", basis_theta_epsilon)
    )
    pinv_rcond = float(method_settings.get("pinv_rcond", 1e-10))
    lambda_value = method_settings.get("lambda")
    if lambda_value is not None:
        lambda_value = float(lambda_value)
        if not np.isfinite(lambda_value) or lambda_value <= 0:
            raise ValueError(
                "weighted sensitivity lambda must be finite and positive"
            )
    projection_strength = float(method_settings.get("projection_strength", 1.0))
    if (
        not np.isfinite(projection_strength)
        or not 0.0 <= projection_strength <= 1.0
    ):
        raise ValueError(
            "kappa projection_strength must be finite and between 0 and 1"
        )
    proposal_step_size = float(method_settings.get("proposal_step_size", 0.15))
    if not 0 < proposal_step_size <= 1:
        raise ValueError(
            "weighted sensitivity proposal_step_size must be in (0, 1]"
        )
    progress_interval = int(
        calibration_settings.get(
            "diagnostic_interval",
            method_settings.get("progress_interval", 50),
        )
    )
    if progress_interval < 1:
        raise ValueError("calibration diagnostic_interval must be positive")
    if theta_epsilon <= 0:
        raise ValueError("kappa theta_epsilon must be positive")
    if pinv_rcond < 0:
        raise ValueError("kappa pinv_rcond must be non-negative")

    return {
        "method": method,
        "enabled": enabled,
        "theta_epsilon": theta_epsilon,
        "pinv_rcond": pinv_rcond,
        "lambda": lambda_value,
        "projection_strength": projection_strength,
        "proposal_step_size": proposal_step_size,
        "progress_interval": progress_interval,
    }


def hyperprior_mean(prior):
    """Return the arithmetic mean of a log-normal hyperprior."""
    return float(np.exp(prior["log_mu"] + 0.5 * prior["log_sigma"] ** 2))


def hyperprior_square_mean(prior):
    """Return E[X²] when X has the configured log-normal hyperprior."""
    return float(np.exp(2.0 * prior["log_mu"] + 2.0 * prior["log_sigma"] ** 2))


def _prior_for_kappa(kappa_hyperpriors, index):
    prior = kappa_hyperpriors[index]
    return (
        {"mu": prior["rho"]["log_mu"], "sigma": prior["rho"]["log_sigma"]},
        {
            "mu": 2.0 * prior["sigma"]["log_mu"],
            "sigma": 2.0 * prior["sigma"]["log_sigma"],
        },
    )


def holdout_sensitivity_metric(
    y_true,
    y_pred,
    holdout_fractions=(0.1, 0.2, 0.3),
    n_repeats=20,
    random_state=0,
    x_domain=None,
    y_pred_std=None,
    parameter_corrections=None,
):
    """Estimate predictive sensitivity to withholding observations.

    Predictions are evaluated on randomly withheld observations for each
    requested fraction.  Application-domain minimum and maximum points are
    protected from holdout selection. ``sensitivity`` is the change in
    normalized RMSE relative to the score on all observations; positive values
    indicate degradation when observations are withheld.
    """
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if y_true.size < 2:
        raise ValueError("At least two observations are required")
    if n_repeats < 1:
        raise ValueError("n_repeats must be positive")

    if x_domain is None:
        x_domain = np.arange(y_true.size, dtype=float)
    x_domain = np.asarray(x_domain, dtype=float)
    if x_domain.ndim == 1:
        x_domain = x_domain[:, None]
    if x_domain.shape[0] != y_true.size:
        raise ValueError("x_domain must have one row per observation")
    if y_pred_std is not None:
        y_pred_std = np.asarray(y_pred_std, dtype=float).ravel()
        if y_pred_std.shape != y_true.shape:
            raise ValueError("y_pred_std must have one value per observation")
    if parameter_corrections is not None:
        parameter_corrections = np.asarray(parameter_corrections, dtype=float)
        if parameter_corrections.shape[0] != y_true.size:
            raise ValueError(
                "parameter_corrections must have one row per observation"
            )

    domain_min = np.min(x_domain, axis=0)
    domain_max = np.max(x_domain, axis=0)
    endpoint_mask = np.any(
        np.isclose(x_domain, domain_min) | np.isclose(x_domain, domain_max),
        axis=1,
    )
    eligible_indices = np.flatnonzero(~endpoint_mask)
    if eligible_indices.size == 0:
        raise ValueError("No interior application-domain points are available")

    fractions = tuple(float(fraction) for fraction in holdout_fractions)
    if any(fraction <= 0 or fraction >= 1 for fraction in fractions):
        raise ValueError("holdout fractions must be between zero and one")

    scale = np.ptp(y_true)
    scale = scale if scale > 0 else 1.0
    full_nrmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)) / scale)
    rng = np.random.default_rng(random_state)
    results = {}
    cases = []

    for fraction in fractions:
        n_holdout = max(1, int(round(fraction * y_true.size)))
        if n_holdout > eligible_indices.size:
            raise ValueError(
                f"Holdout size ({n_holdout}) exceeds available interior points "
                f"({eligible_indices.size})"
            )
        scores = []
        for _ in range(n_repeats):
            holdout = rng.choice(eligible_indices, size=n_holdout, replace=False)
            score = np.sqrt(np.mean((y_true[holdout] - y_pred[holdout]) ** 2))
            scores.append(float(score / scale))
            case = {
                "fraction": fraction,
                "indices": holdout.tolist(),
                "x": x_domain[holdout].tolist(),
                "y_true": y_true[holdout].tolist(),
                "y_pred": y_pred[holdout].tolist(),
            }
            if y_pred_std is not None:
                case["y_pred_std"] = y_pred_std[holdout].tolist()
            if parameter_corrections is not None:
                case["parameter_corrections"] = (
                    parameter_corrections[holdout].tolist()
                )
            cases.append(case)
        mean_score = float(np.mean(scores))
        results[str(fraction)] = {
            "holdout_count": n_holdout,
            "nrmse": mean_score,
            "nrmse_std": float(np.std(scores)),
            "sensitivity": mean_score - full_nrmse,
        }

    return {
        "full_nrmse": full_nrmse,
        "holdout_results": results,
        "n_repeats": int(n_repeats),
        "scale": float(scale),
        "protected_indices": np.flatnonzero(endpoint_mask).tolist(),
        "eligible_indices": eligible_indices.tolist(),
        "cases": cases,
    }


def run_delta_sampler(
    x_obs,
    y_obs,
    theta,
    gp_eta,
    dtheta,
    n_mcmc,
    burn_in,
    mh_scale_delta,
    allow_singular_covariance=False,
    kappa_hyperpriors=None,
    random_seed=None,
    physical_constraints=None,
    domain_labels=None,
    parameter_labels=None,
    observable_labels=None,
    parameter_transforms=None,
    observable_transforms=None,
    orthogonalize_kappa=False,
    theta_epsilon=1e-4,
    weighted_kappa_projection=False,
    pinv_rcond=1e-10,
    sigma2_initial=0.02**2,
    sigma2_prior_a=2.0,
    sigma2_prior_b=0.5,
):
    """Run the discrepancy sampler for one calibration training subset."""
    x_obs = np.asarray(x_obs, dtype=float)
    y_obs = np.asarray(y_obs, dtype=float)
    if y_obs.ndim == 1:
        y_obs = y_obs[:, None]
    if y_obs.ndim != 2 or y_obs.shape[0] != len(x_obs):
        raise ValueError("y_obs must have shape (observations, responses)")
    if orthogonalize_kappa:
        basis = compute_kappa_basis(x_obs, theta, gp_eta, theta_epsilon)
    else:
        basis = np.eye(dtheta)
    if weighted_kappa_projection:
        _, confounding_bases = compute_kappa_confounding_bases(
            x_obs, theta, gp_eta, theta_epsilon, pinv_rcond
        )
    else:
        confounding_bases = None
    delta_z = np.zeros((dtheta, len(x_obs)))
    delta = basis @ delta_z
    has_configured_field_priors = kappa_hyperpriors is not None
    kappa_hyperpriors = build_kappa_hyperpriors(kappa_hyperpriors, dtheta)
    ell_delta = np.array([
        hyperprior_mean(prior["rho"]) for prior in kappa_hyperpriors
    ])
    var_delta = np.array([
        hyperprior_square_mean(prior["sigma"]) for prior in kappa_hyperpriors
    ])
    sigma2 = np.broadcast_to(
        np.asarray(sigma2_initial, dtype=float), (y_obs.shape[1],)
    ).copy()
    delta_chain = np.zeros((n_mcmc, dtheta, len(x_obs)))

    if random_seed is not None:
        np.random.seed(random_seed)
    directional_constraints = compile_directional_constraints(
        physical_constraints,
        domain_labels if domain_labels is not None else [
            f"x_{k}" for k in range(np.asarray(x_obs).shape[1])
        ],
        parameter_labels if parameter_labels is not None else [
            f"theta_{k}" for k in range(dtheta)
        ],
        observable_labels if observable_labels is not None else ["observable"],
        parameter_transforms=parameter_transforms,
        observable_transforms=observable_transforms,
    )
    configured_steps = np.array([prior["step_size"] for prior in kappa_hyperpriors])
    if np.ndim(mh_scale_delta) == 0:
        mh_scale_delta = np.full(dtheta, float(mh_scale_delta))
    else:
        mh_scale_delta = np.asarray(mh_scale_delta, dtype=float)
    mh_scale_delta = configured_steps if has_configured_field_priors else mh_scale_delta
    mh_scales = [
        {
            "log_ell_delta": prior["hyperparameter_step_sizes"]["log_rho"],
            "log_var_delta": prior["hyperparameter_step_sizes"]["log_sigma"],
        }
        for prior in kappa_hyperpriors
    ]
    accept_delta = np.zeros(dtheta)
    target_accept = 0.35

    def project_latent_fields(fields, parameter_override=None):
        if not weighted_kappa_projection:
            return fields
        projected = []
        for parameter in range(dtheta):
            ell = ell_delta[parameter]
            variance = var_delta[parameter]
            if parameter_override and parameter_override[0] == parameter:
                ell, variance = parameter_override[1:]
            covariance = rbf_kernel(
                x_obs, x_obs, ell=ell, var=variance
            ) + 1e-8 * np.eye(len(x_obs))
            projected.append(orthogonalize_kappa_field(
                fields[parameter],
                confounding_bases[parameter],
                covariance,
                pinv_rcond,
            ))
        return np.asarray(projected)

    if directional_constraints["enabled"] and directional_constraints["mode"] == "hard":
        theta_base = np.asarray(theta, dtype=float)
        if theta_base.ndim == 1:
            theta_base = np.broadcast_to(
                theta_base, (len(x_obs), len(theta_base))
            )
        delta_z = initialize_hard_constraint_state(
            delta_z,
            lambda fields: theta_base
            + (basis @ project_latent_fields(fields)).T,
            gp_eta,
            x_obs,
            directional_constraints,
        )
        delta = basis @ project_latent_fields(delta_z)

    for iteration in range(n_mcmc):
        for k in range(dtheta):
            delta_z, accepted = mh_update_delta_k(
                k, delta_z, theta, ell_delta[k], var_delta[k],
                x_obs, y_obs, gp_eta, sigma2, mh_scale_delta[k],
                constraints=directional_constraints,
                basis=basis,
                state_projection=project_latent_fields,
            )
            delta = basis @ project_latent_fields(delta_z)
            accept_delta[k] += accepted

        if iteration < burn_in and (iteration + 1) % 50 == 0:
            recent_accept = accept_delta / (iteration + 1)
            mh_scale_delta *= np.exp(0.05 * (recent_accept - target_accept))

        for k in range(dtheta):
            prior_ell, prior_var = _prior_for_kappa(kappa_hyperpriors, k)

            def projected_likelihood(ell, variance, parameter=k):
                projected_fields = project_latent_fields(
                    delta_z,
                    (parameter, ell, variance),
                )
                physical_fields = basis @ projected_fields
                score = float(log_likelihood_embedded(
                    y_obs,
                    x_obs,
                    theta,
                    physical_fields,
                    gp_eta,
                    sigma2,
                ))
                if directional_constraints.get("enabled"):
                    theta_base = np.asarray(theta, dtype=float)
                    if theta_base.ndim == 1:
                        theta_base = np.broadcast_to(
                            theta_base, (len(x_obs), len(theta_base))
                        )
                    score += monotonicity_log_penalty(
                        gp_eta,
                        x_obs,
                        theta_base + physical_fields.T,
                        directional_constraints,
                    )
                return score

            ell_delta[k], var_delta[k], _ = mh_update_delta_hyperparams(
                delta_z[k], ell_delta[k], var_delta[k], x_obs,
                prior_ell, prior_var, mh_scales[k],
                allow_singular_covariance=allow_singular_covariance,
                target_adjustment=(
                    projected_likelihood if weighted_kappa_projection else None
                ),
            )
        delta = basis @ project_latent_fields(delta_z)
        sigma2 = gibbs_sigma2(
            y_obs,
            x_obs,
            theta,
            delta,
            gp_eta,
            sigma2_prior_a,
            sigma2_prior_b,
            sigma2,
        )
        delta_chain[iteration] = delta

    return delta_chain, ell_delta, var_delta


def kappa_hyperprior_sensitivity(
    x_obs,
    y_obs,
    theta,
    gp_eta,
    dtheta,
    kappa_hyperpriors,
    factors=(0.5, 1.0, 2.0),
    n_repeats=5,
    n_mcmc=1000,
    burn_in=250,
    mh_scale_delta=0.15,
    allow_singular_covariance=False,
    random_state=0,
    physical_constraints=None,
    domain_labels=None,
    parameter_labels=None,
    observable_labels=None,
    parameter_transforms=None,
    observable_transforms=None,
    orthogonalize_kappa=False,
    theta_epsilon=1e-4,
    weighted_kappa_projection=False,
    pinv_rcond=1e-10,
    sigma2_initial=0.02**2,
    sigma2_prior_a=2.0,
    sigma2_prior_b=0.5,
):
    """Quantify posterior sensitivity to each kappa rho/sigma hyperprior.

    One rho or sigma prior median is scaled at a time. Each perturbed run is
    paired with a nominal run using the same random seed, so reported changes
    isolate hyperprior sensitivity rather than sampler randomness.
    """
    x_obs = np.asarray(x_obs, dtype=float)
    y_obs = np.asarray(y_obs, dtype=float).ravel()
    theta = np.asarray(theta, dtype=float)
    priors = build_kappa_hyperpriors(kappa_hyperpriors, dtheta)
    factors = tuple(float(factor) for factor in factors)
    if any(factor <= 0 for factor in factors):
        raise ValueError("Hyperprior sensitivity factors must be positive")

    y_scale = np.ptp(y_obs)
    y_scale = y_scale if y_scale > 0 else 1.0
    scenarios = []
    for kappa_index in range(dtheta):
        for hyperparameter in ("rho", "sigma"):
            for factor in factors:
                for repeat in range(n_repeats):
                    seed = int(random_state + repeat)
                    nominal_chain, _, _ = run_delta_sampler(
                        x_obs, y_obs, theta, gp_eta, dtheta, n_mcmc,
                        burn_in, mh_scale_delta, allow_singular_covariance,
                        kappa_hyperpriors=priors, random_seed=seed,
                        physical_constraints=physical_constraints,
                        domain_labels=domain_labels,
                        parameter_labels=parameter_labels,
                        observable_labels=observable_labels,
                        parameter_transforms=parameter_transforms,
                        observable_transforms=observable_transforms,
                        orthogonalize_kappa=orthogonalize_kappa,
                        theta_epsilon=theta_epsilon,
                        weighted_kappa_projection=weighted_kappa_projection,
                        pinv_rcond=pinv_rcond,
                        sigma2_initial=sigma2_initial,
                        sigma2_prior_a=sigma2_prior_a,
                        sigma2_prior_b=sigma2_prior_b,
                    )
                    perturbed = copy.deepcopy(priors)
                    perturbed[kappa_index][hyperparameter]["log_mu"] += np.log(factor)
                    perturbed_chain, _, _ = run_delta_sampler(
                        x_obs, y_obs, theta, gp_eta, dtheta, n_mcmc,
                        burn_in, mh_scale_delta, allow_singular_covariance,
                        kappa_hyperpriors=perturbed, random_seed=seed,
                        physical_constraints=physical_constraints,
                        domain_labels=domain_labels,
                        parameter_labels=parameter_labels,
                        observable_labels=observable_labels,
                        parameter_transforms=parameter_transforms,
                        observable_transforms=observable_transforms,
                        orthogonalize_kappa=orthogonalize_kappa,
                        theta_epsilon=theta_epsilon,
                        weighted_kappa_projection=weighted_kappa_projection,
                        pinv_rcond=pinv_rcond,
                        sigma2_initial=sigma2_initial,
                        sigma2_prior_a=sigma2_prior_a,
                        sigma2_prior_b=sigma2_prior_b,
                    )
                    start = min(max(burn_in, 0), n_mcmc - 1)
                    nominal_mean = nominal_chain[start:].mean(axis=0)
                    perturbed_mean = perturbed_chain[start:].mean(axis=0)
                    kappa_change = np.sqrt(
                        np.mean((perturbed_mean - nominal_mean) ** 2)
                    )
                    theta_change = np.sqrt(
                        np.mean(
                            (
                                (theta[:, None] + perturbed_mean)
                                - (theta[:, None] + nominal_mean)
                            ) ** 2
                        )
                    )
                    predictive = []
                    for point, correction in zip(x_obs, perturbed_mean.T):
                        mean, _ = eta_predict(point, theta + correction, gp_eta)
                        predictive.append(mean)
                    predictive_nrmse = (
                        np.sqrt(np.mean((y_obs - predictive) ** 2)) / y_scale
                    )
                    scenarios.append({
                        "kappa": kappa_index + 1,
                        "hyperparameter": hyperparameter,
                        "factor": factor,
                        "repeat": repeat + 1,
                        "kappa_posterior_rmse": float(kappa_change),
                        "theta_posterior_rmse": float(theta_change),
                        "predictive_nrmse": float(predictive_nrmse),
                    })
    return {
        "factors": list(factors),
        "n_repeats": int(n_repeats),
        "n_mcmc": int(n_mcmc),
        "burn_in": int(burn_in),
        "scenarios": scenarios,
    }


def holdout_sensitivity_refit(
    x_obs,
    y_obs,
    x_display,
    y_display,
    theta,
    gp_eta,
    dtheta,
    holdout_fractions=(0.1, 0.2, 0.3),
    n_repeats=20,
    n_mcmc=2000,
    burn_in=500,
    mh_scale_delta=0.5,
    allow_singular_covariance=False,
    random_state=0,
    kappa_hyperpriors=None,
    physical_constraints=None,
    domain_labels=None,
    parameter_labels=None,
    observable_labels=None,
    parameter_transforms=None,
    observable_transforms=None,
    orthogonalize_kappa=False,
    theta_epsilon=1e-4,
    weighted_kappa_projection=False,
    pinv_rcond=1e-10,
    sigma2_initial=0.02**2,
    sigma2_prior_a=2.0,
    sigma2_prior_b=0.5,
):
    """Run true refit-based holdout sensitivity analysis.

    Each trial fits only retained observations and evaluates predictions only
    at withheld interior points. The returned cases retain the same structure
    as the plotting diagnostics while recording the refit predictions.
    """
    x_obs = np.asarray(x_obs, dtype=float)
    y_obs = np.asarray(y_obs, dtype=float).ravel()
    x_display = np.asarray(x_display, dtype=float)
    y_display = np.asarray(y_display, dtype=float).ravel()
    if x_display.ndim == 1:
        x_display = x_display[:, None]
    if len(x_obs) != len(y_obs) or len(x_display) != len(y_display):
        raise ValueError("Holdout arrays must have matching lengths")
    if len(x_obs) != len(x_display):
        raise ValueError("x_obs and x_display must describe the same observations")

    endpoint_mask = np.any(
        np.isclose(x_display, np.min(x_display, axis=0))
        | np.isclose(x_display, np.max(x_display, axis=0)),
        axis=1,
    )
    eligible = np.flatnonzero(~endpoint_mask)
    if not len(eligible):
        raise ValueError("No interior application-domain points are available")

    scale = np.ptp(y_display)
    scale = scale if scale > 0 else 1.0
    rng = np.random.default_rng(random_state)
    cases = []
    results = {}

    for fraction in holdout_fractions:
        fraction = float(fraction)
        n_holdout = max(1, int(round(fraction * len(y_obs))))
        if n_holdout > len(eligible):
            raise ValueError("Requested holdout exceeds available interior points")
        scores = []
        for _ in range(n_repeats):
            holdout = rng.choice(eligible, size=n_holdout, replace=False)
            retained = np.setdiff1d(np.arange(len(y_obs)), holdout)
            chain, ell, var = run_delta_sampler(
                x_obs[retained], y_obs[retained], theta, gp_eta, dtheta,
                n_mcmc, burn_in, mh_scale_delta, allow_singular_covariance,
                kappa_hyperpriors=kappa_hyperpriors,
                random_seed=int(random_state + len(cases)),
                physical_constraints=physical_constraints,
                domain_labels=domain_labels,
                parameter_labels=parameter_labels,
                observable_labels=observable_labels,
                parameter_transforms=parameter_transforms,
                observable_transforms=observable_transforms,
                orthogonalize_kappa=orthogonalize_kappa,
                theta_epsilon=theta_epsilon,
                weighted_kappa_projection=weighted_kappa_projection,
                pinv_rcond=pinv_rcond,
                sigma2_initial=sigma2_initial,
                sigma2_prior_a=sigma2_prior_a,
                sigma2_prior_b=sigma2_prior_b,
            )
            start = min(max(burn_in, 0), n_mcmc - 1)
            posterior = chain[start:]
            predictions = []
            corrections = []
            weights_by_parameter = []
            for k in range(dtheta):
                K = rbf_kernel(
                    x_obs[retained], x_obs[retained],
                    ell=ell[k], var=var[k]
                ) + 1e-8 * np.eye(len(retained))
                K_cross = rbf_kernel(
                    x_obs[holdout], x_obs[retained],
                    ell=ell[k], var=var[k]
                )
                weights_by_parameter.append(np.linalg.solve(K, K_cross.T))
            for index, point in enumerate(x_obs[holdout]):
                sample_predictions = []
                sample_corrections = []
                for delta_sample in posterior[::max(1, len(posterior) // 200)]:
                    correction = np.array([
                        delta_sample[k] @ weights_by_parameter[k][:, index]
                        for k in range(dtheta)
                    ])
                    mean, _ = eta_predict(
                        point, theta + correction, gp_eta
                    )
                    sample_predictions.append(mean)
                    sample_corrections.append(correction)
                predictions.append(float(np.mean(sample_predictions)))
                corrections.append(np.mean(sample_corrections, axis=0).tolist())

            predictions = np.asarray(predictions)
            score = np.sqrt(np.mean(
                (y_display[holdout] - predictions) ** 2
            )) / scale
            scores.append(float(score))
            cases.append({
                "fraction": fraction,
                "indices": holdout.tolist(),
                "x": x_display[holdout].tolist(),
                "y_true": y_display[holdout].tolist(),
                "y_pred": predictions.tolist(),
                "parameter_corrections": corrections,
                "refit": True,
            })
        mean_score = float(np.mean(scores))
        results[str(fraction)] = {
            "holdout_count": n_holdout,
            "nrmse": mean_score,
            "nrmse_std": float(np.std(scores)),
            "sensitivity": None,
        }

    return {
        "full_nrmse": None,
        "holdout_results": results,
        "n_repeats": int(n_repeats),
        "scale": float(scale),
        "protected_indices": np.flatnonzero(endpoint_mask).tolist(),
        "eligible_indices": eligible.tolist(),
        "cases": cases,
        "refit": True,
    }

def rbf_kernel(X, Y, ell=1.0, var=1.0):
    X = np.atleast_2d(X)
    Y = np.atleast_2d(Y)
    sqdist = np.sum((X[:, None, :] - Y[None, :, :])**2, axis=2)
    return var * np.exp(-0.5 * sqdist / ell**2)

def log_likelihood(y, x, theta, delta, eta, sigma2):
    """
    y_i ~ N( eta(x_i, theta + delta(x_i)), sigma2 )
    """
    y_pred = np.zeros_like(y)

    for i in range(len(x)):
        theta_star = theta + delta[:, i]
        y_pred[i] = eta(x[i], theta_star)

    resid = y - y_pred
    return -0.5 * (
        np.sum(resid**2) / sigma2
        + len(y) * np.log(2 * np.pi * sigma2)
    )

def log_prior_delta(delta_k, K_delta_inv):
    return -0.5 * delta_k.T @ K_delta_inv @ delta_k

def gp_log_density(delta_k, K):
    """
    Stable log N(0,K) evaluation.
    """
    No = len(delta_k)
    L = np.linalg.cholesky(K)

    alpha = np.linalg.solve(L.T, np.linalg.solve(L, delta_k))

    logdet = 2*np.sum(np.log(np.diag(L)))

    return -0.5 * (delta_k @ alpha + logdet + No*np.log(2*np.pi))


def log_prior_hyperparams(ell, var, prior_ell, prior_var):
    """
    Log-prior for kernel hyperparameters (ell, var).

    prior_ell = {"mu": ..., "sigma": ...} on log(ell)
    prior_var = {"mu": ..., "sigma": ...} on log(var)
    """

    log_ell = np.log(ell)
    log_var = np.log(var)

    lp_ell = norm.logpdf(
        log_ell,
        loc=prior_ell["mu"],
        scale=prior_ell["sigma"]
    )

    lp_var = norm.logpdf(
        log_var,
        loc=prior_var["mu"],
        scale=prior_var["sigma"]
    )

    return lp_ell + lp_var

def mh_update_delta_hyperparams(
    delta_k, ell, var, x_md,
    prior_ell, prior_var,
    mh_scales, allow_singular_covariance=False,
    target_adjustment=None,
):
    log_ell_prop = np.log(ell) + mh_scales["log_ell_delta"] * np.random.randn()
    log_var_prop = np.log(var) + mh_scales["log_var_delta"] * np.random.randn()

    ell_prop = np.exp(log_ell_prop)
    var_prop = np.exp(log_var_prop)

    K_curr = rbf_kernel(x_md, x_md, ell=ell, var=var)+ 1e-8*np.eye(len(x_md))
    K_prop = rbf_kernel(x_md, x_md, ell=ell_prop, var=var_prop) + 1e-8*np.eye(len(x_md))

    logp_curr = (
        multivariate_normal.logpdf(delta_k, mean=np.zeros(len(delta_k)), cov=K_curr, allow_singular=allow_singular_covariance)
        + log_prior_hyperparams(ell, var, prior_ell, prior_var)
    )

    logp_prop = (
        multivariate_normal.logpdf(delta_k, mean=np.zeros(len(delta_k)), cov=K_prop, allow_singular=allow_singular_covariance)
        + log_prior_hyperparams(ell_prop, var_prop, prior_ell, prior_var)
    )
    if target_adjustment is not None:
        logp_curr += target_adjustment(ell, var)
        logp_prop += target_adjustment(ell_prop, var_prop)

    if np.log(np.random.rand()) < (logp_prop - logp_curr):
        return ell_prop, var_prop, True
    else:
        return ell, var, False
    
def _log_sigma2_conditional(log_sigma2, residuals, emulator_variances, a, b):
    """Log conditional density in log-variance coordinates, up to a constant."""
    if not np.isfinite(log_sigma2) or log_sigma2 > np.log(np.finfo(float).max):
        return -np.inf
    if log_sigma2 < -700:
        return -np.inf
    with np.errstate(divide="ignore"):
        log_emulator_variances = np.log(emulator_variances)
    log_variances = np.logaddexp(log_sigma2, log_emulator_variances)
    prior_rate = b * np.exp(-log_sigma2)
    return float(
        -a * log_sigma2
        - prior_rate
        - 0.5 * np.sum(
            log_variances
            + residuals**2 * np.exp(-log_variances)
        )
    )


def gibbs_sigma2(
    y_obs,
    x_obs,
    theta,
    delta,
    gp_eta,
    a,
    b,
    current_sigma2=0.02**2,
    slice_width=1.0,
    max_steps_out=100,
    emulator_x_obs=None,
    observation_case_index=None,
):
    """Draw sigma2 from its exact heteroskedastic likelihood conditional."""
    y_obs = np.asarray(y_obs, dtype=float)
    scalar_output = y_obs.ndim == 1
    if scalar_output:
        y_obs = y_obs[:, None]
    if y_obs.ndim != 2:
        raise ValueError("y_obs must be one- or two-dimensional")
    x_obs = np.asarray(x_obs, dtype=float)
    delta = np.asarray(delta, dtype=float)
    theta = np.asarray(theta, dtype=float)
    current_sigma2 = np.broadcast_to(
        np.asarray(current_sigma2, dtype=float), (y_obs.shape[1],)
    ).copy()
    a = np.broadcast_to(np.asarray(a, dtype=float), (y_obs.shape[1],)).copy()
    b = np.broadcast_to(np.asarray(b, dtype=float), (y_obs.shape[1],)).copy()
    if observation_case_index is None:
        observation_case_index = np.arange(len(y_obs))
    observation_case_index = np.asarray(observation_case_index, dtype=int)
    if emulator_x_obs is None:
        emulator_x_obs = x_obs[observation_case_index]
    emulator_x_obs = np.asarray(emulator_x_obs, dtype=float)
    if (
        observation_case_index.shape != (len(y_obs),)
        or emulator_x_obs.shape[0] != len(y_obs)
        or np.any(observation_case_index < 0)
        or np.any(observation_case_index >= len(x_obs))
        or delta.shape[1] != len(x_obs)
    ):
        raise ValueError("Curve samples must map to valid kappa domain locations")
    if np.any(~np.isfinite(current_sigma2)) or np.any(current_sigma2 <= 0):
        raise ValueError("current_sigma2 must be finite and positive")
    if np.any(~np.isfinite(a)) or np.any(a <= 0) or np.any(~np.isfinite(b)) or np.any(b <= 0):
        raise ValueError("Inverse-gamma shape and scale must be positive")
    if slice_width <= 0 or max_steps_out < 1:
        raise ValueError("Slice width and stepping-out limit must be positive")

    theta_star = theta + delta[:, observation_case_index].T
    emulator_means, emulator_stds = gp_eta.predict(
        np.column_stack((emulator_x_obs, theta_star)), return_std=True
    )
    if np.ndim(emulator_means) == 1:
        emulator_means = np.asarray(emulator_means)[:, None]
        emulator_stds = np.asarray(emulator_stds)[:, None]
    residuals = y_obs - emulator_means
    emulator_variances = np.asarray(emulator_stds) ** 2
    if (
        not np.all(np.isfinite(residuals))
        or not np.all(np.isfinite(emulator_variances))
        or np.any(emulator_variances < 0)
    ):
        raise ValueError("Emulator means and variances must be finite and valid")

    def sample_one(channel):
        def log_density(value):
            return _log_sigma2_conditional(
                value, residuals[:, channel],
                emulator_variances[:, channel], a[channel], b[channel]
            )

        current_log_sigma2 = np.log(current_sigma2[channel])
        slice_level = log_density(current_log_sigma2) + np.log(np.random.random())
        left = current_log_sigma2 - slice_width * np.random.random()
        right = left + slice_width
        left_steps = np.random.randint(max_steps_out)
        right_steps = max_steps_out - 1 - left_steps
        while left_steps > 0 and log_density(left) > slice_level:
            left -= slice_width
            left_steps -= 1
        while right_steps > 0 and log_density(right) > slice_level:
            right += slice_width
            right_steps -= 1
        for _ in range(10000):
            proposal = np.random.uniform(left, right)
            if log_density(proposal) >= slice_level:
                return float(np.exp(proposal))
            if proposal < current_log_sigma2:
                left = proposal
            else:
                right = proposal
        raise RuntimeError("sigma2 slice sampler failed to find a valid draw")
    draws = np.asarray([sample_one(channel) for channel in range(y_obs.shape[1])])
    return float(draws[0]) if scalar_output else draws


def posterior_predictive_moments(
    x_obs,
    theta,
    delta_chain,
    sigma2_chain,
    gp_eta,
    burn_in,
    n_samples,
    rng=None,
):
    """Compute post-burn-in predictive moments including emulator and noise variance."""
    x_obs = np.asarray(x_obs, dtype=float)
    theta = np.asarray(theta, dtype=float)
    delta_chain = np.asarray(delta_chain, dtype=float)
    sigma2_chain = np.asarray(sigma2_chain, dtype=float)
    burn_in = int(burn_in)
    n_samples = int(n_samples)
    if delta_chain.ndim != 3:
        raise ValueError("delta_chain must have shape (iterations, parameters, observations)")
    if sigma2_chain.ndim == 1:
        sigma2_chain = sigma2_chain[:, None]
    if sigma2_chain.shape[0] != delta_chain.shape[0]:
        raise ValueError("sigma2_chain must have one row per MCMC iteration")
    if theta.ndim != 1 or theta.size != delta_chain.shape[1]:
        raise ValueError("theta must match the parameter dimension of delta_chain")
    if x_obs.ndim != 2:
        raise ValueError("x_obs must have shape (observations, dimensions)")
    if x_obs.shape[0] != delta_chain.shape[2]:
        raise ValueError("x_obs and delta_chain observation counts must match")
    if not 0 <= burn_in < len(delta_chain):
        raise ValueError("burn_in must leave at least one posterior iteration")
    if n_samples < 1:
        raise ValueError("n_samples must be positive")
    posterior_indices = np.arange(burn_in, len(delta_chain))
    if rng is None:
        rng = np.random
    sample_indices = rng.choice(
        posterior_indices,
        size=n_samples,
        replace=n_samples > len(posterior_indices),
    )

    first_mean, _ = eta_predict(x_obs[0], theta + delta_chain[burn_in, :, 0], gp_eta)
    n_responses = np.asarray(first_mean).size
    conditional_means = np.empty((n_samples, len(x_obs), n_responses), dtype=float)
    conditional_variances = np.empty_like(conditional_means)
    for sample_index, iteration in enumerate(sample_indices):
        if np.any(~np.isfinite(sigma2_chain[iteration])) or np.any(sigma2_chain[iteration] <= 0):
            raise ValueError("Posterior sigma2 draws must be finite and positive")
        for observation_index, domain in enumerate(x_obs):
            mean, emulator_variance = eta_predict(
                domain,
                theta + delta_chain[iteration, :, observation_index],
                gp_eta,
            )
            conditional_means[sample_index, observation_index] = np.asarray(mean).reshape(-1)
            conditional_variances[sample_index, observation_index] = (
                np.asarray(emulator_variance).reshape(-1) + sigma2_chain[iteration]
            )

    predictive_mean = conditional_means.mean(axis=0)
    predictive_variance = np.mean(
        conditional_variances + conditional_means**2,
        axis=0,
    ) - predictive_mean**2
    predictive_variance = np.maximum(predictive_variance, 0.0)
    return predictive_mean, np.sqrt(predictive_variance), sample_indices

def eta_predict(x, theta_star, gp_eta):

    x = np.atleast_1d(np.asarray(x))
    theta_star = np.atleast_1d(np.asarray(theta_star))

    z = np.hstack([x, theta_star]).reshape(1, -1)

    m, s2 = gp_eta.predict(z, return_std=True)

    mean = np.asarray(m)[0]
    variance = np.asarray(s2)[0] ** 2
    if np.ndim(mean) == 0:
        return float(mean), float(variance)
    return mean, np.broadcast_to(variance, np.shape(mean)).copy()


def compute_kappa_basis(x_obs, theta, gp_eta, eps=1e-4):
    """Return the right-singular-vector basis of emulator theta sensitivities."""
    x_obs = np.asarray(x_obs, dtype=float)
    theta = np.asarray(theta, dtype=float)
    if eps <= 0:
        raise ValueError("theta_epsilon must be positive")

    dtheta = theta.shape[-1]
    jacobian_rows = []
    for index, x in enumerate(x_obs):
        theta_at_x = theta if theta.ndim == 1 else theta[index]
        base, _ = eta_predict(x, theta_at_x, gp_eta)
        base = np.asarray(base, dtype=float).reshape(-1)
        local_jacobian = np.zeros((base.size, dtheta), dtype=float)
        for parameter in range(dtheta):
            perturbed = theta_at_x.copy()
            perturbed[parameter] += eps
            value, _ = eta_predict(x, perturbed, gp_eta)
            value = np.asarray(value, dtype=float).reshape(-1)
            local_jacobian[:, parameter] = (value - base) / eps
        jacobian_rows.append(local_jacobian)

    jacobian = np.vstack(jacobian_rows)
    _, _, right_vectors = np.linalg.svd(jacobian, full_matrices=True)
    return right_vectors.T


def compute_kappa_confounding_bases(x_obs, theta, gp_eta, eps=1e-4, rcond=1e-10):
    """Build fixed per-parameter overlap bases from emulator sensitivities."""
    x_obs = np.asarray(x_obs, dtype=float)
    theta = np.asarray(theta, dtype=float)
    if eps <= 0:
        raise ValueError("theta_epsilon must be positive")

    dtheta = theta.shape[-1]
    sensitivity = np.zeros((len(x_obs), dtheta), dtype=float)
    for index, x in enumerate(x_obs):
        theta_at_x = theta if theta.ndim == 1 else theta[index]
        base, _ = eta_predict(x, theta_at_x, gp_eta)
        base = np.asarray(base, dtype=float).reshape(-1)
        for parameter in range(dtheta):
            perturbed = theta_at_x.copy()
            perturbed[parameter] += eps
            value, _ = eta_predict(x, perturbed, gp_eta)
            value = np.asarray(value, dtype=float).reshape(-1)
            sensitivity[index, parameter] = np.mean((value - base) / eps)

    pinv_sensitivity_transpose = np.linalg.pinv(
        sensitivity, rcond=rcond
    ).T
    bases = []
    for parameter in range(dtheta):
        basis = np.diag(sensitivity[:, parameter]) @ pinv_sensitivity_transpose
        bases.append(np.delete(basis, parameter, axis=1))
    return sensitivity, bases


def orthogonalize_kappa_field(
    kappa, basis, covariance, rcond=1e-10, projection_strength=1.0
):
    kappa = np.asarray(kappa, dtype=float)
    basis = np.asarray(basis, dtype=float)
    covariance = np.asarray(covariance, dtype=float)
    projection_strength = float(projection_strength)
    if (
        not np.isfinite(projection_strength)
        or not 0.0 <= projection_strength <= 1.0
    ):
        raise ValueError(
            "projection_strength must be finite and between 0 and 1"
        )
    if basis.shape[0] != kappa.size:
        raise ValueError("confounding basis must have one row per kappa value")
    if covariance.shape != (kappa.size, kappa.size):
        raise ValueError("kappa covariance must be square and match kappa")
    if basis.shape[1] == 0 or projection_strength == 0.0:
        return kappa.copy()
    weighted_basis = covariance @ basis
    projected_component = weighted_basis @ np.linalg.pinv(
        basis.T @ weighted_basis, rcond=rcond
    ) @ (basis.T @ kappa)
    return kappa - projection_strength * projected_component


def log_likelihood_embedded(
    y_obs,
    x_obs,
    theta,
    delta,
    gp_eta,
    sigma2,
    emulator_x_obs=None,
    observation_case_index=None,
):
    """
    y_i ~ N( m_i , sigma2 + s_i^2 )
    where emulator provides (m_i, s_i^2)
    """
    y_obs = np.asarray(y_obs, dtype=float)
    scalar_output = y_obs.ndim == 1
    if scalar_output:
        y_obs = y_obs[:, None]
    x_obs = np.asarray(x_obs, dtype=float)
    delta = np.asarray(delta, dtype=float)
    if observation_case_index is None:
        observation_case_index = np.arange(len(y_obs))
    observation_case_index = np.asarray(observation_case_index, dtype=int)
    if emulator_x_obs is None:
        emulator_x_obs = x_obs[observation_case_index]
    emulator_x_obs = np.asarray(emulator_x_obs, dtype=float)
    if (
        observation_case_index.shape != (len(y_obs),)
        or emulator_x_obs.shape[0] != len(y_obs)
        or np.any(observation_case_index < 0)
        or np.any(observation_case_index >= len(x_obs))
        or delta.shape[1] != len(x_obs)
    ):
        raise ValueError("Curve samples must map to valid kappa domain locations")
    sigma2 = np.broadcast_to(np.asarray(sigma2, dtype=float), (y_obs.shape[1],))
    theta_star = np.asarray(theta, dtype=float) + delta[:, observation_case_index].T
    means, stds = gp_eta.predict(
        np.column_stack((emulator_x_obs, theta_star)), return_std=True
    )
    if np.ndim(means) == 1:
        means = np.asarray(means)[:, None]
        stds = np.asarray(stds)[:, None]
    total_var = sigma2[None, :] + np.asarray(stds) ** 2
    residuals = y_obs - means
    return float(np.sum(-0.5 * (
        np.log(2 * np.pi * total_var) + residuals**2 / total_var
    )))

def mh_update_delta_k(
    k, delta, theta,
    ell_k, var_k,
    x_obs, y_obs,
    gp_eta,
    sigma2,
    mh_scale,
    constraints=None,
    basis=None,
    state_projection=None,
    emulator_x_obs=None,
    observation_case_index=None,
):
    No = len(x_obs)
    if basis is None:
        basis = np.eye(delta.shape[0])

    # --- GP prior covariance ---
    K = rbf_kernel(x_obs, x_obs, ell=ell_k, var=var_k) + 1e-8*np.eye(No)
    L = np.linalg.cholesky(K)

    # --- proposal ---
    proposal = delta[k] + mh_scale * (L @ np.random.randn(No))

    delta_prop = delta.copy()
    delta_prop[k] = proposal

    def log_posterior(candidate):
        projected_candidate = (
            state_projection(candidate)
            if state_projection is not None
            else candidate
        )
        physical_candidate = basis @ projected_candidate
        value = float(np.sum(log_likelihood_embedded(
            y_obs, x_obs, theta, physical_candidate, gp_eta, sigma2,
            emulator_x_obs=emulator_x_obs,
            observation_case_index=observation_case_index,
        )))
        value += gp_log_density(candidate[k], K)
        if constraints and constraints.get("enabled"):
            theta_base = np.asarray(theta, dtype=float)
            if theta_base.ndim == 1:
                theta_base = np.broadcast_to(
                    theta_base, (len(x_obs), len(theta_base))
                )
            theta_star = theta_base + physical_candidate.T
            value += monotonicity_log_penalty(
                gp_eta, x_obs, theta_star, constraints
            )
        return value

    logpost_curr = log_posterior(delta)
    logpost_prop = log_posterior(delta_prop)

    # print("mean proposal jump:", np.linalg.norm(delta_prop - delta))

    if not np.isfinite(logpost_curr):
        accepted = np.isfinite(logpost_prop)
    elif not np.isfinite(logpost_prop):
        accepted = False
    else:
        accepted = np.log(np.random.rand()) < logpost_prop - logpost_curr
    if accepted:
        delta[k] = proposal
        return delta, True
    else:
        return delta, False


def mh_update_delta_joint(
    delta,
    theta,
    ell_delta,
    var_delta,
    x_obs,
    y_obs,
    gp_eta,
    sigma2,
    mh_scale,
    constraints,
):
    """Jointly update discrepancy fields under monotonicity constraints."""
    delta = np.asarray(delta, dtype=float)
    covariances = [
        rbf_kernel(x_obs, x_obs, ell=ell_delta[k], var=var_delta[k])
        + 1e-8 * np.eye(len(x_obs))
        for k in range(len(delta))
    ]

    def propose():
        return np.vstack([
            delta[k] + mh_scale * (
                np.linalg.cholesky(covariances[k])
                @ np.random.randn(len(x_obs))
            )
            for k in range(len(delta))
        ])

    proposal = propose()

    def log_posterior(candidate):
        value = float(np.sum(log_likelihood_embedded(
            y_obs, x_obs, theta, candidate, gp_eta, sigma2
        )))
        value += sum(
            gp_log_density(candidate[k], covariances[k])
            for k in range(len(candidate))
        )
        theta_base = np.asarray(theta, dtype=float)
        if theta_base.ndim == 1:
            theta_base = np.broadcast_to(
                theta_base, (len(x_obs), len(theta_base))
            )
        theta_star = theta_base + candidate.T
        value += monotonicity_log_penalty(
            gp_eta, x_obs, theta_star, constraints
        )
        return value

    current_logpost = log_posterior(delta)
    proposed_logpost = log_posterior(proposal)
    if not np.isfinite(current_logpost):
        accepted = np.isfinite(proposed_logpost)
    elif not np.isfinite(proposed_logpost):
        accepted = False
    else:
        accepted = np.log(np.random.rand()) < proposed_logpost - current_logpost
    if accepted:
        return proposal, True
    return delta, False

def export_emulator_json(gp, filename,path="results/"):
    """
    Export sklearn GaussianProcessRegressor to JSON.
    """

    if isinstance(gp, pd.DataFrame):
        gp.to_json(f"{path}{filename}", orient="table", indent=4)
        print(f"Emulator exported to {filename}")
        return

    export_dict = {
        "kernel": str(gp.kernel_),
        "kernel_params": gp.kernel_.get_params(),
        "alpha": float(gp.alpha),
        "normalize_y": bool(gp.normalize_y),
        "X_train_shape": gp.X_train_.shape,
        "y_train_shape": gp.y_train_.shape,
    }

    # Convert numpy arrays to lists for JSON
    export_dict["X_train"] = gp.X_train_.tolist()
    export_dict["y_train"] = gp.y_train_.tolist()

    with open(f"{path}{filename}", "w") as f:
        json.dump(export_dict, f, indent=4)

    print(f"Emulator exported to {filename}")

def export_emulator_csv(gp, filename_prefix, path="results/"):
    """
    Export training data to CSV files.
    """

    if isinstance(gp, pd.DataFrame):
        gp.to_csv(f"{path}{filename_prefix}", index=False)
    else:
        df_X = pd.DataFrame(gp.X_train_)
        df_y = pd.DataFrame(gp.y_train_, columns=["y"])

        df_X.to_csv(f"{path}{filename_prefix}_X_train.csv", index=False)
        df_y.to_csv(f"{path}{filename_prefix}_y_train.csv", index=False)

    print("Training data exported to CSV.")

def _custom_domain_matrix(values, domain_labels=None):
    domain = np.asarray(values, dtype=float)
    if domain.ndim == 1:
        domain = domain[:, None]
    if domain.ndim != 2 or domain.shape[1] == 0:
        raise ValueError("Application-domain values must be one- or two-dimensional")
    labels = list(domain_labels or [])
    if labels and len(labels) != domain.shape[1]:
        raise ValueError("domain_labels must match the application-domain columns")
    if not labels:
        labels = [str(index) for index in range(domain.shape[1])]
    return domain, labels


def _custom_domain_column(domain, labels, specification, key="coordinate"):
    coordinate = specification.get(key)
    if coordinate is None:
        index = 0
    elif isinstance(coordinate, str):
        if coordinate not in labels:
            raise ValueError(
                f"Unknown application-domain coordinate: {coordinate!r}"
            )
        index = labels.index(coordinate)
    else:
        index = int(coordinate)
    if not 0 <= index < domain.shape[1]:
        raise ValueError(f"{key} must select an available application coordinate")
    return domain[:, index]


def build_known_theta_field(
    known_theta_form,
    form_config,
    x_phys,
    theta_idx
):
    """Return a known theta field in physical units."""
    domain, domain_labels = _custom_domain_matrix(
        x_phys, form_config.get("domain_labels")
    )
    x = domain[:, 0]

    if known_theta_form == "constant":

        values = form_config.get("values", [])

        if theta_idx < len(values):
            return np.ones_like(x) * values[theta_idx]

    elif known_theta_form == "trig_funct":

        funcs = form_config.get("functions", [])
        offsets = form_config.get("offsets", [])

        if theta_idx < len(funcs):

            f = funcs[theta_idx]
            offset = (
                float(offsets[theta_idx])
                if theta_idx < len(offsets)
                else 0.0
            )

            if f == "sin":
                return np.sin(x) + offset

            elif f == "cos":
                return np.cos(x) + offset
            
    elif known_theta_form == "custom":

        fields = form_config.get("fields")
        if fields is not None:
            if theta_idx >= len(fields):
                raise ValueError(
                    f"No custom field configured for theta index {theta_idx}"
                )
            field = fields[theta_idx]
            if not isinstance(field, dict):
                raise ValueError("Each custom field specification must be an object")

            values = np.full_like(x, float(field.get("offset", 0.0)))
            for term in field.get("terms", []):
                coefficient = float(term.get("coefficient", 1.0))
                function = term.get("function")
                term_x = _custom_domain_column(
                    domain, domain_labels, term
                )
                if function == "sin":
                    values += coefficient * np.sin(
                        float(term.get("frequency", 1.0)) * term_x
                        + float(term.get("phase", 0.0))
                    )
                elif function == "cos":
                    values += coefficient * np.cos(
                        float(term.get("frequency", 1.0)) * term_x
                        + float(term.get("phase", 0.0))
                    )
                elif function == "jacobian_ratio":
                    jacobians = form_config.get("jacobians", [])
                    numerator = int(term.get("numerator", 0))
                    denominator = int(term.get("denominator", 0))
                    if not (1 <= numerator <= len(jacobians)):
                        raise ValueError(
                            "Jacobian ratio numerator must be a valid 1-based index"
                        )
                    if not (1 <= denominator <= len(jacobians)):
                        raise ValueError(
                            "Jacobian ratio denominator must be a valid 1-based index"
                        )
                    numerator_values = _evaluate_custom_jacobian(
                        jacobians[numerator - 1], domain, domain_labels
                    )
                    denominator_values = _evaluate_custom_jacobian(
                        jacobians[denominator - 1], domain, domain_labels
                    )
                    if np.any(np.isclose(denominator_values, 0.0)):
                        raise ValueError(
                            "Custom Jacobian ratio denominator is zero on the evaluation domain"
                        )
                    values += coefficient * numerator_values / denominator_values
                else:
                    raise ValueError(
                        f"Unknown custom field term function: {function!r}"
                    )
            baseline = form_config.get("baseline", [])
            if theta_idx >= len(baseline):
                raise ValueError(
                    f"No baseline configured for custom theta index {theta_idx}"
                )
            return values + float(baseline[theta_idx])

        funcs = form_config.get("functions", [])

        if theta_idx < len(funcs):

            f = funcs[theta_idx]

            if f=="cust_1":
                return 0.15 * np.sin(2.0 * np.pi * x / 10.0) + 1
            
            if f=="cust_2":
                return 0.10 * np.cos(np.pi * x / 10.0) + 1

    return np.zeros_like(x)


def _evaluate_custom_jacobian(specification, domain, domain_labels=None):
    if not isinstance(specification, dict):
        raise ValueError("Each custom Jacobian specification must be an object")
    domain, domain_labels = _custom_domain_matrix(domain, domain_labels)
    x = _custom_domain_column(domain, domain_labels, specification)
    function = specification.get("function")
    if function == "exp":
        values = float(specification.get("offset", 0.0)) + float(
            specification.get("scale", 1.0)
        ) * np.exp(
            float(specification.get("rate", 1.0)) * x
        )
    elif function in {"sin", "cos"}:
        angle = (
            float(specification.get("frequency", 1.0)) * x
            + float(specification.get("phase", 0.0))
        )
        values = (
            np.sin(angle)
            if function == "sin"
            else np.cos(angle)
        )
        values = float(specification.get("offset", 0.0)) + float(
            specification.get("scale", 1.0)
        ) * values
    else:
        raise ValueError(f"Unknown custom Jacobian function: {function!r}")
    multiplier_coordinate = specification.get("multiplier_coordinate")
    if multiplier_coordinate is not None:
        values = values * _custom_domain_column(
            domain,
            domain_labels,
            {"coordinate": multiplier_coordinate},
        )
    return values
