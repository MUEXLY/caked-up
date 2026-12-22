"""Bayesian calibration for the reduced thermal PTW stress–strain model."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.special import erf
from scipy.stats import gaussian_kde, invgamma

try:
    from .curve_mode import _read_curve_cases
    from .functs import orthogonalize_kappa_field, rbf_kernel
except ImportError:
    from curve_mode import _read_curve_cases
    from functs import orthogonalize_kappa_field, rbf_kernel


GLOBAL_NAMES = ("p", "s0", "s_inf", "k", "gamma", "y0")


def ptw_reduced_stress(strain, strain_rate, temperature_c, r, parameters, fixed):
    """Evaluate the reduced thermal-regime PTW flow-stress equation in MPa.

    ``r`` replaces the usual PTW initial-hardening-rate symbol ``theta`` and
    may vary over application-domain locations. All stresses in the PTW
    equations are normalized by ``2 G(T)`` before conversion back to MPa.
    """
    strain = np.asarray(strain, dtype=float)
    strain_rate = np.asarray(strain_rate, dtype=float)
    temperature_c = np.asarray(temperature_c, dtype=float)
    r = np.asarray(r, dtype=float)
    p, s0, s_inf, k, gamma, y0 = [float(parameters[name]) for name in GLOBAL_NAMES]
    y_inf = float(fixed["y_inf"])
    melting_temperature = float(fixed["melting_temperature_k"])
    shear_modulus_0 = float(fixed["shear_modulus_0_mpa"])
    shear_modulus_slope = float(fixed["shear_modulus_temperature_slope"])
    reference_rate = float(fixed["reference_rate_per_s"])

    temperature_k = temperature_c + 273.15
    temperature_hat = temperature_k / melting_temperature
    shear_modulus = shear_modulus_0 * (1.0 - shear_modulus_slope * temperature_hat)
    if np.any(shear_modulus <= 0):
        raise ValueError("Fixed PTW constants produce a non-positive shear modulus")
    rate_scale = gamma * reference_rate
    thermal_argument = k * temperature_hat * np.log(rate_scale / strain_rate)
    activation = erf(thermal_argument)
    saturation = s0 - (s0 - s_inf) * activation
    yield_stress = y0 - (y0 - y_inf) * activation
    denominator = s0 - yield_stress
    if np.any(denominator <= 0):
        raise ValueError("PTW constraints require s0 to exceed the thermal yield stress")
    ratio = (saturation - yield_stress) / denominator

    if abs(p) < 1e-6:
        normalized_stress = saturation - (saturation - yield_stress) * np.exp(
            -r * strain / np.maximum(saturation - yield_stress, 1e-14)
        )
    else:
        expm1_pr = np.expm1(p * ratio)
        expm1_pr = np.where(np.abs(expm1_pr) < 1e-14, np.sign(expm1_pr) * 1e-14 + 1e-14, expm1_pr)
        attenuation = -np.expm1(-p * ratio)
        hardening_exponent = -p * r * strain / (denominator * expm1_pr)
        log_argument = np.log1p(-attenuation * np.exp(hardening_exponent))
        normalized_stress = saturation + (denominator / p) * log_argument
    return 2.0 * shear_modulus * normalized_stress


def _parameter_dict(values):
    return dict(zip(GLOBAL_NAMES, np.asarray(values, dtype=float)))


def _parameter_valid(values, bounds, y_inf):
    values = np.asarray(values, dtype=float)
    if values.shape != (len(GLOBAL_NAMES),) or np.any(~np.isfinite(values)):
        return False
    if np.any(values < bounds[:, 0]) or np.any(values > bounds[:, 1]):
        return False
    p, s0, s_inf, k, gamma, y0 = values
    return bool(p > 0 and k > 0 and gamma > 0 and s0 > y0 > y_inf and s0 > s_inf > y_inf)


def _log_likelihood(observed, predicted, sigma2):
    residual = observed - predicted
    variance = float(sigma2)
    return float(-0.5 * np.sum(np.log(2.0 * np.pi * variance) + residual**2 / variance))


def _stress_for_cases(cases, domain_index, r_values, parameters, fixed):
    outputs = []
    for case_index, case in enumerate(cases):
        outputs.append(ptw_reduced_stress(
            case["strain"],
            case["domain"][0],
            case["domain"][1],
            r_values[domain_index[case_index]],
            parameters,
            fixed,
        ))
    return np.concatenate(outputs)


def _parameter_sensitivities(cases, domain_index, q_reference, r_reference, fixed, steps):
    n_domains = len(np.unique(domain_index))
    global_jacobian = np.zeros((sum(len(case["strain"]) for case in cases), len(GLOBAL_NAMES)))
    r_jacobian = np.zeros(global_jacobian.shape[0])
    row = 0
    for curve_index, case in enumerate(cases):
        count = len(case["strain"])
        for parameter_index, name in enumerate(GLOBAL_NAMES):
            step = steps[parameter_index]
            plus = dict(q_reference)
            minus = dict(q_reference)
            plus[name] += step
            minus[name] -= step
            y_plus = _stress_for_cases([case], [0], np.asarray([r_reference[domain_index[curve_index]]]), plus, fixed)
            y_minus = _stress_for_cases([case], [0], np.asarray([r_reference[domain_index[curve_index]]]), minus, fixed)
            global_jacobian[row:row + count, parameter_index] = (y_plus - y_minus) / (2.0 * step)
        step_r = max(1e-6, 1e-4 * float(r_reference[domain_index[curve_index]]))
        y_plus = _stress_for_cases([case], [0], np.asarray([r_reference[domain_index[curve_index]] + step_r]), q_reference, fixed)
        y_minus = _stress_for_cases([case], [0], np.asarray([r_reference[domain_index[curve_index]] - step_r]), q_reference, fixed)
        r_jacobian[row:row + count] = (y_plus - y_minus) / (2.0 * step_r)
        row += count

    # For each domain, find functional-r changes that best reproduce each
    # global-parameter sensitivity in the likelihood's observation metric.
    domain_information = np.zeros(n_domains)
    cross_information = np.zeros((n_domains, len(GLOBAL_NAMES)))
    row = 0
    for curve_index, case in enumerate(cases):
        count = len(case["strain"])
        index = domain_index[curve_index]
        local_r = r_jacobian[row:row + count]
        domain_information[index] += float(local_r @ local_r)
        cross_information[index] += local_r @ global_jacobian[row:row + count]
        row += count
    basis = np.zeros_like(cross_information)
    nonzero = domain_information > np.finfo(float).eps
    basis[nonzero] = (
        cross_information[nonzero]
        / domain_information[nonzero, None]
        / r_reference[nonzero, None]
    )
    if np.linalg.matrix_rank(basis) == 0:
        raise ValueError("Could not form a weighted orthogonality basis from PTW sensitivities")
    return basis


def _plot_curve_predictions(cases, mean, sd, output_path):
    n_cases = len(cases)
    columns = min(4, max(1, int(np.ceil(np.sqrt(n_cases)))))
    rows = int(np.ceil(n_cases / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(4.5 * columns, 3.6 * rows), squeeze=False, sharey=True)
    cursor = 0
    for i, case in enumerate(cases):
        axis = axes.flat[i]
        count = len(case["strain"])
        axis.scatter(case["strain"], case["response"], color="black", s=12, label="Observation")
        axis.plot(case["strain"], mean[cursor:cursor + count], color="tab:blue", lw=1.6, label="Posterior mean")
        axis.fill_between(case["strain"], mean[cursor:cursor + count] - 2 * sd[cursor:cursor + count], mean[cursor:cursor + count] + 2 * sd[cursor:cursor + count], color="tab:blue", alpha=0.2)
        axis.set_title(f"Rate={case['domain'][0]:.3g} s⁻¹, T={case['domain'][1]:.0f} °C")
        axis.grid(alpha=0.25)
        cursor += count
    for axis in axes[-1, :]:
        axis.set_xlabel("True strain")
    for axis in axes[:, 0]:
        axis.set_ylabel("True stress (MPa)")
    for axis in axes.flat[n_cases:]:
        axis.set_visible(False)
    axes.flat[0].legend(fontsize="small")
    figure.suptitle("PTW posterior predictive stress–strain curves")
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(figure)


def _plot_r_surfaces(rate_grid, temperature_grid, recovered, truth, domains, observed_r, output_path):
    """Compare recovered and synthetic-truth r surfaces with common z limits."""
    rate_display = np.log10(rate_grid)
    mesh_rate, mesh_temperature = np.meshgrid(rate_display, temperature_grid, indexing="xy")
    recovered = np.asarray(recovered).reshape(len(temperature_grid), len(rate_grid))
    truth = np.asarray(truth).reshape(len(temperature_grid), len(rate_grid))
    lower = float(min(recovered.min(), truth.min()))
    upper = float(max(recovered.max(), truth.max()))
    figure = plt.figure(figsize=(14, 6))
    for index, (surface_values, title) in enumerate(((truth, "Synthetic truth"), (recovered, "Posterior mean")), start=1):
        axis = figure.add_subplot(1, 2, index, projection="3d")
        surface = axis.plot_surface(mesh_rate, mesh_temperature, surface_values, cmap="viridis", vmin=lower, vmax=upper, linewidth=0, alpha=0.9)
        axis.scatter(np.log10(domains[:, 0]), domains[:, 1], observed_r, color="black", s=20, depthshade=False, label="Observed conditions")
        axis.set_zlim(lower, upper)
        axis.set_xlabel("log₁₀ strain rate (s⁻¹)")
        axis.set_ylabel("Temperature (°C)")
        axis.set_zlabel("Initial hardening rate r")
        axis.set_title(title)
        axis.view_init(elev=25, azim=-130)
        axis.legend(fontsize="small")
        figure.colorbar(surface, ax=axis, shrink=0.68, pad=0.08, label="r")
    figure.suptitle("PTW initial hardening rate over the application domain")
    figure.tight_layout()
    figure.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(figure)


PTW_PARAMETER_LABELS = {
    "p": r"$p$",
    "s0": r"$s_0$",
    "s_inf": r"$s_\infty$",
    "k": r"$k$",
    "gamma": r"$\gamma$",
    "y0": r"$y_0$",
}


def _prior_marginal_samples(bounds, y_inf, n_samples, rng):
    """Draw from the global-parameter prior: uniform on bounds, truncated by the PTW inequalities.

    Mirrors ``_parameter_valid`` so the plotted prior matches what the sampler enforces.
    """
    draws = rng.uniform(bounds[:, 0], bounds[:, 1], size=(n_samples, bounds.shape[0]))
    p, s0, s_inf, k, gamma, y0 = draws.T
    valid = (p > 0) & (k > 0) & (gamma > 0) & (s0 > y0) & (y0 > y_inf) & (s0 > s_inf) & (s_inf > y_inf)
    return draws[valid]


def _posterior_density(draws, grid):
    """Gaussian KDE of posterior draws on ``grid``; None if the chain has no spread."""
    draws = np.asarray(draws, dtype=float)
    if draws.size < 2 or np.ptp(draws) <= 0:
        return None
    try:
        return gaussian_kde(draws)(grid)
    except (np.linalg.LinAlgError, ValueError):
        return None


def _draw_density_panel(axis, grid, posterior_draws, label, prior_density=None, prior_histogram=None, truth=None):
    if prior_histogram is not None:
        density, edges = prior_histogram
        axis.stairs(density, edges, fill=True, color="tab:orange", alpha=0.30)
    if prior_density is not None:
        axis.fill_between(grid, prior_density, color="tab:orange", alpha=0.30)
    posterior = _posterior_density(posterior_draws, grid)
    if posterior is not None:
        axis.plot(grid, posterior, color="tab:blue", lw=1.8)
        axis.fill_between(grid, posterior, color="tab:blue", alpha=0.20)
    else:
        axis.axvline(float(np.mean(posterior_draws)), color="tab:blue", lw=1.8)
    if truth is not None:
        axis.axvline(float(truth), color="black", ls="--", lw=1.4)
    axis.set_xlim(grid[0], grid[-1])
    axis.set_ylim(bottom=0)
    axis.set_xlabel(label)
    axis.set_ylabel("Density")
    axis.grid(alpha=0.25)
    axis.ticklabel_format(axis="x", style="sci", scilimits=(-3, 4))


def _draw_r_surface_panel(figure, position, rate_grid, temperature_grid, values, lower, upper, domains, observed_r, title):
    mesh_rate, mesh_temperature = np.meshgrid(np.log10(rate_grid), temperature_grid, indexing="xy")
    axis = figure.add_subplot(position, projection="3d")
    surface = axis.plot_surface(mesh_rate, mesh_temperature, values, cmap="viridis", vmin=lower, vmax=upper, linewidth=0, alpha=0.9)
    axis.scatter(np.log10(domains[:, 0]), domains[:, 1], observed_r, color="black", s=20, depthshade=False, label="Observed conditions")
    axis.set_zlim(lower, upper)
    axis.set_xlabel("log₁₀ strain rate (s⁻¹)")
    axis.set_ylabel("Temperature (°C)")
    axis.set_zlabel("Initial hardening rate r")
    axis.set_title(title)
    axis.view_init(elev=25, azim=-130)
    axis.legend(fontsize="small")
    figure.colorbar(surface, ax=axis, shrink=0.68, pad=0.08, label="r")


def _plot_ptw_prior_posterior(
    names, bounds, y_inf, q_draws, noise_draws, noise_shape, noise_scale,
    truth_globals, truth_noise_sd, rate_grid, temperature_grid, recovered_surface,
    truth_surface, domains, observed_r, output_path, seed,
):
    """Prior/posterior densities for every sampled scalar plus the functional r surface.

    Scalars (six global PTW constants and the noise SD) get marginal prior and
    posterior densities. The functional r field has no scalar density, so it is
    shown as the posterior-mean surface (with the synthetic truth when known).
    """
    rng = np.random.default_rng(seed)
    prior_draws = _prior_marginal_samples(bounds, y_inf, 400_000, rng)
    truth_globals = truth_globals or {}

    figure = plt.figure(figsize=(16, 13))
    grid_spec = figure.add_gridspec(3, 4, height_ratios=[1.0, 1.0, 1.6])

    for index, name in enumerate(names):
        axis = figure.add_subplot(grid_spec[index // 4, index % 4])
        lower, upper = float(bounds[index, 0]), float(bounds[index, 1])
        grid = np.linspace(lower, upper, 400)
        histogram = np.histogram(prior_draws[:, index], bins=60, range=(lower, upper), density=True)
        _draw_density_panel(
            axis, grid, q_draws[:, index], PTW_PARAMETER_LABELS.get(name, name),
            prior_histogram=histogram, truth=truth_globals.get(name),
        )

    sigma_draws = np.sqrt(np.asarray(noise_draws, dtype=float))
    sigma_upper = max(2.0 * float(np.quantile(sigma_draws, 0.999)), 1e-6)
    if truth_noise_sd is not None:
        sigma_upper = max(sigma_upper, 2.0 * float(truth_noise_sd))
    sigma_grid = np.linspace(1e-6, sigma_upper, 400)
    # sigma^2 ~ InvGamma(shape, scale) => density of sigma is 2 sigma f(sigma^2)
    sigma_prior = 2.0 * sigma_grid * invgamma(a=noise_shape, scale=noise_scale).pdf(sigma_grid**2)
    noise_axis = figure.add_subplot(grid_spec[len(names) // 4, len(names) % 4])
    _draw_density_panel(
        noise_axis, sigma_grid, sigma_draws, r"$\sigma$ (MPa)",
        prior_density=sigma_prior, truth=truth_noise_sd,
    )

    legend_axis = figure.add_subplot(grid_spec[(len(names) + 1) // 4, (len(names) + 1) % 4])
    legend_axis.axis("off")
    handles = [
        Patch(facecolor="tab:orange", alpha=0.30, label="Prior"),
        Line2D([0], [0], color="tab:blue", lw=1.8, label="Posterior"),
    ]
    if truth_globals or truth_noise_sd is not None:
        handles.append(Line2D([0], [0], color="black", ls="--", lw=1.4, label="Synthetic truth"))
    legend_axis.legend(handles=handles, loc="center", fontsize="large", frameon=False)

    recovered = np.asarray(recovered_surface).reshape(len(temperature_grid), len(rate_grid))
    truth = None if truth_surface is None else np.asarray(truth_surface).reshape(len(temperature_grid), len(rate_grid))
    bounds_source = [recovered] if truth is None else [recovered, truth]
    z_lower = float(min(values.min() for values in bounds_source))
    z_upper = float(max(values.max() for values in bounds_source))
    if truth is None:
        _draw_r_surface_panel(figure, grid_spec[2, 1:3], rate_grid, temperature_grid, recovered, z_lower, z_upper, domains, observed_r, "Posterior mean")
    else:
        _draw_r_surface_panel(figure, grid_spec[2, 0:2], rate_grid, temperature_grid, truth, z_lower, z_upper, domains, observed_r, "Synthetic truth")
        _draw_r_surface_panel(figure, grid_spec[2, 2:4], rate_grid, temperature_grid, recovered, z_lower, z_upper, domains, observed_r, "Posterior mean")

    figure.suptitle("PTW calibration: prior and posterior of calibrated parameters; functional r surface")
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    figure.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(figure)


def run_ptw_calibration(config):
    """Jointly sample global PTW constants, the functional r field, and noise."""
    input_settings = config["input_settings"]
    settings = input_settings.get("curve_long_format", {})
    delimiter = input_settings.get("input_delimiter", ",")
    observation_path = Path(input_settings["input_observations_path"]).expanduser()
    if not observation_path.is_absolute():
        observation_path = Path.cwd() / observation_path
    observation_file = observation_path / settings.get("observation_file", "curves.csv")
    cases, domain_columns, _, _, _ = _read_curve_cases(observation_file, delimiter, settings, simulator=False)
    if len(domain_columns) != 2:
        raise ValueError("PTW functional-r calibration requires (strain rate, temperature) domain columns")

    ptw = config["ptw_settings"]
    fixed = ptw["fixed_constants"]
    names = list(GLOBAL_NAMES)
    bounds = np.asarray([ptw["global_parameter_priors"][name]["bounds"] for name in names], dtype=float)
    if bounds.shape != (len(names), 2) or np.any(bounds[:, 1] <= bounds[:, 0]):
        raise ValueError("Each global PTW parameter prior needs increasing [lower, upper] bounds")
    reference = np.asarray([ptw["global_parameter_priors"][name].get("initial", np.mean(bounds[i])) for i, name in enumerate(names)], dtype=float)
    if not _parameter_valid(reference, bounds, float(fixed["y_inf"])):
        raise ValueError("Configured PTW initial global parameters violate their bounds or physical inequalities")

    raw_domains = np.asarray([case["domain"] for case in cases], dtype=float)
    unique_domains, domain_index = np.unique(raw_domains, axis=0, return_inverse=True)
    domain_min, domain_max = unique_domains.min(axis=0), unique_domains.max(axis=0)
    if np.any(domain_max <= domain_min):
        raise ValueError("PTW observations must span both application-domain variables")
    domain_normalized = (unique_domains - domain_min) / (domain_max - domain_min)
    # Correlation is defined in log10 strain-rate and linearly scaled temperature.
    domain_gp = domain_normalized.copy()
    domain_gp[:, 0] = (np.log10(unique_domains[:, 0]) - np.log10(domain_min[0])) / (np.log10(domain_max[0]) - np.log10(domain_min[0]))

    r_settings = ptw["r_field_prior"]
    r_mean = float(r_settings["mean"])
    log_r_mean = np.log(r_mean)
    r_sd = float(r_settings["log_standard_deviation"])
    rho = float(r_settings["correlation_length"])
    lambda_value = float(ptw.get("orthogonalization", {}).get("lambda", 10.0))
    if r_mean <= 0 or r_sd <= 0 or rho <= 0 or lambda_value <= 0:
        raise ValueError("r-field mean, prior scales, and orthogonalization lambda must be positive")
    covariance = r_sd**2 / lambda_value * rbf_kernel(domain_gp, domain_gp, ell=rho, var=1.0)
    covariance += 1e-9 * np.eye(len(unique_domains))
    root = np.linalg.cholesky(covariance)
    r_reference = np.full(len(unique_domains), r_mean)
    reference_parameters = _parameter_dict(reference)
    sensitivity_steps = np.maximum((bounds[:, 1] - bounds[:, 0]) * 1e-4, 1e-8)
    confounding_basis = _parameter_sensitivities(
        cases, domain_index, reference_parameters, r_reference, fixed, sensitivity_steps
    )

    n_mcmc = int(config["calibration_settings"]["N_mcmc"])
    burn = int(config["calibration_settings"]["burn_in"])
    if n_mcmc < 2 or not 0 <= burn < n_mcmc:
        raise ValueError("PTW calibration needs N_mcmc >= 2 and burn_in < N_mcmc")
    seed = int(config["calibration_settings"].get("random_seed", 0))
    rng = np.random.default_rng(seed)
    observed = np.concatenate([case["response"] for case in cases])
    parameter_steps = np.asarray(ptw.get("proposal_steps", (bounds[:, 1] - bounds[:, 0]) * 0.015), dtype=float)
    if parameter_steps.shape != (len(names),) or np.any(parameter_steps <= 0):
        raise ValueError("ptw_settings.proposal_steps must have one positive value per global parameter")
    pcn_beta = float(ptw.get("r_field_prior", {}).get("pcn_beta", 0.12))
    if not 0 < pcn_beta <= 1:
        raise ValueError("r-field pCN beta must be in (0, 1]")
    noise_prior = ptw.get("noise_prior", {"shape": 2.0, "scale": 100.0, "initial_sd": 12.0})
    noise_shape = float(noise_prior["shape"])
    noise_scale = float(noise_prior["scale"])
    sigma2 = float(noise_prior.get("initial_sd", 12.0)) ** 2
    if noise_shape <= 0 or noise_scale <= 0 or sigma2 <= 0:
        raise ValueError("Noise inverse-gamma parameters and initial SD must be positive")

    raw_field = np.zeros(len(unique_domains))

    def physical_r(field):
        projected = orthogonalize_kappa_field(
            field, confounding_basis, covariance, rcond=1e-10
        )
        return np.exp(log_r_mean + projected)

    def prediction(q_values, field):
        params = _parameter_dict(q_values)
        return _stress_for_cases(cases, domain_index, physical_r(field), params, fixed)

    q_current = reference.copy()
    pred = prediction(q_current, raw_field)
    current_loglike = _log_likelihood(observed, pred, sigma2)
    q_chain = np.empty((n_mcmc, len(names)))
    r_chain = np.empty((n_mcmc, len(unique_domains)))
    field_chain = np.empty((n_mcmc, len(unique_domains)))
    noise_chain = np.empty(n_mcmc)
    accept_q = np.zeros(len(names), dtype=int)
    accept_r = 0
    trace_rows = []

    for iteration in range(n_mcmc):
        for parameter in range(len(names)):
            proposal = q_current.copy()
            proposal[parameter] += rng.normal(scale=parameter_steps[parameter])
            if not _parameter_valid(proposal, bounds, float(fixed["y_inf"])):
                continue
            proposal_prediction = prediction(proposal, raw_field)
            proposal_loglike = _log_likelihood(observed, proposal_prediction, sigma2)
            if np.log(rng.random()) < proposal_loglike - current_loglike:
                q_current = proposal
                pred = proposal_prediction
                current_loglike = proposal_loglike
                accept_q[parameter] += 1

        raw_proposal = np.sqrt(1.0 - pcn_beta**2) * raw_field + pcn_beta * (root @ rng.normal(size=len(unique_domains)))
        proposal_prediction = prediction(q_current, raw_proposal)
        proposal_loglike = _log_likelihood(observed, proposal_prediction, sigma2)
        if np.log(rng.random()) < proposal_loglike - current_loglike:
            raw_field = raw_proposal
            pred = proposal_prediction
            current_loglike = proposal_loglike
            accept_r += 1

        residual = observed - pred
        sigma2 = 1.0 / rng.gamma(noise_shape + len(observed) / 2.0, 1.0 / (noise_scale + 0.5 * float(residual @ residual)))
        current_loglike = _log_likelihood(observed, pred, sigma2)
        q_chain[iteration] = q_current
        r_chain[iteration] = physical_r(raw_field)
        field_chain[iteration] = raw_field
        noise_chain[iteration] = sigma2
        trace_rows.append({
            "iteration": iteration + 1,
            "sigma": np.sqrt(sigma2),
            "r_mean": float(r_chain[iteration].mean()),
            "r_sd": float(r_chain[iteration].std()),
            "global_acceptance_mean": float(accept_q.sum() / ((iteration + 1) * len(names))),
            "r_acceptance": accept_r / (iteration + 1),
            **{name: q_current[i] for i, name in enumerate(names)},
        })
        progress_interval = int(ptw.get("progress_interval", 50))
        if (iteration + 1) % progress_interval == 0 or iteration + 1 == n_mcmc:
            print(f"[PTW-KOH] Iter {iteration + 1}/{n_mcmc} sigma={np.sqrt(sigma2):.3g} r-accept={accept_r / (iteration + 1):.2f}", flush=True)

    posterior = np.arange(burn, n_mcmc)
    predictions = []
    selected = np.linspace(0, len(posterior) - 1, min(300, len(posterior))).round().astype(int)
    for selected_index in selected:
        iteration = posterior[selected_index]
        predictions.append(prediction(q_chain[iteration], field_chain[iteration]))
    prediction_draws = np.asarray(predictions)
    predictive_mean = prediction_draws.mean(axis=0)
    predictive_sd = np.sqrt(
        (prediction_draws.var(axis=0, ddof=1) if len(prediction_draws) > 1 else 0.0)
        + float(noise_chain[posterior].mean())
    )

    output = config["output_settings"]
    figures_dir = Path(output.get("figures_path", "figures")).expanduser()
    results_dir = Path(output.get("results_options", {}).get("results_path", "results")).expanduser()
    if not figures_dir.is_absolute():
        figures_dir = Path.cwd() / figures_dir
    if not results_dir.is_absolute():
        results_dir = Path.cwd() / results_dir
    figures_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    q_summary = []
    for i, name in enumerate(names):
        draws = q_chain[posterior, i]
        q_summary.append({"parameter": name, "mean": float(draws.mean()), "sd": float(draws.std(ddof=1)), "q025": float(np.quantile(draws, 0.025)), "median": float(np.quantile(draws, 0.5)), "q975": float(np.quantile(draws, 0.975))})
    pd.DataFrame(q_summary).to_csv(results_dir / "ptw_global_parameter_posterior.csv", index=False)
    pd.DataFrame(trace_rows).to_csv(results_dir / "ptw_calibration_trace.csv", index=False)
    r_summary = pd.DataFrame({
        "strain_rate": unique_domains[:, 0],
        "temperature": unique_domains[:, 1],
        "r_posterior_mean": r_chain[posterior].mean(axis=0),
        "r_posterior_sd": r_chain[posterior].std(axis=0, ddof=1),
        "r_truth": [np.nan] * len(unique_domains),
    })
    r_summary.to_csv(results_dir / "ptw_r_field_posterior.csv", index=False)
    prediction_rows = []
    cursor = 0
    for case in cases:
        for strain, stress, mean, sd in zip(case["strain"], case["response"], predictive_mean[cursor:cursor + len(case["strain"])], predictive_sd[cursor:cursor + len(case["strain"]) ]):
            prediction_rows.append({"curve_id": case["id"], "strain_rate": case["domain"][0], "temperature": case["domain"][1], "true_strain": strain, "true_stress_observed": stress, "posterior_mean": mean, "posterior_sd": sd})
        cursor += len(case["strain"])
    pd.DataFrame(prediction_rows).to_csv(results_dir / "ptw_posterior_predictive_curves.csv", index=False)
    _plot_curve_predictions(cases, predictive_mean, predictive_sd, figures_dir / "ptw_posterior_predictive_curves.png")

    if len(domain_columns) == 2:
        rate_grid = np.geomspace(unique_domains[:, 0].min(), unique_domains[:, 0].max(), 50)
        temperature_grid = np.linspace(unique_domains[:, 1].min(), unique_domains[:, 1].max(), 50)
        mesh_rate, mesh_temperature = np.meshgrid(rate_grid, temperature_grid, indexing="xy")
        grid_physical = np.column_stack((mesh_rate.ravel(), mesh_temperature.ravel()))
        grid_gp = (grid_physical - domain_min) / (domain_max - domain_min)
        grid_gp[:, 0] = (np.log10(grid_physical[:, 0]) - np.log10(domain_min[0])) / (np.log10(domain_max[0]) - np.log10(domain_min[0]))
        selected = np.linspace(burn, n_mcmc - 1, min(100, n_mcmc - burn)).round().astype(int)
        surface_draws = []
        K = rbf_kernel(domain_gp, domain_gp, ell=rho, var=1.0) + 1e-9 * np.eye(len(domain_gp))
        cross = rbf_kernel(grid_gp, domain_gp, ell=rho, var=1.0)
        for iteration in selected:
            sampled_log_field = field_chain[iteration]
            surface_field = cross @ np.linalg.solve(K, sampled_log_field)
            surface_field -= cross @ confounding_basis @ np.linalg.pinv(confounding_basis.T @ K @ confounding_basis) @ (confounding_basis.T @ sampled_log_field)
            surface_draws.append(np.exp(log_r_mean + surface_field))
        surface_mean = np.mean(surface_draws, axis=0)[None, :]
        truth_surface = None
        if ptw.get("truth_field_settings"):
            truth_surface = np.asarray([
                ptw["truth_field_settings"]["base"] + ptw["truth_field_settings"]["amplitude"] * np.sin(2 * np.pi * ((np.log10(grid_physical[:, 0]) - np.log10(domain_min[0])) / (np.log10(domain_max[0]) - np.log10(domain_min[0])))) * np.cos(np.pi * ((grid_physical[:, 1] - domain_min[1]) / (domain_max[1] - domain_min[1])))
            ])
            r_summary["r_truth"] = ptw["truth_field_settings"]["base"] + ptw["truth_field_settings"]["amplitude"] * np.sin(2 * np.pi * ((np.log10(unique_domains[:, 0]) - np.log10(domain_min[0])) / (np.log10(domain_max[0]) - np.log10(domain_min[0])))) * np.cos(np.pi * ((unique_domains[:, 1] - domain_min[1]) / (domain_max[1] - domain_min[1])))
            r_summary.to_csv(results_dir / "ptw_r_field_posterior.csv", index=False)
        if truth_surface is not None:
            _plot_r_surfaces(
                rate_grid, temperature_grid, surface_mean[0], truth_surface[0],
                unique_domains, r_chain[posterior].mean(axis=0),
                figures_dir / "ptw_r_truth_vs_recovered_surface.png",
            )
        figure_options = output.get("figure_options", {})
        if figure_options.get("ptw_prior_posterior", True):
            _plot_ptw_prior_posterior(
                names, bounds, float(fixed["y_inf"]), q_chain[posterior], noise_chain[posterior],
                noise_shape, noise_scale, ptw.get("truth_global_parameters"), ptw.get("truth_noise_sd"),
                rate_grid, temperature_grid, surface_mean[0],
                None if truth_surface is None else truth_surface[0],
                unique_domains, r_chain[posterior].mean(axis=0),
                figures_dir / figure_options.get("ptw_prior_posterior_filename", "ptw_prior_posterior_densities.png"),
                seed + 1,
            )

    summary = {
        "model": "reduced thermal-regime PTW",
        "global_parameters": list(names),
        "functional_parameter": "r(strain_rate, temperature)",
        "orthogonalization": "weighted sensitivity projection against all six global-parameter sensitivities",
        "lambda": lambda_value,
        "lambda_role": "scales the projected r-field log-SD by 1/sqrt(lambda)",
        "observation_curves": len(cases),
        "observation_samples": int(len(observed)),
        "posterior_mean_sigma_mpa": float(np.sqrt(noise_chain[posterior].mean())),
        "fixed_constants": fixed,
    }
    (results_dir / "ptw_calibration_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("PTW KOH-style calibration complete.", flush=True)
