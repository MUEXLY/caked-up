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
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator


SURFACE_SUMMARY_FILENAME = "multivariate_surface_posterior_summary.csv"
SURFACE_OBSERVATIONS_FILENAME = "multivariate_surface_observations.csv"


def _math_label(label: str) -> str:
    """Wrap configured LaTeX commands for Matplotlib mathtext."""
    label = str(label)
    if label.startswith("$") and label.endswith("$"):
        return label
    if label.startswith("\\"):
        return f"${label}$"
    return label


def _math_subscript(label: str, index: int) -> str:
    label = str(label)
    if label.startswith("$") and label.endswith("$"):
        label = label[1:-1]
    return rf"${label}_{{{index}}}$"


def _interpolate_to_surface(
    source_domain: np.ndarray,
    values: np.ndarray,
    target_domain: np.ndarray,
) -> np.ndarray:
    """Interpolate a field over the domain, filling outside the hull by nearest."""
    source_domain = np.asarray(source_domain, dtype=float)
    values = np.asarray(values, dtype=float)
    target_domain = np.asarray(target_domain, dtype=float)
    if source_domain.ndim != 2 or source_domain.shape[1] != 2:
        raise ValueError("source_domain must have shape (points, 2)")
    if values.shape != (len(source_domain),):
        raise ValueError("values must have one entry per source-domain point")
    if target_domain.ndim != 2 or target_domain.shape[1] != 2:
        raise ValueError("target_domain must have shape (points, 2)")
    if len(source_domain) < 3 or np.linalg.matrix_rank(
        source_domain - source_domain.mean(axis=0)
    ) < 2:
        raise ValueError("At least three non-collinear domain points are required")
    linear = LinearNDInterpolator(source_domain, values, fill_value=np.nan)
    interpolated = np.asarray(linear(target_domain), dtype=float).reshape(-1)
    missing = ~np.isfinite(interpolated)
    if np.any(missing):
        nearest = NearestNDInterpolator(source_domain, values)
        interpolated[missing] = nearest(target_domain[missing])
    return interpolated


def evaluate_gp_kappa_surface_draw(
    x_observed: np.ndarray,
    x_grid: np.ndarray,
    latent_fields: np.ndarray,
    hyperparameters: np.ndarray,
    parameter_basis: np.ndarray,
    confounding_bases: list[np.ndarray] | None = None,
    projection_strength: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Condition latent kappa GPs at grid points and map to physical fields.

    Returns normalized field means ``(parameters, grid_points)`` and pointwise
    cross-parameter covariance ``(grid_points, parameters, parameters)``.
    """
    x_observed = np.asarray(x_observed, dtype=float)
    x_grid = np.asarray(x_grid, dtype=float)
    latent_fields = np.asarray(latent_fields, dtype=float)
    hyperparameters = np.asarray(hyperparameters, dtype=float)
    parameter_basis = np.asarray(parameter_basis, dtype=float)
    n_parameters, n_observations = latent_fields.shape
    if x_observed.ndim != 2 or x_grid.ndim != 2:
        raise ValueError("Observed and grid domains must be two-dimensional")
    if len(x_observed) != n_observations:
        raise ValueError("Latent fields must match observed domain locations")
    if parameter_basis.shape != (n_parameters, n_parameters):
        raise ValueError("parameter_basis must be square and match fields")
    if hyperparameters.shape != (n_parameters, 2):
        raise ValueError("hyperparameters must contain (rho, variance) per field")
    if confounding_bases is not None and len(confounding_bases) != n_parameters:
        raise ValueError("One confounding basis is required per latent field")

    means = np.empty((n_parameters, len(x_grid)))
    conditional_variances = np.empty_like(means)
    for parameter in range(n_parameters):
        ell, variance = hyperparameters[parameter]
        if ell <= 0 or variance <= 0:
            raise ValueError("Kappa GP length scales and variances must be positive")
        squared_observed = np.sum(
            (x_observed[:, None, :] - x_observed[None, :, :]) ** 2, axis=2
        )
        squared_cross = np.sum(
            (x_grid[:, None, :] - x_observed[None, :, :]) ** 2, axis=2
        )
        covariance = variance * np.exp(-0.5 * squared_observed / ell**2)
        covariance += 1e-8 * np.eye(n_observations)
        cross_covariance = variance * np.exp(-0.5 * squared_cross / ell**2)
        solved_field = np.linalg.solve(covariance, latent_fields[parameter])
        mean = cross_covariance @ solved_field
        solved_cross = np.linalg.solve(covariance, cross_covariance.T)
        conditional_variance = np.maximum(
            variance - np.einsum("ij,ji->i", cross_covariance, solved_cross),
            0.0,
        )
        if confounding_bases is not None:
            basis = np.asarray(confounding_bases[parameter], dtype=float)
            if basis.shape[0] != n_observations:
                raise ValueError("Confounding basis row count must match observations")
            if basis.shape[1] and projection_strength:
                weighted_basis = covariance @ basis
                gram_inverse = np.linalg.pinv(basis.T @ weighted_basis)
                mean -= projection_strength * (
                    cross_covariance @ basis @ gram_inverse
                    @ (basis.T @ latent_fields[parameter])
                )
        means[parameter] = mean
        conditional_variances[parameter] = conditional_variance

    mapped_mean = parameter_basis @ means
    covariance_by_grid = np.empty(
        (len(x_grid), n_parameters, n_parameters), dtype=float
    )
    for point in range(len(x_grid)):
        covariance_by_grid[point] = parameter_basis @ np.diag(
            conditional_variances[:, point]
        ) @ parameter_basis.T
    return mapped_mean, covariance_by_grid


def load_true_response_surface(
    path: str | Path,
    target_domain: np.ndarray,
    domain_labels: list[str],
    response_column: str = "true_response",
) -> np.ndarray:
    """Interpolate a benchmark's exact response surface onto a plotting grid."""
    target_domain = np.asarray(target_domain, dtype=float)
    if target_domain.ndim != 2 or target_domain.shape[1] != 2:
        raise ValueError("target_domain must have shape (points, 2)")
    if len(domain_labels) != 2:
        raise ValueError("Two domain labels are required for a response surface")

    with Path(path).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        required_columns = [*domain_labels, response_column]
        missing_columns = [
            column for column in required_columns
            if column not in (reader.fieldnames or [])
        ]
        if missing_columns:
            raise ValueError(
                f"True response surface is missing columns: {missing_columns}"
            )
        rows = list(reader)
    if len(rows) < 3:
        raise ValueError("True response surface needs at least three grid points")
    source_domain = np.asarray([
        [float(row[label]) for label in domain_labels] for row in rows
    ])
    values = np.asarray([float(row[response_column]) for row in rows])
    return _interpolate_to_surface(source_domain, values, target_domain)


def write_multivariate_surface_summary(
    results_directory: str | Path,
    observation_domain_physical: np.ndarray,
    observation_domain_normalized: np.ndarray,
    observation_response_physical: np.ndarray,
    simulation_domain_physical: np.ndarray,
    simulation_response_physical: np.ndarray,
    delta_chain: np.ndarray,
    delta_chain_physical: np.ndarray,
    sigma2_chain: np.ndarray,
    theta_fixed: np.ndarray,
    gp_eta,
    posterior_start: int,
    posterior_samples: int,
    domain_bounds_physical: np.ndarray,
    theta_scales: np.ndarray,
    response_offset: float,
    response_scale: float,
    domain_labels: list[str],
    grid_points_per_dimension: int = 40,
    true_kappa_fields: np.ndarray | None = None,
    true_posterior_predictive: np.ndarray | None = None,
    kappa_surface_evaluator=None,
) -> tuple[Path, Path]:
    """Save chain-specific kappa and predictive summaries on a 2D grid.

    ``kappa_surface_evaluator`` maps an iteration and normalized grid to
    normalized kappa means and pointwise cross-parameter covariance. It is
    used to condition the sampled GP fields across the plotting domain.
    """
    observation_domain_physical = np.asarray(
        observation_domain_physical, dtype=float
    )
    observation_domain_normalized = np.asarray(
        observation_domain_normalized, dtype=float
    )
    observation_response_physical = np.asarray(
        observation_response_physical, dtype=float
    ).reshape(-1)
    simulation_domain_physical = np.asarray(
        simulation_domain_physical, dtype=float
    )
    simulation_response_physical = np.asarray(
        simulation_response_physical, dtype=float
    ).reshape(-1)
    delta_chain = np.asarray(delta_chain, dtype=float)
    delta_chain_physical = np.asarray(delta_chain_physical, dtype=float)
    sigma2_chain = np.asarray(sigma2_chain, dtype=float)
    theta_fixed = np.asarray(theta_fixed, dtype=float).reshape(-1)
    bounds = np.asarray(domain_bounds_physical, dtype=float)
    theta_scales = np.asarray(theta_scales, dtype=float).reshape(-1)
    if observation_domain_physical.ndim != 2 or observation_domain_physical.shape[1] != 2:
        raise ValueError("Surface summaries require a two-coordinate domain")
    if observation_domain_normalized.shape != observation_domain_physical.shape:
        raise ValueError("Physical and normalized observation domains must match")
    if simulation_domain_physical.ndim != 2 or simulation_domain_physical.shape[1] != 2:
        raise ValueError("simulation_domain_physical must have shape (points, 2)")
    if len(observation_response_physical) != len(observation_domain_physical):
        raise ValueError("Observation responses and domains must have matching rows")
    if len(simulation_response_physical) != len(simulation_domain_physical):
        raise ValueError("Simulation responses and domains must have matching rows")
    if delta_chain.ndim != 3 or delta_chain.shape[2] != len(observation_domain_physical):
        raise ValueError("delta_chain must match the observation-domain point count")
    if delta_chain_physical.shape != delta_chain.shape:
        raise ValueError("Physical and normalized kappa chains must have matching shapes")
    if sigma2_chain.shape != (len(delta_chain),):
        raise ValueError("sigma2_chain must contain one variance per MCMC iteration")
    if theta_fixed.shape != (delta_chain.shape[1],):
        raise ValueError("theta_fixed must match the number of kappa fields")
    if bounds.shape != (2, 2) or np.any(bounds[1] <= bounds[0]):
        raise ValueError("domain_bounds_physical must be [[min1,min2],[max1,max2]]")
    if theta_scales.shape != (delta_chain.shape[1],):
        raise ValueError("theta_scales must match the number of kappa fields")
    if true_kappa_fields is not None:
        true_kappa_fields = np.asarray(true_kappa_fields, dtype=float)
        expected_shape = (
            delta_chain.shape[1],
            grid_points_per_dimension**2,
        )
        if true_kappa_fields.shape != expected_shape:
            raise ValueError(
                "true_kappa_fields must have shape "
                f"{expected_shape}, got {true_kappa_fields.shape}"
            )
    if true_posterior_predictive is not None:
        true_posterior_predictive = np.asarray(
            true_posterior_predictive, dtype=float
        ).reshape(-1)
        if true_posterior_predictive.shape != (
            grid_points_per_dimension**2,
        ):
            raise ValueError(
                "true_posterior_predictive must contain one value per "
                "surface-grid point"
            )
        if not np.all(np.isfinite(true_posterior_predictive)):
            raise ValueError("true_posterior_predictive must be finite")
    if len(domain_labels) != 2:
        raise ValueError("Two domain labels are required for surface summaries")
    if posterior_start < 0 or posterior_start >= len(delta_chain):
        raise ValueError("posterior_start must leave at least one posterior draw")
    if posterior_samples < 1 or grid_points_per_dimension < 2:
        raise ValueError("posterior_samples must be positive and grid resolution >= 2")
    if not np.isfinite(response_scale) or response_scale <= 0:
        raise ValueError("response_scale must be finite and positive")

    coordinates_1 = np.linspace(bounds[0, 0], bounds[1, 0], grid_points_per_dimension)
    coordinates_2 = np.linspace(bounds[0, 1], bounds[1, 1], grid_points_per_dimension)
    mesh_1, mesh_2 = np.meshgrid(coordinates_1, coordinates_2, indexing="ij")
    grid_physical = np.column_stack((mesh_1.ravel(), mesh_2.ravel()))
    grid_normalized = (grid_physical - bounds[0]) / (bounds[1] - bounds[0])

    posterior_indices = np.arange(posterior_start, len(delta_chain))
    selected_indices = np.linspace(
        0, len(posterior_indices) - 1,
        min(int(posterior_samples), len(posterior_indices)),
    ).round().astype(int)
    posterior_indices = posterior_indices[selected_indices]
    n_parameters = delta_chain.shape[1]
    kappa_draws = np.empty(
        (len(posterior_indices), n_parameters, len(grid_physical)),
        dtype=float,
    )
    kappa_conditional_variance_sum = np.zeros(
        (n_parameters, len(grid_physical)), dtype=float
    )
    predictive_means = np.empty(
        (len(posterior_indices), len(grid_physical)), dtype=float
    )
    predictive_variances = np.empty_like(predictive_means)
    emulator_inputs = np.empty(
        (len(grid_physical), len(grid_normalized[0]) + len(theta_fixed)),
        dtype=float,
    )
    emulator_inputs[:, :2] = grid_normalized

    for draw_index, iteration in enumerate(posterior_indices):
        if kappa_surface_evaluator is None:
            interpolated_delta = np.column_stack([
                _interpolate_to_surface(
                    observation_domain_physical,
                    delta_chain[iteration, parameter],
                    grid_physical,
                )
                for parameter in range(n_parameters)
            ])
            normalized_mean = interpolated_delta.T
        else:
            normalized_mean, conditional_covariance = kappa_surface_evaluator(
                int(iteration), grid_normalized
            )
            normalized_mean = np.asarray(normalized_mean, dtype=float)
            conditional_covariance = np.asarray(
                conditional_covariance, dtype=float
            )
            if normalized_mean.shape != (n_parameters, len(grid_physical)):
                raise ValueError("Kappa surface evaluator returned a mean with an invalid shape")
            if conditional_covariance.shape != (
                len(grid_physical), n_parameters, n_parameters
            ):
                raise ValueError("Kappa surface evaluator returned covariance with an invalid shape")
            kappa_conditional_variance_sum += np.diagonal(
                conditional_covariance, axis1=1, axis2=2
            ).T
            interpolated_delta = normalized_mean.T
        kappa_draws[draw_index] = normalized_mean * theta_scales[:, None]
        emulator_inputs[:, 2:] = theta_fixed[None, :] + interpolated_delta
        mean, emulator_std = gp_eta.predict(emulator_inputs, return_std=True)
        kappa_response_variance = np.zeros(len(grid_physical))
        if kappa_surface_evaluator is not None:
            mean = np.asarray(mean, dtype=float).reshape(-1)
            gradient = np.empty((len(grid_physical), n_parameters))
            theta_step = 1e-4
            for parameter in range(n_parameters):
                shifted_inputs = emulator_inputs.copy()
                shifted_inputs[:, 2 + parameter] += theta_step
                shifted_mean = gp_eta.predict(shifted_inputs)
                gradient[:, parameter] = (
                    np.asarray(shifted_mean, dtype=float).reshape(-1) - mean
                ) / theta_step
            kappa_response_variance = np.einsum(
                "pi,pij,pj->p",
                gradient,
                conditional_covariance,
                gradient,
            )
            kappa_response_variance = np.maximum(kappa_response_variance, 0.0)
        predictive_means[draw_index] = (
            np.asarray(mean, dtype=float).reshape(-1) * response_scale
            + response_offset
        )
        predictive_variances[draw_index] = (
            np.asarray(emulator_std, dtype=float).reshape(-1) ** 2
            + sigma2_chain[iteration]
            + kappa_response_variance
        ) * response_scale**2

    kappa_mean = kappa_draws.mean(axis=0)
    kappa_std = np.sqrt(
        kappa_draws.var(axis=0)
        + (kappa_conditional_variance_sum / len(posterior_indices))
        * theta_scales[:, None] ** 2
    )
    predictive_mean = predictive_means.mean(axis=0)
    predictive_variance = np.mean(
        predictive_variances + predictive_means**2, axis=0
    ) - predictive_mean**2
    predictive_std = np.sqrt(np.maximum(predictive_variance, 0.0))

    results_directory = Path(results_directory)
    results_directory.mkdir(parents=True, exist_ok=True)
    summary_path = results_directory / SURFACE_SUMMARY_FILENAME
    fieldnames = [
        domain_labels[0], domain_labels[1],
        *[
            field
            for parameter in range(n_parameters)
            for field in (
                f"kappa{parameter + 1}_mean",
                f"kappa{parameter + 1}_std",
            )
        ],
        *(
            [f"true_kappa{parameter + 1}" for parameter in range(n_parameters)]
            if true_kappa_fields is not None
            else []
        ),
        "posterior_predictive_mean",
        "posterior_predictive_std",
        *(
            ["true_posterior_predictive"]
            if true_posterior_predictive is not None
            else []
        ),
    ]
    with summary_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for point, coordinates in enumerate(grid_physical):
            row = {
                domain_labels[0]: coordinates[0],
                domain_labels[1]: coordinates[1],
                "posterior_predictive_mean": predictive_mean[point],
                "posterior_predictive_std": predictive_std[point],
            }
            if true_posterior_predictive is not None:
                row["true_posterior_predictive"] = (
                    true_posterior_predictive[point]
                )
            for parameter in range(n_parameters):
                row[f"kappa{parameter + 1}_mean"] = kappa_mean[parameter, point]
                row[f"kappa{parameter + 1}_std"] = kappa_std[parameter, point]
                if true_kappa_fields is not None:
                    row[f"true_kappa{parameter + 1}"] = (
                        true_kappa_fields[parameter, point]
                    )
            writer.writerow(row)

    observations_path = results_directory / SURFACE_OBSERVATIONS_FILENAME
    with observations_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            domain_labels[0], domain_labels[1], "observed", "simulation"
        ])
        writer.writerows(
            (x[0], x[1], y, "")
            for x, y in zip(
                observation_domain_physical, observation_response_physical
            )
        )
        writer.writerows(
            (x[0], x[1], "", y)
            for x, y in zip(
                simulation_domain_physical, simulation_response_physical
            )
        )
    return summary_path, observations_path


def plot_multivariate_surface_summaries(
    chain_results: list[Path],
    figures_directory: str | Path,
    domain_labels: list[str],
    kappa_labels: list[str],
    response_label: str,
    cutout_planes_per_dimension: int = 3,
    figure_prefix: str = "multichain",
) -> list[Path]:
    """Plot pooled and per-chain surfaces with coordinate cutout slices."""
    if cutout_planes_per_dimension < 1:
        raise ValueError("cutout_planes_per_dimension must be positive")
    chain_summaries = []
    chain_observations = []
    for path in chain_results:
        summary_path = path / SURFACE_SUMMARY_FILENAME
        observation_path = path / SURFACE_OBSERVATIONS_FILENAME
        if not summary_path.is_file() or not observation_path.is_file():
            return []
        with summary_path.open(encoding="utf-8", newline="") as stream:
            chain_summaries.append(list(csv.DictReader(stream)))
        with observation_path.open(encoding="utf-8", newline="") as stream:
            chain_observations.append(list(csv.DictReader(stream)))
    if any(not rows for rows in chain_summaries):
        raise ValueError("Multivariate surface summary is empty for a chain")

    coordinate_names = list(domain_labels)
    coordinate_vectors = [
        np.asarray(
            sorted({float(row[name]) for row in chain_summaries[0]}),
            dtype=float,
        )
        for name in coordinate_names
    ]
    expected_points = len(coordinate_vectors[0]) * len(coordinate_vectors[1])
    for rows in chain_summaries:
        if len(rows) != expected_points:
            raise ValueError("Surface summary does not contain a complete grid")
    mesh_1, mesh_2 = np.meshgrid(
        coordinate_vectors[0], coordinate_vectors[1], indexing="ij"
    )
    shape = mesh_1.shape

    figures_directory = Path(figures_directory)
    figures_directory.mkdir(parents=True, exist_ok=True)
    chain_colors = plt.get_cmap("tab10")
    files = []
    quantity_specs = [
        (
            f"kappa{index + 1}_mean",
            label,
            f"{figure_prefix}_kappa{index + 1}_surface.png",
        )
        for index, label in enumerate(kappa_labels)
    ]
    quantity_specs.append((
        "posterior_predictive_mean",
        response_label,
        f"{figure_prefix}_posterior_predictive_surface.png",
    ))
    cutout_indices_1 = np.unique(
        np.linspace(
            0, len(coordinate_vectors[0]) - 1,
            min(cutout_planes_per_dimension, len(coordinate_vectors[0])),
        ).round().astype(int)
    )
    cutout_indices_2 = np.unique(
        np.linspace(
            0, len(coordinate_vectors[1]) - 1,
            min(cutout_planes_per_dimension, len(coordinate_vectors[1])),
        ).round().astype(int)
    )

    for quantity, z_label, filename in quantity_specs:
        surfaces = []
        for rows in chain_summaries:
            ordered = sorted(
                rows,
                key=lambda row: (
                    float(row[coordinate_names[0]]),
                    float(row[coordinate_names[1]]),
                ),
            )
            surfaces.append(
                np.asarray([float(row[quantity]) for row in ordered]).reshape(shape)
            )
        pooled = np.mean(surfaces, axis=0)
        lower_quantity = (
            "posterior_predictive_std"
            if quantity == "posterior_predictive_mean"
            else quantity.replace("_mean", "_std")
        )
        pooled_std = None
        if lower_quantity in chain_summaries[0][0]:
            pooled_std = np.sqrt(np.maximum(
                np.mean([
                    np.asarray([
                        float(row[lower_quantity]) for row in sorted(
                            rows,
                            key=lambda row: (
                                float(row[coordinate_names[0]]),
                                float(row[coordinate_names[1]]),
                            ),
                        )
                    ]).reshape(shape) ** 2
                    + surface**2
                    for rows, surface in zip(chain_summaries, surfaces)
                ], axis=0)
                - pooled**2,
                0.0,
            ))

        figure = plt.figure(figsize=(14, 11))
        layout = figure.add_gridspec(2, 2, height_ratios=(2.0, 1.0))
        surface_axis = figure.add_subplot(layout[0, :], projection="3d")
        color_mesh = surface_axis.plot_surface(
            mesh_1,
            mesh_2,
            pooled,
            cmap="viridis",
            alpha=0.62,
            linewidth=0,
            antialiased=True,
        )
        if len(surfaces) > 1:
            stride = max(1, len(coordinate_vectors[0]) // 10)
            for chain_index, surface in enumerate(surfaces):
                surface_axis.plot_wireframe(
                    mesh_1,
                    mesh_2,
                    surface,
                    rstride=stride,
                    cstride=stride,
                    color=chain_colors(chain_index % 10),
                    linewidth=0.9,
                    alpha=0.9,
                    label=f"Chain {chain_index + 1}",
                )
        if pooled_std is not None:
            surface_axis.plot_surface(
                mesh_1,
                mesh_2,
                pooled + 2 * pooled_std,
                color="gray",
                alpha=0.10,
                linewidth=0,
            )
            surface_axis.plot_surface(
                mesh_1,
                mesh_2,
                pooled - 2 * pooled_std,
                color="gray",
                alpha=0.10,
                linewidth=0,
            )
        if quantity.startswith("kappa"):
            truth_quantity = (
                f"true_kappa{quantity[len('kappa'):quantity.index('_mean')]}"
            )
            true_surface_label = f"True {_math_label(z_label)}"
        elif quantity == "posterior_predictive_mean":
            truth_quantity = "true_posterior_predictive"
            true_surface_label = "True response surface"
        else:
            truth_quantity = None
            true_surface_label = "True surface"
        truth_surface = None
        if truth_quantity and truth_quantity in chain_summaries[0][0]:
            truth_surface = np.asarray([
                float(row[truth_quantity])
                for row in sorted(
                    chain_summaries[0],
                    key=lambda row: (
                        float(row[coordinate_names[0]]),
                        float(row[coordinate_names[1]]),
                    ),
                )
            ]).reshape(shape)
            surface_axis.plot_surface(
                mesh_1,
                mesh_2,
                truth_surface,
                color="magenta",
                alpha=0.34,
                linewidth=0,
                antialiased=True,
                shade=False,
            )
        observations = chain_observations[0]
        if quantity == "posterior_predictive_mean":
            observed_rows = [
                row for row in observations if row.get("observed", "").strip()
            ]
            simulation_rows = [
                row for row in observations if row.get("simulation", "").strip()
            ]
            if observed_rows:
                surface_axis.scatter(
                    [float(row[coordinate_names[0]]) for row in observed_rows],
                    [float(row[coordinate_names[1]]) for row in observed_rows],
                    [float(row["observed"]) for row in observed_rows],
                    color="black",
                    marker="o",
                    s=18,
                    label="Observed",
                )
            if simulation_rows:
                surface_axis.scatter(
                    [float(row[coordinate_names[0]]) for row in simulation_rows],
                    [float(row[coordinate_names[1]]) for row in simulation_rows],
                    [float(row["simulation"]) for row in simulation_rows],
                    color="darkorange",
                    marker="x",
                    s=18,
                    label="Simulation",
                )
        value_min = min(float(np.min(surface)) for surface in surfaces)
        value_max = max(float(np.max(surface)) for surface in surfaces)
        if pooled_std is not None:
            value_min = min(value_min, float(np.min(pooled - 2 * pooled_std)))
            value_max = max(value_max, float(np.max(pooled + 2 * pooled_std)))
        if truth_surface is not None:
            value_min = min(value_min, float(np.min(truth_surface)))
            value_max = max(value_max, float(np.max(truth_surface)))
        padding = max((value_max - value_min) * 0.04, 1e-8)
        plane_bottom, plane_top = value_min - padding, value_max + padding
        pane_handles = []
        if len(surfaces) > 1:
            pane_handles.extend(
                Line2D(
                    [0], [0],
                    color=chain_colors(chain_index % 10),
                    linewidth=1.5,
                    label=f"Chain {chain_index + 1}",
                )
                for chain_index in range(len(surfaces))
            )
        if quantity == "posterior_predictive_mean":
            if any(row.get("observed", "").strip() for row in observations):
                pane_handles.append(Line2D(
                    [0], [0], color="black", marker="o", linestyle="None",
                    label="Observed",
                ))
            if any(row.get("simulation", "").strip() for row in observations):
                pane_handles.append(Line2D(
                    [0], [0], color="darkorange", marker="x",
                    linestyle="None", label="Simulation",
                ))
        if truth_surface is not None:
            pane_handles.append(Patch(
                facecolor="magenta",
                edgecolor="magenta",
                alpha=0.4,
                label=true_surface_label,
            ))
        for plane_index, cut_index in enumerate(cutout_indices_1):
            title = _math_subscript(coordinate_names[0], plane_index + 1)
            pane_color = plt.get_cmap("Blues")(0.55 + 0.12 * plane_index)
            plane_x = np.full((2, len(coordinate_vectors[1])), coordinate_vectors[0][cut_index])
            plane_y = np.tile(coordinate_vectors[1], (2, 1))
            plane_z = np.vstack((
                np.full(len(coordinate_vectors[1]), plane_bottom),
                np.full(len(coordinate_vectors[1]), plane_top),
            ))
            surface_axis.plot_surface(
                plane_x,
                plane_y,
                plane_z,
                color=pane_color,
                alpha=0.13,
                linewidth=0,
                shade=False,
            )
            surface_axis.plot(
                mesh_1[cut_index, :],
                mesh_2[cut_index, :],
                pooled[cut_index, :],
                color=pane_color,
                linewidth=1.8,
                alpha=1.0,
            )
            pane_handles.append(Patch(
                facecolor=pane_color, edgecolor=pane_color, alpha=0.3,
                label=title,
            ))
        for plane_index, cut_index in enumerate(cutout_indices_2):
            title = _math_subscript(coordinate_names[1], plane_index + 1)
            pane_color = plt.get_cmap("Oranges")(0.55 + 0.12 * plane_index)
            plane_x = np.tile(coordinate_vectors[0], (2, 1))
            plane_y = np.full((2, len(coordinate_vectors[0])), coordinate_vectors[1][cut_index])
            plane_z = np.vstack((
                np.full(len(coordinate_vectors[0]), plane_bottom),
                np.full(len(coordinate_vectors[0]), plane_top),
            ))
            surface_axis.plot_surface(
                plane_x,
                plane_y,
                plane_z,
                color=pane_color,
                alpha=0.13,
                linewidth=0,
                shade=False,
            )
            surface_axis.plot(
                mesh_1[:, cut_index],
                mesh_2[:, cut_index],
                pooled[:, cut_index],
                color=pane_color,
                linewidth=1.8,
                alpha=1.0,
            )
            pane_handles.append(Patch(
                facecolor=pane_color, edgecolor=pane_color, alpha=0.3,
                label=title,
            ))
        coordinate_labels = [_math_label(name) for name in coordinate_names]
        formatted_z_label = _math_label(z_label)
        surface_axis.set_xlabel(coordinate_labels[0])
        surface_axis.set_ylabel(coordinate_labels[1])
        surface_axis.set_zlabel(formatted_z_label)
        surface_axis.set_title(f"{formatted_z_label} across the application domain")
        figure.colorbar(color_mesh, ax=surface_axis, shrink=0.65, pad=0.08)
        if pane_handles:
            surface_axis.legend(
                handles=pane_handles,
                loc="upper left",
                title="Surfaces and cut planes",
            )

        first_slice_axis = figure.add_subplot(layout[1, 0])
        second_slice_axis = figure.add_subplot(layout[1, 1])
        for chain_index, surface in enumerate(surfaces):
            for plane_index, cut_index in enumerate(cutout_indices_1):
                first_slice_axis.plot(
                    coordinate_vectors[1],
                    surface[cut_index, :],
                    color=plt.get_cmap("Blues")(0.55 + 0.12 * plane_index),
                    alpha=0.8,
                    linestyle=["-", "--", ":"][chain_index % 3],
                    label=_math_subscript(
                        coordinate_names[0], plane_index + 1
                    ),
                )
            for plane_index, cut_index in enumerate(cutout_indices_2):
                second_slice_axis.plot(
                    coordinate_vectors[0],
                    surface[:, cut_index],
                    color=plt.get_cmap("Oranges")(0.55 + 0.12 * plane_index),
                    alpha=0.8,
                    linestyle=["-", "--", ":"][chain_index % 3],
                    label=_math_subscript(
                        coordinate_names[1], plane_index + 1
                    ),
                )
            if chain_index == 0 and truth_surface is not None:
                for plane_index, cut_index in enumerate(cutout_indices_1):
                    first_slice_axis.plot(
                        coordinate_vectors[1],
                        truth_surface[cut_index, :],
                        color="magenta",
                        linestyle=":",
                        linewidth=1.6,
                        label=true_surface_label if plane_index == 0 else None,
                    )
                for plane_index, cut_index in enumerate(cutout_indices_2):
                    second_slice_axis.plot(
                        coordinate_vectors[0],
                        truth_surface[:, cut_index],
                        color="magenta",
                        linestyle=":",
                        linewidth=1.6,
                        label=true_surface_label if plane_index == 0 else None,
                    )
        first_slice_axis.set_xlabel(coordinate_names[1])
        first_slice_axis.set_ylabel(formatted_z_label)
        first_slice_axis.set_title(
            f"{coordinate_names[1]} slices at {coordinate_names[0]} planes"
        )
        first_slice_axis.grid(alpha=0.25)
        first_slice_axis.legend()
        second_slice_axis.set_xlabel(coordinate_names[0])
        second_slice_axis.set_ylabel(formatted_z_label)
        second_slice_axis.set_title(
            f"{coordinate_names[0]} slices at {coordinate_names[1]} planes"
        )
        second_slice_axis.grid(alpha=0.25)
        second_slice_axis.legend()
        figure.suptitle(
            f"Surface reconstruction: {formatted_z_label} "
            f"({cutout_planes_per_dimension} cutout planes per dimension)"
        )
        figure.tight_layout()
        destination = figures_directory / filename
        figure.savefig(destination, dpi=180, bbox_inches="tight")
        plt.close(figure)
        files.append(destination)
    return files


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
    surface_plots = []
    surface_settings = output.get("multivariate_surface_settings", {})
    if (
        framework == "IB"
        and surface_settings.get("enabled", True)
        and (chain_results[0] / SURFACE_SUMMARY_FILENAME).is_file()
    ):
        with (chain_results[0] / SURFACE_SUMMARY_FILENAME).open(
            encoding="utf-8", newline=""
        ) as stream:
            surface_columns = list(csv.DictReader(stream).fieldnames or [])
        domain_labels = surface_columns[:2]
        configured_kappa_labels = config.get("label_settings", {}).get(
            "kappa_labels", {}
        )
        parameter_count = sum(
            column.startswith("kappa") and column.endswith("_mean")
            for column in surface_columns
        )
        kappa_labels = [
            configured_kappa_labels.get(
                f"kappa{index + 1}",
                configured_kappa_labels.get(
                    f"kappa_{index + 1}", rf"$\kappa_{{{index + 1}}}$"
                ),
            )
            for index in range(parameter_count)
        ]
        observation_labels = config.get("label_settings", {}).get(
            "observation_labels", {}
        )
        response_label = observation_labels.get(
            "obs1", observation_labels.get("obs_1", "Response")
        )
        surface_plots = plot_multivariate_surface_summaries(
            chain_results,
            figures_root,
            domain_labels,
            kappa_labels,
            response_label,
            int(surface_settings.get("cutout_planes_per_dimension", 3)),
        )
        if surface_settings.get("individual_chain_plots", True):
            for chain_index, chain_result in enumerate(chain_results, start=1):
                chain_name = f"chain_{chain_index:02d}"
                chain_figure_directory = (
                    figures_root / "chains" / chain_name
                )
                surface_plots.extend(plot_multivariate_surface_summaries(
                    [chain_result],
                    chain_figure_directory,
                    domain_labels,
                    kappa_labels,
                    response_label,
                    int(surface_settings.get(
                        "cutout_planes_per_dimension", 3
                    )),
                    figure_prefix=chain_name,
                ))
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
            *[str(path) for path in surface_plots],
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
    for path in surface_plots:
        print(f"Saved multivariate surface plot: {path}")
    if confounding_plot:
        print(f"Saved multichain kappa confounding overlay: {confounding_plot}")
    return True
