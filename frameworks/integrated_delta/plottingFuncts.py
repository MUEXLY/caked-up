import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from scipy.stats import gaussian_kde
from sklearn.decomposition import PCA
from mpl_toolkits.axes_grid1.inset_locator import inset_axes


def _math_label(label):
    """Format a configured LaTeX command for Matplotlib mathtext."""
    label = str(label)
    if label.startswith("$") and label.endswith("$"):
        return label
    if label.startswith("\\"):
        return f"${label}$"
    return label


def _density(values, x_grid):
    """Return a KDE where possible, falling back for constant samples."""
    values = np.asarray(values, dtype=float)
    if np.ptp(values) == 0 or len(values) < 2:
        return np.zeros_like(x_grid)
    try:
        return gaussian_kde(values)(x_grid)
    except np.linalg.LinAlgError:
        return np.zeros_like(x_grid)


def plot_prior_posterior_densities(
    prior_samples,
    posterior_samples,
    parameter_labels,
    figures_directory,
    filename="prior_posterior_densities.png",
):
    """Plot prior theta and posterior theta* = theta^0 + delta_theta densities."""
    prior_samples = np.asarray(prior_samples, dtype=float)
    posterior_samples = np.asarray(posterior_samples, dtype=float)
    if prior_samples.ndim != 2 or posterior_samples.ndim != 2:
        raise ValueError("prior_samples and posterior_samples must be two-dimensional")
    if prior_samples.shape[1] != posterior_samples.shape[1]:
        raise ValueError("Prior and posterior must have the same parameter count")
    if len(parameter_labels) != prior_samples.shape[1]:
        raise ValueError("parameter_labels must match the parameter count")

    n_parameters = prior_samples.shape[1]
    fig, axes = plt.subplots(
        n_parameters, 1, figsize=(8, max(3, 2.8 * n_parameters)), squeeze=False
    )
    axes = axes[:, 0]
    for index, label in enumerate(parameter_labels):
        ax = axes[index]
        prior = prior_samples[:, index]
        posterior = posterior_samples[:, index]
        combined = np.concatenate((prior, posterior))
        x_grid = np.linspace(np.min(combined), np.max(combined), 300)
        if np.ptp(combined) > 0:
            ax.plot(
                x_grid,
                _density(prior, x_grid),
                label=r"Prior $\theta$",
            )
            ax.plot(
                x_grid,
                _density(posterior, x_grid),
                label=r"Posterior $\theta^*=\theta^0+\delta_\theta$",
            )
        else:
            ax.axvline(
                combined[0],
                label=r"Prior $\theta$ and posterior $\theta^*=\theta^0+\delta_\theta$",
            )
        ax.set_ylabel("Density")
        ax.set_title(_math_label(label))
        ax.grid(True, alpha=0.3)
        ax.legend()
    axes[-1].set_xlabel(r"Calibration parameter value: $\theta$ or $\theta^*$")
    fig.tight_layout()
    os.makedirs(figures_directory, exist_ok=True)
    path = os.path.join(figures_directory, filename)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved prior-posterior density figure to {path}")
    return path


def plot_posterior_predictive_check(
    observation_domain,
    observations,
    simulation_domain,
    simulations,
    posterior_mean,
    posterior_std,
    domain_labels,
    figures_directory,
    filename,
    title,
    x_axis_label,
    response_axis_label,
    observation_set_label="Observations",
    simulation_set_label="Simulations",
):
    """Plot predictive fit, coloring multivariate-domain data by coordinate 2."""
    observation_domain = np.asarray(observation_domain, dtype=float)
    simulation_domain = np.asarray(simulation_domain, dtype=float)
    if observation_domain.ndim == 1:
        observation_domain = observation_domain[:, None]
    if simulation_domain.ndim == 1:
        simulation_domain = simulation_domain[:, None]
    if (
        observation_domain.ndim != 2
        or simulation_domain.ndim != 2
        or observation_domain.shape[1] != simulation_domain.shape[1]
    ):
        raise ValueError(
            "Observation and simulation domains must have matching 1D or 2D shapes"
        )
    if observation_domain.shape[1] > 2:
        raise ValueError(
            "Posterior predictive plotting supports at most two domain coordinates"
        )

    observations = np.asarray(observations, dtype=float).reshape(-1)
    simulations = np.asarray(simulations, dtype=float).reshape(-1)
    posterior_mean = np.asarray(posterior_mean, dtype=float).reshape(-1)
    posterior_std = np.asarray(posterior_std, dtype=float).reshape(-1)
    if (
        len(observations) != len(observation_domain)
        or len(simulations) != len(simulation_domain)
        or len(posterior_mean) != len(observation_domain)
        or len(posterior_std) != len(observation_domain)
    ):
        raise ValueError("Domain and response arrays must have matching row counts")
    if len(domain_labels) != observation_domain.shape[1]:
        raise ValueError("domain_labels must match the domain coordinates")

    figure, axis = plt.subplots(figsize=(8, 6))
    observation_x = observation_domain[:, 0]
    simulation_x = simulation_domain[:, 0]
    observation_order = np.argsort(observation_x)

    if observation_domain.shape[1] == 1:
        axis.scatter(
            observation_x,
            observations,
            label=f"{observation_set_label} data",
            marker="o",
            s=45,
        )
        axis.scatter(
            simulation_x,
            simulations,
            label=f"{simulation_set_label} runs",
            marker="x",
            alpha=0.7,
        )
        axis.plot(
            observation_x[observation_order],
            posterior_mean[observation_order],
            label="Posterior mean",
            linewidth=2,
        )
        axis.fill_between(
            observation_x[observation_order],
            (posterior_mean - 2 * posterior_std)[observation_order],
            (posterior_mean + 2 * posterior_std)[observation_order],
            alpha=0.25,
            label="±2 posterior std",
        )
    else:
        observation_z = observation_domain[:, 1]
        simulation_z = simulation_domain[:, 1]
        z_min = float(min(observation_z.min(), simulation_z.min()))
        z_max = float(max(observation_z.max(), simulation_z.max()))
        if z_min == z_max:
            z_min -= 0.5
            z_max += 0.5
        observations_artist = axis.scatter(
            observation_x,
            observations,
            c=observation_z,
            cmap="viridis",
            vmin=z_min,
            vmax=z_max,
            label=f"{observation_set_label} data",
            marker="o",
            s=45,
        )
        axis.scatter(
            simulation_x,
            simulations,
            c=simulation_z,
            cmap="viridis",
            vmin=z_min,
            vmax=z_max,
            label=f"{simulation_set_label} runs",
            marker="x",
            alpha=0.6,
        )
        color_map = plt.get_cmap("viridis")
        for z_value in np.unique(observation_z):
            indices = np.flatnonzero(
                np.isclose(observation_z, z_value, rtol=0.0, atol=1e-12)
            )
            order = indices[np.argsort(observation_x[indices])]
            color = color_map((z_value - z_min) / (z_max - z_min))
            axis.plot(
                observation_x[order],
                posterior_mean[order],
                color=color,
                marker="s",
                linewidth=1.6,
                label=f"Posterior mean ({domain_labels[1]}={z_value:g})",
            )
            axis.fill_between(
                observation_x[order],
                (posterior_mean - 2 * posterior_std)[order],
                (posterior_mean + 2 * posterior_std)[order],
                color=color,
                alpha=0.14,
            )
        colorbar = figure.colorbar(observations_artist, ax=axis)
        colorbar.set_label(domain_labels[1])

    axis.set_title(title)
    axis.set_xlabel(x_axis_label)
    axis.set_ylabel(response_axis_label)
    axis.grid(True, alpha=0.25)
    axis.legend()
    figure.tight_layout()
    os.makedirs(figures_directory, exist_ok=True)
    path = os.path.join(figures_directory, filename)
    figure.savefig(path, dpi=150)
    plt.close(figure)
    print(f"Saved posterior predictive check figure to {path}")
    return path


def _compute_emulator_sensitivities(
    emulator,
    emulator_inputs,
    theta_indices,
    finite_difference_step=1e-4,
):
    """Return local emulator derivatives with respect to each theta."""
    emulator_inputs = np.asarray(emulator_inputs, dtype=float)
    theta_indices = np.asarray(theta_indices, dtype=int)
    if emulator_inputs.ndim != 2:
        raise ValueError("emulator_inputs must be a two-dimensional array")
    if theta_indices.ndim != 1 or theta_indices.size == 0:
        raise ValueError("theta_indices must contain at least one index")
    if np.any(theta_indices < 0) or np.any(theta_indices >= emulator_inputs.shape[1]):
        raise ValueError("theta_indices must refer to emulator input columns")
    if finite_difference_step <= 0:
        raise ValueError("finite_difference_step must be positive")

    output_count = None
    columns = []
    for column, theta_index in enumerate(theta_indices):
        plus = emulator_inputs.copy()
        minus = emulator_inputs.copy()
        plus[:, theta_index] += finite_difference_step
        minus[:, theta_index] -= finite_difference_step
        plus_prediction = np.asarray(emulator.predict(plus), dtype=float)
        minus_prediction = np.asarray(emulator.predict(minus), dtype=float)
        if plus_prediction.ndim == 1:
            plus_prediction = plus_prediction[:, None]
            minus_prediction = minus_prediction[:, None]
        if plus_prediction.shape != minus_prediction.shape or plus_prediction.shape[0] != len(emulator_inputs):
            raise ValueError("Emulator predictions must have shape (rows, outputs)")
        output_count = plus_prediction.shape[1]
        columns.append((plus_prediction - minus_prediction) / (2 * finite_difference_step))
    sensitivity = np.stack(columns, axis=1)
    return sensitivity[:, :, 0] if output_count == 1 else sensitivity


def plot_emulator_sensitivity_pca(
    emulator,
    emulator_inputs,
    theta_indices,
    theta_labels,
    figures_directory,
    filename="emulator_sensitivity_pca.png",
    finite_difference_step=1e-4,
):
    """Plot a PCA biplot of local emulator sensitivities to each theta.

    Sensitivities are finite-difference derivatives of the emulator response
    with respect to each normalized theta input. Each point is one emulator
    evaluation, while arrows show the contribution of each theta to the first
    two principal components.
    """
    theta_indices = np.asarray(theta_indices, dtype=int)
    if len(theta_labels) != theta_indices.size:
        raise ValueError("theta_labels must match theta_indices")
    sensitivity = _compute_emulator_sensitivities(
        emulator,
        emulator_inputs,
        theta_indices,
        finite_difference_step=finite_difference_step,
    )

    if sensitivity.ndim == 3:
        n_outputs = sensitivity.shape[2]
        fig, axes = plt.subplots(
            n_outputs, 1, figsize=(8, max(4.0, 3.6 * n_outputs)), squeeze=False
        )
        domain_color = (
            emulator_inputs[:, 1]
            if emulator_inputs.shape[1] > 1
            else emulator_inputs[:, 0]
        )
        for output_index, ax in enumerate(axes[:, 0]):
            values = sensitivity[:, :, output_index]
            if values.shape[1] == 1:
                points = ax.scatter(
                    emulator_inputs[:, 0], values[:, 0], c=domain_color,
                    cmap="viridis", s=30, edgecolors="white", linewidths=0.3,
                )
                fig.colorbar(points, ax=ax, label="Other normalized input")
                ax.set_xlabel("First normalized emulator input")
                ax.set_ylabel(f"$\\partial y_{output_index + 1}/\\partial \\theta$")
                ax.set_title(f"Output {output_index + 1}: scalar-theta sensitivity")
            else:
                centered = values - values.mean(axis=0)
                scales = values.std(axis=0)
                scales[scales == 0] = 1.0
                standardized = centered / scales
                pca = PCA(n_components=min(2, values.shape[1], len(values)))
                scores = pca.fit_transform(standardized)
                if scores.shape[1] == 1:
                    scores = np.column_stack((scores[:, 0], np.zeros(len(scores))))
                points = ax.scatter(
                    scores[:, 0], scores[:, 1], c=domain_color,
                    cmap="viridis", s=28, alpha=0.8,
                )
                ax.set_xlabel("Sensitivity PC1")
                ax.set_ylabel("Sensitivity PC2")
                ax.set_title(f"Output {output_index + 1}: theta-sensitivity PCA")
                fig.colorbar(points, ax=ax, label="Other normalized input")
            ax.grid(True, alpha=0.25)
        fig.tight_layout()
        os.makedirs(figures_directory, exist_ok=True)
        path = os.path.join(figures_directory, filename)
        fig.savefig(path, dpi=250, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved emulator sensitivity PCA figure to {path}")
        return path

    sensitivity_mean = sensitivity.mean(axis=0)
    sensitivity_scale = sensitivity.std(axis=0)
    sensitivity_scale[sensitivity_scale == 0] = 1.0
    standardized = (sensitivity - sensitivity_mean) / sensitivity_scale

    n_components = min(2, standardized.shape[0], standardized.shape[1])
    if np.allclose(standardized, 0):
        scores = np.zeros((len(standardized), 2))
        components = np.zeros((2, standardized.shape[1]))
        explained_variance = np.zeros(2)
    else:
        pca = PCA(n_components=n_components)
        scores = pca.fit_transform(standardized)
        if n_components == 1:
            scores = np.column_stack((scores[:, 0], np.zeros(len(scores))))
            components = np.vstack(
                (pca.components_[0], np.zeros(pca.n_features_in_))
            )
            explained_variance = np.array(
                [pca.explained_variance_ratio_[0], 0.0]
            )
        else:
            components = pca.components_[:2]
            explained_variance = pca.explained_variance_ratio_[:2]

    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    color_values = emulator_inputs[:, 0]
    scatter = ax.scatter(
        scores[:, 0],
        scores[:, 1],
        c=color_values,
        cmap="viridis",
        s=28,
        alpha=0.78,
        edgecolors="white",
        linewidths=0.35,
        rasterized=len(scores) > 500,
    )

    arrow_scale = max(np.max(np.abs(scores)), 1.0) * 0.72
    for index, label in enumerate(theta_labels):
        vector = components[:, index]
        display_label = str(label)
        if display_label.startswith("\\") and not display_label.startswith("$"):
            display_label = f"${display_label}$"
        ax.arrow(
            0,
            0,
            vector[0] * arrow_scale,
            vector[1] * arrow_scale,
            color=f"C{index % 10}",
            width=0.006 * arrow_scale,
            head_width=0.045 * arrow_scale,
            length_includes_head=True,
            alpha=0.9,
        )
        ax.text(
            vector[0] * arrow_scale * 1.08,
            vector[1] * arrow_scale * 1.08,
            display_label,
            color=f"C{index % 10}",
            fontsize=11,
            ha="center",
            va="center",
        )

    ax.axhline(0, color="0.75", linewidth=0.8)
    ax.axvline(0, color="0.75", linewidth=0.8)
    ax.set_xlabel(f"PC1 ({explained_variance[0]:.1%} variance)")
    ax.set_ylabel(f"PC2 ({explained_variance[1]:.1%} variance)")
    ax.set_title("Emulator sensitivity to calibration parameters")
    ax.grid(True, alpha=0.22)
    colorbar = fig.colorbar(scatter, ax=ax, pad=0.02)
    colorbar.set_label("Normalized application-domain input")
    fig.tight_layout()

    os.makedirs(figures_directory, exist_ok=True)
    path = os.path.join(figures_directory, filename)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved emulator sensitivity PCA figure to {path}")
    return path


def plot_emulator_sensitivity_boxplot(
    emulator,
    emulator_inputs,
    theta_indices,
    theta_labels,
    figures_directory,
    filename="emulator_sensitivity_boxplot.png",
    finite_difference_step=1e-4,
):
    """Plot a ranked boxplot of absolute local emulator sensitivities."""
    theta_indices = np.asarray(theta_indices, dtype=int)
    if len(theta_labels) != theta_indices.size:
        raise ValueError("theta_labels must match theta_indices")

    sensitivity = _compute_emulator_sensitivities(
        emulator,
        emulator_inputs,
        theta_indices,
        finite_difference_step=finite_difference_step,
    )
    if sensitivity.ndim == 3:
        n_outputs = sensitivity.shape[2]
        fig, axes = plt.subplots(
            1, n_outputs, figsize=(6.0 * n_outputs, 4.8), squeeze=False
        )
        for output_index, ax in enumerate(axes[0]):
            values = np.abs(sensitivity[:, :, output_index])
            order = np.argsort(np.median(values, axis=0))[::-1]
            ranked = values[:, order]
            ranked_labels = [theta_labels[index] for index in order]
            positions = np.arange(1, len(ranked_labels) + 1)
            ax.boxplot(
                [ranked[:, index] for index in range(len(ranked_labels))],
                vert=False, positions=positions, patch_artist=True,
                showfliers=True,
            )
            ax.set_yticks(positions)
            ax.set_yticklabels(ranked_labels)
            ax.invert_yaxis()
            ax.set_xlabel(r"$|\partial y/\partial \theta|$")
            ax.set_title(f"Output {output_index + 1}")
            ax.grid(True, axis="x", alpha=0.25)
        fig.suptitle("Emulator sensitivity by response channel")
        fig.tight_layout()
        os.makedirs(figures_directory, exist_ok=True)
        path = os.path.join(figures_directory, filename)
        fig.savefig(path, dpi=250, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved emulator sensitivity boxplot to {path}")
        return path
    absolute_sensitivity = np.abs(sensitivity)
    order = np.argsort(np.median(absolute_sensitivity, axis=0))[::-1]
    ranked_values = absolute_sensitivity[:, order]
    ranked_labels = [theta_labels[index] for index in order]

    fig_height = max(4.4, 0.72 * len(ranked_labels) + 1.8)
    fig, ax = plt.subplots(figsize=(8.2, fig_height))
    positions = np.arange(1, len(ranked_labels) + 1)
    box = ax.boxplot(
        [ranked_values[:, index] for index in range(len(ranked_labels))],
        vert=False,
        positions=positions,
        patch_artist=True,
        widths=0.58,
        showfliers=True,
        flierprops={
            "marker": "o",
            "markersize": 3.5,
            "markerfacecolor": "0.35",
            "markeredgecolor": "0.35",
            "alpha": 0.45,
        },
        medianprops={"color": "black", "linewidth": 1.6},
        whiskerprops={"color": "0.35", "linewidth": 1.1},
        capprops={"color": "0.35", "linewidth": 1.1},
    )
    for patch, index in zip(box["boxes"], range(len(ranked_labels))):
        patch.set_facecolor(plt.get_cmap("viridis")(
            index / max(len(ranked_labels) - 1, 1)
        ))
        patch.set_alpha(0.78)
        patch.set_edgecolor("0.25")
        patch.set_linewidth(0.8)

    means = ranked_values.mean(axis=0)
    display_labels = [
        f"${label}$"
        if str(label).startswith("\\") and not str(label).startswith("$")
        else str(label)
        for label in ranked_labels
    ]
    ax.scatter(
        means,
        positions,
        marker="D",
        s=32,
        color="white",
        edgecolor="black",
        linewidth=0.8,
        zorder=3,
        label="Mean",
    )
    ax.set_yticks(positions)
    ax.set_yticklabels(display_labels)
    ax.invert_yaxis()
    ax.set_xlabel(r"Absolute local sensitivity $|\partial \eta / \partial \theta|$")
    ax.set_title("Ranked emulator sensitivity to calibration parameters")
    ax.grid(True, axis="x", alpha=0.25)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()

    os.makedirs(figures_directory, exist_ok=True)
    path = os.path.join(figures_directory, filename)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved emulator sensitivity boxplot to {path}")
    return path


def plot_emulator_sensitivity_profiles(
    emulator,
    emulator_inputs,
    n_domain,
    domain_labels,
    response_labels,
    theta_labels,
    domain_bounds,
    theta_scales,
    response_scales,
    figures_directory,
    filename="emulator_sensitivity_profiles.png",
    reference_sensitivities=None,
    finite_difference_step=1e-4,
    n_grid=200,
):
    """Plot fitted-emulator response derivatives along each domain input."""
    emulator_inputs = np.asarray(emulator_inputs, dtype=float)
    domain_bounds = np.asarray(domain_bounds, dtype=float)
    theta_scales = np.asarray(theta_scales, dtype=float)
    response_scales = np.asarray(response_scales, dtype=float)
    if response_scales.ndim == 0:
        response_scales = response_scales.reshape(1)
    n_theta = len(theta_labels)
    n_outputs = len(response_labels)
    if emulator_inputs.ndim != 2 or not 0 < n_domain < emulator_inputs.shape[1]:
        raise ValueError("emulator_inputs must contain domain and theta columns")
    if len(domain_labels) != n_domain or theta_scales.shape != (n_theta,):
        raise ValueError("Domain and theta scales must match their labels")
    if domain_bounds.shape != (n_domain, 2):
        raise ValueError("domain_bounds must have shape (n_domain, 2)")
    if response_scales.shape != (n_outputs,):
        raise ValueError("response_scales must provide one value per response")
    if np.any(theta_scales <= 0) or np.any(response_scales <= 0):
        raise ValueError("Physical input and response scales must be positive")
    if finite_difference_step <= 0 or n_grid < 2:
        raise ValueError("finite_difference_step and n_grid must be positive")
    if reference_sensitivities is not None:
        is_nested = (
            len(reference_sensitivities) == n_outputs
            and all(
                isinstance(output_references, (list, tuple))
                and len(output_references) == n_theta
                for output_references in reference_sensitivities
            )
        )
        if not is_nested and (n_outputs != 1 or len(reference_sensitivities) != n_theta):
            raise ValueError(
                "reference_sensitivities must provide one reference per "
                "theta, or one per output and theta"
            )

    theta_indices = np.arange(n_domain, emulator_inputs.shape[1])
    center = emulator_inputs.mean(axis=0)
    x_ranges = emulator_inputs[:, :n_domain].max(axis=0) - emulator_inputs[
        :, :n_domain
    ].min(axis=0)
    theta_ranges = emulator_inputs[:, n_domain:].max(axis=0) - emulator_inputs[
        :, n_domain:
    ].min(axis=0)
    if np.any(x_ranges <= 0) or np.any(theta_ranges <= 0):
        raise ValueError("Emulator training inputs must vary across all dimensions")
    normalized_domain_min = emulator_inputs[:, :n_domain].min(axis=0)
    domain_center = (
        domain_bounds[:, 0]
        + (center[:n_domain] - normalized_domain_min)
        / x_ranges
        * (domain_bounds[:, 1] - domain_bounds[:, 0])
    )

    figure, axes = plt.subplots(
        n_domain * n_outputs,
        n_theta,
        figsize=(5.0 * n_theta, 3.8 * n_domain * n_outputs),
        squeeze=False,
        sharex="row",
    )
    csv_rows = []
    for domain_index in range(n_domain):
        normalized_grid = np.linspace(
            emulator_inputs[:, domain_index].min(),
            emulator_inputs[:, domain_index].max(),
            n_grid,
        )
        physical_grid = (
            domain_bounds[domain_index, 0]
            + (normalized_grid - emulator_inputs[:, domain_index].min())
            / x_ranges[domain_index]
            * (domain_bounds[domain_index, 1] - domain_bounds[domain_index, 0])
        )
        points = np.tile(center, (n_grid, 1))
        points[:, domain_index] = normalized_grid

        for theta_index, theta_input_index in enumerate(theta_indices):
            plus = points.copy()
            minus = points.copy()
            plus[:, theta_input_index] += finite_difference_step
            minus[:, theta_input_index] -= finite_difference_step
            plus_prediction = np.asarray(emulator.predict(plus), dtype=float)
            minus_prediction = np.asarray(emulator.predict(minus), dtype=float)
            if plus_prediction.ndim == 1:
                plus_prediction = plus_prediction[:, None]
                minus_prediction = minus_prediction[:, None]
            if plus_prediction.shape != minus_prediction.shape or (
                plus_prediction.shape != (n_grid, n_outputs)
            ):
                raise ValueError(
                    "Emulator predictions must have one column per response"
                )
            derivative = (
                plus_prediction - minus_prediction
            ) / (2.0 * finite_difference_step)

            for output_index, response_label in enumerate(response_labels):
                physical_derivative = (
                    derivative[:, output_index]
                    * response_scales[output_index]
                    / theta_scales[theta_index]
                )
                axis_index = domain_index * n_outputs + output_index
                ax = axes[axis_index, theta_index]
                line, = ax.plot(
                    physical_grid,
                    physical_derivative,
                    label="Fitted emulator",
                    color=f"C{theta_index % 10}",
                )
                reference = None
                if reference_sensitivities is not None:
                    if n_outputs == 1 and len(reference_sensitivities) == n_theta:
                        reference = reference_sensitivities[theta_index]
                    else:
                        reference = reference_sensitivities[output_index][
                            theta_index
                        ]
                reference_values = None
                if reference is not None:
                    reference_values = _evaluate_sensitivity_reference(
                        reference,
                        physical_grid,
                        domain_index=domain_index,
                        domain_labels=domain_labels,
                        domain_center=domain_center,
                    )
                    ax.plot(
                        physical_grid,
                        reference_values,
                        linestyle="--",
                        color=line.get_color(),
                        label="Analytical reference",
                    )
                ax.axhline(0.0, color="0.5", linewidth=0.8)
                ax.set_title(
                    f"{response_label}: {theta_labels[theta_index]} sensitivity"
                )
                ax.set_ylabel(r"$\partial\eta/\partial\theta$")
                ax.set_xlabel(domain_labels[domain_index])
                ax.grid(True, alpha=0.25)
                ax.legend()

                for point_index, x_value in enumerate(physical_grid):
                    csv_rows.append({
                        "domain": domain_labels[domain_index],
                        "response": response_label,
                        "x": float(x_value),
                        "parameter": theta_labels[theta_index],
                        "emulator_sensitivity": float(
                            physical_derivative[point_index]
                        ),
                        "analytical_sensitivity": (
                            float(reference_values[point_index])
                            if reference_values is not None
                            else ""
                        ),
                    })

    figure.suptitle(
        "Fitted emulator sensitivities at the simulator-design center"
    )
    figure.tight_layout()
    os.makedirs(figures_directory, exist_ok=True)
    path = os.path.join(figures_directory, filename)
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)

    csv_path = os.path.splitext(path)[0] + ".csv"
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)
    print(f"Saved emulator sensitivity profiles to {path}")
    return path


def _evaluate_sensitivity_reference(
    specification,
    x,
    domain_index=0,
    domain_labels=None,
    domain_center=None,
):
    if not isinstance(specification, dict):
        raise ValueError("Each analytical sensitivity reference must be an object")
    domain_labels = list(domain_labels or [])
    domain_center = np.asarray(
        domain_center if domain_center is not None else [0.0],
        dtype=float,
    )

    def coordinate_index(value, default):
        coordinate = specification.get(value)
        if coordinate is None:
            return default
        if isinstance(coordinate, str):
            if coordinate not in domain_labels:
                raise ValueError(
                    f"Unknown sensitivity-reference coordinate: {coordinate!r}"
                )
            index = domain_labels.index(coordinate)
        else:
            index = int(coordinate)
        if not 0 <= index < domain_center.size:
            raise ValueError(
                f"{value} must select an available domain coordinate"
            )
        return index

    coordinate = coordinate_index("coordinate", domain_index)
    argument = (
        np.asarray(x, dtype=float)
        if coordinate == domain_index
        else np.full_like(np.asarray(x, dtype=float), domain_center[coordinate])
    )
    function = specification.get("function")
    scale = float(specification.get("scale", 1.0))
    offset = float(specification.get("offset", 0.0))
    if function == "exp":
        values = offset + scale * np.exp(
            float(specification["rate"]) * argument
        )
    elif function in {"sin", "cos"}:
        angle = (
            float(specification.get("frequency", 1.0)) * argument
            + float(specification.get("phase", 0.0))
        )
        values = offset + scale * (
            np.sin(angle) if function == "sin" else np.cos(angle)
        )
    else:
        raise ValueError(
            f"Unknown analytical sensitivity reference: {function!r}"
        )
    multiplier_coordinate = specification.get("multiplier_coordinate")
    if multiplier_coordinate is not None:
        multiplier_index = coordinate_index(
            "multiplier_coordinate", domain_index
        )
        multiplier = (
            np.asarray(x, dtype=float)
            if multiplier_index == domain_index
            else domain_center[multiplier_index]
        )
        values = values * multiplier
    return values


def plot_holdout_predictions(
    holdout_cases,
    parameter_labels,
    figures_directory,
    full_x,
    full_y_true,
    full_y_pred,
    full_y_pred_std,
    full_parameter_corrections,
    filename="holdout_predictions.png",
):
    """Plot full-domain predictive checks and corrections for each trial.

    Each trial occupies one row. The first column shows the full posterior
    predictive over the application domain, with held-out points highlighted;
    the remaining columns show one correction field per calibration parameter.
    """
    if not holdout_cases:
        raise ValueError("holdout_cases must not be empty")
    full_x = np.asarray(full_x, dtype=float)
    full_x = full_x[:, 0] if full_x.ndim > 1 else full_x
    full_y_true = np.asarray(full_y_true, dtype=float).ravel()
    full_y_pred = np.asarray(full_y_pred, dtype=float).ravel()
    full_y_pred_std = np.asarray(full_y_pred_std, dtype=float).ravel()
    full_parameter_corrections = np.asarray(
        full_parameter_corrections, dtype=float
    )
    n_cases = len(holdout_cases)
    n_parameters = len(parameter_labels)
    if not (
        len(full_x)
        == len(full_y_true)
        == len(full_y_pred)
        == len(full_y_pred_std)
        == full_parameter_corrections.shape[0]
    ):
        raise ValueError("Full-domain arrays must have the same number of points")
    if full_parameter_corrections.shape[1] != n_parameters:
        raise ValueError("Correction columns must match parameter_labels")

    fig, axes = plt.subplots(
        n_cases,
        n_parameters + 1,
        figsize=(5 * (n_parameters + 1), max(4, 3.2 * n_cases)),
        squeeze=False,
        sharex="col",
    )

    for row, case in enumerate(holdout_cases):
        holdout_indices = np.asarray(case["indices"], dtype=int)
        prediction_ax = axes[row, 0]
        prediction_ax.fill_between(
            full_x,
            full_y_pred - 2 * full_y_pred_std,
            full_y_pred + 2 * full_y_pred_std,
            alpha=0.2,
            label="95% posterior interval",
        )
        prediction_ax.scatter(
            full_x, full_y_true, color="0.35", s=18, label="Observations"
        )
        prediction_ax.plot(full_x, full_y_pred, label="Posterior mean")
        prediction_ax.scatter(
            full_x[holdout_indices],
            full_y_true[holdout_indices],
            color="tab:red",
            marker="x",
            s=55,
            label="Holdout",
        )
        prediction_ax.set_title(
            f"Full posterior\nfraction={case['fraction']:.2g}, trial={row + 1}"
        )
        prediction_ax.set_xlabel("Application domain")
        prediction_ax.set_ylabel("Response")
        prediction_ax.grid(True, alpha=0.3)
        prediction_ax.legend(fontsize="small")

        for parameter_index, label in enumerate(parameter_labels):
            correction_ax = axes[row, parameter_index + 1]
            correction_ax.plot(
                full_x,
                full_parameter_corrections[:, parameter_index],
                color=f"C{parameter_index}",
            )
            correction_ax.scatter(
                full_x[holdout_indices],
                full_parameter_corrections[holdout_indices, parameter_index],
                color="tab:red",
                marker="x",
                s=55,
                label="Holdout",
            )
            correction_ax.axhline(0, color="black", linewidth=0.8)
            correction_ax.set_title(
                f"{label} correction\nfraction={case['fraction']:.2g}, "
                f"trial={row + 1}"
            )
            correction_ax.set_xlabel("Application domain")
            correction_ax.set_ylabel("Correction")
            correction_ax.grid(True, alpha=0.3)

    fig.tight_layout()
    os.makedirs(figures_directory, exist_ok=True)
    path = os.path.join(figures_directory, filename)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved holdout prediction figure to {path}")
    return path


def plot_kappa_hyperprior_sensitivity(
    sensitivity_metrics,
    correction_labels,
    theta_labels,
    figures_directory,
    filename="kappa_hyperprior_sensitivity.png",
):
    """Plot posterior sensitivity to each delta_theta rho/sigma hyperprior."""
    scenarios = sensitivity_metrics.get("scenarios", [])
    if not scenarios:
        raise ValueError("sensitivity_metrics contains no scenarios")

    groups = []
    labels = []
    if len(correction_labels) != len(theta_labels):
        raise ValueError("correction_labels and theta_labels must have equal length")
    for kappa_index, (correction_label, theta_label) in enumerate(
        zip(correction_labels, theta_labels), start=1
    ):
        for hyperparameter in ("rho", "sigma"):
            values = [
                item["kappa_posterior_rmse"]
                for item in scenarios
                if item["kappa"] == kappa_index
                and item["hyperparameter"] == hyperparameter
            ]
            if values:
                groups.append(values)
                labels.append(
                    f"{_math_label(correction_label)}"
                    f"\n({_math_label(theta_label)})"
                    f"\n${hyperparameter}$"
                )

    fig, ax = plt.subplots(figsize=(max(8, 1.25 * len(groups)), 5.5))
    positions = np.arange(1, len(groups) + 1)
    box = ax.boxplot(
        groups,
        positions=positions,
        patch_artist=True,
        widths=0.62,
        medianprops={"color": "black", "linewidth": 1.5},
        whiskerprops={"color": "0.35"},
        capprops={"color": "0.35"},
    )
    for index, patch in enumerate(box["boxes"]):
        patch.set_facecolor("tab:blue" if index % 2 == 0 else "tab:orange")
        patch.set_alpha(0.72)
    ax.axhline(0, color="0.25", linestyle="--", linewidth=0.8)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylabel(r"Posterior $\delta_\theta$ RMS change")
    ax.set_title(
        r"Sensitivity of posterior $\delta_\theta$ fields to GP hyperpriors"
    )
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()

    os.makedirs(figures_directory, exist_ok=True)
    path = os.path.join(figures_directory, filename)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved delta_theta hyperprior sensitivity figure to {path}")
    return path


def plot_holdout_nrmse_sensitivity(
    holdout_metrics,
    figures_directory,
    filename="holdout_nrmse_sensitivity.png",
    holdout_cases=None,
    full_x=None,
    full_y_true=None,
    full_y_pred=None,
    full_y_pred_std=None,
):
    """Plot aggregate NRMSE sensitivity with a largest-fraction posterior inset."""
    holdout_results = holdout_metrics.get("holdout_results", {})
    if not holdout_results:
        raise ValueError("holdout_metrics contains no holdout results")

    sorted_results = sorted(
        ((float(fraction), result) for fraction, result in holdout_results.items()),
        key=lambda item: item[0],
    )
    fractions = np.array([item[0] for item in sorted_results], dtype=float)
    result_values = [item[1] for item in sorted_results]
    means = np.array([result["nrmse"] for result in result_values])
    spreads = np.array([result["nrmse_std"] for result in result_values])
    full_nrmse = float(holdout_metrics["full_nrmse"])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.axhline(
        full_nrmse,
        color="black",
        linestyle="--",
        linewidth=1.2,
        label=f"Full dataset (NRMSE={full_nrmse:.3f})",
    )
    ax.fill_between(
        fractions,
        means - spreads,
        means + spreads,
        color="tab:blue",
        alpha=0.18,
        label="Holdout mean +/- 1 SD",
    )
    ax.errorbar(
        fractions,
        means,
        yerr=spreads,
        color="tab:blue",
        marker="o",
        linewidth=2,
        capsize=4,
        label="Mean holdout NRMSE",
    )
    ax.set_xticks(fractions)
    ax.set_xticklabels([f"{fraction:.0%}" for fraction in fractions])
    ax.set_xlabel("Fraction of observations withheld")
    ax.set_ylabel("Normalized RMSE")
    ax.set_title("Holdout sensitivity across the application domain")
    ax.grid(True, alpha=0.3)
    ax.legend()

    if holdout_cases and all(
        value is not None
        for value in (full_x, full_y_true, full_y_pred, full_y_pred_std)
    ):
        selected_case = max(
            holdout_cases,
            key=lambda case: float(case["fraction"]),
        )
        holdout_indices = np.asarray(selected_case["indices"], dtype=int)
        full_x = np.asarray(full_x, dtype=float).ravel()
        full_y_true = np.asarray(full_y_true, dtype=float).ravel()
        full_y_pred = np.asarray(full_y_pred, dtype=float).ravel()
        full_y_pred_std = np.asarray(full_y_pred_std, dtype=float).ravel()
        inset_ax = inset_axes(
            ax,
            width="43%",
            height="43%",
            loc="lower right",
            borderpad=1.2,
        )
        order = np.argsort(full_x)
        inset_ax.fill_between(
            full_x[order],
            full_y_pred[order] - 2 * full_y_pred_std[order],
            full_y_pred[order] + 2 * full_y_pred_std[order],
            color="tab:blue",
            alpha=0.2,
            label="95% posterior interval",
        )
        inset_ax.scatter(
            full_x,
            full_y_true,
            color="0.35",
            s=10,
            label="Observations",
        )
        inset_ax.plot(
            full_x[order],
            full_y_pred[order],
            color="tab:blue",
            linewidth=1.2,
            label="Posterior mean",
        )
        inset_ax.scatter(
            full_x[holdout_indices],
            full_y_true[holdout_indices],
            color="tab:red",
            marker="x",
            s=22,
            label="Holdout",
        )
        inset_ax.set_title(
            f"Full posterior\n"
            f"holdout={float(selected_case['fraction']):.1%}",
            fontsize=8,
        )
        inset_ax.tick_params(labelsize=7)
        inset_ax.grid(True, alpha=0.2)
        inset_ax.legend(fontsize=6, loc="best")

    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.12, top=0.90)

    os.makedirs(figures_directory, exist_ok=True)
    path = os.path.join(figures_directory, filename)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved holdout NRMSE sensitivity figure to {path}")
    return path


def plot_external_validation(
    x_sim,
    y_sim,
    x_observation,
    y_observation,
    x_obs,
    y_post_mean,
    y_post_std,
    x_external,
    y_external,
    y_external_pred,
    parameter_names,
    external_parameters,
    parameter_corrections,
    figures_directory,
    observation_set_label="Observation",
    simulation_set_label="Simulation",
    application_domain_label="Application domain",
    observation_label="Response",
    filename="external_validation.png",
    prior_parameters=None,
):
    """Plot validation points and prior/posterior parameter corrections.

    ``prior_parameters`` are the calibration routine's prior input points,
    while ``external_parameters`` are the parameter values from the external
    validation file used to form the corrected posterior points.
    """
    x_obs = np.asarray(x_obs, dtype=float).ravel()
    y_post_mean = np.asarray(y_post_mean, dtype=float).ravel()
    y_post_std = np.asarray(y_post_std, dtype=float).ravel()
    x_external = np.asarray(x_external, dtype=float).ravel()
    y_external = np.asarray(y_external, dtype=float).ravel()
    y_external_pred = np.asarray(y_external_pred, dtype=float).ravel()
    external_parameters = np.asarray(external_parameters, dtype=float)
    parameter_corrections = np.asarray(parameter_corrections, dtype=float)

    x_sim = np.asarray(x_sim, dtype=float).ravel()
    y_sim = np.asarray(y_sim, dtype=float).ravel()
    x_observation = np.asarray(x_observation, dtype=float).ravel()
    y_observation = np.asarray(y_observation, dtype=float).ravel()

    n_parameters = len(parameter_names)
    if prior_parameters is None:
        raise ValueError("prior_parameters must be provided")
    prior_parameters = np.asarray(prior_parameters, dtype=float)
    if prior_parameters.ndim != 2 or prior_parameters.shape[1] != n_parameters:
        raise ValueError(
            "prior_parameters must be a two-dimensional array with one column "
            "per parameter"
        )
    if external_parameters.ndim != 2 or external_parameters.shape[1] != n_parameters:
        raise ValueError(
            "external_parameters must be a two-dimensional array with one column "
            "per parameter"
        )
    if parameter_corrections.shape != external_parameters.shape:
        raise ValueError(
            "parameter_corrections must have the same shape as external_parameters"
        )
    if len(x_external) != len(external_parameters):
        raise ValueError("x_external must have one value per external parameter row")

    unique_external_x = np.unique(x_external)
    marker_cycle = ("x", "D", "^", "s", "P", "*")
    external_markers = {
        x_value: marker_cycle[index % len(marker_cycle)]
        for index, x_value in enumerate(unique_external_x)
    }

    fig, axes = plt.subplots(
        1,
        n_parameters + 1,
        figsize=(7 + 3.0 * n_parameters, 5.5),
        gridspec_kw={"width_ratios": [2.2] + [1] * n_parameters},
        squeeze=False,
    )
    prediction_ax = axes[0, 0]
    parameter_axes = axes[0, 1:]
    order = np.argsort(x_obs)
    prediction_ax.scatter(
        x_sim,
        y_sim,
        color="0.35",
        marker="x",
        alpha=0.45,
        label=f"{simulation_set_label} runs",
    )
    prediction_ax.scatter(
        x_observation,
        y_observation,
        color="black",
        s=35,
        alpha=0.7,
        label=f"{observation_set_label} data",
    )
    prediction_ax.plot(
        x_obs[order],
        y_post_mean[order],
        color="tab:blue",
        label="Calibration posterior predictive",
    )
    prediction_ax.fill_between(
        x_obs[order],
        y_post_mean[order] - 2 * y_post_std[order],
        y_post_mean[order] + 2 * y_post_std[order],
        color="tab:blue",
        alpha=0.2,
        label="95% posterior interval",
    )
    corrected_handles = []
    for x_value in unique_external_x:
        rows = x_external == x_value
        corrected_scatter = prediction_ax.scatter(
            x_external[rows],
            y_external[rows],
            color="tab:red",
            marker=external_markers[x_value],
            s=90 if external_markers[x_value] == "x" else 58,
            alpha=0.95,
            edgecolors="black" if external_markers[x_value] != "x" else None,
            linewidths=1.2 if external_markers[x_value] == "x" else 0.6,
            label="_nolegend_",
        )
        corrected_handles.append(corrected_scatter)
    # prediction_ax.scatter(
    #     x_external,
    #     y_external_pred,
    #     color="tab:green",
    #     marker="D",
    #     s=48,
    #     edgecolors="black",
    #     label="Emulator at corrected parameters",
    # )
    # for x_value, observed, predicted in zip(
    #     x_external, y_external, y_external_pred
    # ):
    #     prediction_ax.plot(
    #         [x_value, x_value],
    #         [observed, predicted],
    #         color="tab:green",
    #         alpha=0.35,
    #         linewidth=1,
    #     )
    prediction_ax.set_xlabel(_math_label(application_domain_label))
    prediction_ax.set_ylabel(_math_label(observation_label))
    prediction_ax.set_title("External validation against calibration posterior")
    prediction_ax.grid(True, alpha=0.3)
    prediction_ax.legend()

    prior_handle = None
    for index, (parameter_ax, parameter_name) in enumerate(
        zip(parameter_axes, parameter_names)
    ):
        prior_scatter = parameter_ax.scatter(
            np.zeros(len(prior_parameters)),
            prior_parameters[:, index],
            color="0.45",
            marker="o",
            s=20,
            alpha=0.65,
        )
        if prior_handle is None:
            prior_handle = prior_scatter

        for x_value in unique_external_x:
            rows = x_external == x_value
            posterior_scatter = parameter_ax.scatter(
                np.ones(np.count_nonzero(rows)),
                (external_parameters + parameter_corrections)[rows, index],
                color="tab:orange",
                marker=external_markers[x_value],
                s=42,
                alpha=0.85,
                edgecolors="black" if external_markers[x_value] != "x" else None,
                linewidths=0.6,
            )
        parameter_ax.set_xticks([0, 1])
        parameter_ax.set_xticklabels(["Prior", "Posterior"], rotation=30)
        parameter_ax.set_ylabel("Parameter value")
        parameter_ax.set_title(_math_label(parameter_name))
        parameter_ax.grid(True, axis="y", alpha=0.3)

    legend_handles = [prior_handle] + corrected_handles
    legend_labels = [r"Prior $\theta$"] + [
        f"Corrected {simulation_set_label} at {_math_label(application_domain_label)}={x_value:g}"
        for x_value in unique_external_x
    ]
    fig.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=min(1 + len(corrected_handles), 3),
        fontsize="large",
        frameon=False,
        markerscale=0.9,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    os.makedirs(figures_directory, exist_ok=True)
    path = os.path.join(figures_directory, filename)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved external validation figure to {path}")
    return path


def plot_emulator_prior_predictive(
    gp_eta,
    x_sim,
    y_sim,
    x_obs,
    y_obs,
    theta_reference_normalized,
    theta_reference_physical,
    domain_bounds,
    response_means,
    response_scales,
    domain_labels,
    response_labels,
    figures_directory,
    theta_labels=None,
    simulation_set_label="Simulation",
    observation_set_label="Observation",
    filename="emulator_prior_predictive.png",
    csv_filename="emulator_prior_predictive.csv",
    n_grid=200,
):
    """Plot the pre-calibration emulator at reference theta with raw data."""
    x_sim = np.asarray(x_sim, dtype=float)
    y_sim = np.asarray(y_sim, dtype=float)
    x_obs = np.asarray(x_obs, dtype=float)
    y_obs = np.asarray(y_obs, dtype=float)
    if x_sim.ndim == 1:
        x_sim = x_sim[:, None]
    if x_obs.ndim == 1:
        x_obs = x_obs[:, None]
    if y_sim.ndim == 1:
        y_sim = y_sim[:, None]
    if y_obs.ndim == 1:
        y_obs = y_obs[:, None]
    theta_reference_normalized = np.asarray(
        theta_reference_normalized, dtype=float
    ).reshape(-1)
    theta_reference_physical = np.asarray(
        theta_reference_physical, dtype=float
    ).reshape(-1)
    domain_bounds = np.asarray(domain_bounds, dtype=float)
    response_means = np.asarray(response_means, dtype=float).reshape(-1)
    response_scales = np.asarray(response_scales, dtype=float).reshape(-1)

    n_domain = x_sim.shape[1]
    n_responses = y_sim.shape[1]
    if x_obs.shape[1] != n_domain or domain_bounds.shape != (n_domain, 2):
        raise ValueError("Simulation, observation, and domain dimensions must match")
    if y_obs.shape[1] != n_responses:
        raise ValueError("Simulation and observation response counts must match")
    if len(response_means) != n_responses or len(response_scales) != n_responses:
        raise ValueError("Response scales must match the response count")
    if len(response_labels) != n_responses or len(domain_labels) != n_domain:
        raise ValueError("Axis labels must match their data dimensions")
    if len(theta_reference_normalized) != len(theta_reference_physical):
        raise ValueError("Normalized and physical reference theta must match")
    if theta_labels is None:
        theta_labels = [
            f"theta{index + 1}"
            for index in range(len(theta_reference_physical))
        ]
    if len(theta_labels) != len(theta_reference_physical):
        raise ValueError("theta_labels must match the theta reference")
    if np.any(response_scales <= 0):
        raise ValueError("Response scales must be positive")
    if n_grid < 2:
        raise ValueError("n_grid must be at least two")

    domain_ranges = domain_bounds[:, 1] - domain_bounds[:, 0]
    if np.any(domain_ranges <= 0):
        raise ValueError("Each application-domain coordinate must have a positive range")
    if n_domain > 1:
        contexts = np.unique(np.round(x_obs[:, 1:], decimals=12), axis=0)
    else:
        contexts = np.empty((1, 0), dtype=float)

    context_colors = plt.get_cmap("viridis")(
        np.linspace(0.15, 0.85, len(contexts))
    )
    x_grid = np.linspace(domain_bounds[0, 0], domain_bounds[0, 1], n_grid)
    figure, axes = plt.subplots(
        n_responses,
        1,
        figsize=(9, max(4.5, 3.8 * n_responses)),
        squeeze=False,
        sharex=True,
    )
    csv_rows = []
    theta_description = ", ".join(
        f"{_math_label(label)}={value:.4g}"
        for label, value in zip(
            theta_labels, theta_reference_physical
        )
    )

    for response_index, axis in enumerate(axes[:, 0]):
        axis.scatter(
            x_sim[:, 0],
            y_sim[:, response_index],
            color="0.55",
            alpha=0.25,
            s=18,
            label=simulation_set_label,
            zorder=1,
        )
        for context_index, context in enumerate(contexts):
            context_mask = (
                np.ones(len(x_obs), dtype=bool)
                if n_domain == 1
                else np.all(
                    np.isclose(x_obs[:, 1:], context, rtol=0.0, atol=1e-10),
                    axis=1,
                )
            )
            context_label = ", ".join(
                f"{label}={value:.4g}"
                for label, value in zip(domain_labels[1:], context)
            )
            if context_label:
                context_label = f" ({context_label})"
            color = context_colors[context_index]
            axis.scatter(
                x_obs[context_mask, 0],
                y_obs[context_mask, response_index],
                color=[color],
                edgecolor="black",
                linewidth=0.5,
                s=42,
                label=f"{observation_set_label}{context_label}",
                zorder=4,
            )

            domain_grid = np.tile(
                np.concatenate(([0.0], context)),
                (n_grid, 1),
            )
            domain_grid[:, 0] = x_grid
            domain_grid_normalized = (
                domain_grid - domain_bounds[:, 0]
            ) / domain_ranges
            theta_grid = np.tile(
                theta_reference_normalized, (n_grid, 1)
            )
            emulator_inputs = np.hstack((domain_grid_normalized, theta_grid))
            prediction_mean, prediction_std = gp_eta.predict(
                emulator_inputs,
                return_std=True,
            )
            prediction_mean = np.asarray(prediction_mean, dtype=float)
            prediction_std = np.asarray(prediction_std, dtype=float)
            if prediction_mean.ndim == 1:
                prediction_mean = prediction_mean[:, None]
            if prediction_std.ndim == 1:
                prediction_std = prediction_std[:, None]

            mean_physical = (
                prediction_mean[:, response_index] * response_scales[response_index]
                + response_means[response_index]
            )
            std_physical = (
                prediction_std[:, response_index] * response_scales[response_index]
            )
            lower = mean_physical - 2.0 * std_physical
            upper = mean_physical + 2.0 * std_physical
            axis.plot(
                x_grid,
                mean_physical,
                color=color,
                linewidth=2,
                label=f"Emulator mean{context_label}",
                zorder=3,
            )
            axis.fill_between(
                x_grid,
                lower,
                upper,
                color=color,
                alpha=0.18,
                label="Emulator mean ±2 SD" if context_index == 0 else None,
                zorder=2,
            )
            for grid_index in range(n_grid):
                row = {
                    label: value
                    for label, value in zip(domain_labels, domain_grid[grid_index])
                }
                row.update({
                    "response": response_labels[response_index],
                    "theta_reference_physical": json.dumps(
                        theta_reference_physical.tolist()
                    ),
                    "emulator_mean": mean_physical[grid_index],
                    "emulator_std": std_physical[grid_index],
                    "emulator_variance": std_physical[grid_index] ** 2,
                    "lower_95": lower[grid_index],
                    "upper_95": upper[grid_index],
                })
                csv_rows.append(row)

        axis.set_ylabel(_math_label(response_labels[response_index]))
        axis.set_title(f"{_math_label(response_labels[response_index])} at reference θ")
        axis.grid(True, alpha=0.25)
        axis.legend(fontsize="small", ncol=2)

    axes[-1, 0].set_xlabel(_math_label(domain_labels[0]))
    figure.suptitle(
        f"Pre-calibration emulator at reference θ ({theta_description})",
        y=1.01,
    )
    figure.tight_layout()
    os.makedirs(figures_directory, exist_ok=True)
    path = os.path.join(figures_directory, filename)
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    pd.DataFrame(csv_rows).to_csv(
        os.path.join(figures_directory, csv_filename),
        index=False,
    )
    print(f"Saved emulator prior predictive figure to {path}")
    return path


def generate_rawData_figure(
    model_data,
    obs_data,
    figures_directory,
    observation_set_label="Observation",
    simulation_set_label="Simulation",
    theta_labels=None,
    application_domain_label=None,
    observation_label=None,
    output_index=0,
    filename=None,
):
    """
    Create subplots for each theta parameter showing:
    - X-axis: application domain (x values)
    - Y-axis: calibration metric (y values)
    - Point color: theta parameter value
    - Observed data points
    """
    
    model_x_columns = [col for col in model_data.columns if col.startswith('x_')]
    model_y_columns = [col for col in model_data.columns if col.startswith('y_')]
    observation_x_columns = [col for col in obs_data.columns if col.startswith('x_')] if obs_data is not None else []
    observation_y_columns = [col for col in obs_data.columns if col.startswith('xi_')] if obs_data is not None else []
    
    theta_columns = [col for col in model_data.columns if col.startswith('theta_')]
    
    if not model_x_columns or not model_y_columns or not theta_columns:
        print("Missing required columns (x_, y_, or theta_)")
        return
    
    if not 0 <= output_index < len(model_y_columns):
        raise ValueError("output_index is outside the simulator output columns")
    if observation_y_columns and output_index >= len(observation_y_columns):
        raise ValueError("Simulator and observation output counts differ")
    y_col = model_y_columns[output_index]
    obs_y_col = observation_y_columns[output_index] if observation_y_columns else None
    x_col = model_x_columns[0]
    
    if theta_labels is None:
        theta_labels = [column.replace("theta_", "") for column in theta_columns]
    if len(theta_labels) != len(theta_columns):
        raise ValueError("theta_labels must match the theta column count")
    application_domain_label = application_domain_label or x_col
    observation_label = observation_label or y_col

    # Use a fixed three-column layout for consistent publication figures.
    n_theta = len(theta_columns)
    n_cols = 3
    n_rows = int(np.ceil(n_theta / n_cols))
    
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(5.4 * n_cols, 4.2 * n_rows),
        squeeze=False,
    )
    axes = np.atleast_1d(axes).flatten()
    
    for idx, theta_col in enumerate(theta_columns):
        ax = axes[idx]
        
        # Scatter plot colored by theta parameter value
        scatter = ax.scatter(model_data[x_col], model_data[y_col], 
                            c=model_data[theta_col], cmap='viridis', 
                            alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
        
        # Plot observed data
        if obs_data is not None and obs_y_col and obs_y_col in obs_data.columns and observation_x_columns and observation_x_columns[0] in obs_data.columns:
            ax.scatter(
                obs_data[observation_x_columns[0]],
                obs_data[obs_y_col],
                color='red',
                label=f'{observation_set_label} data',
                alpha=0.8,
                s=30,
                edgecolors='black',
            )
        
        ax.set_xlabel(_math_label(application_domain_label))
        ax.set_ylabel(_math_label(observation_label))
        ax.set_title(
            f"{_math_label(observation_label)} colored by "
            f"{_math_label(theta_labels[idx])}"
        )
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        # Add colorbar for each subplot
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label(_math_label(theta_labels[idx]))
    
    # Hide unused subplots
    for idx in range(n_theta, len(axes)):
        axes[idx].set_visible(False)
    
    plt.tight_layout()
    # plt_path = os.path.join(figures_directory, f'rawData_theta_parameters.png')
    # # plt.savefig(plt_path, dpi=150)
    # # print(f'Saved raw data figure to {plt_path}')
    # plt.close()
    # plt.show()
    plt_path = os.path.join(figures_directory, filename or f'rawData_theta_parameters.png')
    plt.savefig(plt_path, dpi=150)
    print(f'Saved raw data figure to {plt_path}')
    plt.close()

def plot_delta_acceptance_trajectory(accept_trace, window=50, figures_directory=None):
    """
    Plot acceptance-rate trajectories for each discrepancy GP delta_k.

    Parameters
    ----------
    accept_trace : list of lists
        accept_trace[k][t] = 1 if delta_k accepted at iteration t, else 0

    window : int
        Rolling window size for smoothing acceptance rates

    Output
    ------
    Displays a trajectory plot of rolling acceptance rates.
    """

    n_delta = len(accept_trace)

    plt.figure(figsize=(10, 6))

    for k in range(n_delta):
        accepts = np.array(accept_trace[k])

        # Rolling acceptance rate
        rolling = np.convolve(
            accepts,
            np.ones(window) / window,
            mode="valid"
        )

        plt.plot(
            rolling,
            label=f"delta[{k}]"
        )

    plt.axhline(0.25, linestyle="--", label="Target ~0.25")
    plt.axhline(0.50, linestyle="--", label="Target ~0.50")

    plt.xlabel("Iteration")
    plt.ylabel(f"Rolling Acceptance Rate (window={window})")
    plt.title("Delta GP Acceptance Rate Trajectories")
    plt.legend()
    plt.grid(True)
    # plt.show()
    plt_path = os.path.join(figures_directory, f"delta_acceptance_trajectory.png")
    plt.savefig(plt_path, dpi=150)
    print(f"Saved delta acceptance trajectory figure to {plt_path}")
    plt.close()


def plot_ib_mcmc_diagnostics(
    hyperparameter_trace,
    hyperparameter_priors,
    parameter_labels,
    accept_trace,
    step_size_trace,
    burn_in,
    figures_directory,
    filename="mcmc_diagnostics.png",
    acceptance_window=50,
    target_acceptance=0.35,
    hyperparameter_labels=None,
    acceptance_labels=None,
    step_size_labels=None,
    hyperparameters_fixed=False,
    hyperparameter_fields=None,
):
    """Plot GP hyperparameters, field acceptance, and proposal scales together."""
    trace = np.asarray(hyperparameter_trace, dtype=float)
    if trace.ndim != 3 or trace.shape[2] not in (2, 3):
        raise ValueError(
            "hyperparameter_trace must have shape (steps, groups, 2 or 3)"
        )
    n_states, n_hyperparameter_groups, _ = trace.shape
    n_iterations = n_states - 1
    if n_hyperparameter_groups == 0:
        raise ValueError("At least one kappa hyperparameter trace is required")
    hyperparameter_labels = (
        list(parameter_labels)
        if hyperparameter_labels is None
        else list(hyperparameter_labels)
    )
    acceptance_labels = (
        list(parameter_labels)
        if acceptance_labels is None
        else list(acceptance_labels)
    )
    step_size_labels = (
        list(parameter_labels)
        if step_size_labels is None
        else list(step_size_labels)
    )
    if (
        len(hyperparameter_labels) != n_hyperparameter_groups
        or len(hyperparameter_priors) != n_hyperparameter_groups
    ):
        raise ValueError("Labels and hyperpriors must match the trace groups")

    step_sizes = np.asarray(step_size_trace, dtype=float)
    if step_sizes.shape != (n_states, len(step_size_labels)):
        raise ValueError(
            "step_size_trace must match the step-size labels and trace length"
        )
    if len(accept_trace) != len(acceptance_labels) or any(
        len(values) != n_iterations for values in accept_trace
    ):
        raise ValueError("Each acceptance trace must match the MCMC iteration count")
    burn_in = int(burn_in)
    if burn_in < 0 or burn_in > n_iterations:
        raise ValueError("burn_in must be between zero and the iteration count")

    hyperparameter_fields = (
        [
            ("ell_prior", r"$\rho$"),
            ("var_prior", r"$\sigma^2$"),
        ]
        if hyperparameter_fields is None and trace.shape[2] == 2
        else hyperparameter_fields
    )
    if hyperparameter_fields is None:
        hyperparameter_fields = [
            ("ell_prior", r"$\ell$"),
            ("var_prior", r"$s^2$"),
            ("tau_var_prior", r"$\tau^2$"),
        ]
    if len(hyperparameter_fields) != trace.shape[2]:
        raise ValueError("Hyperparameter fields must match the trace columns")
    n_columns = len(hyperparameter_fields)
    n_rows = n_hyperparameter_groups + 2
    fig = plt.figure(figsize=(
        6.5 * n_columns,
        max(7, 2.6 * n_hyperparameter_groups + 5),
    ))
    grid = fig.add_gridspec(
        n_rows,
        n_columns,
        height_ratios=[1] * n_hyperparameter_groups + [1.25, 1.0],
        hspace=0.5,
        wspace=0.3,
    )
    iterations = np.arange(n_states)

    for group in range(n_hyperparameter_groups):
        prior = hyperparameter_priors[group]
        for column, (prior_name, name) in enumerate(hyperparameter_fields):
            ax = fig.add_subplot(grid[group, column])
            prior_parameters = prior[prior_name]
            mu = float(prior_parameters["mu"])
            sigma = float(prior_parameters["sigma"])
            lower = np.exp(mu - 1.96 * sigma)
            upper = np.exp(mu + 1.96 * sigma)
            median = np.exp(mu)
            ax.axhspan(
                lower,
                upper,
                color="tab:orange",
                alpha=0.16,
                label="95% hyperprior interval",
            )
            ax.axhline(
                median,
                color="tab:orange",
                linestyle="--",
                label="Hyperprior median",
            )
            ax.plot(
                iterations,
                trace[:, group, column],
                color="tab:blue",
                linewidth=1.0,
                label=(
                    "Fixed value"
                    if hyperparameters_fixed
                    else "MCMC state"
                ),
            )
            ax.axhline(
                trace[0, group, column],
                color="black",
                linestyle=":",
                label="Initial value",
            )
            ax.axvspan(0, burn_in, color="0.5", alpha=0.08)
            ax.axvline(
                burn_in,
                color="tab:red",
                linestyle="--",
                label="Burn-in end",
            )
            ax.set_yscale("log")
            ax.set_xlim(0, max(n_iterations, 1))
            ax.set_xlabel("MCMC iteration")
            ax.set_ylabel(name)
            ax.set_title(f"{_math_label(hyperparameter_labels[group])}: {name}")
            ax.grid(True, alpha=0.25)
            if group == 0 and column == 0:
                ax.legend(loc="best", fontsize="small")

    acceptance_axis = fig.add_subplot(grid[n_hyperparameter_groups, :])
    window = max(1, int(acceptance_window))
    for group, values in enumerate(accept_trace):
        accepts = np.asarray(values, dtype=float)
        cumulative = np.concatenate(([0.0], np.cumsum(accepts)))
        rolling = np.empty(n_iterations, dtype=float)
        for index in range(n_iterations):
            stop = index + 1
            start = max(0, stop - window)
            rolling[index] = (
                cumulative[stop] - cumulative[start]
            ) / (stop - start)
        acceptance_axis.plot(
            np.arange(1, n_iterations + 1),
            rolling,
            label=_math_label(acceptance_labels[group]),
        )
    acceptance_axis.axhline(
        target_acceptance,
        color="black",
        linestyle=":",
        label=f"Target {target_acceptance:.2f}",
    )
    acceptance_axis.axvspan(0, burn_in, color="0.5", alpha=0.08)
    acceptance_axis.axvline(
        burn_in, color="tab:red", linestyle="--", label="Burn-in end"
    )
    acceptance_axis.set_xlim(0, max(n_iterations, 1))
    acceptance_axis.set_ylim(0, 1)
    acceptance_axis.set_xlabel("MCMC iteration")
    acceptance_axis.set_ylabel(f"Rolling acceptance ({window} iterations)")
    acceptance_axis.set_title("Sampler block acceptance")
    acceptance_axis.grid(True, alpha=0.25)
    acceptance_axis.legend(
        loc="best",
        ncol=min(len(acceptance_labels) + 2, 5),
        fontsize="small",
    )

    step_axis = fig.add_subplot(grid[n_hyperparameter_groups + 1, :])
    for group in range(len(step_size_labels)):
        step_axis.step(
            iterations,
            step_sizes[:, group],
            where="post",
            label=_math_label(step_size_labels[group]),
        )
    step_axis.axvspan(0, burn_in, color="0.5", alpha=0.08)
    step_axis.axvline(
        burn_in, color="tab:red", linestyle="--", label="Burn-in end"
    )
    step_axis.set_xlim(0, max(n_iterations, 1))
    step_axis.set_xlabel("MCMC iteration")
    step_axis.set_ylabel("Proposal step size")
    step_axis.set_title("Proposal scale")
    step_axis.grid(True, alpha=0.25)
    step_axis.legend(
        loc="best", ncol=min(len(step_size_labels) + 1, 5), fontsize="small"
    )

    fig.suptitle(
        "IB MCMC diagnostics"
        + (" (shared GP hyperparameters fixed)" if hyperparameters_fixed else "")
    )
    os.makedirs(figures_directory, exist_ok=True)
    path = os.path.join(figures_directory, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved IB MCMC diagnostics figure to {path}")
    return path


def plot_delta_jump_sizes(delta_chain, figures_directory=None):
    """
    Plot jump magnitudes ||delta^(t) - delta^(t-1)|| for each delta_k.

    Parameters
    ----------
    delta_chain : array
        Shape (Nmcmc, dtheta, n_obs)
        Stored delta latent fields across iterations.

    Output
    ------
    Line plot of jump norms for each discrepancy GP.
    """

    Nmcmc, dtheta, n_obs = delta_chain.shape

    plt.figure(figsize=(10, 6))

    for k in range(dtheta):

        # difference between successive iterations
        diffs = delta_chain[1:, k, :] - delta_chain[:-1, k, :]

        # norm of each jump
        jump_norms = np.linalg.norm(diffs, axis=1)

        plt.plot(jump_norms, label=f"delta[{k}] jump size")

    plt.xlabel("Iteration")
    plt.ylabel(r"$\|\delta^{(t)} - \delta^{(t-1)}\|$")
    plt.title("Delta GP Jump Magnitudes (Mixing Diagnostic)")
    plt.legend()
    plt.grid(True)
    # plt.show()
    plt_path = os.path.join(figures_directory, f"delta_jump_sizes.png")
    plt.savefig(plt_path, dpi=150)
    print(f"Saved delta jump size figure to {plt_path}")
    plt.close()


def plot_ib_noise_update_diagnostic(
    sigma2_chain,
    delta_chain,
    x_obs,
    y_obs,
    theta,
    gp_eta,
    eta_predict_fn,
    burn_in,
    figures_directory,
    filename="noise_update_diagnostic.png",
    max_residual_draws=400,
    parameter_labels=None,
    response_labels=None,
):
    """Plot residual-noise draws against fitted residual and kappa scales.

    Residual diagnostics are evaluated on at most ``max_residual_draws`` evenly
    spaced iterations to limit repeated emulator predictions for long chains.
    """
    sigma2_chain = np.asarray(sigma2_chain, dtype=float)
    delta_chain = np.asarray(delta_chain, dtype=float)
    x_obs = np.asarray(x_obs, dtype=float)
    y_obs = np.asarray(y_obs, dtype=float)
    if y_obs.ndim == 1:
        y_obs = y_obs[:, None]
    theta = np.asarray(theta, dtype=float).reshape(-1)
    if sigma2_chain.ndim == 1:
        sigma2_chain = sigma2_chain[:, None]
    if sigma2_chain.ndim != 2 or delta_chain.ndim != 3:
        raise ValueError("sigma2_chain and delta_chain have invalid dimensions")
    if delta_chain.shape[0] != len(sigma2_chain):
        raise ValueError("sigma2_chain and delta_chain must have equal lengths")
    if y_obs.ndim != 2 or delta_chain.shape[1] != len(theta) or delta_chain.shape[2] != len(y_obs):
        raise ValueError("theta, observations, and kappa fields must align")
    if x_obs.shape[0] != len(y_obs):
        raise ValueError("x_obs and y_obs must have equal lengths")
    if sigma2_chain.shape[1] != y_obs.shape[1]:
        raise ValueError("sigma2_chain must have one column per response")
    labels = (
        [f"Response {index + 1}" for index in range(y_obs.shape[1])]
        if response_labels is None else list(response_labels)
    )
    if len(labels) != y_obs.shape[1]:
        raise ValueError("response_labels must match the response count")
    if np.any(~np.isfinite(sigma2_chain)) or np.any(sigma2_chain <= 0):
        raise ValueError("sigma2_chain must contain finite positive values")
    burn_in = int(burn_in)
    if burn_in < 0 or burn_in >= len(sigma2_chain):
        raise ValueError("burn_in must be within the saved chain")

    n_iterations, n_parameters, _ = delta_chain.shape
    draw_indices = np.unique(np.linspace(
        burn_in, n_iterations - 1,
        min(max(int(max_residual_draws), 1), n_iterations - burn_in),
        dtype=int,
    ))
    residual_rms = np.empty((len(draw_indices), y_obs.shape[1]))
    emulator_sd_rms = np.empty_like(residual_rms)
    for draw_position, iteration in enumerate(draw_indices):
        residuals = np.empty_like(y_obs)
        emulator_variances = np.empty_like(y_obs)
        for observation_index in range(len(y_obs)):
            mean, variance = eta_predict_fn(
                x_obs[observation_index],
                theta + delta_chain[iteration, :, observation_index],
                gp_eta,
            )
            residuals[observation_index] = (
                y_obs[observation_index] - np.asarray(mean).reshape(-1)
            )
            emulator_variances[observation_index] = np.maximum(
                np.asarray(variance).reshape(-1), 0.0
            )
        residual_rms[draw_position] = np.sqrt(np.mean(residuals**2, axis=0))
        emulator_sd_rms[draw_position] = np.sqrt(np.mean(emulator_variances, axis=0))

    iterations = np.arange(n_iterations)
    if y_obs.shape[1] > 1:
        n_responses = y_obs.shape[1]
        fig, axes = plt.subplots(
            n_responses, 2,
            figsize=(14, max(5.0, 3.8 * n_responses)),
            squeeze=False, sharex="col",
        )
        for channel in range(n_responses):
            axes[channel, 0].plot(
                iterations, np.sqrt(sigma2_chain[:, channel]),
                color="tab:red", lw=0.9, label=r"noise SD $\sqrt{\sigma^2}$",
            )
            axes[channel, 0].plot(draw_indices, residual_rms[:, channel], color="black", label="residual RMS")
            axes[channel, 0].plot(draw_indices, emulator_sd_rms[:, channel], color="tab:blue", label="emulator SD RMS")
            axes[channel, 0].set_ylabel(f"{labels[channel]}: SD")
            axes[channel, 0].set_title(f"{labels[channel]}: noise and residual scales")
            axes[channel, 0].grid(True, alpha=0.25)
            axes[channel, 0].legend(fontsize="small")
            axes[channel, 1].plot(
                iterations, np.sqrt(sigma2_chain[:, channel]),
                color="tab:red", lw=0.9, label="noise SD",
            )
            axes[channel, 1].plot(
                draw_indices,
                np.sqrt(sigma2_chain[draw_indices, channel] + emulator_sd_rms[:, channel]**2),
                color="tab:purple", lw=1.0, ls="--", label="combined noise + emulator SD",
            )
            axes[channel, 1].set_ylabel(f"{labels[channel]}: SD")
            axes[channel, 1].set_title(f"{labels[channel]}: combined predictive error scale")
            axes[channel, 1].grid(True, alpha=0.25)
            axes[channel, 1].legend(fontsize="small")
        axes[-1, 0].set_xlabel("MCMC iteration")
        axes[-1, 1].set_xlabel("MCMC iteration")
        fig.suptitle("Residual-noise update by response channel")
        fig.tight_layout()
        os.makedirs(figures_directory, exist_ok=True)
        path = os.path.join(figures_directory, filename)
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"Saved residual-noise diagnostic to {path}")
        return path


def plot_recovered_kappa_surface(
    coordinate_1,
    coordinate_2,
    kappa_surface_mean,
    observation_domain,
    observation_kappa_mean,
    domain_labels,
    kappa_labels,
    figures_directory,
    filename="kappa_recovered_surface.png",
    logarithmic_coordinate_1=False,
):
    """Plot posterior-mean kappa fields as 3D surfaces over a 2D domain."""
    coordinate_1 = np.asarray(coordinate_1, dtype=float)
    coordinate_2 = np.asarray(coordinate_2, dtype=float)
    kappa_surface_mean = np.asarray(kappa_surface_mean, dtype=float)
    observation_domain = np.asarray(observation_domain, dtype=float)
    observation_kappa_mean = np.asarray(observation_kappa_mean, dtype=float)
    if len(domain_labels) != 2:
        raise ValueError("Recovered kappa surfaces require two domain labels")
    if kappa_surface_mean.ndim == 1:
        kappa_surface_mean = kappa_surface_mean[None, :]
    n_parameters = kappa_surface_mean.shape[0]
    if len(kappa_labels) != n_parameters:
        raise ValueError("kappa_labels must match the number of kappa fields")
    expected_grid_size = len(coordinate_1) * len(coordinate_2)
    if kappa_surface_mean.shape != (n_parameters, expected_grid_size):
        raise ValueError("kappa_surface_mean does not match the requested grid")
    if observation_kappa_mean.shape != (n_parameters, len(observation_domain)):
        raise ValueError("observation_kappa_mean must match parameters and observations")

    surface_shape = (len(coordinate_2), len(coordinate_1))
    display_x = (
        np.log10(coordinate_1) if logarithmic_coordinate_1 else coordinate_1
    )
    mesh_x, mesh_y = np.meshgrid(display_x, coordinate_2, indexing="xy")
    surfaces = kappa_surface_mean.reshape((n_parameters, *surface_shape))
    maximum = max(float(np.max(np.abs(surfaces))), 1e-12)
    figure = plt.figure(figsize=(8.4 * n_parameters, 7.0))
    for parameter in range(n_parameters):
        axis = figure.add_subplot(1, n_parameters, parameter + 1, projection="3d")
        surface = axis.plot_surface(
            mesh_x,
            mesh_y,
            surfaces[parameter],
            cmap="coolwarm",
            vmin=-maximum,
            vmax=maximum,
            linewidth=0,
            antialiased=True,
            alpha=0.9,
        )
        obs_x = observation_domain[:, 0]
        if logarithmic_coordinate_1:
            obs_x = np.log10(obs_x)
        axis.scatter(
            obs_x,
            observation_domain[:, 1],
            observation_kappa_mean[parameter],
            color="black",
            s=24,
            depthshade=False,
            label="Posterior mean at observations",
        )
        if logarithmic_coordinate_1:
            axis.set_xticks(np.log10(coordinate_1[::max(1, len(coordinate_1) // 5)]))
            axis.set_xticklabels([
                f"{value:.3g}"
                for value in coordinate_1[::max(1, len(coordinate_1) // 5)]
            ])
            axis.set_xlabel(f"{domain_labels[0]} (log scale)", labelpad=9)
        else:
            axis.set_xlabel(domain_labels[0], labelpad=9)
        axis.set_ylabel(domain_labels[1], labelpad=9)
        axis.set_zlabel(_math_label(kappa_labels[parameter]), labelpad=8)
        axis.set_title(f"Posterior mean {_math_label(kappa_labels[parameter])}")
        axis.view_init(elev=26, azim=-135)
        axis.legend(loc="upper left", fontsize="small")
        figure.colorbar(
            surface, ax=axis, shrink=0.68, pad=0.12,
            label=_math_label(kappa_labels[parameter]),
        )
    figure.subplots_adjust(wspace=0.12, top=0.9)
    os.makedirs(figures_directory, exist_ok=True)
    path = os.path.join(figures_directory, filename)
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved recovered kappa surface figure to {path}")
    return path

    sigma2_chain = sigma2_chain[:, 0]
    residual_rms = residual_rms[:, 0]
    emulator_sd_rms = emulator_sd_rms[:, 0]
    y_obs = y_obs[:, 0]

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    axes[0].plot(iterations, np.sqrt(sigma2_chain), color="tab:red", lw=0.9,
                 alpha=0.8, label=r"noise SD $\sqrt{\sigma^2}$")
    axes[0].plot(draw_indices, residual_rms, color="black", lw=1.1,
                 label="observation residual RMS")
    axes[0].plot(draw_indices, emulator_sd_rms, color="tab:blue", lw=1.0,
                 label="emulator predictive SD RMS")
    axes[0].plot(
        draw_indices,
        np.sqrt(sigma2_chain[draw_indices] + emulator_sd_rms**2),
        color="tab:purple", lw=1.0, ls="--",
        label="combined noise + emulator SD RMS",
    )
    axes[0].set_ylabel("Response scale (normalized units)")
    axes[0].set_title("Residual-noise update and fitted residual scale")
    axes[0].legend(ncol=2, fontsize="small")
    axes[0].grid(True, alpha=0.25)

    labels = (
        [rf"$\kappa_{{{index + 1}}}$" for index in range(n_parameters)]
        if parameter_labels is None else list(parameter_labels)
    )
    if len(labels) != n_parameters:
        raise ValueError("parameter_labels must match the kappa field count")
    for parameter_index, label in enumerate(labels):
        field_rms = np.sqrt(np.mean(
            delta_chain[:, parameter_index, :] ** 2, axis=1
        ))
        axes[1].plot(
            iterations, field_rms, lw=0.9,
            label=f"{_math_label(label)} RMS",
        )
    axes[1].set_ylabel("Kappa field RMS (normalized parameter units)")
    axes[1].set_xlabel("Iteration")
    axes[1].legend()
    axes[1].grid(True, alpha=0.25)
    for ax in axes:
        ax.axvspan(0, burn_in, color="0.8", alpha=0.35, label="burn-in")
        ax.axvline(burn_in, color="0.35", ls="--", lw=0.9)
    plt.tight_layout()
    path = os.path.join(figures_directory, filename)
    plt.savefig(path, dpi=160)
    plt.close(fig)
    print(f"Saved residual-noise diagnostic figure to {path}")
