import csv

import numpy as np

from frameworks.integrated_delta.plottingFuncts import (
    plot_emulator_prior_predictive,
)


class LinearEmulator:
    def predict(self, inputs, return_std=False):
        mean = inputs[:, 0] + 2.0 * inputs[:, 1] + inputs[:, 2]
        std = np.full(len(inputs), 0.1)
        return (mean, std) if return_std else mean


def test_prior_predictive_plot_scales_gp_and_shows_observation_contexts(tmp_path):
    x_sim = np.array([
        [0.0, 0.5],
        [10.0, 1.5],
        [5.0, 0.9],
    ])
    y_sim = np.array([[11.0], [20.0], [15.0]])
    x_obs = np.array([[0.0, 0.9], [10.0, 0.9], [0.0, 1.1]])
    y_obs = np.array([[13.0], [17.0], [14.0]])

    path = plot_emulator_prior_predictive(
        gp_eta=LinearEmulator(),
        x_sim=x_sim,
        y_sim=y_sim,
        x_obs=x_obs,
        y_obs=y_obs,
        theta_reference_normalized=np.array([0.5]),
        theta_reference_physical=np.array([2.0]),
        domain_bounds=np.array([[0.0, 10.0], [0.5, 1.5]]),
        response_means=np.array([10.0]),
        response_scales=np.array([3.0]),
        domain_labels=["x", "z"],
        response_labels=["response"],
        figures_directory=tmp_path,
        n_grid=5,
    )

    assert (tmp_path / "emulator_prior_predictive.png").is_file()
    assert path.endswith("emulator_prior_predictive.png")
    with (tmp_path / "emulator_prior_predictive.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 10
    z_09 = [row for row in rows if np.isclose(float(row["z"]), 0.9)]
    z_11 = [row for row in rows if np.isclose(float(row["z"]), 1.1)]
    assert len(z_09) == len(z_11) == 5
    np.testing.assert_allclose(float(z_09[0]["emulator_mean"]), 13.9)
    np.testing.assert_allclose(float(z_11[0]["emulator_mean"]), 15.1)
    np.testing.assert_allclose(float(z_09[0]["emulator_std"]), 0.3)
    np.testing.assert_allclose(float(z_09[0]["emulator_variance"]), 0.09)
    np.testing.assert_allclose(
        float(z_09[0]["lower_95"]),
        float(z_09[0]["emulator_mean"]) - 0.6,
    )
