import csv

import numpy as np

from frameworks.integrated_delta.plottingFuncts import (
    plot_emulator_sensitivity_profiles,
)


class LinearEmulator:
    def predict(self, inputs):
        return inputs[:, 1] + 2.0 * inputs[:, 2]


def test_sensitivity_profile_scales_to_physical_units_and_saves_reference(
    tmp_path,
):
    emulator_inputs = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        [0.5, 0.25, 0.75],
    ])
    plot_path = plot_emulator_sensitivity_profiles(
        LinearEmulator(),
        emulator_inputs,
        n_domain=1,
        domain_labels=["x"],
        response_labels=["y"],
        theta_labels=["theta1", "theta2"],
        domain_bounds=np.array([[0.0, 10.0]]),
        theta_scales=np.array([2.0, 4.0]),
        response_scales=3.0,
        figures_directory=tmp_path,
        reference_sensitivities=[
            {
                "function": "sin",
                "scale": 0.6,
                "offset": 1.0,
                "frequency": 2.0 * np.pi / 10.0,
            },
            {"function": "cos", "scale": 1.5, "frequency": 0.0},
        ],
        n_grid=5,
    )

    assert plot_path.endswith("emulator_sensitivity_profiles.png")
    assert (tmp_path / "emulator_sensitivity_profiles.png").exists()
    with (tmp_path / "emulator_sensitivity_profiles.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    theta1_rows = [row for row in rows if row["parameter"] == "theta1"]
    theta2_rows = [row for row in rows if row["parameter"] == "theta2"]
    np.testing.assert_allclose(
        [float(row["emulator_sensitivity"]) for row in theta1_rows],
        1.5,
    )
    np.testing.assert_allclose(
        [float(row["emulator_sensitivity"]) for row in theta2_rows],
        1.5,
    )
    np.testing.assert_allclose(
        [float(row["analytical_sensitivity"]) for row in theta1_rows],
        1.0 + 0.6 * np.sin(
            2.0 * np.pi
            * np.asarray([float(row["x"]) for row in theta1_rows])
            / 10.0
        ),
    )


def test_sensitivity_profiles_handle_multiple_responses(tmp_path):
    class MultiOutputEmulator:
        def predict(self, inputs):
            return np.column_stack((
                inputs[:, 1] + inputs[:, 2],
                2.0 * inputs[:, 1] - inputs[:, 2],
            ))

    plot_emulator_sensitivity_profiles(
        MultiOutputEmulator(),
        np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]),
        n_domain=1,
        domain_labels=["x"],
        response_labels=["y1", "y2"],
        theta_labels=["theta1", "theta2"],
        domain_bounds=np.array([[0.0, 1.0]]),
        theta_scales=np.array([1.0, 1.0]),
        response_scales=np.array([2.0, 3.0]),
        figures_directory=tmp_path,
        n_grid=4,
    )

    with (tmp_path / "emulator_sensitivity_profiles.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    values = {
        (row["response"], row["parameter"]): float(row["emulator_sensitivity"])
        for row in rows
        if float(row["x"]) == 0.0
    }
    np.testing.assert_allclose(values[("y1", "theta1")], 2.0)
    np.testing.assert_allclose(values[("y1", "theta2")], 2.0)
    np.testing.assert_allclose(values[("y2", "theta1")], 6.0)
    np.testing.assert_allclose(values[("y2", "theta2")], -3.0)
