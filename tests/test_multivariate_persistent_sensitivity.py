import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from frameworks.integrated_delta.functs import build_known_theta_field
from frameworks.integrated_delta.plottingFuncts import (
    _evaluate_sensitivity_reference,
    plot_posterior_predictive_check,
)
from generate_ib_multivariate_persistent_sensitivity import (
    CASE_FIELDS,
    JACOBIAN_CONFIG,
    generate_datasets,
    jacobian_sensitivities,
    kappa_truth,
    simulator_response,
)


class MultivariatePersistentSensitivityTests(unittest.TestCase):
    def test_posterior_predictive_plot_handles_two_domain_coordinates(self):
        observation_domain = np.column_stack((
            np.tile([1.0, 8.0], 5),
            np.repeat([0.5, 0.75, 1.0, 1.25, 1.5], 2),
        ))
        simulation_domain = np.array([
            [0.0, 0.5],
            [5.0, 1.0],
            [10.0, 1.5],
        ])
        observations = np.sum(observation_domain, axis=1)
        posterior_mean = observations - 0.1
        posterior_std = np.full(len(observations), 0.05)

        with tempfile.TemporaryDirectory() as directory:
            path = plot_posterior_predictive_check(
                observation_domain=observation_domain,
                observations=observations,
                simulation_domain=simulation_domain,
                simulations=np.sum(simulation_domain, axis=1),
                posterior_mean=posterior_mean,
                posterior_std=posterior_std,
                domain_labels=["x", "z"],
                figures_directory=directory,
                filename="posterior_predictive_check_physical.png",
                title="Physical posterior predictive check",
                x_axis_label="x (physical domain)",
                response_axis_label="y (physical)",
            )
            self.assertTrue(Path(path).is_file())
            self.assertGreater(Path(path).stat().st_size, 0)

    def test_jacobian_simulator_and_kappa_truth(self):
        domain = np.array([
            [0.0, 0.5],
            [2.5, 1.0],
            [5.0, 1.5],
            [7.5, 1.25],
        ])
        x, z = domain.T
        expected_j1 = 1.0 + 0.6 * np.sin(2.0 * np.pi * x / 10.0)
        expected_j2 = z * (
            1.0 - 0.6 * np.sin(2.0 * np.pi * x / 10.0)
        )
        jacobian = jacobian_sensitivities(domain)
        np.testing.assert_allclose(jacobian, np.column_stack((expected_j1, expected_j2)))
        self.assertGreater(float(jacobian[:, 0].min()), 0.0)
        self.assertGreater(float(jacobian[:, 1].min()), 0.0)

        theta = np.column_stack((np.ones(len(domain)), 2.0 * np.ones(len(domain))))
        np.testing.assert_allclose(
            simulator_response(domain, theta),
            expected_j1 + 2.0 * expected_j2 + 0.2 * x,
        )
        np.testing.assert_allclose(
            kappa_truth("separable_kappa", domain)[:, 0],
            0.5 + 0.8 * np.sin(x),
        )
        np.testing.assert_allclose(
            kappa_truth("separable_kappa", domain)[:, 1],
            0.75 - 0.6 * np.cos(0.7 * x),
        )

        confounded = kappa_truth("jacobian_confounded_kappa", domain)
        np.testing.assert_allclose(
            confounded[:, 0], 0.5 + 0.3 * expected_j2 / expected_j1
        )
        np.testing.assert_allclose(confounded[:, 1], 0.75)
        custom = {
            "baseline": [0.0, 0.0],
            "domain_labels": ["x", "z"],
            "fields": CASE_FIELDS["jacobian_confounded_kappa"],
            "jacobians": JACOBIAN_CONFIG,
        }
        for parameter_index in range(2):
            np.testing.assert_allclose(
                build_known_theta_field(
                    "custom", custom, domain, parameter_index
                ),
                confounded[:, parameter_index],
            )

    def test_multivariate_references_follow_fixed_and_varying_coordinates(self):
        x_values = np.array([0.0, 2.5, 5.0, 7.5, 10.0])
        z_center = 1.2
        x_center = 5.0
        j2_reference = {
            "function": "sin",
            "coordinate": "x",
            "multiplier_coordinate": "z",
            "scale": -0.6,
            "offset": 1.0,
            "frequency": 2.0 * np.pi / 10.0,
        }
        along_x = _evaluate_sensitivity_reference(
            j2_reference,
            x_values,
            domain_index=0,
            domain_labels=["x", "z"],
            domain_center=[x_center, z_center],
        )
        along_z = _evaluate_sensitivity_reference(
            j2_reference,
            np.array([0.5, 0.75, 1.0, 1.25, 1.5]),
            domain_index=1,
            domain_labels=["x", "z"],
            domain_center=[x_center, z_center],
        )
        np.testing.assert_allclose(
            along_x,
            z_center * (
                1.0 - 0.6 * np.sin(2.0 * np.pi * x_values / 10.0)
            ),
        )
        np.testing.assert_allclose(
            along_z,
            np.array([0.5, 0.75, 1.0, 1.25, 1.5])
            * (1.0 - 0.6 * np.sin(2.0 * np.pi * x_center / 10.0)),
        )

    def test_generator_writes_five_z_levels_and_recoverable_truth(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "datasets"
            outputs = generate_datasets(
                root,
                n_observations=10,
                n_simulations=50,
                seed=47,
            )
            self.assertEqual(set(outputs), set(CASE_FIELDS))
            self.assertTrue((root / "jacobian_sensitivities.png").is_file())
            with (root / "jacobian_sensitivities.csv").open(
                encoding="utf-8", newline=""
            ) as stream:
                jacobian_rows = list(csv.DictReader(stream))
            self.assertEqual(len(jacobian_rows), 5 * 501)

            for case, case_dir in outputs.items():
                with (case_dir / "observationData" / "appDomain.txt").open(
                    encoding="utf-8", newline=""
                ) as stream:
                    observations = list(csv.DictReader(stream))
                z_values = np.array([float(row["z"]) for row in observations])
                self.assertEqual(np.unique(z_values).size, 5)
                self.assertTrue(np.all((z_values >= 0.5) & (z_values <= 1.5)))

                with (case_dir / "known_kappa.csv").open(
                    encoding="utf-8", newline=""
                ) as stream:
                    truth_rows = list(csv.DictReader(stream))
                domain = np.column_stack((
                    [float(row["x"]) for row in truth_rows],
                    [float(row["z"]) for row in truth_rows],
                ))
                kappa = kappa_truth(case, domain)
                np.testing.assert_allclose(
                    [float(row["kappa1"]) for row in truth_rows],
                    kappa[:, 0],
                )
                np.testing.assert_allclose(
                    [float(row["kappa2"]) for row in truth_rows],
                    kappa[:, 1],
                )

                config = json.loads(
                    (case_dir / "config.json").read_text(encoding="utf-8")
                )
                custom = config["cross_validation_settings"][
                    "known_theta_form_params"
                ]["custom"]
                self.assertEqual(custom["domain_labels"], ["x", "z"])
                baseline = np.asarray(custom["baseline"])
                for parameter_index in range(2):
                    recovered = build_known_theta_field(
                        "custom", custom, domain, parameter_index
                    ) - baseline[parameter_index]
                    np.testing.assert_allclose(recovered, kappa[:, parameter_index])
                self.assertTrue(
                    config["output_settings"]["figure_options"][
                        "emulator_sensitivity_profiles"
                    ]
                )
                self.assertTrue(
                    config["output_settings"]["figure_options"][
                        "kappa_confounding_trace"
                    ]
                )


if __name__ == "__main__":
    unittest.main()
