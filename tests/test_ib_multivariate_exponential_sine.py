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
)
from generate_ib_multivariate_exponential_sine import (
    CASE_FIELDS,
    JACOBIAN_CONFIG,
    Z_LEVELS,
    generate_datasets,
    jacobian_sensitivities,
    kappa_truth,
    simulator_response,
)


class MultivariateExponentialSineTests(unittest.TestCase):
    def test_configured_sensitivity_references_match_the_jacobian(self):
        x = np.array([0.0, 2.0, 6.0])
        z_value = 1.1
        x_reference_j1 = _evaluate_sensitivity_reference(
            JACOBIAN_CONFIG[0],
            x,
            domain_index=0,
            domain_labels=["x", "z"],
            domain_center=[3.0, z_value],
        )
        x_reference_j2 = _evaluate_sensitivity_reference(
            JACOBIAN_CONFIG[1],
            x,
            domain_index=0,
            domain_labels=["x", "z"],
            domain_center=[3.0, z_value],
        )
        np.testing.assert_allclose(x_reference_j1, np.exp(-0.3 * x))
        np.testing.assert_allclose(
            x_reference_j2,
            z_value * np.sin(2.0 * np.pi * x / 10.0),
        )

    def test_jacobian_and_simulator_match_requested_formulation(self):
        domain = np.array([
            [0.0, 0.9],
            [3.0, 1.1],
            [6.0, 0.9],
        ])
        x, z = domain.T
        expected_jacobian = np.column_stack((
            np.exp(-0.3 * x),
            z * np.sin(2.0 * np.pi * x / 10.0),
        ))
        np.testing.assert_allclose(
            jacobian_sensitivities(domain),
            expected_jacobian,
        )
        theta = np.array([
            [1.0, 2.0],
            [0.5, -1.0],
            [2.0, 0.25],
        ])
        expected_response = (
            theta[:, 0] * expected_jacobian[:, 0]
            + theta[:, 1] * expected_jacobian[:, 1]
            + 0.2 * x
        )
        np.testing.assert_allclose(
            simulator_response(domain, theta),
            expected_response,
        )

    def test_generated_datasets_use_exact_z_levels_and_recoverable_truth(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "datasets"
            outputs = generate_datasets(
                root,
                n_observations=10,
                n_simulations=20,
                seed=121,
            )
            self.assertEqual(set(outputs), set(CASE_FIELDS))
            self.assertTrue((root / "jacobian_sensitivities.png").is_file())
            with (root / "jacobian_sensitivities.csv").open(
                encoding="utf-8", newline=""
            ) as stream:
                jacobian_rows = list(csv.DictReader(stream))
            self.assertEqual(len(jacobian_rows), 2 * 501)

            for case, case_dir in outputs.items():
                with (case_dir / "modelData" / "appDomain.txt").open(
                    encoding="utf-8", newline=""
                ) as stream:
                    model_rows = list(csv.DictReader(stream))
                model_x = np.array([float(row["x"]) for row in model_rows])
                model_z = np.array([float(row["z"]) for row in model_rows])
                self.assertEqual((model_x.min(), model_x.max()), (0.0, 6.0))
                np.testing.assert_array_equal(np.unique(model_z), Z_LEVELS)

                with (case_dir / "observationData" / "appDomain.txt").open(
                    encoding="utf-8", newline=""
                ) as stream:
                    observation_rows = list(csv.DictReader(stream))
                observation_x = np.array([
                    float(row["x"]) for row in observation_rows
                ])
                observation_z = np.array([
                    float(row["z"]) for row in observation_rows
                ])
                self.assertEqual(
                    (observation_x.min(), observation_x.max()),
                    (0.0, 6.0),
                )
                np.testing.assert_array_equal(
                    np.unique(observation_z),
                    Z_LEVELS,
                )

                with (case_dir / "known_kappa.csv").open(
                    encoding="utf-8", newline=""
                ) as stream:
                    truth_rows = list(csv.DictReader(stream))
                domain = np.column_stack((
                    [float(row["x"]) for row in truth_rows],
                    [float(row["z"]) for row in truth_rows],
                ))
                truth = kappa_truth(case, domain)
                np.testing.assert_allclose(
                    [float(row["kappa1"]) for row in truth_rows],
                    truth[:, 0],
                )
                np.testing.assert_allclose(
                    [float(row["kappa2"]) for row in truth_rows],
                    truth[:, 1],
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
                    np.testing.assert_allclose(recovered, truth[:, parameter_index])

                self.assertEqual(custom["fields"], CASE_FIELDS[case])
                self.assertEqual(custom["jacobians"], JACOBIAN_CONFIG)
                self.assertTrue(
                    config["output_settings"]["figure_options"][
                        "mcmc_diagnostics"
                    ]
                )


if __name__ == "__main__":
    unittest.main()
