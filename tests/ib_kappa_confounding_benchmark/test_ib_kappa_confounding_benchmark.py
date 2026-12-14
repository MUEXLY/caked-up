import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "frameworks" / "integrated_delta"))

from frameworks.integrated_delta.functs import build_known_theta_field
from generate_ib_kappa_confounding_benchmark import (
    CASE_FIELDS,
    CASE_NAMES,
    JACOBIAN_CONFIG,
    Z_LEVELS,
    generate_datasets,
    jacobian_sensitivities,
    kappa_truth,
    simulator_response,
)


class IBKappaConfoundingBenchmarkTests(unittest.TestCase):
    def test_jacobian_ratio_fields_have_exact_expected_b_attribution(self):
        x_values = np.linspace(0.0, 10.0, 12)
        domain = np.asarray([
            [x, z] for z in Z_LEVELS for x in x_values
        ])
        jacobian = jacobian_sensitivities(domain)
        kappa = kappa_truth("strongly_confounded", domain)
        inverse = np.linalg.pinv(jacobian)

        b_from_kappa1 = inverse @ (jacobian[:, 0] * kappa[:, 0])
        b_from_kappa2 = inverse @ (jacobian[:, 1] * kappa[:, 1])
        self.assertAlmostEqual(b_from_kappa1[1], 0.30, places=12)
        self.assertAlmostEqual(b_from_kappa1[0], 0.0, places=12)
        self.assertAlmostEqual(b_from_kappa2[0], -0.25, places=12)
        self.assertAlmostEqual(b_from_kappa2[1], 0.0, places=12)

        control = kappa_truth("orthogonal_control", domain)
        control_b1 = inverse @ (jacobian[:, 0] * control[:, 0])
        control_b2 = inverse @ (jacobian[:, 1] * control[:, 1])
        self.assertAlmostEqual(control_b1[1], 0.0, places=12)
        self.assertAlmostEqual(control_b2[0], 0.0, places=12)

    def test_confounding_correction_is_observationally_a_theta_shift(self):
        domain = np.array([
            [0.0, 0.8],
            [2.0, 0.9],
            [4.0, 1.0],
            [7.0, 1.1],
            [10.0, 1.2],
        ])
        theta = np.array([
            [0.1, -0.4],
            [0.3, 0.2],
            [-0.5, 0.8],
            [1.0, -0.2],
            [-0.1, 0.6],
        ])
        kappa = kappa_truth("strongly_confounded", domain)
        shifted_theta = theta + np.array([-0.25, 0.30])
        np.testing.assert_allclose(
            simulator_response(domain, theta + kappa),
            simulator_response(domain, shifted_theta),
            atol=1e-14,
        )

    def test_generated_cases_include_ib_configs_and_reconstruct_truth(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "benchmark"
            outputs = generate_datasets(
                root,
                n_observations=10,
                n_simulations=20,
                seed=81,
            )
            self.assertEqual(set(outputs), set(CASE_NAMES))
            self.assertTrue((root / "README.md").is_file())
            self.assertTrue((root / "jacobian_sensitivities.png").is_file())
            self.assertAlmostEqual(
                json.loads(
                    (root / "strongly_confounded" / "dataset_metadata.json")
                    .read_text(encoding="utf-8")
                )["expected_off_diagonal_B"]["B21"],
                0.30,
            )

            for case, case_dir in outputs.items():
                with (case_dir / "known_kappa.csv").open(
                    encoding="utf-8", newline=""
                ) as stream:
                    truth_rows = list(csv.DictReader(stream))
                domain = np.column_stack((
                    [float(row["x"]) for row in truth_rows],
                    [float(row["z"]) for row in truth_rows],
                ))
                self.assertEqual(len(truth_rows), 10)
                np.testing.assert_array_equal(
                    np.unique(domain[:, 1]), Z_LEVELS
                )
                np.testing.assert_array_equal(
                    np.unique(domain[:, 0]), np.linspace(0.0, 10.0, 10)
                )
                with (case_dir / "modelData" / "modelPredictions.txt").open(
                    encoding="utf-8", newline=""
                ) as stream:
                    self.assertEqual(len(list(csv.DictReader(stream))), 20)
                expected_kappa = kappa_truth(case, domain)
                np.testing.assert_allclose(
                    np.column_stack((
                        [float(row["kappa1"]) for row in truth_rows],
                        [float(row["kappa2"]) for row in truth_rows],
                    )),
                    expected_kappa,
                )

                config = json.loads(
                    (case_dir / "config.json").read_text(encoding="utf-8")
                )
                custom = config["cross_validation_settings"][
                    "known_theta_form_params"
                ]["custom"]
                self.assertEqual(custom["fields"], CASE_FIELDS[case])
                self.assertEqual(custom["jacobians"], JACOBIAN_CONFIG)
                for parameter in range(2):
                    recovered = build_known_theta_field(
                        "custom", custom, domain, parameter
                    ) - custom["baseline"][parameter]
                    np.testing.assert_allclose(recovered, expected_kappa[:, parameter])


if __name__ == "__main__":
    unittest.main()
