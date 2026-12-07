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
from generate_ib_kappa_zero_b_drifting import (
    JACOBIAN_CONFIG,
    THETA_BASELINE_TRUE,
    Z_LEVELS,
    generate_dataset,
    jacobian_sensitivities,
    kappa_truth,
    orthogonal_drift_coefficients,
    simulator_response,
)


class IBKappaZeroBDriftingTests(unittest.TestCase):
    def test_drifting_fields_have_zero_cross_sensitivity_projection(self):
        x = np.linspace(0.0, 10.0, 10)
        z = np.resize(Z_LEVELS, len(x))
        domain = np.column_stack((x, z))
        alpha, beta = orthogonal_drift_coefficients(domain)
        sensitivities = jacobian_sensitivities(domain)
        kappa = kappa_truth(domain, (alpha, beta))
        pinv = np.linalg.pinv(sensitivities)
        b_from_kappa1 = pinv @ (sensitivities[:, 0] * kappa[:, 0])
        b_from_kappa2 = pinv @ (sensitivities[:, 1] * kappa[:, 1])

        self.assertAlmostEqual(b_from_kappa1[1], 0.0, places=12)
        self.assertAlmostEqual(b_from_kappa2[0], 0.0, places=12)
        self.assertGreater(np.ptp(kappa[:, 0]), 0.2)
        self.assertGreater(np.ptp(kappa[:, 1]), 0.2)

    def test_theta_baseline_is_offset_but_truth_is_theta0_plus_kappa(self):
        domain = np.array([
            [0.0, 0.8],
            [2.5, 0.9],
            [5.0, 1.0],
            [7.5, 1.1],
            [10.0, 1.2],
        ])
        theta0 = np.zeros(2)
        theta_true = theta0 + kappa_truth(
            domain, orthogonal_drift_coefficients(domain)
        )
        self.assertTrue(np.all(THETA_BASELINE_TRUE != theta0))
        np.testing.assert_allclose(
            simulator_response(domain, theta_true),
            simulator_response(domain, theta0 + (theta_true - theta0)),
        )

    def test_generator_writes_ten_observations_and_fifty_simulations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "dataset"
            case_dir = generate_dataset(root, seed=52)
            with (case_dir / "observationData" / "appDomain.txt").open(
                encoding="utf-8", newline=""
            ) as stream:
                observations = list(csv.DictReader(stream))
            with (case_dir / "modelData" / "modelPredictions.txt").open(
                encoding="utf-8", newline=""
            ) as stream:
                simulations = list(csv.DictReader(stream))
            self.assertEqual(len(observations), 10)
            self.assertEqual(len(simulations), 50)

            metadata = json.loads(
                (case_dir / "dataset_metadata.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertLess(metadata["max_absolute_off_diagonal_B"], 1e-12)
            np.testing.assert_allclose(
                metadata["theta_baseline_offset"],
                THETA_BASELINE_TRUE,
                atol=1e-12,
            )
            config = json.loads(
                (case_dir / "config.json").read_text(encoding="utf-8")
            )
            custom = config["cross_validation_settings"][
                "known_theta_form_params"
            ]["custom"]
            self.assertEqual(custom["jacobians"], JACOBIAN_CONFIG)
            with (case_dir / "known_kappa.csv").open(
                encoding="utf-8", newline=""
            ) as stream:
                truth_rows = list(csv.DictReader(stream))
            domain = np.column_stack((
                [float(row["x"]) for row in truth_rows],
                [float(row["z"]) for row in truth_rows],
            ))
            for parameter in range(2):
                reconstructed = build_known_theta_field(
                    "custom", custom, domain, parameter
                )
                np.testing.assert_allclose(
                    reconstructed - custom["baseline"][parameter],
                    [
                        float(row[f"kappa{parameter + 1}"])
                        for row in truth_rows
                    ],
                    atol=1e-12,
                )


if __name__ == "__main__":
    unittest.main()
