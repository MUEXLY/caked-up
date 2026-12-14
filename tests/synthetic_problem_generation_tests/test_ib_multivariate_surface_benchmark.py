import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from frameworks.integrated_delta.functs import build_known_theta_field
from frameworks.integrated_delta.multichain import load_true_response_surface
from generate_ib_multivariate_surface_benchmark import (
    THETA_BASELINE_TRUE,
    generate_dataset,
    kappa_truth,
    simulator_response,
)


class MultivariateSurfaceBenchmarkTests(unittest.TestCase):
    def test_generator_creates_cross_validated_known_xz_kappa(self):
        with tempfile.TemporaryDirectory() as directory:
            case_dir = generate_dataset(output_dir=directory, seed=41)
            metadata = json.loads(
                (case_dir / "dataset_metadata.json").read_text(
                    encoding="utf-8"
                )
            )
            config = json.loads(
                (case_dir / "config.json").read_text(encoding="utf-8")
            )

            self.assertEqual(metadata["n_observations"], 10)
            self.assertEqual(metadata["n_simulations"], 50)
            self.assertTrue(
                config["cross_validation_settings"]["conduct_cross_validation"]
            )
            for prior in config["hyperprior_settings"]["kappa_fields"].values():
                self.assertEqual(prior["rho"]["log_mu"], -2.0)
                self.assertEqual(prior["rho"]["log_sigma"], 0.75)
            model_x = np.genfromtxt(
                case_dir / "modelData" / "appDomain.txt",
                delimiter=",",
                skip_header=1,
            )
            observations = np.genfromtxt(
                case_dir / "observationData" / "appDomain.txt",
                delimiter=",",
                skip_header=1,
            )
            self.assertEqual(model_x.shape, (50, 2))
            self.assertEqual(observations.shape, (10, 2))

            xz = np.array([
                [0.0, 0.8],
                [2.5, 0.9],
                [5.0, 1.0],
                [7.5, 1.1],
            ])
            truth = kappa_truth(xz)
            self.assertGreater(np.ptp(truth[:, 0]), 0.2)
            self.assertGreater(np.ptp(truth[:, 1]), 0.2)
            self.assertGreater(
                np.ptp(kappa_truth(np.column_stack((np.full(5, 3.0), np.linspace(0.8, 1.2, 5))))[:, 0]),
                0.2,
            )

            form = config["cross_validation_settings"]["known_theta_form"]
            form_config = config["cross_validation_settings"][
                "known_theta_form_params"
            ][form]
            theta_baseline = np.asarray(form_config["baseline"]) - THETA_BASELINE_TRUE
            response_surface_path = Path(
                config["cross_validation_settings"][
                    "true_response_surface_path"
                ]
            )
            self.assertTrue(response_surface_path.is_file())
            expected_response = simulator_response(
                xz,
                theta_baseline[None, :] + kappa_truth(xz),
            )
            np.testing.assert_allclose(
                load_true_response_surface(
                    response_surface_path, xz, ["x", "z"]
                ),
                expected_response,
                atol=1e-3,
            )
            for parameter in range(2):
                theta_true = build_known_theta_field(
                    form, form_config, xz, parameter
                )
                np.testing.assert_allclose(
                    theta_true,
                    theta_baseline[parameter] + truth[:, parameter],
                )


if __name__ == "__main__":
    unittest.main()
