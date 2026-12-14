import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

from synthetic_problem_generator import (
    generate_synthetic_dataset,
    generate_synthetic_overlap_suite,
)
from frameworks.integrated_delta.functs import build_known_theta_field

TESTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TESTS_DIR))
from generate_ib_weighted_orthogonality_datasets import (
    CASE_FIELDS,
    JACOBIAN_CONFIG,
    generate_datasets,
    jacobian_sensitivities,
    kappa_truth,
    simulator_response as weighted_simulator_response,
)


class SyntheticProblemGeneratorTests(unittest.TestCase):
    def test_ib_weighted_orthogonality_datasets_match_requested_functions(self):
        x = np.linspace(0.0, 10.0, 11)
        jacobian = jacobian_sensitivities(x)
        np.testing.assert_allclose(
            jacobian[:, 0], 1.0 + 0.6 * np.sin(2.0 * np.pi * x / 10.0)
        )
        np.testing.assert_allclose(
            jacobian[:, 1], 1.0 - 0.6 * np.sin(2.0 * np.pi * x / 10.0)
        )
        self.assertGreaterEqual(float(jacobian.min()), 0.4)
        self.assertLessEqual(float(jacobian.max()), 1.6)

        np.testing.assert_allclose(
            kappa_truth("separable_kappa", x)[:, 0],
            0.5 + 0.8 * np.sin(x),
        )
        np.testing.assert_allclose(
            kappa_truth("separable_kappa", x)[:, 1],
            0.75 - 0.6 * np.cos(0.7 * x),
        )
        confounded = kappa_truth("jacobian_confounded_kappa", x)
        np.testing.assert_allclose(
            confounded[:, 0], 0.5 + 0.3 * jacobian[:, 1] / jacobian[:, 0]
        )
        np.testing.assert_allclose(confounded[:, 1], 0.75)

        theta = np.column_stack((np.ones_like(x), 2 * np.ones_like(x)))
        np.testing.assert_allclose(
            weighted_simulator_response(x, theta),
            jacobian[:, 0] + 2.0 * jacobian[:, 1]
            + 0.2 * x,
        )

        custom = {
            "baseline": [0.0, 0.0],
            "fields": CASE_FIELDS["jacobian_confounded_kappa"],
            "jacobians": JACOBIAN_CONFIG,
        }
        np.testing.assert_allclose(
            build_known_theta_field("custom", custom, x, 0),
            confounded[:, 0],
        )
        np.testing.assert_allclose(
            build_known_theta_field("custom", custom, x, 1),
            confounded[:, 1],
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            outputs = generate_datasets(Path(temp_dir) / "datasets", seed=41)
            self.assertEqual(set(outputs), set(CASE_FIELDS))
            self.assertTrue(
                (Path(temp_dir) / "datasets" / "jacobian_sensitivities.png").exists()
            )
            for case, case_dir in outputs.items():
                with (case_dir / "config.json").open() as stream:
                    config = json.load(stream)
                self.assertEqual(
                    config["cross_validation_settings"]["known_theta_form"],
                    "custom",
                )
                self.assertEqual(
                    config["cross_validation_settings"]
                    ["known_theta_form_params"]["custom"]["fields"],
                    CASE_FIELDS[case],
                )
                self.assertEqual(
                    config["calibration_settings"]
                    ["orthogonalization_settings"]["kappa"]["method"],
                    "weighted_sensitivity_projection",
                )
                self.assertNotIn(
                    "delta_eta",
                    config["calibration_settings"]["orthogonalization_settings"],
                )
                self.assertTrue(
                    config["output_settings"]["figure_options"][
                        "emulator_sensitivity_profiles"
                    ]
                )
                self.assertEqual(
                    len(
                        config["output_settings"][
                            "emulator_sensitivity_reference"
                        ]
                    ),
                    2,
                )

    def test_generates_paired_lhs_data_and_known_kappa_for_both_frameworks(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            paths = generate_synthetic_dataset(
                Path(temp_dir) / "dataset",
                n_observations=10,
                n_simulations=50,
                seed=17,
            )
            root = paths["output_dir"]

            for framework in ("IB", "IBFU"):
                framework_root = root / framework
                model_path = framework_root / "modelData"
                observation_path = framework_root / "observationData"
                x_sim = np.loadtxt(
                    model_path / "appDomain.txt", delimiter=",", skiprows=1
                )
                theta = np.loadtxt(
                    model_path / "thetaVals.txt", delimiter=",", skiprows=1
                )
                y_sim = np.loadtxt(
                    model_path / "modelPredictions.txt",
                    delimiter=",",
                    skiprows=1,
                )
                x_obs = np.loadtxt(
                    observation_path / "appDomain.txt",
                    delimiter=",",
                    skiprows=1,
                )
                y_obs = np.loadtxt(
                    observation_path / "observationData.txt",
                    delimiter=",",
                    skiprows=1,
                )
                self.assertEqual(len(x_sim), 50)
                self.assertEqual(theta.shape, (50, 2))
                self.assertEqual(y_sim.shape, (50,))
                self.assertEqual(len(x_obs), 10)
                self.assertEqual(y_obs.shape, (10,))
                self.assertAlmostEqual(x_obs[0], 0.0)
                self.assertLess(x_obs[-1], 2.0 * np.pi)
                np.testing.assert_allclose(
                    np.diff(x_obs), 2.0 * np.pi / 10
                )
                np.testing.assert_allclose(
                    theta.mean(axis=0), [0.0, 0.0], atol=1e-14
                )

                unit_design = np.column_stack(
                    (x_sim / (2.0 * np.pi), (theta + 1.0) / 2.0)
                )
                for column in unit_design.T:
                    self.assertEqual(
                        sorted(np.floor(column * 50).astype(int).tolist()),
                        list(range(50)),
                    )

                with (framework_root / "config.json").open() as stream:
                    config = json.load(stream)
                self.assertTrue(
                    config["cross_validation_settings"][
                        "conduct_cross_validation"
                    ]
                )
                self.assertEqual(
                    config["cross_validation_settings"]["known_theta_form"],
                    "trig_funct",
                )
                self.assertEqual(
                    config["cross_validation_settings"]
                    ["known_theta_form_params"]["trig_funct"]["functions"],
                    ["sin", "cos"],
                )
                input_settings = config["input_settings"]
                expected_model_path = str(model_path.resolve()) + "/"
                expected_observation_path = str(observation_path.resolve()) + "/"
                if framework == "IB":
                    self.assertEqual(
                        input_settings["input_model_path"],
                        expected_model_path,
                    )
                    self.assertEqual(
                        input_settings["input_observations_path"],
                        expected_observation_path,
                    )
                else:
                    self.assertEqual(
                        input_settings["model_data_path"],
                        expected_model_path,
                    )
                    self.assertEqual(
                        input_settings["obs_data_path"],
                        expected_observation_path,
                    )

            truth = np.genfromtxt(
                paths["known_kappa"], delimiter=",", names=True
            )
            np.testing.assert_allclose(
                truth["kappa1"],
                np.sin(truth["x"]) - np.mean(np.sin(truth["x"])),
                atol=1e-14,
            )
            np.testing.assert_allclose(
                truth["kappa2"],
                np.cos(truth["x"]) - np.mean(np.cos(truth["x"])),
                atol=1e-14,
            )
            np.testing.assert_allclose(truth["kappa1"].mean(), 0.0, atol=1e-14)
            np.testing.assert_allclose(truth["kappa2"].mean(), 0.0, atol=1e-14)
            metadata = json.loads(paths["metadata"].read_text())
            offsets = metadata["known_theta_offsets"]
            theta_base = metadata["theta_base"]
            np.testing.assert_allclose(
                truth["theta1_true"], np.sin(truth["x"]) + offsets[0]
            )
            np.testing.assert_allclose(
                truth["theta2_true"], np.cos(truth["x"]) + offsets[1]
            )
            for framework in ("IB", "IBFU"):
                with (root / framework / "config.json").open() as stream:
                    config = json.load(stream)
                trig_settings = config["cross_validation_settings"][
                    "known_theta_form_params"
                ]["trig_funct"]
                np.testing.assert_allclose(trig_settings["offsets"], offsets)
                np.testing.assert_allclose(
                    trig_settings["offsets"],
                    np.asarray(theta_base)
                    - np.asarray(
                        [
                            np.sin(truth["x"]).mean(),
                            np.cos(truth["x"]).mean(),
                        ]
                    ),
                    atol=1e-14,
                )
            integrated_delta_truth = np.column_stack(
                [
                    build_known_theta_field(
                        "trig_funct",
                        {
                            "functions": ["sin", "cos"],
                            "offsets": offsets,
                        },
                        truth["x"],
                        parameter_index,
                    )
                    for parameter_index in range(2)
                ]
            )
            np.testing.assert_allclose(
                integrated_delta_truth,
                np.column_stack(
                    (truth["theta1_true"], truth["theta2_true"])
                ),
            )
            observations = np.genfromtxt(
                root / "known_observations.csv",
                delimiter=",",
                names=True,
            )
            self.assertTrue(np.any(np.abs(observations["noise"]) > 0))

            with self.assertRaises(FileExistsError):
                generate_synthetic_dataset(root, seed=17)

    def test_zero_mean_kappa_preserves_nonzero_simulator_baseline(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            paths = generate_synthetic_dataset(
                Path(temp_dir) / "odd-design",
                n_observations=7,
                n_simulations=9,
                seed=31,
            )
            truth = np.genfromtxt(
                paths["known_kappa"], delimiter=",", names=True
            )
            metadata = json.loads(paths["metadata"].read_text())
            theta_base = np.asarray(metadata["theta_base"])
            offsets = np.asarray(metadata["known_theta_offsets"])

            self.assertGreater(np.max(np.abs(theta_base)), 1e-3)
            np.testing.assert_allclose(truth["kappa1"].mean(), 0.0, atol=1e-14)
            np.testing.assert_allclose(truth["kappa2"].mean(), 0.0, atol=1e-14)
            np.testing.assert_allclose(
                truth["theta1_true"], np.sin(truth["x"]) + offsets[0]
            )
            np.testing.assert_allclose(
                truth["theta2_true"], np.cos(truth["x"]) + offsets[1]
            )
            for framework in ("IB", "IBFU"):
                with (paths["output_dir"] / framework / "config.json").open() as stream:
                    config = json.load(stream)
                config_offsets = config["cross_validation_settings"][
                    "known_theta_form_params"
                ]["trig_funct"]["offsets"]
                np.testing.assert_allclose(config_offsets, offsets)

    def test_overlap_suite_targets_additive_contribution_correlations(self):
        levels = (0.0, 0.25, 0.5, 0.75, 1.0)
        with tempfile.TemporaryDirectory() as temp_dir:
            datasets = generate_synthetic_overlap_suite(
                Path(temp_dir) / "overlap",
                contribution_overlaps=levels,
                n_observations=10,
                n_simulations=50,
                seed=29,
            )

            reference_x = None
            reference_theta1 = None
            for target in levels:
                paths = datasets[target]
                root = paths["output_dir"]
                x = np.loadtxt(
                    root / "IB/modelData/appDomain.txt",
                    delimiter=",",
                    skiprows=1,
                )
                theta = np.loadtxt(
                    root / "IB/modelData/thetaVals.txt",
                    delimiter=",",
                    skiprows=1,
                )
                theta1_effect = 1.0 + 0.8 * x
                theta2_effect = (
                    (1.0 - target) * (1.5 - x) + target * theta1_effect
                )
                realized = np.corrcoef(
                    theta[:, 0] * theta1_effect,
                    theta[:, 1] * theta2_effect,
                )[0, 1]
                self.assertAlmostEqual(realized, target, places=3)

                unit_design = np.column_stack(
                    (x / (2.0 * np.pi), (theta + 1.0) / 2.0)
                )
                for column in unit_design.T:
                    self.assertEqual(
                        sorted(np.floor(column * 50).astype(int).tolist()),
                        list(range(50)),
                    )

                if reference_x is None:
                    reference_x = x
                    reference_theta1 = theta[:, 0]
                else:
                    np.testing.assert_array_equal(x, reference_x)
                    np.testing.assert_array_equal(
                        theta[:, 0], reference_theta1
                    )

                metadata = json.loads(paths["metadata"].read_text())
                overlap = metadata["theta_contribution_overlap"]
                self.assertEqual(
                    overlap["target_pearson_correlation"], target
                )
                self.assertAlmostEqual(
                    overlap["realized_pearson_correlation"],
                    realized,
                    places=12,
                )


if __name__ == "__main__":
    unittest.main()
