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
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "frameworks" / "integrated_delta"))

from frameworks.integrated_delta.functs import build_known_theta_field
from run_ib_data_volume_sensitivity import (
    DEFAULT_LAMBDAS,
    DATASET_SOURCES,
    SAMPLE_SIZES,
    _read_columns,
    _read_rows,
    _array_task_selection,
    _methods_from_args,
    _pooled_field_summary,
    _recovery_row,
    _write_method_configs,
    prepare_study_data,
)


class IBDataVolumeSensitivityTests(unittest.TestCase):
    def test_slurm_array_mapping_covers_sizes_and_comparison_methods(self):
        methods = _methods_from_args([None, 1.0, 10.0, 100.0, 1000.0])
        self.assertEqual(len(methods), 7)
        self.assertEqual(
            _array_task_selection(0, methods),
            ((10, 50), methods[0]),
        )
        self.assertEqual(
            _array_task_selection(6, methods),
            ((10, 50), methods[6]),
        )
        self.assertEqual(
            _array_task_selection(7, methods),
            ((20, 65), methods[0]),
        )
        self.assertEqual(
            _array_task_selection(27, methods),
            ((50, 100), methods[6]),
        )
        with self.assertRaises(ValueError):
            _array_task_selection(28, methods)

        default_methods = _methods_from_args(list(DEFAULT_LAMBDAS))
        self.assertEqual(DEFAULT_LAMBDAS, (10.0,))
        self.assertEqual(len(default_methods), 4)
        self.assertEqual(_array_task_selection(3, default_methods), ((10, 50), 10.0))
        self.assertEqual(_array_task_selection(4, default_methods), ((20, 65), default_methods[0]))

    def test_nested_data_preserves_original_truth_and_10_50_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            data = prepare_study_data(Path(directory) / "study", seed=814)
            self.assertEqual(list(data), ["x_z_dependent_kappa"])

            for case_name, source_dir in DATASET_SOURCES.items():
                source_obs = _read_columns(
                    source_dir / "observationData" / "appDomain.txt",
                    ("x", "z"),
                )
                source_sim_domain = _read_columns(
                    source_dir / "modelData" / "appDomain.txt",
                    ("x", "z"),
                )
                source_sim_theta = _read_columns(
                    source_dir / "modelData" / "thetaVals.txt",
                    ("theta1", "theta2"),
                )
                source_sim_response = _read_columns(
                    source_dir / "modelData" / "modelPredictions.txt",
                    ("y",),
                )
                source_kappa = _read_rows(source_dir / "known_kappa.csv")
                previous_obs = None
                previous_sim = None
                for n_observations, n_simulations in SAMPLE_SIZES:
                    case_dir = data[case_name][(n_observations, n_simulations)]
                    observed = _read_columns(
                        case_dir / "observationData" / "appDomain.txt",
                        ("x", "z"),
                    )
                    sim_domain = _read_columns(
                        case_dir / "modelData" / "appDomain.txt",
                        ("x", "z"),
                    )
                    sim_theta = _read_columns(
                        case_dir / "modelData" / "thetaVals.txt",
                        ("theta1", "theta2"),
                    )
                    sim_response = _read_columns(
                        case_dir / "modelData" / "modelPredictions.txt",
                        ("y",),
                    )
                    self.assertEqual(len(observed), n_observations)
                    self.assertEqual(len(sim_domain), n_simulations)
                    np.testing.assert_allclose(observed[:10], source_obs)
                    np.testing.assert_allclose(sim_domain[:50], source_sim_domain)
                    np.testing.assert_allclose(sim_theta[:50], source_sim_theta)
                    np.testing.assert_allclose(
                        sim_response[:50], source_sim_response
                    )
                    self.assertEqual(len(np.unique(observed[:, 0])), n_observations)
                    if previous_obs is not None:
                        np.testing.assert_allclose(
                            observed[:len(previous_obs)], previous_obs
                        )
                        np.testing.assert_allclose(
                            np.column_stack((sim_domain, sim_theta))[
                                :len(previous_sim)
                            ],
                            previous_sim,
                        )
                    previous_obs = observed
                    previous_sim = np.column_stack((sim_domain, sim_theta))

                    generated_truth = _read_rows(case_dir / "known_kappa.csv")
                    for field in ("kappa1", "kappa2"):
                        np.testing.assert_allclose(
                            [float(row[field]) for row in generated_truth[:10]],
                            [float(row[field]) for row in source_kappa[:10]],
                            atol=1e-12,
                        )
                    config = json.loads(
                        (case_dir / "config.json").read_text(encoding="utf-8")
                    )
                    self.assertTrue(
                        config["cross_validation_settings"][
                            "conduct_cross_validation"
                        ]
                    )
                    custom = config["cross_validation_settings"][
                        "known_theta_form_params"
                    ]["custom"]
                    truth_domain = np.column_stack((
                        [float(row["x"]) for row in generated_truth],
                        [float(row["z"]) for row in generated_truth],
                    ))
                    for parameter_index, field_name in enumerate(
                        ("kappa1", "kappa2")
                    ):
                        reconstructed = build_known_theta_field(
                            "custom", custom, truth_domain, parameter_index
                        )
                        np.testing.assert_allclose(
                            reconstructed,
                            [float(row[field_name]) for row in generated_truth],
                            atol=1e-12,
                        )

                    theta_settings = config["calibration_settings"]["theta_settings"]
                    self.assertFalse(theta_settings["fixed_settings"]["use_mean"])

                    if (n_observations, n_simulations) == SAMPLE_SIZES[0]:
                        methods = _methods_from_args(list(DEFAULT_LAMBDAS))
                        configs = _write_method_configs(
                            case_dir / "config.json",
                            Path(directory) / "configs",
                            methods,
                            {"projection_strength": 1.0},
                            n_chains=3,
                            seed=814,
                        )
                        lambda_config = json.loads(
                            configs[10.0].read_text(encoding="utf-8")
                        )
                        kappa_settings = lambda_config["calibration_settings"][
                            "orthogonalization_settings"]["kappa"]
                        self.assertEqual(
                            kappa_settings["method"],
                            "weighted_sensitivity_projection",
                        )
                        self.assertEqual(kappa_settings["settings"]["lambda"], 10.0)

    def test_study_manifest_reuses_matching_design(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "study"
            first = prepare_study_data(root, seed=932)
            second = prepare_study_data(root, seed=932)
            self.assertEqual(first, second)
            manifest = json.loads(
                (root / "study_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                manifest["sample_sizes"],
                [list(pair) for pair in SAMPLE_SIZES],
            )
            self.assertTrue(manifest["nested_design"])
            self.assertTrue(manifest["fixed_truth"])

    def test_pooled_field_recovery_metrics_compare_posterior_means_to_truth(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            chain_dirs = [root / "chain_1", root / "chain_2"]
            values = {
                "chain_1": {
                    "theta1": ([0.2, 1.2], [0.0, 1.0]),
                    "theta2": ([1.2, 2.2], [1.0, 2.0]),
                },
                "chain_2": {
                    "theta1": ([0.4, 1.4], [0.0, 1.0]),
                    "theta2": ([1.4, 2.4], [1.0, 2.0]),
                },
            }
            for chain_dir in chain_dirs:
                chain_dir.mkdir()
                with (chain_dir / "kappa_field_posterior_summary.csv").open(
                    "w", newline="", encoding="utf-8"
                ) as stream:
                    writer = csv.DictWriter(
                        stream,
                        fieldnames=(
                            "parameter",
                            "posterior_mean",
                            "posterior_std",
                            "true_kappa",
                        ),
                    )
                    writer.writeheader()
                    for parameter, (means, truth) in values[chain_dir.name].items():
                        writer.writerows(
                            {
                                "parameter": parameter,
                                "posterior_mean": mean,
                                "posterior_std": 0.1,
                                "true_kappa": true,
                            }
                            for mean, true in zip(means, truth)
                        )

            pooled = _pooled_field_summary(chain_dirs)
            metrics = _recovery_row(
                "orthogonal_control",
                10,
                50,
                None,
                pooled,
                {
                    "off_diagonal_B_for_observation_design": {
                        "B21": 0.0,
                        "B12": 0.0,
                    }
                },
            )
            self.assertAlmostEqual(metrics["kappa1_rmse"], 0.3)
            self.assertAlmostEqual(metrics["kappa2_rmse"], 0.3)
            self.assertAlmostEqual(metrics["combined_rmse"], 0.3)


if __name__ == "__main__":
    unittest.main()
