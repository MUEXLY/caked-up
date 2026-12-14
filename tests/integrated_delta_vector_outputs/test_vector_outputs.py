import csv
import json
from pathlib import Path
import tempfile
import unittest

import matplotlib
import numpy as np

matplotlib.use("Agg")

from frameworks.integrated_delta.functs import (
    eta_predict,
    gibbs_sigma2,
    log_likelihood_embedded,
)
from frameworks.integrated_delta.main import main


class _TwoChannelEmulator:
    def predict(self, inputs, return_std=False):
        inputs = np.asarray(inputs, dtype=float)
        mean = np.column_stack((inputs[:, 0], 2.0 * inputs[:, 0]))
        std = np.full_like(mean, 0.2)
        return (mean, std) if return_std else mean


class _ScalarEmulator:
    def predict(self, inputs, return_std=False):
        inputs = np.asarray(inputs, dtype=float)
        mean = inputs[:, 0]
        std = np.full(len(inputs), 0.2)
        return (mean, std) if return_std else mean


def _write_table(path, headers, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(rows)


class VectorOutputLikelihoodTests(unittest.TestCase):
    def test_scalar_output_noise_update_remains_scalar(self):
        emulator = _ScalarEmulator()
        x_obs = np.array([[0.2], [0.7], [0.9]])
        delta = np.zeros((1, len(x_obs)))
        variance = gibbs_sigma2(
            x_obs[:, 0], x_obs, np.array([0.0]), delta,
            emulator, 2.0, 0.5,
        )
        self.assertIsInstance(variance, float)

    def test_joint_likelihood_sums_independent_output_channel_terms(self):
        emulator = _TwoChannelEmulator()
        x_obs = np.array([[0.2], [0.7]])
        theta = np.array([0.1])
        delta = np.zeros((1, 2))
        y_obs = np.array([[0.25, 0.35], [0.6, 1.45]])
        sigma2 = np.array([0.03, 0.08])

        actual = log_likelihood_embedded(
            y_obs, x_obs, theta, delta, emulator, sigma2
        )
        expected = 0.0
        for i, x in enumerate(x_obs[:, 0]):
            mean = np.array([x, 2.0 * x])
            variance = sigma2 + 0.2**2
            residual = y_obs[i] - mean
            expected += np.sum(
                -0.5 * (np.log(2 * np.pi * variance) + residual**2 / variance)
            )
        self.assertAlmostEqual(actual, expected)

    def test_noise_update_returns_one_variance_per_response_channel(self):
        emulator = _TwoChannelEmulator()
        x_obs = np.array([[0.2], [0.7], [0.9]])
        y_obs = np.column_stack((x_obs[:, 0], 2.0 * x_obs[:, 0]))
        delta = np.zeros((1, len(x_obs)))
        draws = gibbs_sigma2(
            y_obs, x_obs, np.array([0.0]), delta, emulator, 2.0, 0.5
        )
        self.assertEqual(draws.shape, (2,))
        self.assertTrue(np.all(np.isfinite(draws) & (draws > 0)))

    def test_full_ib_run_accepts_vector_tables_and_writes_channel_plots(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model_dir = root / "model"
            observation_dir = root / "observations"
            figures_dir = root / "figures"
            results_dir = root / "results"

            x_sim = np.linspace(0.0, 1.0, 8)
            theta_sim = np.column_stack((
                np.linspace(0.1, 0.9, 8),
                np.linspace(0.8, 0.2, 8),
            ))
            outputs = np.column_stack((
                theta_sim[:, 0] * (1.0 + x_sim) + theta_sim[:, 1],
                theta_sim[:, 0] - theta_sim[:, 1] * (0.5 + x_sim),
            ))
            _write_table(model_dir / "appDomain.txt", ["x"], x_sim[:, None])
            _write_table(model_dir / "thetaVals.txt", ["theta1", "theta2"], theta_sim)
            _write_table(model_dir / "modelPredictions.txt", ["channel_a", "channel_b"], outputs)

            x_obs = np.array([0.1, 0.35, 0.65, 0.9])
            y_obs = np.column_stack((
                0.5 * (1.0 + x_obs) + 0.45,
                0.5 - 0.45 * (0.5 + x_obs),
            ))
            _write_table(observation_dir / "appDomain.txt", ["x"], x_obs[:, None])
            _write_table(
                observation_dir / "observationData.txt",
                ["channel_a", "channel_b"],
                y_obs,
            )

            config = json.loads(
                (Path(__file__).resolve().parents[2]
                 / "frameworks/integrated_delta/config.json").read_text(encoding="utf-8")
            )
            config["input_settings"].update({
                "input_model_path": str(model_dir) + "/",
                "input_observations_path": str(observation_dir) + "/",
                "input_delimiter": ",",
            })
            calibration = config["calibration_settings"]
            calibration.update({
                "N_mcmc": 8,
                "burn_in": 2,
                "posterior_predictive_samples": 4,
                "random_seed": 312,
                "allow_singular_covariance": True,
                "theta_initialization": "fixed",
            })
            calibration.setdefault("multi_chain_settings", {})["enabled"] = False
            calibration["theta_settings"] = {
                "theta_initialization": "fixed",
                "fixed_settings": {"use_mean": True, "fixed_values": []},
            }
            config["cross_validation_settings"]["conduct_cross_validation"] = False
            output = config["output_settings"]
            output["figures_path"] = str(figures_dir)
            output["results_options"]["results_path"] = str(results_dir)
            for key in output["figure_options"]:
                output["figure_options"][key] = False
            output["figure_options"].update({
                "data_priors": True,
                "posterior_predict_normalized": True,
                "posterior_predict_physical": True,
            })
            config_path = root / "config.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")

            main(str(config_path))

            self.assertTrue((figures_dir / "rawData_theta_parameters_channel_a.png").is_file())
            self.assertTrue((figures_dir / "rawData_theta_parameters_channel_b.png").is_file())
            self.assertTrue((figures_dir / "posterior_predictive_check_normalized.png").is_file())
            self.assertTrue((figures_dir / "posterior_predictive_check_physical.png").is_file())


if __name__ == "__main__":
    unittest.main()
