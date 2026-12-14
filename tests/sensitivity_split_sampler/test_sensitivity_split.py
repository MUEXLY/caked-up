import csv
from contextlib import redirect_stdout
from io import StringIO
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "frameworks" / "integrated_delta"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from frameworks.integrated_delta.functs import (
    get_kappa_orthogonalization_settings,
    orthogonalize_kappa_field,
)
from frameworks.integrated_delta.multichain import compute_kappa_confounding_trace
from frameworks.integrated_delta.sensitivity_split import (
    build_sensitivity_split_model,
    project_sensitivity_split_state,
    run_sensitivity_split_sampler,
)
from run_ib_sensitivity_split_lambda import (
    DEFAULT_UNORTHOGONALIZED,
    UNORTHOGONALIZED,
    _lambda_name,
    _bulk_effective_sample_size,
    _rank_normalized_split_rhat,
    build_run_configs,
    plot_lambda_responses,
    _write_lambda_mixing_diagnostics,
)


def _hyperpriors():
    return [
        {
            "rho": {"log_mu": -1.0, "log_sigma": 0.4},
            "sigma": {"log_mu": -0.8, "log_sigma": 0.3},
            "step_size": 0.15,
        },
        {
            "rho": {"log_mu": -0.5, "log_sigma": 0.6},
            "sigma": {"log_mu": -0.6, "log_sigma": 0.5},
            "step_size": 0.15,
        },
    ]


class SensitivitySplitTests(unittest.TestCase):
    def test_sensitivity_directions_are_orthogonal_and_constraint_holds(self):
        x = np.linspace(0.0, 1.0, 7)[:, None]
        sensitivities = np.column_stack((
            0.8 + 0.3 * x[:, 0],
            1.7 - 0.4 * x[:, 0],
        ))
        model = build_sensitivity_split_model(
            x, sensitivities, _hyperpriors(), lambda_value=10.0
        )
        np.testing.assert_allclose(
            np.sum(model["r"] * model["q"], axis=1),
            0.0,
            atol=1e-14,
        )
        expected_covariance = (
            model["s"] ** 2
            * model["constant_basis"]
            @ model["constant_basis"].T
            + model["s"] ** 2
            * model["seen_basis"]
            @ model["kernel"]
            @ model["seen_basis"].T
            + model["tau"] ** 2
            * model["unseen_basis"]
            @ model["kernel"]
            @ model["unseen_basis"].T
        )
        np.testing.assert_allclose(
            model["prior_covariance"],
            expected_covariance,
        )
        state = {
            "c": np.array([0.3, -0.2]),
            "m": np.linspace(-0.4, 0.5, len(x)),
            "n": np.linspace(0.6, -0.3, len(x)),
        }
        projected, n_hat = project_sensitivity_split_state(state, model)
        np.testing.assert_allclose(n_hat, np.sum(
            model["q"] * (projected.T - state["c"]),
            axis=1,
        ))
        _, trace = compute_kappa_confounding_trace(
            sensitivities,
            projected[None, :, :],
        )
        np.testing.assert_allclose(trace[0, 0, 1], 0.0, atol=1e-10)
        np.testing.assert_allclose(trace[0, 1, 0], 0.0, atol=1e-10)

    def test_lambda_controls_the_unseen_prior_scale(self):
        x = np.linspace(0.0, 1.0, 6)[:, None]
        sensitivities = np.column_stack((
            np.ones(len(x)),
            np.linspace(0.5, 1.5, len(x)),
        ))
        models = {
            value: build_sensitivity_split_model(
                x, sensitivities, _hyperpriors(), lambda_value=value
            )
            for value in (1, 10, 100)
        }
        self.assertAlmostEqual(
            models[1]["tau"], models[1]["s"]
        )
        self.assertAlmostEqual(
            models[10]["tau"], models[10]["s"] / np.sqrt(10)
        )
        self.assertAlmostEqual(
            models[100]["tau"], models[100]["s"] / 10
        )
        self.assertLess(
            np.trace(models[100]["prior_covariance"]),
            np.trace(models[10]["prior_covariance"]),
        )
        self.assertLess(
            np.trace(models[10]["prior_covariance"]),
            np.trace(models[1]["prior_covariance"]),
        )

    def test_projection_strength_interpolates_to_unconstrained_fields(self):
        x = np.linspace(0.0, 1.0, 7)[:, None]
        sensitivities = np.column_stack((
            0.8 + 0.3 * x[:, 0],
            1.7 - 0.4 * x[:, 0],
        ))
        models = {
            strength: build_sensitivity_split_model(
                x,
                sensitivities,
                _hyperpriors(),
                lambda_value=1.0,
                projection_strength=strength,
            )
            for strength in (0.0, 0.5, 1.0)
        }
        state = {
            "c": np.array([0.3, -0.2]),
            "m": np.linspace(-0.4, 0.5, len(x)),
            "n": np.linspace(0.6, -0.3, len(x)),
        }
        raw = (
            models[1.0]["constant_basis"] @ state["c"]
            + models[1.0]["seen_basis"] @ state["m"]
            + models[1.0]["unseen_basis"] @ state["n"]
        ).reshape(2, -1)
        projected = {
            strength: project_sensitivity_split_state(state, model)[0]
            for strength, model in models.items()
        }
        np.testing.assert_allclose(projected[0.0], raw)
        np.testing.assert_allclose(
            projected[0.5],
            0.5 * (raw + projected[1.0]),
        )
        for strength, model in models.items():
            residual = model["constraints"].T @ projected[strength].reshape(-1)
            if strength == 1.0:
                np.testing.assert_allclose(residual, 0.0, atol=1e-10)
            else:
                raw_residual = (
                    model["constraints"].T @ raw.reshape(-1)
                )
                np.testing.assert_allclose(
                    residual, (1.0 - strength) * raw_residual
                )

        basis = np.array([[1.0], [0.0], [-1.0]])
        covariance = np.array([
            [2.0, 0.2, 0.0],
            [0.2, 1.0, 0.1],
            [0.0, 0.1, 1.5],
        ])
        field = np.array([0.4, -0.8, 1.2])
        exact = orthogonalize_kappa_field(field, basis, covariance)
        partial = orthogonalize_kappa_field(
            field, basis, covariance, projection_strength=0.5
        )
        np.testing.assert_allclose(partial, 0.5 * (field + exact))

    def test_fixed_lambda_sampler_returns_only_projected_kappa(self):
        class LinearEmulator:
            def predict(self, inputs, return_std=False):
                theta = inputs[:, 1:]
                mean = theta[:, 0] + 2.0 * theta[:, 1]
                std = np.full(len(inputs), 0.05)
                return (mean, std) if return_std else mean

        x = np.linspace(0.0, 1.0, 6)[:, None]
        sensitivities = np.tile([1.0, 2.0], (len(x), 1))
        model = build_sensitivity_split_model(
            x, sensitivities, _hyperpriors(), lambda_value=10
        )
        np.random.seed(18)
        output = StringIO()
        with redirect_stdout(output):
            result = run_sensitivity_split_sampler(
                x_obs=x,
                y_obs=0.2 + 0.1 * x[:, 0],
                theta=np.array([0.2, 0.4]),
                gp_eta=LinearEmulator(),
                model=model,
                n_mcmc=8,
                burn_in=4,
                adapt_interval=2,
                progress_interval=2,
            )
        self.assertIn("[SENSITIVITY-SPLIT] Iter 2/8", output.getvalue())
        self.assertIn("accept(ell,s)=", output.getvalue())
        self.assertIn("slice_shrinkages=", output.getvalue())
        self.assertEqual(result["kappa_chain"].shape, (8, 2, len(x)))
        self.assertEqual(result["n_hat_chain"].shape, (8, len(x)))
        self.assertEqual(result["step_size_trace"].shape, (9, 2))
        self.assertEqual(len(result["accept_trace"]), 2)
        self.assertEqual(result["slice_shrinkage_trace"].shape, (8,))
        self.assertEqual(result["slice_evaluation_trace"].shape, (8,))
        self.assertEqual(result["hyperparameter_trace"].shape, (9, 1, 3))
        self.assertTrue(np.any(
            np.ptp(result["hyperparameter_trace"][:, 0, :2], axis=0) > 0
        ))
        np.testing.assert_allclose(
            result["hyperparameter_trace"][:, 0, 2],
            result["hyperparameter_trace"][:, 0, 1] / model["lambda"],
        )
        np.testing.assert_allclose(
            result["step_size_trace"][5:],
            np.broadcast_to(
                result["step_size_trace"][5],
                result["step_size_trace"][5:].shape,
            ),
        )
        self.assertTrue(np.all(result["slice_evaluation_trace"] >= 1))
        self.assertEqual(
            result["hyperparameter_fields"],
            [
                ("ell_prior", r"$\ell$"),
                ("var_prior", r"$s^2$"),
                ("tau_var_prior", r"$\tau^2$"),
            ],
        )
        _, trace = compute_kappa_confounding_trace(
            sensitivities, result["kappa_chain"]
        )
        np.testing.assert_allclose(
            trace[:, 0, 1], 0.0, atol=1e-9
        )
        np.testing.assert_allclose(
            trace[:, 1, 0], 0.0, atol=1e-9
        )

    def test_weighted_config_accepts_positive_fixed_lambda(self):
        settings = get_kappa_orthogonalization_settings({
            "orthogonalization_settings": {
                "kappa": {
                    "method": "weighted_sensitivity_projection",
                    "settings": {
                        "enabled": True,
                        "lambda": 10,
                    },
                }
            }
        })
        self.assertEqual(settings["lambda"], 10)
        self.assertEqual(settings["projection_strength"], 1.0)
        self.assertEqual(settings["proposal_step_size"], 0.15)
        self.assertEqual(settings["progress_interval"], 50)
        custom_interval = get_kappa_orthogonalization_settings({
            "orthogonalization_settings": {
                "kappa": {
                    "method": "weighted_sensitivity_projection",
                    "settings": {"progress_interval": 3},
                }
            }
        })
        self.assertEqual(custom_interval["progress_interval"], 3)
        partial_projection = get_kappa_orthogonalization_settings({
            "orthogonalization_settings": {
                "kappa": {
                    "method": "weighted_sensitivity_projection",
                    "settings": {"projection_strength": 0.4},
                }
            }
        })
        self.assertEqual(partial_projection["projection_strength"], 0.4)
        with self.assertRaises(ValueError):
            get_kappa_orthogonalization_settings({
                "orthogonalization_settings": {
                    "kappa": {
                        "method": "weighted_sensitivity_projection",
                        "settings": {"lambda": 0},
                    }
                }
            })
        with self.assertRaises(ValueError):
            get_kappa_orthogonalization_settings({
                "diagnostic_interval": 0,
            })
        with self.assertRaises(ValueError):
            get_kappa_orthogonalization_settings({
                "orthogonalization_settings": {
                    "kappa": {
                        "method": "weighted_sensitivity_projection",
                        "settings": {"projection_strength": 1.1},
                    }
                }
            })

    def test_runner_writes_orthogonalized_and_unorthogonalized_cases(self):
        baseline = {
            "calibration_settings": {
                "N_mcmc": 1000,
                "burn_in": 100,
                "multi_chain_settings": {"enabled": False, "n_chains": 2},
                "orthogonalization_settings": {
                    "kappa": {"method": "basis_projection", "settings": {}},
                    "delta_eta": {"method": "basis_projection", "settings": {}},
                },
            },
            "output_settings": {
                "figure_options": {},
                "results_options": {},
                "validation_options": {},
            },
            "hyperprior_settings": {
                "kappa_fields": {
                    "kappa1": {
                        "rho": {"log_mu": -1.0, "log_sigma": 0.4},
                        "sigma": {"log_mu": -0.8, "log_sigma": 0.3},
                    },
                    "kappa2": {
                        "rho": {"log_mu": -0.5, "log_sigma": 0.6},
                        "sigma": {"log_mu": -0.6, "log_sigma": 0.5},
                    },
                }
            },
        }
        configs = build_run_configs(
            baseline,
            Path("/tmp/sensitivity-split-test"),
            [None, DEFAULT_UNORTHOGONALIZED, UNORTHOGONALIZED, 1, 10, 100],
        )
        self.assertEqual(
            list(configs),
            [None, DEFAULT_UNORTHOGONALIZED, UNORTHOGONALIZED, 1, 10, 100],
        )
        for lambda_value, config in configs.items():
            kappa_settings = config["calibration_settings"][
                "orthogonalization_settings"
            ]["kappa"]
            if lambda_value == DEFAULT_UNORTHOGONALIZED:
                self.assertEqual(kappa_settings["method"], "basis_projection")
                self.assertFalse(kappa_settings["settings"]["enabled"])
                self.assertNotIn("lambda", kappa_settings["settings"])
                self.assertNotIn(
                    "projection_strength", kappa_settings["settings"]
                )
                self.assertEqual(
                    config["hyperprior_settings"],
                    baseline["hyperprior_settings"],
                )
            elif lambda_value is None:
                self.assertEqual(
                    kappa_settings["method"],
                    "weighted_sensitivity_projection",
                )
                self.assertNotIn("lambda", kappa_settings["settings"])
            elif lambda_value == UNORTHOGONALIZED:
                self.assertEqual(
                    kappa_settings["method"],
                    "weighted_sensitivity_projection",
                )
                self.assertEqual(kappa_settings["settings"]["lambda"], 1.0)
                self.assertEqual(
                    kappa_settings["settings"]["projection_strength"], 0.0
                )
            else:
                self.assertEqual(
                    kappa_settings["method"],
                    "weighted_sensitivity_projection",
                )
                self.assertEqual(
                    kappa_settings["settings"]["lambda"], lambda_value
                )
                self.assertEqual(
                    kappa_settings["settings"]["projection_strength"], 1.0
                )
            self.assertEqual(
                config["output_settings"]["results_options"]["results_path"],
                str(
                    Path("/tmp/sensitivity-split-test")
                    / _lambda_name(lambda_value)
                    / "results"
                ),
            )
            self.assertTrue(
                config["calibration_settings"]["multi_chain_settings"]["enabled"]
            )
            self.assertTrue(
                config["output_settings"]["figure_options"]["mcmc_diagnostics"]
            )
            self.assertNotIn(
                "delta_eta",
                config["calibration_settings"]["orthogonalization_settings"],
            )
            self.assertEqual(config["calibration_settings"]["N_mcmc"], 1000)
            self.assertEqual(config["calibration_settings"]["burn_in"], 100)

        overridden = build_run_configs(
            baseline,
            Path("/tmp/sensitivity-split-override-test"),
            [1],
            {
                "n_mcmc": 200,
                "burn_in": 50,
                "theta0": [0.8, -0.5],
                "rho_log_mu": [-2.0, -3.0],
                "rho_log_sigma": [0.2, 0.3],
                "sigma_log_mu": [-0.4, -0.6],
                "sigma_log_sigma": [0.7, 0.8],
                "progress_interval": 10,
                "projection_strength": 0.65,
            },
        )[1.0]
        self.assertEqual(
            overridden["calibration_settings"]["N_mcmc"], 200
        )
        self.assertEqual(overridden["calibration_settings"]["burn_in"], 50)
        theta_fixed_settings = overridden["calibration_settings"][
            "theta_settings"
        ]["fixed_settings"]
        self.assertFalse(theta_fixed_settings["use_mean"])
        self.assertEqual(theta_fixed_settings["fixed_values"], [0.8, -0.5])
        overridden_fields = overridden["hyperprior_settings"]["kappa_fields"]
        self.assertEqual(overridden_fields["kappa1"]["rho"]["log_mu"], -2.0)
        self.assertEqual(overridden_fields["kappa2"]["rho"]["log_sigma"], 0.3)
        self.assertEqual(overridden_fields["kappa1"]["sigma"]["log_mu"], -0.4)
        self.assertEqual(overridden_fields["kappa2"]["sigma"]["log_sigma"], 0.8)
        self.assertEqual(
            overridden["calibration_settings"]["orthogonalization_settings"]
            ["kappa"]["settings"]["progress_interval"],
            10,
        )
        self.assertEqual(
            overridden["calibration_settings"]["orthogonalization_settings"]
            ["kappa"]["settings"]["projection_strength"],
            0.65,
        )

    def test_mixing_metrics_detect_between_chain_disagreement(self):
        rng = np.random.default_rng(42)
        well_mixed = rng.normal(size=(4, 1200))
        self.assertLess(_rank_normalized_split_rhat(well_mixed), 1.03)
        self.assertGreater(_bulk_effective_sample_size(well_mixed), 1000)

        separated = well_mixed.copy()
        separated[0] += 2.0
        separated[1] -= 2.0
        self.assertGreater(_rank_normalized_split_rhat(separated), 1.1)

    def test_mixing_report_discards_burn_in_and_writes_figure(self):
        rng = np.random.default_rng(23)
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            for case in (10.0, UNORTHOGONALIZED):
                chain_dirs = []
                results_dir = output_dir / _lambda_name(case) / "results"
                for chain_index in range(3):
                    chain_dir = results_dir / "chains" / (
                        f"chain_{chain_index + 1:02d}"
                    ) / "results"
                    chain_dir.mkdir(parents=True)
                    chain_dirs.append(chain_dir)
                    values = rng.normal(loc=chain_index * 0.01, size=600)
                    path = chain_dir / "sensitivity_split_diagnostic_trace.csv"
                    with path.open("w", encoding="utf-8", newline="") as stream:
                        writer = csv.DictWriter(
                            stream,
                            fieldnames=(
                                "iteration", "burn_in", "ell", "sigma2",
                                "kappa1_obs_01",
                            ),
                        )
                        writer.writeheader()
                        for iteration, value in enumerate(values, start=1):
                            writer.writerow({
                                "iteration": iteration,
                                "burn_in": 100,
                                "ell": np.exp(value * 0.1),
                                "sigma2": np.exp(value * 0.05),
                                "kappa1_obs_01": value,
                            })
                (results_dir / "multichain_manifest.json").write_text(
                    json.dumps({
                        "chain_results": [str(path) for path in chain_dirs],
                    }),
                    encoding="utf-8",
                )
            outputs = _write_lambda_mixing_diagnostics(
                output_dir, [10.0, UNORTHOGONALIZED]
            )
            self.assertIsNotNone(outputs)
            report_path, figure_path = outputs
            self.assertTrue(report_path.is_file())
            self.assertTrue(figure_path.is_file())
            with report_path.open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertTrue(rows)
            self.assertTrue(all(int(row["draws_per_chain"]) == 500 for row in rows))
            self.assertIn("kappa1_obs_01", {row["parameter"] for row in rows})
            self.assertIn(
                "Split no projection ($\\lambda=1$)",
                {row["case"] for row in rows},
            )

    def test_comparison_plot_accepts_unsplit_weighted_run(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            for value in (
                None,
                DEFAULT_UNORTHOGONALIZED,
                UNORTHOGONALIZED,
                10.0,
            ):
                results_dir = output_dir / _lambda_name(value) / "results"
                chain_results = results_dir / "chains" / "chain_01" / "results"
                chain_results.mkdir(parents=True)
                (results_dir / "multichain_manifest.json").write_text(
                    json.dumps({"chain_results": [str(chain_results)]}),
                    encoding="utf-8",
                )
                with (
                    (chain_results / "posterior_predictive_chain_summary.csv")
                    .open("w", encoding="utf-8", newline="") as stream
                ):
                    writer = csv.DictWriter(
                        stream,
                        fieldnames=("x", "observed", "posterior_mean", "posterior_std"),
                    )
                    writer.writeheader()
                    writer.writerows([
                        {"x": 0.0, "observed": 1.0, "posterior_mean": 0.9, "posterior_std": 0.1},
                        {"x": 1.0, "observed": 2.0, "posterior_mean": 2.1, "posterior_std": 0.2},
                    ])
                if (
                    value is not None
                    and value != DEFAULT_UNORTHOGONALIZED
                ):
                    with (
                        (chain_results / "sensitivity_split_posterior_summary.csv")
                        .open("w", encoding="utf-8", newline="") as stream
                    ):
                        writer = csv.DictWriter(
                            stream,
                            fieldnames=("x", "n_hat_mean", "n_hat_std"),
                        )
                        writer.writeheader()
                        writer.writerows([
                            {"x": 0.0, "n_hat_mean": 0.1, "n_hat_std": 0.05},
                            {"x": 1.0, "n_hat_mean": 0.2, "n_hat_std": 0.06},
                        ])

            response_path, n_hat_path = plot_lambda_responses(
                output_dir, [None, 10.0]
            )
            self.assertTrue(response_path.is_file())
            self.assertTrue(n_hat_path.is_file())


if __name__ == "__main__":
    unittest.main()
