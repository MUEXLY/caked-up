import json
from pathlib import Path
import sys
import tempfile
import unittest
import csv


TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parents[1]
sys.path.insert(0, str(TESTS_DIR))

from run_ib_kappa_orthogonality_comparison import (
    CASES,
    SENSITIVITY_FIGURE_TOGGLES,
    build_run_configs,
    plot_kappa_field_comparison,
    plot_kappa_field_chain_comparison,
    plot_orthogonality_comparison,
    plot_theta_star_field_chain_comparison,
)


class IbOrthogonalityComparisonRunnerTests(unittest.TestCase):
    def test_build_run_configs_keeps_baseline_and_sets_each_method(self):
        baseline_path = (
            REPO_ROOT / "frameworks" / "integrated_delta" / "config.json"
        )
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        original_iterations = baseline["calibration_settings"]["N_mcmc"]

        configs = build_run_configs(baseline, Path("/tmp/orthogonality-runs"))

        self.assertEqual(len(configs), 3)
        self.assertEqual(
            baseline["calibration_settings"]["N_mcmc"], original_iterations
        )
        for config in configs.values():
            self.assertEqual(
                config["calibration_settings"]["N_mcmc"], original_iterations
            )
            self.assertNotIn(
                "delta_eta",
                config["calibration_settings"]["orthogonalization_settings"],
            )
            figures = config["output_settings"]["figure_options"]
            self.assertTrue(
                all(not figures[toggle] for toggle in SENSITIVITY_FIGURE_TOGGLES)
            )
            self.assertFalse(
                config["output_settings"]["validation_options"]
                ["external_validation"]["enabled"]
            )

        no_orthogonality = configs["no_orthogonality"][
            "calibration_settings"
        ]["orthogonalization_settings"]["kappa"]
        self.assertFalse(
            no_orthogonality["settings"]["enabled"]
        )
        basis_projection = configs["basis_projection"][
            "calibration_settings"
        ]["orthogonalization_settings"]["kappa"]
        self.assertEqual(basis_projection["method"], "basis_projection")
        self.assertTrue(basis_projection["settings"]["enabled"])
        weighted = configs["weighted_sensitivity_projection"][
            "calibration_settings"
        ]["orthogonalization_settings"]["kappa"]
        self.assertEqual(
            weighted["method"], "weighted_sensitivity_projection"
        )
        self.assertTrue(weighted["settings"]["enabled"])

        overridden = build_run_configs(
            baseline,
            Path("/tmp/orthogonality-runs-overridden"),
            {
                "n_mcmc": 200,
                "burn_in": 40,
                "rho_log_mu": [-1.2, -1.4],
                "rho_log_sigma": [0.3, 0.4],
                "sigma_log_mu": [-0.7, -0.8],
                "sigma_log_sigma": [0.5, 0.6],
                "progress_interval": 20,
            },
        )
        for config in overridden.values():
            calibration = config["calibration_settings"]
            self.assertEqual(calibration["N_mcmc"], 200)
            self.assertEqual(calibration["burn_in"], 40)
            fields = config["hyperprior_settings"]["kappa_fields"]
            self.assertEqual(fields["kappa1"]["rho"]["log_mu"], -1.2)
            self.assertEqual(fields["kappa2"]["rho"]["log_sigma"], 0.4)
            self.assertEqual(fields["kappa1"]["sigma"]["log_mu"], -0.7)
            self.assertEqual(fields["kappa2"]["sigma"]["log_sigma"], 0.6)
            self.assertEqual(
                calibration["orthogonalization_settings"]["kappa"]
                ["settings"]["progress_interval"],
                20,
            )

    def test_plot_comparison_from_run_summaries(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            for case, label in CASES:
                results_dir = output_dir / case / "results"
                for chain_index in range(1, 4):
                    chain_results = (
                        results_dir / "chains" / f"chain_{chain_index:02d}"
                        / "results"
                    )
                    chain_results.mkdir(parents=True)
                    summary = {
                        "method": label,
                        "parameters": [
                            {
                                "parameter": "theta1",
                                "q25": 0.1,
                                "median": 0.2 + chain_index * 0.01,
                                "q75": 0.3,
                            },
                            {
                                "parameter": "theta2",
                                "q25": 0.2,
                                "median": 0.4 + chain_index * 0.01,
                                "q75": 0.6,
                            },
                        ],
                    }
                    (
                        chain_results / "orthogonality_overlap_summary.json"
                    ).write_text(json.dumps(summary), encoding="utf-8")

            figure_path = plot_orthogonality_comparison(output_dir)

            self.assertTrue(figure_path.is_file())
            self.assertGreater(figure_path.stat().st_size, 0)

    def test_plot_kappa_fields_from_run_summaries(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            for case, _ in CASES:
                results_dir = output_dir / case / "results"
                results_dir.mkdir(parents=True)
                summary_path = (
                    results_dir / "kappa_field_posterior_summary.csv"
                )
                with summary_path.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(
                        stream,
                        fieldnames=(
                            "x",
                            "x_label",
                            "parameter",
                            "parameter_label",
                            "posterior_mean",
                            "posterior_std",
                            "prior_lower",
                            "prior_upper",
                            "theta0_phys",
                            "true_kappa",
                        ),
                    )
                    writer.writeheader()
                    for parameter, label, means, truth in (
                        ("theta1", r"$\kappa_1$", (0.0, 0.2, 0.4), (0.0, 0.5, 0.8)),
                        ("theta2", r"$\kappa_2$", (0.8, 0.5, 0.2), (1.0, 0.8, 0.5)),
                    ):
                        for point, x in enumerate((0.0, 0.5, 1.0)):
                            writer.writerow({
                                "x": x,
                                "x_label": "x",
                                "parameter": parameter,
                                "parameter_label": label,
                                "posterior_mean": means[point],
                                "posterior_std": 0.1,
                                "prior_lower": -1.0,
                                "prior_upper": 1.0,
                                "theta0_phys": 2.0,
                                "true_kappa": truth[point],
                            })

            figure_path = plot_kappa_field_comparison(output_dir)

            self.assertTrue(figure_path.is_file())
            self.assertGreater(figure_path.stat().st_size, 0)

            for case, _ in CASES:
                for chain_index in range(1, 4):
                    chain_results = (
                        output_dir / case / "results" / "chains"
                        / f"chain_{chain_index:02d}" / "results"
                    )
                    chain_results.mkdir(parents=True)
                    (chain_results / "kappa_field_posterior_summary.csv").write_text(
                        summary_path.read_text(encoding="utf-8"),
                        encoding="utf-8",
                    )

            chain_figure_path = plot_kappa_field_chain_comparison(output_dir)
            self.assertTrue(chain_figure_path.is_file())
            self.assertGreater(chain_figure_path.stat().st_size, 0)

            theta_star_figure_path = plot_theta_star_field_chain_comparison(
                output_dir
            )
            self.assertTrue(theta_star_figure_path.is_file())
            self.assertGreater(theta_star_figure_path.stat().st_size, 0)
            theta_star_summary = output_dir / "theta_star_field_chain_summary.csv"
            with theta_star_summary.open(
                encoding="utf-8", newline=""
            ) as stream:
                first_row = next(csv.DictReader(stream))
            self.assertEqual(first_row["parameter"], "theta1")
            self.assertAlmostEqual(
                float(first_row["posterior_theta_star_mean"]), 2.0
            )
            self.assertAlmostEqual(float(first_row["true_theta_star"]), 2.0)


if __name__ == "__main__":
    unittest.main()
