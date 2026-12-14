import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path(__file__).with_name("run_ib_true_kappa_prior_range.py")
SPEC = importlib.util.spec_from_file_location("ib_true_kappa_prior_range", SCRIPT)
STUDY = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(STUDY)


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class IBTrueKappaPriorRangeTests(unittest.TestCase):
    def test_preparation_preserves_design_and_builds_three_consistent_truth_scales(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "study"
            manifest = STUDY.prepare_cases(output)
            self.assertEqual(set(manifest["cases"]), {
                "within_theta_range", "bordering_theta_range", "outside_theta_range"
            })

            source_theta = read_rows(STUDY.SOURCE / "modelData/thetaVals.txt")
            expected_theta = np.asarray([
                [float(row["theta1"]), float(row["theta2"])]
                for row in source_theta
            ])
            source_kappa = read_rows(STUDY.SOURCE / "known_kappa.csv")
            source_noise = read_rows(STUDY.SOURCE / "known_observations.csv")
            ranges = manifest["theta_sample_ranges"]

            for case_id, _, scale in STUDY.CASE_SPECS:
                case_dir = output / case_id
                case_theta = read_rows(case_dir / "modelData/thetaVals.txt")
                np.testing.assert_allclose(
                    [[float(row["theta1"]), float(row["theta2"])] for row in case_theta],
                    expected_theta,
                )
                truth = read_rows(case_dir / "known_kappa.csv")
                for j in (1, 2):
                    np.testing.assert_allclose(
                        [float(row[f"kappa{j}"]) for row in truth],
                        scale * np.asarray([float(row[f"kappa{j}"]) for row in source_kappa]),
                    )
                observations = read_rows(case_dir / "known_observations.csv")
                np.testing.assert_allclose(
                    [float(row["noise"]) for row in observations],
                    [float(row["noise"]) for row in source_noise],
                )
                np.testing.assert_allclose(
                    [float(row["y_observed"]) - float(row["y_clean"]) for row in observations],
                    [float(row["noise"]) for row in observations],
                )

            outside = read_rows(output / "outside_theta_range/known_kappa.csv")
            self.assertGreater(
                max(float(row["kappa1"]) for row in outside),
                ranges["theta1"][1],
            )
            bordering = read_rows(output / "bordering_theta_range/known_kappa.csv")
            self.assertLess(
                max(float(row["kappa1"]) for row in bordering),
                ranges["theta1"][1],
            )
            self.assertLess(
                ranges["theta1"][1]
                - max(float(row["kappa1"]) for row in bordering),
                0.03,
            )

    def test_comparison_plot_uses_chain_summaries_and_writes_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            manifest = STUDY.prepare_cases(output)
            for case_index, (case_id, _, scale) in enumerate(STUDY.CASE_SPECS):
                chain_dir = output / case_id / "results/chains/chain_01/results"
                chain_dir.mkdir(parents=True)
                rows = []
                for i in range(3):
                    truth1 = scale * (0.5 + 0.1 * i)
                    truth2 = scale * (-0.4 + 0.05 * i)
                    rows.append({
                        "x": str(i), "z": "1.0",
                        "kappa1_mean": str(truth1 + 0.02 * (case_index + 1)),
                        "kappa1_std": "0.1", "true_kappa1": str(truth1),
                        "kappa2_mean": str(truth2 - 0.03),
                        "kappa2_std": "0.2", "true_kappa2": str(truth2),
                        "posterior_predictive_mean": str(1.0 + i + case_index * 0.1),
                        "posterior_predictive_std": "0.15",
                        "true_posterior_predictive": str(1.0 + i),
                    })
                fields = list(rows[0])
                with (chain_dir / "multivariate_surface_posterior_summary.csv").open(
                    "w", encoding="utf-8", newline=""
                ) as stream:
                    writer = csv.DictWriter(stream, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(rows)

            figure = STUDY.plot_comparison(output)
            self.assertTrue(figure.is_file())
            self.assertTrue(
                (output / "true_kappa_prior_range_physical_surfaces.png").is_file()
            )
            metrics = read_rows(output / "comparison_metrics.csv")
            self.assertEqual(len(metrics), 3)
            self.assertEqual(json.loads((output / "manifest.json").read_text())["cases"], manifest["cases"])


if __name__ == "__main__":
    unittest.main()
