from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from frameworks.integrated_delta.plottingFuncts import plot_ib_mcmc_diagnostics


class IntegratedDeltaMCMCDiagnosticsTests(unittest.TestCase):
    def test_combined_diagnostic_figure_is_written(self):
        iterations = np.arange(6, dtype=float)
        hyperparameter_trace = np.empty((6, 2, 2))
        hyperparameter_trace[:, 0, 0] = np.exp(-1.0 + iterations * 0.02)
        hyperparameter_trace[:, 0, 1] = np.exp(-2.0 + iterations * 0.03)
        hyperparameter_trace[:, 1, 0] = np.exp(-0.5 + iterations * 0.01)
        hyperparameter_trace[:, 1, 1] = np.exp(-1.5 + iterations * 0.02)
        hyperparameter_priors = [
            {
                "ell_prior": {"mu": -1.0, "sigma": 0.5},
                "var_prior": {"mu": -2.0, "sigma": 0.6},
            },
            {
                "ell_prior": {"mu": -0.5, "sigma": 0.4},
                "var_prior": {"mu": -1.5, "sigma": 0.5},
            },
        ]
        acceptance = [
            [True, False, True, True, False],
            [False, True, True, False, True],
        ]
        step_sizes = np.array([
            [0.15, 0.2],
            [0.15, 0.2],
            [0.16, 0.21],
            [0.16, 0.21],
            [0.17, 0.22],
            [0.17, 0.22],
        ])

        with tempfile.TemporaryDirectory() as directory:
            path = plot_ib_mcmc_diagnostics(
                hyperparameter_trace=hyperparameter_trace,
                hyperparameter_priors=hyperparameter_priors,
                parameter_labels=[r"\kappa_1", r"\kappa_2"],
                accept_trace=acceptance,
                step_size_trace=step_sizes,
                burn_in=3,
                figures_directory=directory,
                acceptance_window=2,
            )
            self.assertTrue(Path(path).is_file())
            self.assertGreater(Path(path).stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
