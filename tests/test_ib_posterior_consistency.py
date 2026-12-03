import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "frameworks" / "integrated_delta"))

from frameworks.integrated_delta.functs import (
    _log_sigma2_conditional,
    gibbs_sigma2,
    posterior_predictive_moments,
)


class _PredictiveEmulator:
    def predict(self, inputs, return_std=False):
        mean = inputs[:, -1]
        std = np.full(len(inputs), 2.0)
        return (mean, std) if return_std else mean


class IBPosteriorConsistencyTests(unittest.TestCase):
    def test_sigma2_conditional_includes_emulator_variance(self):
        residuals = np.array([1.2, -0.4])
        emulator_variances = np.array([0.1, 2.0])
        sigma2 = 0.5
        a = 2.0
        b = 0.5

        actual = _log_sigma2_conditional(
            np.log(sigma2), residuals, emulator_variances, a, b
        )
        total_variances = sigma2 + emulator_variances
        expected = (
            -a * np.log(sigma2)
            - b / sigma2
            - 0.5
            * np.sum(
                np.log(total_variances)
                + residuals**2 / total_variances
            )
        )
        self.assertAlmostEqual(actual, expected)

    def test_sigma2_slice_update_returns_a_valid_variance(self):
        class Emulator:
            def predict(self, inputs, return_std=False):
                mean = np.zeros(len(inputs))
                std = np.full(len(inputs), 0.5)
                return (mean, std) if return_std else mean

        np.random.seed(17)
        result = gibbs_sigma2(
            y_obs=np.array([0.3, -0.1]),
            x_obs=np.array([[0.0], [1.0]]),
            theta=np.array([0.2]),
            delta=np.zeros((1, 2)),
            gp_eta=Emulator(),
            a=2.0,
            b=0.5,
            current_sigma2=0.04,
        )
        self.assertTrue(np.isfinite(result))
        self.assertGreater(result, 0)

    def test_predictive_moments_exclude_burnin_and_include_both_variances(self):
        delta_chain = np.array([[[99.0]], [[0.0]], [[2.0]]])
        sigma2_chain = np.array([100.0, 1.0, 3.0])

        mean, std, selected = posterior_predictive_moments(
            x_obs=np.array([[0.0]]),
            theta=np.array([0.0]),
            delta_chain=delta_chain,
            sigma2_chain=sigma2_chain,
            gp_eta=_PredictiveEmulator(),
            burn_in=1,
            n_samples=2,
            rng=np.random.default_rng(42),
        )

        self.assertEqual(set(selected), {1, 2})
        np.testing.assert_allclose(mean, [1.0])
        # Conditional variances are (sigma2 + emulator variance) = 5 and 7.
        # The between-state variance of means adds another 1.
        np.testing.assert_allclose(std, [np.sqrt(7.0)])


if __name__ == "__main__":
    unittest.main()
