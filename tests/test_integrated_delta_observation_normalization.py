from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

INTEGRATED_DELTA_DIR = (
    Path(__file__).resolve().parents[1] / "frameworks" / "integrated_delta"
)
sys.path.insert(0, str(INTEGRATED_DELTA_DIR))

from functs import normalize_observation_data


class IntegratedDeltaObservationNormalizationTests(unittest.TestCase):
    def test_observations_use_simulator_domain_and_response_scales(self):
        model_data = pd.DataFrame({
            "x_a": [2.0, 4.0, 6.0],
            "x_b": [10.0, 20.0, 30.0],
            "y_a": [10.0, 20.0, 30.0],
            "y_b": [100.0, 200.0, 300.0],
        })
        observation_data = pd.DataFrame({
            "x_a": [0.0, 8.0],
            "x_b": [0.0, 40.0],
            "xi_a": [15.0, 25.0],
            "xi_b": [150.0, 250.0],
        })

        normalized = normalize_observation_data(model_data, observation_data)

        np.testing.assert_allclose(normalized["x_a"], [-0.5, 1.5])
        np.testing.assert_allclose(normalized["x_b"], [-0.5, 1.5])
        np.testing.assert_allclose(normalized["xi_a"], [-0.5, 0.5])
        np.testing.assert_allclose(normalized["xi_b"], [-0.5, 0.5])

    def test_rejects_mismatched_response_dimensions(self):
        model_data = pd.DataFrame({
            "x_a": [0.0, 1.0],
            "y_a": [0.0, 1.0],
        })
        observation_data = pd.DataFrame({
            "x_a": [0.0, 1.0],
            "xi_a": [0.0, 1.0],
            "xi_b": [0.0, 1.0],
        })

        with self.assertRaisesRegex(ValueError, "response dimensions differ"):
            normalize_observation_data(model_data, observation_data)


if __name__ == "__main__":
    unittest.main()
