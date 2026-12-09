import unittest

import numpy as np

from frameworks.integrated_delta.main import _fixed_theta_normalized


class FixedThetaInitializationTests(unittest.TestCase):
    def setUp(self):
        self.theta_sim_physical = np.array([
            [1.0, 10.0],
            [3.0, 30.0],
            [5.0, 50.0],
        ])
        self.theta_sim_normalized = np.array([
            [0.0, 0.0],
            [0.5, 0.5],
            [1.0, 1.0],
        ])

    def test_uses_simulator_mean_by_default(self):
        result = _fixed_theta_normalized(
            self.theta_sim_normalized,
            self.theta_sim_physical,
            {"theta_initialization": "fixed"},
        )
        np.testing.assert_allclose(result, [0.5, 0.5])

    def test_converts_configured_physical_theta0_to_normalized_scale(self):
        result = _fixed_theta_normalized(
            self.theta_sim_normalized,
            self.theta_sim_physical,
            {
                "theta_settings": {
                    "theta_initialization": "fixed",
                    "fixed_settings": {
                        "use_mean": False,
                        "fixed_values": [2.0, 40.0],
                    },
                }
            },
        )
        np.testing.assert_allclose(result, [0.25, 0.75])

    def test_rejects_wrong_number_of_theta0_values(self):
        with self.assertRaisesRegex(ValueError, "one physical theta0"):
            _fixed_theta_normalized(
                self.theta_sim_normalized,
                self.theta_sim_physical,
                {
                    "theta_settings": {
                        "fixed_settings": {
                            "use_mean": False,
                            "fixed_values": [2.0],
                        }
                    }
                },
            )


if __name__ == "__main__":
    unittest.main()
