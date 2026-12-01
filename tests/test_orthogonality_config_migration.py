import sys
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sensitivity_analysis"))

from generate_orthogonality_sensitivity import configure_case_orthogonality
from post_process_orthogonality_sensitivity import case_metadata


class OrthogonalityConfigMigrationTests(unittest.TestCase):
    def test_sweep_case_uses_nested_component_settings(self):
        settings = {
            "method": "basis_projection",
            "basis_projection_settings": {
                "orthogonalize_delta_eta": True,
                "orthogonalize_kappa": True,
                "theta_epsilon": 1e-2,
            },
            "kappa_method": "weighted_sensitivity_projection",
            "kappa_method_settings": {
                "enabled": True,
                "theta_epsilon": 2e-3,
                "pinv_rcond": 1e-8,
            },
            "prior_conditioning_settings": {"enabled": True},
        }

        configure_case_orthogonality(
            settings,
            {"orthogonalize_delta_eta": False, "orthogonalize_kappa": True},
        )

        self.assertEqual(
            settings["delta_eta"]["method"], "basis_projection"
        )
        self.assertFalse(settings["delta_eta"]["settings"]["enabled"])
        self.assertEqual(
            settings["delta_eta"]["settings"]["theta_epsilon"], 1e-2
        )
        self.assertEqual(
            settings["kappa"]["method"], "weighted_sensitivity_projection"
        )
        self.assertTrue(settings["kappa"]["settings"]["enabled"])
        self.assertEqual(settings["kappa"]["settings"]["pinv_rcond"], 1e-8)
        self.assertEqual(
            settings["prior_conditioning_settings"], {"enabled": True}
        )
        self.assertNotIn("basis_projection_settings", settings)
        self.assertNotIn("kappa_method", settings)

    def test_postprocessor_reads_nested_and_legacy_configs(self):
        nested = case_metadata({
            "calibration_settings": {
                "orthogonalization_settings": {
                    "delta_eta": {
                        "method": "basis_projection",
                        "settings": {"enabled": False},
                    },
                    "kappa": {
                        "method": "weighted_sensitivity_projection",
                        "settings": {"enabled": True},
                    },
                }
            }
        })
        legacy = case_metadata({
            "calibration_settings": {
                "orthogonalization_settings": {
                    "method": "basis_projection",
                    "basis_projection_settings": {
                        "orthogonalize_delta_eta": True,
                        "orthogonalize_kappa": False,
                    },
                    "kappa_method": "weighted_sensitivity_projection",
                    "kappa_method_settings": {"enabled": True},
                }
            }
        })

        self.assertFalse(nested["orthogonalize_delta_eta"])
        self.assertTrue(nested["orthogonalize_kappa"])
        self.assertTrue(legacy["orthogonalize_delta_eta"])
        self.assertTrue(legacy["orthogonalize_kappa"])


if __name__ == "__main__":
    unittest.main()
