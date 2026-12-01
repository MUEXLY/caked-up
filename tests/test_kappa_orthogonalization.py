import unittest

import numpy as np

from functs import (
    build_kappa_confounding_bases,
    get_delta_eta_orthogonalization_settings,
    get_kappa_orthogonalization_settings,
    orthogonalize_kappa_field,
)
from shrinkage import (
    FusedLassoPrior,
    GPPrior,
    HorseshoePrior,
    LassoPrior,
    SpikeSlabPrior,
)
from frameworks.integrated_delta.functs import (
    compute_kappa_confounding_bases,
    get_kappa_orthogonalization_settings as get_ib_kappa_orthogonalization_settings,
    orthogonalize_kappa_field as ib_orthogonalize_kappa_field,
    run_delta_sampler,
)


class KappaOrthogonalizationTests(unittest.TestCase):
    def setUp(self):
        self.sensitivity = np.array([
            [1.0, 0.2, 0.4],
            [0.8, 0.3, 0.1],
            [0.2, 1.0, 0.7],
            [0.1, 0.6, 1.2],
            [0.5, 0.4, 0.3],
        ])

    def test_confounding_basis_uses_non_k_columns(self):
        bases = build_kappa_confounding_bases(self.sensitivity)
        expected = np.diag(self.sensitivity[:, 1]) @ np.linalg.pinv(
            self.sensitivity
        ).T
        expected = np.delete(expected, 1, axis=1)
        np.testing.assert_allclose(bases[1], expected)
        self.assertEqual(bases[1].shape, (5, 2))

    def test_projection_removes_overlap_and_is_idempotent(self):
        basis = build_kappa_confounding_bases(self.sensitivity)[1]
        covariance = np.array([
            [1.5, 0.1, 0.0, 0.0, 0.0],
            [0.1, 1.2, 0.1, 0.0, 0.0],
            [0.0, 0.1, 1.4, 0.1, 0.0],
            [0.0, 0.0, 0.1, 1.3, 0.1],
            [0.0, 0.0, 0.0, 0.1, 1.1],
        ])
        field = np.array([0.3, -0.5, 1.2, 0.4, -0.2])
        projected = orthogonalize_kappa_field(field, basis, covariance)
        np.testing.assert_allclose(basis.T @ projected, 0.0, atol=1e-10)
        np.testing.assert_allclose(
            orthogonalize_kappa_field(projected, basis, covariance),
            projected,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            ib_orthogonalize_kappa_field(field, basis, covariance),
            projected,
        )

    def test_ib_sensitivity_basis_matches_main_definition(self):
        class LinearEmulator:
            def predict(self, inputs, return_std=False):
                means = inputs[:, 1] + 2.0 * inputs[:, 2]
                return (means, np.ones_like(means)) if return_std else means

        x = np.linspace(0.0, 1.0, len(self.sensitivity))[:, None]
        _, ib_bases = compute_kappa_confounding_bases(
            x, np.array([0.2, 0.4]), LinearEmulator()
        )
        np.testing.assert_allclose(
            ib_bases,
            build_kappa_confounding_bases(
                np.tile([1.0, 2.0], (len(x), 1))
            ),
        )

    def test_ib_sampler_keeps_weighted_projected_fields(self):
        class LinearEmulator:
            def predict(self, inputs, return_std=False):
                x = inputs[:, 0]
                theta = inputs[:, 1:]
                mean = theta[:, 0] + 2.0 * theta[:, 1] + 0.1 * x
                std = np.full(len(inputs), 0.05)
                return (mean, std) if return_std else mean

        x = np.linspace(0.0, 1.0, 6)[:, None]
        theta = np.array([0.2, 0.4])
        emulator = LinearEmulator()
        y = theta[0] + 2.0 * theta[1] + 0.1 * x[:, 0]
        _, bases = compute_kappa_confounding_bases(x, theta, emulator)
        chain, _, _ = run_delta_sampler(
            x,
            y,
            theta,
            emulator,
            dtheta=2,
            n_mcmc=5,
            burn_in=0,
            mh_scale_delta=0.05,
            random_seed=11,
            weighted_kappa_projection=True,
        )
        for sample in chain:
            for parameter, basis in enumerate(bases):
                np.testing.assert_allclose(
                    basis.T @ sample[parameter],
                    0.0,
                    atol=1e-8,
                )

    def test_weighted_method_config_is_independent_of_basis_method(self):
        settings = get_kappa_orthogonalization_settings({
            "orthogonalization_settings": {
                "delta_eta": {
                    "method": "basis_projection",
                    "settings": {"enabled": True, "theta_epsilon": 1e-2},
                },
                "kappa": {
                    "method": "weighted_sensitivity_projection",
                    "settings": {
                        "enabled": True,
                        "theta_epsilon": 1e-3,
                        "pinv_rcond": 1e-8,
                    },
                },
            }
        })
        delta_settings = get_delta_eta_orthogonalization_settings({
            "orthogonalization_settings": {
                "delta_eta": {
                    "method": "basis_projection",
                    "settings": {"enabled": False, "theta_epsilon": 1e-2},
                }
            }
        })
        ib_settings = get_ib_kappa_orthogonalization_settings({
            "orthogonalization_settings": {
                "kappa": {
                    "method": "basis_projection",
                    "settings": {
                        "enabled": True,
                        "theta_epsilon": 1e-4,
                    },
                }
            }
        })
        self.assertEqual(settings["method"], "weighted_sensitivity_projection")
        self.assertTrue(settings["enabled"])
        self.assertEqual(settings["theta_epsilon"], 1e-3)
        self.assertEqual(settings["pinv_rcond"], 1e-8)
        self.assertFalse(delta_settings["enabled"])
        self.assertEqual(ib_settings["method"], "basis_projection")
        self.assertTrue(ib_settings["enabled"])
        self.assertEqual(ib_settings["theta_epsilon"], 1e-4)

    def test_legacy_flat_orthogonality_config_remains_supported(self):
        settings = get_kappa_orthogonalization_settings({
            "orthogonalization_settings": {
                "method": "basis_projection",
                "basis_projection_settings": {
                    "orthogonalize_delta_eta": True,
                    "orthogonalize_kappa": False,
                    "theta_epsilon": 1e-2,
                },
                "kappa_method": "basis_projection",
                "kappa_method_settings": {"pinv_rcond": 1e-8},
            }
        })
        delta_settings = get_delta_eta_orthogonalization_settings({
            "orthogonalization_settings": {
                "method": "basis_projection",
                "basis_projection_settings": {
                    "orthogonalize_delta_eta": True,
                    "theta_epsilon": 1e-2,
                },
            }
        })
        self.assertFalse(settings["enabled"])
        self.assertEqual(settings["pinv_rcond"], 1e-8)
        self.assertTrue(delta_settings["enabled"])

    def test_prior_families_provide_finite_projection_covariances(self):
        x = np.linspace(0.0, 1.0, 5)[:, None]
        priors = [
            GPPrior({
                "ell_init": 0.3,
                "var_init": 0.7,
                "ell_prior": {"mu": 0.3, "sigma": 0.5},
                "var_prior": {"mu": 0.05, "sigma": 0.5},
            }),
            LassoPrior({
                "lambda_init": 0.8,
                "lambda_prior": {"shape": 2.0, "rate": 1.0},
            }),
            FusedLassoPrior({
                "lambda_init": 0.8,
                "lambda_prior": {"shape": 2.0, "rate": 1.0},
            }),
            HorseshoePrior({
                "tau_init": 0.5,
                "tau_prior": {"mu": 0.3, "sigma": 0.5},
            }),
            SpikeSlabPrior({
                "pi_init": 0.5,
                "pi_prior": {"alpha": 0.5, "beta": 0.5},
                "sigma_spike": 0.1,
                "sigma_slab": 1.0,
            }),
        ]
        for prior in priors:
            with self.subTest(prior=prior.name):
                covariance = prior.covariance(0, x)
                self.assertEqual(covariance.shape, (len(x), len(x)))
                self.assertTrue(np.all(np.isfinite(covariance)))
                self.assertGreaterEqual(
                    np.linalg.eigvalsh(covariance).min(),
                    -1e-8,
                )


if __name__ == "__main__":
    unittest.main()
