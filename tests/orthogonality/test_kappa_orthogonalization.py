import importlib.util
import unittest
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

def _load_main_module(module_name, path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_main_functs = _load_main_module("_main_functs", ROOT / "functs.py")
_previous_functs = sys.modules.get("functs")
sys.modules["functs"] = _main_functs
try:
    _main_shrinkage = _load_main_module("_main_shrinkage", ROOT / "shrinkage.py")
finally:
    if _previous_functs is None:
        del sys.modules["functs"]
    else:
        sys.modules["functs"] = _previous_functs

build_kappa_confounding_bases = _main_functs.build_kappa_confounding_bases
get_delta_eta_orthogonalization_settings = (
    _main_functs.get_delta_eta_orthogonalization_settings
)
get_kappa_orthogonalization_settings = (
    _main_functs.get_kappa_orthogonalization_settings
)
orthogonalize_kappa_field = _main_functs.orthogonalize_kappa_field
FusedLassoPrior = _main_shrinkage.FusedLassoPrior
GPPrior = _main_shrinkage.GPPrior
HorseshoePrior = _main_shrinkage.HorseshoePrior
LassoPrior = _main_shrinkage.LassoPrior
SpikeSlabPrior = _main_shrinkage.SpikeSlabPrior

from frameworks.integrated_delta.functs import (
    compute_kappa_confounding_bases,
    get_kappa_orthogonalization_settings as get_ib_kappa_orthogonalization_settings,
    mh_update_delta_k,
    mh_update_delta_hyperparams,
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

    def test_ib_mh_evaluates_likelihood_on_projected_proposals(self):
        class RecordingEmulator:
            def __init__(self):
                self.theta_inputs = []

            def predict(self, inputs, return_std=False):
                self.theta_inputs.extend(inputs[:, 1:].copy())
                mean = inputs[:, 1] + inputs[:, 2]
                std = np.full(len(inputs), 0.05)
                return (mean, std) if return_std else mean

        x = np.linspace(0.0, 1.0, 5)[:, None]
        theta = np.array([0.2, 0.4])
        emulator = RecordingEmulator()
        basis = np.ones((len(x), 1))
        covariance = np.eye(len(x))

        def project_state(fields):
            return np.asarray([
                ib_orthogonalize_kappa_field(
                    fields[parameter], basis, covariance
                )
                for parameter in range(fields.shape[0])
            ])

        initial = np.vstack((
            np.linspace(-1.0, 1.0, len(x)),
            np.linspace(1.0, -0.5, len(x)),
        ))
        np.random.seed(23)
        updated, accepted = mh_update_delta_k(
            0,
            initial.copy(),
            theta,
            ell_k=0.5,
            var_k=1.0,
            x_obs=x,
            y_obs=np.zeros(len(x)),
            gp_eta=emulator,
            sigma2=0.1,
            mh_scale=0.0,
            basis=np.eye(2),
            state_projection=project_state,
        )

        self.assertTrue(accepted)
        evaluated_corrections = np.asarray(emulator.theta_inputs) - theta
        self.assertEqual(len(evaluated_corrections), 2 * len(x))
        for correction in evaluated_corrections.reshape(2, len(x), 2):
            for parameter in range(2):
                np.testing.assert_allclose(
                    basis.T @ correction[:, parameter],
                    0.0,
                    atol=1e-10,
                )
        # The GP state remains the latent raw field; only its evaluated effect
        # is projected before the likelihood and constraint calculations.
        np.testing.assert_array_equal(updated, initial)

    def test_ib_hyperparameter_proposals_include_projection_target_change(self):
        x = np.linspace(0.0, 1.0, 5)[:, None]
        evaluated = []

        def target_adjustment(ell, variance):
            evaluated.append((ell, variance))
            return 0.0 if np.allclose((ell, variance), (0.5, 1.0)) else -np.inf

        np.random.seed(31)
        ell, variance, accepted = mh_update_delta_hyperparams(
            delta_k=np.zeros(len(x)),
            ell=0.5,
            var=1.0,
            x_md=x,
            prior_ell={"mu": -0.5, "sigma": 1.0},
            prior_var={"mu": 0.0, "sigma": 1.0},
            mh_scales={"log_ell_delta": 0.1, "log_var_delta": 0.1},
            target_adjustment=target_adjustment,
        )

        self.assertFalse(accepted)
        self.assertEqual((ell, variance), (0.5, 1.0))
        self.assertEqual(len(evaluated), 2)
        self.assertIn((0.5, 1.0), evaluated)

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
