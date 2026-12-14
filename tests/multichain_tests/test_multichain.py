import csv
import json
from pathlib import Path

import numpy as np

from frameworks.integrated_delta.multichain import (
    _math_label,
    compute_kappa_confounding_trace,
    load_true_response_surface,
    plot_multivariate_surface_summaries,
    run_multichain_if_enabled,
    sample_prior_fields,
    write_kappa_confounding_trace,
    write_multivariate_surface_summary,
)


class _GaussianFieldPrior:
    def covariance(self, index, x_obs):
        return (index + 1.0) * np.eye(len(x_obs))


def test_prior_field_initializations_are_distinct():
    priors = [_GaussianFieldPrior(), _GaussianFieldPrior()]
    x_obs = np.arange(4.0)

    np.random.seed(11)
    first = sample_prior_fields(priors, x_obs)
    np.random.seed(12)
    second = sample_prior_fields(priors, x_obs)

    assert first.shape == (2, 4)
    assert np.isfinite(first).all()
    assert not np.array_equal(first, second)


def test_kappa_confounding_trace_matches_projection_formula_and_saves_outputs(
    tmp_path,
):
    sensitivities = np.array([[1.0, 0.2], [0.5, 1.0], [1.5, 0.8]])
    kappa_chain = np.array([
        [[0.1, 0.3, -0.2], [0.5, -0.1, 0.2]],
        [[0.2, 0.4, -0.1], [0.4, 0.0, 0.3]],
    ])

    columns, trace = compute_kappa_confounding_trace(
        sensitivities, kappa_chain
    )
    pinv = np.linalg.pinv(sensitivities)
    expected_b21 = pinv @ (
        sensitivities[:, 0] * kappa_chain[0, 0]
    )
    expected_b12 = pinv @ (
        sensitivities[:, 1] * kappa_chain[0, 1]
    )
    assert columns == ["B_2_1", "B_1_2"]
    assert np.allclose(trace[0, :, 0], expected_b21)
    assert np.allclose(trace[0, :, 1], expected_b12)

    csv_path, plot_path = write_kappa_confounding_trace(
        sensitivities,
        kappa_chain,
        tmp_path / "results",
        tmp_path / "figures",
    )
    assert csv_path.exists()
    assert plot_path is not None and plot_path.exists()
    with csv_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    assert rows[0]["B_2_1"] == str(trace[0, 1, 0])


class _SurfaceEmulator:
    def predict(self, inputs, return_std=False):
        mean = inputs[:, 0] + 2.0 * inputs[:, 1] + inputs[:, 2] - inputs[:, 3]
        std = np.full(len(inputs), 0.1)
        return (mean, std) if return_std else mean


def test_multivariate_surface_summaries_write_chain_fields_and_plots(tmp_path):
    domain = np.array([
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.5, 0.5],
    ])
    delta_chain = np.zeros((4, 2, len(domain)))
    delta_chain[:, 0, :] = np.linspace(0.0, 0.3, 4)[:, None]
    delta_chain[:, 1, :] = np.linspace(-0.2, 0.1, 4)[:, None]
    delta_physical = delta_chain * np.array([2.0, 3.0])[None, :, None]

    chain_paths = []
    for chain_index in range(2):
        chain_results = tmp_path / f"chain_{chain_index + 1}" / "results"
        chain_results.mkdir(parents=True)
        shifted_delta = delta_chain + chain_index * 0.05
        shifted_physical = delta_physical + chain_index * 0.05
        summary_path, observation_path = write_multivariate_surface_summary(
            chain_results,
            domain,
            domain,
            np.sum(domain, axis=1),
            domain,
            np.sum(domain, axis=1),
            shifted_delta,
            shifted_physical,
            np.full(len(delta_chain), 0.02),
            np.array([0.2, 0.4]),
            _SurfaceEmulator(),
            posterior_start=1,
            posterior_samples=3,
            domain_bounds_physical=np.array([[0.0, 0.0], [1.0, 1.0]]),
            theta_scales=np.array([2.0, 3.0]),
            response_offset=10.0,
            response_scale=2.0,
            domain_labels=["x", "z"],
            grid_points_per_dimension=5,
            true_kappa_fields=np.vstack((
                np.full(25, 0.1),
                np.full(25, -0.2),
            )),
            true_posterior_predictive=np.full(25, 7.5),
        )
        assert summary_path.is_file()
        assert observation_path.is_file()
        with summary_path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 25
        assert np.isclose(float(rows[0]["x"]), 0.0)
        assert np.isclose(float(rows[0]["z"]), 0.0)
        assert all(
            np.isfinite(float(row["posterior_predictive_mean"]))
            for row in rows
        )
        assert np.isclose(float(rows[0]["posterior_predictive_mean"]), 10.0)
        assert np.isclose(
            float(rows[0]["posterior_predictive_std"]), np.sqrt(0.12)
        )
        assert np.isclose(
            float(rows[0]["kappa1_mean"]), 0.4 + chain_index * 0.05
        )
        assert np.isclose(float(rows[0]["true_kappa1"]), 0.1)
        assert np.isclose(
            float(rows[0]["true_posterior_predictive"]), 7.5
        )
        chain_paths.append(chain_results)

    figures = plot_multivariate_surface_summaries(
        chain_paths,
        tmp_path / "figures",
        ["x", "z"],
        [r"$\kappa_1$", r"$\kappa_2$"],
        "Response",
        cutout_planes_per_dimension=3,
    )
    assert [path.name for path in figures] == [
        "multichain_kappa1_surface.png",
        "multichain_kappa2_surface.png",
        "multichain_posterior_predictive_surface.png",
    ]
    assert all(path.is_file() and path.stat().st_size > 0 for path in figures)
    individual_figures = plot_multivariate_surface_summaries(
        [chain_paths[0]],
        tmp_path / "chain_01_figures",
        ["x", "z"],
        [r"\kappa_1", r"\kappa_2"],
        "Response",
        cutout_planes_per_dimension=3,
        figure_prefix="chain_01",
    )
    assert [path.name for path in individual_figures] == [
        "chain_01_kappa1_surface.png",
        "chain_01_kappa2_surface.png",
        "chain_01_posterior_predictive_surface.png",
    ]
    assert all(path.is_file() and path.stat().st_size > 0 for path in individual_figures)
    assert _math_label(r"\kappa_1") == r"$\kappa_1$"
    assert _math_label(r"$\kappa_1$") == r"$\kappa_1$"


def test_multichain_runner_writes_chain_overlays_and_manifest(tmp_path):
    child_script = tmp_path / "fake_chain.py"
    child_script.write_text(
        """
import csv
import json
from pathlib import Path
import sys

config = json.loads(Path(sys.argv[1]).read_text())
chain = config["calibration_settings"]["multi_chain_settings"]["chain_index"]
results = Path(config["output_settings"]["results_path"])
results.mkdir(parents=True, exist_ok=True)

with (results / "kappa_field_posterior_summary.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=[
        "x", "x_label", "parameter", "parameter_label", "posterior_mean",
        "posterior_std", "prior_lower", "prior_upper", "theta0_phys", "true_kappa"
    ])
    writer.writeheader()
    for x, truth in ((0.0, -0.2), (1.0, 0.2)):
        writer.writerow({
            "x": x, "x_label": "x", "parameter": "theta1",
            "parameter_label": "kappa1", "posterior_mean": chain * 0.1,
            "posterior_std": 0.05, "prior_lower": -1, "prior_upper": 1,
            "theta0_phys": 0, "true_kappa": truth
        })

with (results / "kappa_trace_summary.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=["iteration", "kappa_1_mean"])
    writer.writeheader()
    for iteration in range(1, 4):
        writer.writerow({"iteration": iteration, "kappa_1_mean": chain + iteration})

with (results / "kappa_confounding_trace.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=[
        "iteration", "B_1_2", "B_2_1"
    ])
    writer.writeheader()
    for iteration in range(1, 4):
        writer.writerow({
            "iteration": iteration, "B_1_2": chain * 0.1 + iteration,
            "B_2_1": chain * 0.2 - iteration
        })

with (results / "posterior_predictive_chain_summary.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=[
        "x", "observed", "posterior_mean", "posterior_std"
    ])
    writer.writeheader()
    for x in (0.0, 1.0):
        writer.writerow({
            "x": x, "observed": x, "posterior_mean": x + chain * 0.1,
            "posterior_std": 0.1
        })
""",
        encoding="utf-8",
    )
    results = tmp_path / "results"
    figures = tmp_path / "figures"
    config = {
        "random_seed": 17,
        "calibration_settings": {
            "multi_chain_settings": {
                "enabled": True,
                "n_chains": 3,
                "initialize_from_prior": True,
                "random_seed": 17,
            }
        },
        "output_settings": {
            "results_path": str(results),
            "figures_path": str(figures),
        },
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    handled = run_multichain_if_enabled(
        config_path, child_script, config, "IBFU"
    )

    assert handled
    manifest = json.loads(
        (results / "multichain_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["chain_seeds"] == [17, 18, 19]
    assert len(manifest["overlay_figures"]) == 4
    assert all(Path(path).exists() for path in manifest["overlay_figures"])
    pooled = results / "kappa_field_posterior_summary.csv"
    with pooled.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert np.isclose(float(rows[0]["posterior_mean"]), 0.2)
