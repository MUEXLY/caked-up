"""Generate synthetic PTW stress–strain curves for functional-r IB calibration."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEFAULT_OUTPUT = ROOT / "synthetic_datasets" / "ib_ptw_functional_r"
sys.path.insert(0, str(ROOT / "frameworks/integrated_delta"))



from frameworks.integrated_delta.ptw_mode import ptw_reduced_stress



SEED = 20261217
STRAIN_RATE_RANGE = (1e-3, 1e3)
TEMPERATURE_RANGE_C = (50.0, 1200.0)
R_BASE = 0.009
R_AMPLITUDE = 0.0017
NOISE_SD = 10.0
TRUE_GLOBALS = {"p": 2.8, "s0": 0.016, "s_inf": 0.0032, "k": 0.28, "gamma": 0.018, "y0": 0.0048}
FIXED_CONSTANTS = {
    "y_inf": 0.001,
    "melting_temperature_k": 1600.0,
    "shear_modulus_0_mpa": 80000.0,
    "shear_modulus_temperature_slope": 0.25,
    "reference_rate_per_s": 1.0e5,
}


def r_truth(strain_rate, temperature_c):
    u_rate = (np.log10(strain_rate) - np.log10(STRAIN_RATE_RANGE[0])) / np.log10(
        STRAIN_RATE_RANGE[1] / STRAIN_RATE_RANGE[0]
    )
    u_temperature = (temperature_c - TEMPERATURE_RANGE_C[0]) / np.ptp(TEMPERATURE_RANGE_C)
    return R_BASE + R_AMPLITUDE * np.sin(2.0 * np.pi * u_rate) * np.cos(np.pi * u_temperature)


def _base_config(output):
    config = json.loads((ROOT / "frameworks/integrated_delta/config.json").read_text())
    template = copy.deepcopy(config)
    rel = output.relative_to(ROOT).as_posix() if output.is_relative_to(ROOT) else str(output)
    observation_path = f"./{rel}/observationData/" if output.is_relative_to(ROOT) else str(output / "observationData") + "/"
    config.update({
        "input_settings": {
            "input_delimiter": ",",
            "input_format": "ptw_koh_curves",
            "input_observations_path": observation_path,
            "curve_long_format": {
                "observation_file": "curves.csv",
                "case_id_column": "curve_id",
                "domain_columns": ["strain_rate", "temperature"],
                "sample_coordinate_column": "true_strain",
                "response_column": "true_stress",
            },
        },
        "calibration_settings": {
            "N_mcmc": 3000,
            "burn_in": 1000,
            "random_seed": SEED,
            "multi_chain_settings": {"enabled": False},
        },
        "ptw_settings": {
            "fixed_constants": FIXED_CONSTANTS,
            "global_parameter_priors": {
                "p": {"bounds": [1.0, 5.0], "initial": 2.8},
                "s0": {"bounds": [0.010, 0.022], "initial": 0.016},
                "s_inf": {"bounds": [0.0015, 0.0070], "initial": 0.0040},
                "k": {"bounds": [0.08, 0.55], "initial": 0.28},
                "gamma": {"bounds": [0.005, 0.040], "initial": 0.018},
                "y0": {"bounds": [0.002, 0.008], "initial": 0.0048},
            },
            "proposal_steps": [0.04, 0.00015, 0.00012, 0.006, 0.0005, 0.00010],
            "r_field_prior": {
                "mean": R_BASE,
                "log_standard_deviation": 0.8,
                "correlation_length": 0.35,
                "pcn_beta": 0.12,
            },
            "orthogonalization": {"method": "weighted_sensitivity_projection", "lambda": 10.0},
            "noise_prior": {"shape": 2.0, "scale": 100.0, "initial_sd": 12.0},
            "progress_interval": 50,
            "truth_field_settings": {"base": R_BASE, "amplitude": R_AMPLITUDE},
            "truth_global_parameters": TRUE_GLOBALS,
            "truth_noise_sd": NOISE_SD,
        },
        "output_settings": {
            "figures_path": f"./{rel}/figures/" if output.is_relative_to(ROOT) else str(output / "figures"),
            "results_options": {"results_path": f"./{rel}/results/" if output.is_relative_to(ROOT) else str(output / "results")},
        },
    })
    for section in ("input_settings", "calibration_settings", "output_settings"):
        config[section] = {**template[section], **config[section]}
    config["calibration_settings"]["multi_chain_settings"] = {"enabled": False}
    config["label_settings"] = {
        **template["label_settings"],
        "application_domain_labels": {
            "domain1": "Strain rate (s$^{-1}$)",
            "domain2": "Temperature (°C)",
        },
    }
    config["output_settings"]["figure_options"] = {
        **template["output_settings"]["figure_options"],
        **config["output_settings"].get("figure_options", {}),
    }
    config["output_settings"]["results_options"] = {
        **template["output_settings"]["results_options"],
        **config["output_settings"]["results_options"],
    }
    return config


def generate(output=DEFAULT_OUTPUT, overwrite=False):
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()) and not overwrite:
        raise FileExistsError(f"{output} already contains files; use --overwrite")
    observation_dir = output / "observationData"
    observation_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    rates = np.geomspace(*STRAIN_RATE_RANGE, 5)
    temperatures = np.linspace(*TEMPERATURE_RANGE_C, 5)
    strain_grid = np.linspace(0.015, 0.65, 24)
    noise_sd = NOISE_SD
    rows = []
    truth_rows = []
    curve_index = 0
    for temperature in temperatures:
        for rate in rates:
            curve_index += 1
            count = 17 + ((curve_index * 7) % 8)
            selected = np.unique(np.rint(np.linspace(0, len(strain_grid) - 1, count)).astype(int))
            strain = strain_grid[selected]
            r = float(r_truth(rate, temperature))
            stress_clean = ptw_reduced_stress(
                strain, rate, temperature, r, TRUE_GLOBALS, FIXED_CONSTANTS
            )
            stress_noise = rng.normal(0.0, noise_sd, size=len(strain))
            for i, (sample_strain, clean, error) in enumerate(zip(strain, stress_clean, stress_noise)):
                common = {
                    "curve_id": f"obs_{curve_index:03d}",
                    "strain_rate": rate,
                    "temperature": temperature,
                    "true_strain": float(sample_strain),
                }
                rows.append({**common, "true_stress": float(clean + error)})
                truth_rows.append({
                    **common,
                    "true_stress_clean": float(clean),
                    "true_stress_observed": float(clean + error),
                    "stress_noise": float(error),
                    "r_true": r,
                    **TRUE_GLOBALS,
                })
    with (observation_dir / "curves.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (output / "known_observations.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(truth_rows[0]))
        writer.writeheader()
        writer.writerows(truth_rows)
    metadata = {
        "dataset": "ib_ptw_functional_r",
        "purpose": "Synthetic reduced thermal-regime PTW calibration with one application-domain functional parameter and six global constants.",
        "seed": SEED,
        "n_observation_curves": curve_index,
        "native_curve_sample_count_range": [17, 24],
        "application_domain": {
            "strain_rate_s-1": list(STRAIN_RATE_RANGE),
            "temperature_C": list(TEMPERATURE_RANGE_C),
        },
        "functional_parameter": {"name": "r", "truth": "0.009 + 0.0017 sin(2 pi u_rate) cos(pi u_temperature)"},
        "global_parameter_truth": TRUE_GLOBALS,
        "fixed_constants": FIXED_CONSTANTS,
        "stress_noise_sd_mpa": noise_sd,
        "equation": "Reduced thermal PTW branch; r replaces the conventional initial-hardening-rate symbol theta. Unlisted high-rate and high-temperature yield terms are fixed or omitted as documented in README.md.",
    }
    (output / "dataset_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (output / "config.json").write_text(json.dumps(_base_config(output), indent=2) + "\n")
    print(f"Generated PTW functional-r dataset at {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    generate(args.output, overwrite=args.overwrite)
