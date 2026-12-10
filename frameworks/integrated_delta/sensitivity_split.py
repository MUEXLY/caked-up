"""Sensitivity-aligned joint kappa prior and sampler for standalone IB."""

from __future__ import annotations

import numpy as np

try:
    from .functs import (
        gibbs_sigma2,
        hyperprior_mean,
        log_likelihood_embedded,
        rbf_kernel,
    )
    from .physical_constraints import monotonicity_log_penalty
except ImportError:
    from functs import (
        gibbs_sigma2,
        hyperprior_mean,
        log_likelihood_embedded,
        rbf_kernel,
    )
    from physical_constraints import monotonicity_log_penalty


def build_sensitivity_split_model(
    x_obs,
    sensitivities,
    kappa_hyperpriors,
    lambda_value,
    rcond=1e-10,
    confounding_bases=None,
    ell=None,
    s=None,
    projection_strength=1.0,
):
    """Build the joint prior and kappa-theta projection for d=2 IB."""
    x_obs = np.asarray(x_obs, dtype=float)
    sensitivities = np.asarray(sensitivities, dtype=float)
    if x_obs.ndim != 2:
        raise ValueError("x_obs must be a two-dimensional domain array")
    if sensitivities.shape != (len(x_obs), 2):
        raise ValueError("sensitivity-split orthogonalization requires two parameters")
    if len(kappa_hyperpriors) != 2:
        raise ValueError("sensitivity-split orthogonalization requires two kappa priors")
    lambda_value = float(lambda_value)
    if not np.isfinite(lambda_value) or lambda_value <= 0:
        raise ValueError("lambda must be finite and positive")
    if rcond < 0:
        raise ValueError("rcond must be non-negative")
    projection_strength = float(projection_strength)
    if (
        not np.isfinite(projection_strength)
        or not 0.0 <= projection_strength <= 1.0
    ):
        raise ValueError(
            "projection_strength must be finite and between 0 and 1"
        )
    if not np.all(np.isfinite(sensitivities)):
        raise ValueError("sensitivities must be finite")

    norms = np.linalg.norm(sensitivities, axis=1)
    if np.any(norms <= np.finfo(float).eps):
        raise ValueError("Each observation must have nonzero parameter sensitivity")
    r = sensitivities / norms[:, None]
    q = np.column_stack((r[:, 1], -r[:, 0]))

    rho_means = np.asarray([
        hyperprior_mean(prior["rho"]) for prior in kappa_hyperpriors
    ])
    sigma_means = np.asarray([
        hyperprior_mean(prior["sigma"]) for prior in kappa_hyperpriors
    ])
    if np.any(rho_means <= 0) or np.any(sigma_means <= 0):
        raise ValueError("Configured rho and sigma prior means must be positive")
    ell = (
        float(np.exp(np.mean(np.log(rho_means))))
        if ell is None else float(ell)
    )
    s = (
        float(np.exp(np.mean(np.log(sigma_means))))
        if s is None else float(s)
    )
    if not np.isfinite(ell) or ell <= 0 or not np.isfinite(s) or s <= 0:
        raise ValueError("ell and s must be finite and positive")
    tau = s / np.sqrt(lambda_value)

    n_observations = len(x_obs)
    kernel = rbf_kernel(x_obs, x_obs, ell=ell, var=1.0)
    kernel += 1e-8 * np.eye(n_observations)

    constant_basis = np.zeros((2 * n_observations, 2))
    constant_basis[:n_observations, 0] = 1.0
    constant_basis[n_observations:, 1] = 1.0
    seen_basis = np.zeros((2 * n_observations, n_observations))
    unseen_basis = np.zeros_like(seen_basis)
    seen_basis[:n_observations] = np.diag(r[:, 0])
    seen_basis[n_observations:] = np.diag(r[:, 1])
    unseen_basis[:n_observations] = np.diag(q[:, 0])
    unseen_basis[n_observations:] = np.diag(q[:, 1])

    prior_covariance = (
        s**2 * constant_basis @ constant_basis.T
        + s**2 * seen_basis @ kernel @ seen_basis.T
        + tau**2 * unseen_basis @ kernel @ unseen_basis.T
    )

    constraints = np.zeros((2 * n_observations, 2))
    if confounding_bases is None:
        sensitivity_pinv_transpose = np.linalg.pinv(
            sensitivities, rcond=rcond
        ).T
        confounding_bases = []
        for parameter in range(2):
            direction = (
                np.diag(sensitivities[:, parameter])
                @ sensitivity_pinv_transpose
            )
            confounding_bases.append(
                np.delete(direction, parameter, axis=1)
            )
    if len(confounding_bases) != 2:
        raise ValueError("confounding_bases must contain one basis per parameter")
    for parameter, basis in enumerate(confounding_bases):
        basis = np.asarray(basis, dtype=float)
        if basis.shape != (n_observations, 1):
            raise ValueError(
                "Each two-parameter confounding basis must have shape (N, 1)"
            )
        rows = slice(
            parameter * n_observations,
            (parameter + 1) * n_observations,
        )
        constraints[rows, parameter] = basis[:, 0]

    covariance_constraints = prior_covariance @ constraints
    constraint_gram = constraints.T @ covariance_constraints
    exact_projection = np.eye(2 * n_observations) - (
        covariance_constraints
        @ np.linalg.pinv(constraint_gram, rcond=rcond)
        @ constraints.T
    )
    projection = (
        np.eye(2 * n_observations)
        - projection_strength * (np.eye(2 * n_observations) - exact_projection)
    )

    ell_prior = {
        "mu": float(np.mean([
            prior["rho"]["log_mu"] for prior in kappa_hyperpriors
        ])),
        "sigma": float(np.sqrt(np.mean([
            prior["rho"]["log_sigma"] ** 2
            for prior in kappa_hyperpriors
        ]))),
    }
    var_prior = {
        "mu": float(2.0 * np.mean([
            prior["sigma"]["log_mu"] for prior in kappa_hyperpriors
        ])),
        "sigma": float(2.0 * np.sqrt(np.mean([
            prior["sigma"]["log_sigma"] ** 2
            for prior in kappa_hyperpriors
        ]))),
    }
    tau_var_prior = {
        "mu": var_prior["mu"] - np.log(lambda_value),
        "sigma": var_prior["sigma"],
    }
    shared_hyperpriors = [{
        "ell_prior": ell_prior,
        "var_prior": var_prior,
        "tau_var_prior": tau_var_prior,
    }]
    proposal_step_sizes = {
        "log_ell": float(np.exp(np.mean(np.log([
            prior.get("hyperparameter_step_sizes", {}).get("log_rho", 0.1)
            for prior in kappa_hyperpriors
        ])))),
        "log_s": float(np.exp(np.mean(np.log([
            prior.get("hyperparameter_step_sizes", {}).get("log_sigma", 0.1)
            for prior in kappa_hyperpriors
        ])))),
    }
    hyperparameter_values = np.array([ell, s**2, tau**2], dtype=float)

    return {
        "x_obs": x_obs,
        "sensitivities": sensitivities,
        "kappa_hyperpriors": kappa_hyperpriors,
        "confounding_bases": [
            np.asarray(basis, dtype=float)
            for basis in confounding_bases
        ],
        "rcond": rcond,
        "r": r,
        "q": q,
        "kernel": kernel,
        "kernel_cholesky": np.linalg.cholesky(kernel),
        "ell": ell,
        "s": s,
        "tau": tau,
        "lambda": lambda_value,
        "constant_basis": constant_basis,
        "seen_basis": seen_basis,
        "unseen_basis": unseen_basis,
        "prior_covariance": prior_covariance,
        "constraints": constraints,
        "projection": projection,
        "projection_strength": projection_strength,
        "hyperparameter_values": hyperparameter_values,
        "hyperparameter_priors": shared_hyperpriors,
        "hyperparameter_proposal_step_sizes": proposal_step_sizes,
        "hyperparameter_fields": [
            ("ell_prior", r"$\ell$"),
            ("var_prior", r"$s^2$"),
            ("tau_var_prior", r"$\tau^2$"),
        ],
    }


def _physical_sensitivity_split_state(whitened_state, model):
    """Map standard-normal latent vectors to c, m, and n fields."""
    root = model["kernel_cholesky"]
    return {
        "c": model["s"] * whitened_state["c"],
        "m": model["s"] * root @ whitened_state["m"],
        "n": model["tau"] * root @ whitened_state["n"],
    }


def _log_hyperprior(model):
    """Evaluate the shared lognormal priors in log-parameter coordinates."""
    priors = model["hyperparameter_priors"][0]
    ell_prior = priors["ell_prior"]
    var_prior = priors["var_prior"]
    log_s_prior = {
        "mu": var_prior["mu"] / 2.0,
        "sigma": var_prior["sigma"] / 2.0,
    }

    def normal_log_density(value, prior):
        standardized = (value - prior["mu"]) / prior["sigma"]
        return (
            -np.log(prior["sigma"])
            -0.5 * np.log(2.0 * np.pi)
            -0.5 * standardized**2
        )

    return float(
        normal_log_density(np.log(model["ell"]), ell_prior)
        + normal_log_density(np.log(model["s"]), log_s_prior)
    )


def project_sensitivity_split_state(state, model):
    """Return constrained kappa and n-hat from a latent c, m, n state."""
    c = np.asarray(state["c"], dtype=float)
    m = np.asarray(state["m"], dtype=float)
    n = np.asarray(state["n"], dtype=float)
    constant = model["constant_basis"] @ c
    raw = (
        constant
        + model["seen_basis"] @ m
        + model["unseen_basis"] @ n
    )
    constrained = model["projection"] @ raw
    n_hat = np.sum(
        model["q"] * (
            constrained.reshape(2, -1).T - c[None, :]
        ),
        axis=1,
    )
    return constrained.reshape(2, -1), n_hat


def decompose_sensitivity_split_state(state, model):
    """Return the three projected kappa contributions and their exact sum."""
    n_observations = model["constant_basis"].shape[0] // 2
    components = {
        "c": (
            model["projection"]
            @ model["constant_basis"]
            @ np.asarray(state["c"], dtype=float)
        ).reshape(2, n_observations),
        "m": (
            model["projection"]
            @ model["seen_basis"]
            @ np.asarray(state["m"], dtype=float)
        ).reshape(2, n_observations),
        "n": (
            model["projection"]
            @ model["unseen_basis"]
            @ np.asarray(state["n"], dtype=float)
        ).reshape(2, n_observations),
    }
    components["sum"] = components["c"] + components["m"] + components["n"]
    return components


def run_sensitivity_split_sampler(
    x_obs,
    y_obs,
    theta,
    gp_eta,
    model,
    n_mcmc,
    burn_in,
    sigma2_initial=0.02**2,
    sigma2_prior_a=2.0,
    sigma2_prior_b=0.5,
    adapt_interval=50,
    physical_constraints=None,
    progress_interval=50,
):
    """Sample whitened fields jointly and hyperparameters for fixed lambda."""
    x_obs = np.asarray(x_obs, dtype=float)
    y_obs = np.asarray(y_obs, dtype=float).reshape(-1)
    theta = np.asarray(theta, dtype=float)
    n_mcmc = int(n_mcmc)
    burn_in = int(burn_in)
    adapt_interval = max(1, int(adapt_interval))
    progress_interval = int(progress_interval)
    if n_mcmc < 1:
        raise ValueError("n_mcmc must be positive")
    if not 0 <= burn_in <= n_mcmc:
        raise ValueError("burn_in must be between zero and n_mcmc")
    if progress_interval < 1:
        raise ValueError("progress_interval must be positive")
    if len(x_obs) != len(y_obs):
        raise ValueError("x_obs and y_obs must have matching lengths")
    if theta.shape != (2,):
        raise ValueError("sensitivity-split orthogonalization requires two parameters")

    n_observations = len(x_obs)
    hyper_step_sizes = np.array([
        model["hyperparameter_proposal_step_sizes"]["log_ell"],
        model["hyperparameter_proposal_step_sizes"]["log_s"],
    ])
    step_size_trace = np.empty((n_mcmc + 1, 2))
    step_size_trace[0] = hyper_step_sizes
    acceptance = [[], []]
    accepted_counts = np.zeros(2, dtype=int)
    state = {
        "c": np.random.randn(2),
        "m": np.random.randn(n_observations),
        "n": np.random.randn(n_observations),
    }
    kappa_chain = np.empty((n_mcmc, 2, n_observations))
    n_hat_chain = np.empty((n_mcmc, n_observations))
    c_chain = np.empty((n_mcmc, 2))
    m_chain = np.empty((n_mcmc, n_observations))
    n_chain = np.empty((n_mcmc, n_observations))
    component_kappa_chain = np.empty((n_mcmc, 4, 2, n_observations))
    reconstruction_error_chain = np.empty((n_mcmc, 2))
    log_target_chain = np.empty(n_mcmc)
    sigma2_chain = np.empty(n_mcmc)
    sigma2 = float(sigma2_initial)
    hyperparameter_trace = np.empty((n_mcmc + 1, 1, 3))
    hyperparameter_trace[0, 0] = model["hyperparameter_values"]
    slice_shrinkages = np.empty(n_mcmc, dtype=int)
    slice_evaluations = np.empty(n_mcmc, dtype=int)
    hyperparameter_target_acceptance = 0.44
    adaptation_batches = 0

    def log_target(candidate_kappa, candidate_model=None):
        candidate_model = model if candidate_model is None else candidate_model
        score = float(log_likelihood_embedded(
            y_obs,
            x_obs,
            theta,
            candidate_kappa,
            gp_eta,
            sigma2,
        ))
        if physical_constraints and physical_constraints.get("enabled"):
            theta_star = np.broadcast_to(
                theta, (n_observations, len(theta))
            ) + candidate_kappa.T
            score += monotonicity_log_penalty(
                gp_eta, x_obs, theta_star, physical_constraints
            )
        return score

    def build_candidate_model(ell, s):
        return build_sensitivity_split_model(
            x_obs=model["x_obs"],
            sensitivities=model["sensitivities"],
            kappa_hyperpriors=model["kappa_hyperpriors"],
            lambda_value=model["lambda"],
            rcond=model["rcond"],
            confounding_bases=model["confounding_bases"],
            ell=ell,
            s=s,
            projection_strength=model["projection_strength"],
        )

    def project_whitened_state(whitened_state, state_model):
        physical_state = _physical_sensitivity_split_state(
            whitened_state, state_model
        )
        kappa, _ = project_sensitivity_split_state(
            physical_state, state_model
        )
        return physical_state, kappa

    physical_state, current_kappa = project_whitened_state(state, model)
    current_target = log_target(current_kappa)
    for iteration in range(n_mcmc):
        current_target = log_target(current_kappa)
        slice_level = current_target + np.log(max(
            np.random.rand(), np.finfo(float).tiny
        ))
        auxiliary = {
            name: np.random.randn(values.size)
            for name, values in state.items()
        }
        angle = np.random.uniform(0.0, 2.0 * np.pi)
        lower_angle = angle - 2.0 * np.pi
        upper_angle = angle
        shrinkages = 0
        for evaluation in range(1000):
            proposed_state = {
                name: (
                    values * np.cos(angle)
                    + auxiliary[name] * np.sin(angle)
                )
                for name, values in state.items()
            }
            proposed_physical, proposed_kappa = project_whitened_state(
                proposed_state, model
            )
            proposed_target = log_target(proposed_kappa)
            if np.isfinite(proposed_target) and proposed_target >= slice_level:
                state = proposed_state
                physical_state = proposed_physical
                current_kappa = proposed_kappa
                current_target = proposed_target
                break
            if angle < 0:
                lower_angle = angle
            else:
                upper_angle = angle
            angle = np.random.uniform(lower_angle, upper_angle)
            shrinkages += 1
        else:
            raise RuntimeError(
                "Joint elliptical-slice update exceeded 1000 bracket evaluations"
            )
        slice_shrinkages[iteration] = shrinkages
        slice_evaluations[iteration] = evaluation + 1

        for offset, (parameter, width) in enumerate(zip(
            ("ell", "s"), hyper_step_sizes
        )):
            block_index = offset
            current_log_value = np.log(model[parameter])
            proposed_log_value = current_log_value + width * np.random.randn()
            accepted = False
            if (
                np.log(np.finfo(float).tiny)
                < proposed_log_value
                < np.log(np.finfo(float).max)
            ):
                proposed_value = float(np.exp(proposed_log_value))
                proposed_ell = (
                    proposed_value if parameter == "ell" else model["ell"]
                )
                proposed_s = (
                    proposed_value if parameter == "s" else model["s"]
                )
                proposed_model = build_candidate_model(
                    proposed_ell, proposed_s
                )
                proposed_physical, proposed_kappa = project_whitened_state(
                    state, proposed_model
                )
                proposed_joint = (
                    log_target(proposed_kappa, proposed_model)
                    + _log_hyperprior(proposed_model)
                )
                current_joint = current_target + _log_hyperprior(model)
                accepted = (
                    np.isfinite(proposed_joint)
                    and (
                        not np.isfinite(current_joint)
                        or np.log(np.random.rand())
                        < proposed_joint - current_joint
                    )
                )
                if accepted:
                    model = proposed_model
                    physical_state = proposed_physical
                    current_kappa = proposed_kappa
                    current_target = log_target(current_kappa)
                    accepted_counts[block_index] += 1
            acceptance[block_index].append(bool(accepted))

        if (
            iteration < burn_in
            and (iteration + 1) % adapt_interval == 0
        ):
            adaptation_batches += 1
            start = max(0, iteration + 1 - adapt_interval)
            gain = 0.5 / np.sqrt(adaptation_batches)
            for block_index in range(2):
                recent_acceptance = np.mean(
                    acceptance[block_index][start:iteration + 1]
                )
                hyper_step_sizes[block_index] *= np.exp(
                    gain * (
                        recent_acceptance
                        - hyperparameter_target_acceptance
                    )
                )
                hyper_step_sizes[block_index] = np.clip(
                    hyper_step_sizes[block_index], 1e-4, 2.0
                )

        step_size_trace[iteration + 1] = hyper_step_sizes
        n_hat = np.sum(
            model["q"] * (
                current_kappa.T - physical_state["c"][None, :]
            ),
            axis=1,
        )
        n_hat_chain[iteration] = n_hat
        c_chain[iteration] = physical_state["c"]
        m_chain[iteration] = physical_state["m"]
        n_chain[iteration] = physical_state["n"]
        components = decompose_sensitivity_split_state(physical_state, model)
        for component_index, name in enumerate(("c", "m", "n", "sum")):
            component_kappa_chain[iteration, component_index] = components[name]
        reconstruction_error_chain[iteration] = np.max(
            np.abs(components["sum"] - current_kappa), axis=1
        )
        kappa_chain[iteration] = current_kappa
        sigma2 = gibbs_sigma2(
            y_obs,
            x_obs,
            theta,
            current_kappa,
            gp_eta,
            a=sigma2_prior_a,
            b=sigma2_prior_b,
            current_sigma2=sigma2,
        )
        sigma2_chain[iteration] = sigma2
        current_target = log_target(current_kappa)
        log_target_chain[iteration] = current_target
        hyperparameter_trace[iteration + 1, 0] = (
            model["ell"],
            model["s"]**2,
            model["tau"]**2,
        )
        if (
            (iteration + 1) % progress_interval == 0
            or iteration + 1 == n_mcmc
        ):
            window_start = max(0, iteration + 1 - progress_interval)
            recent_acceptance = [
                float(np.mean(trace[window_start:iteration + 1]))
                for trace in acceptance
            ]
            print(
                "[SENSITIVITY-SPLIT] "
                f"Iter {iteration + 1}/{n_mcmc} "
                f"log_target={current_target:.5g} "
                f"sigma2={sigma2:.5g} "
                f"ell={model['ell']:.5g} "
                f"s={model['s']:.5g} "
                f"tau={model['tau']:.5g} "
                f"max|kappa|={np.max(np.abs(current_kappa)):.5g} "
                f"c={np.array2string(physical_state['c'], precision=3)} "
                f"slice_shrinkages={int(slice_shrinkages[iteration])} "
                f"accept(ell,s)="
                f"{np.array2string(np.asarray(recent_acceptance), precision=2)} "
                f"log_step(ell,s)="
                f"{np.array2string(hyper_step_sizes, precision=3)}",
                flush=True,
            )

    return {
        "kappa_chain": kappa_chain,
        "n_hat_chain": n_hat_chain,
        "c_chain": c_chain,
        "m_chain": m_chain,
        "n_chain": n_chain,
        "component_kappa_chain": component_kappa_chain,
        "reconstruction_error_chain": reconstruction_error_chain,
        "log_target_chain": log_target_chain,
        "sigma2_chain": sigma2_chain,
        "accept_trace": acceptance,
        "step_size_trace": step_size_trace,
        "slice_shrinkage_trace": slice_shrinkages,
        "slice_evaluation_trace": slice_evaluations,
        "hyperparameter_trace": hyperparameter_trace,
        "hyperparameter_priors": model["hyperparameter_priors"],
        "hyperparameter_fields": model["hyperparameter_fields"],
        "hyperparameter_labels": ["shared m/n GP"],
        "acceptance_labels": [
            "log length scale",
            "shared GP scale",
        ],
        "step_size_labels": [
            "log length scale",
            "shared GP scale",
        ],
        "accepted_counts": accepted_counts,
    }
