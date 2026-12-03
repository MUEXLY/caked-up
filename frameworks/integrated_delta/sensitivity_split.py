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
):
    """Build the fixed joint prior and kappa-theta projection for d=2 IB."""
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
    ell = float(np.exp(np.mean(np.log(rho_means))))
    s = float(np.exp(np.mean(np.log(sigma_means))))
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
    projection = np.eye(2 * n_observations) - (
        covariance_constraints
        @ np.linalg.pinv(constraint_gram, rcond=rcond)
        @ constraints.T
    )

    shared_hyperpriors = [{
        "ell_prior": {
            "mu": float(np.mean([
                prior["rho"]["log_mu"] for prior in kappa_hyperpriors
            ])),
            "sigma": float(np.sqrt(np.mean([
                prior["rho"]["log_sigma"] ** 2
                for prior in kappa_hyperpriors
            ]))),
        },
        "var_prior": {
            "mu": float(2.0 * np.mean([
                prior["sigma"]["log_mu"] for prior in kappa_hyperpriors
            ])),
            "sigma": float(2.0 * np.sqrt(np.mean([
                prior["sigma"]["log_sigma"] ** 2
                for prior in kappa_hyperpriors
            ]))),
        },
    }]
    hyperparameter_values = np.array([ell, s**2], dtype=float)

    return {
        "r": r,
        "q": q,
        "kernel": kernel,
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
        "hyperparameter_values": hyperparameter_values,
        "hyperparameter_priors": shared_hyperpriors,
    }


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


def run_sensitivity_split_sampler(
    x_obs,
    y_obs,
    theta,
    gp_eta,
    model,
    n_mcmc,
    burn_in,
    sigma2_initial=0.02**2,
    proposal_step_size=0.15,
    adapt_interval=50,
    target_acceptance=0.35,
    physical_constraints=None,
    progress_interval=50,
):
    """Sample c, m, n with prior-reversible pCN proposals for fixed lambda."""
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
    if not 0 < proposal_step_size <= 1:
        raise ValueError("proposal_step_size must be in (0, 1]")

    n_observations = len(x_obs)
    kernel_cholesky = np.linalg.cholesky(model["kernel"])
    block_covariance_roots = (
        model["s"] * np.eye(2),
        model["s"] * kernel_cholesky,
        model["tau"] * kernel_cholesky,
    )
    block_names = ("c", "m", "n")
    step_sizes = np.full(3, float(proposal_step_size))
    step_size_trace = np.empty((n_mcmc + 1, 3))
    step_size_trace[0] = step_sizes
    acceptance = [[] for _ in block_names]
    accepted_counts = np.zeros(3, dtype=int)
    state = {
        "c": model["s"] * np.random.randn(2),
        "m": model["s"] * kernel_cholesky @ np.random.randn(n_observations),
        "n": model["tau"] * kernel_cholesky @ np.random.randn(n_observations),
    }
    kappa_chain = np.empty((n_mcmc, 2, n_observations))
    n_hat_chain = np.empty((n_mcmc, n_observations))
    c_chain = np.empty((n_mcmc, 2))
    sigma2_chain = np.empty(n_mcmc)
    sigma2 = float(sigma2_initial)

    def log_target(candidate, candidate_kappa=None):
        if candidate_kappa is None:
            candidate_kappa, _ = project_sensitivity_split_state(
                candidate, model
            )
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

    current_kappa, _ = project_sensitivity_split_state(state, model)
    current_target = log_target(state, current_kappa)
    for iteration in range(n_mcmc):
        for block_index, name in enumerate(block_names):
            beta = step_sizes[block_index]
            prior_root = block_covariance_roots[block_index]
            proposal = (
                np.sqrt(1.0 - beta**2) * state[name]
                + beta * prior_root @ np.random.randn(state[name].size)
            )
            proposed_state = dict(state)
            proposed_state[name] = proposal
            proposed_kappa, _ = project_sensitivity_split_state(
                proposed_state, model
            )
            proposed_target = log_target(proposed_state, proposed_kappa)
            accepted = (
                np.isfinite(proposed_target)
                and (
                    not np.isfinite(current_target)
                    or np.log(np.random.rand())
                    < proposed_target - current_target
                )
            )
            if accepted:
                state = proposed_state
                current_kappa = proposed_kappa
                current_target = proposed_target
                accepted_counts[block_index] += 1
            acceptance[block_index].append(bool(accepted))

        if (
            iteration < burn_in
            and (iteration + 1) % adapt_interval == 0
        ):
            start = max(0, iteration + 1 - adapt_interval)
            for block_index in range(3):
                recent_acceptance = np.mean(
                    acceptance[block_index][start:iteration + 1]
                )
                step_sizes[block_index] *= np.exp(
                    0.05 * (recent_acceptance - target_acceptance)
                )
                step_sizes[block_index] = np.clip(
                    step_sizes[block_index], 1e-3, 0.999
                )

        step_size_trace[iteration + 1] = step_sizes
        n_hat = np.sum(
            model["q"] * (
                current_kappa.T - state["c"][None, :]
            ),
            axis=1,
        )
        n_hat_chain[iteration] = n_hat
        c_chain[iteration] = state["c"]
        kappa_chain[iteration] = current_kappa
        sigma2 = gibbs_sigma2(
            y_obs,
            x_obs,
            theta,
            current_kappa,
            gp_eta,
            a=2.0,
            b=0.5,
            current_sigma2=sigma2,
        )
        sigma2_chain[iteration] = sigma2
        current_target = log_target(state, current_kappa)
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
                f"max|kappa|={np.max(np.abs(current_kappa)):.5g} "
                f"c={np.array2string(state['c'], precision=3)} "
                f"accept(c,m,n)={np.array2string(np.asarray(recent_acceptance), precision=2)} "
                f"step(c,m,n)={np.array2string(step_sizes, precision=3)}",
                flush=True,
            )

    hyperparameter_trace = np.tile(
        model["hyperparameter_values"], (n_mcmc + 1, 1, 1)
    )
    return {
        "kappa_chain": kappa_chain,
        "n_hat_chain": n_hat_chain,
        "c_chain": c_chain,
        "sigma2_chain": sigma2_chain,
        "accept_trace": acceptance,
        "step_size_trace": step_size_trace,
        "hyperparameter_trace": hyperparameter_trace,
        "hyperparameter_priors": model["hyperparameter_priors"],
        "hyperparameter_labels": ["shared m/n GP"],
        "acceptance_labels": [
            "constant c",
            "seen field m",
            "unseen field n",
        ],
        "step_size_labels": [
            "constant c",
            "seen field m",
            "unseen field n",
        ],
        "accepted_counts": accepted_counts,
    }
