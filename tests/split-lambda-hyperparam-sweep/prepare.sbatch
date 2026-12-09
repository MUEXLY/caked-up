#!/bin/bash
#SBATCH --job-name=ib-hyperprior-prepare
#SBATCH --output=tests/split-lambda-hyperparam-sweep/logs/prepare_%j.out
#SBATCH --error=tests/split-lambda-hyperparam-sweep/logs/prepare_%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$PROJECT_ROOT"
if [[ -f "$PROJECT_ROOT/venv/bin/activate" ]]; then
    source "$PROJECT_ROOT/venv/bin/activate"
fi

read -r -a LAMBDAS <<< "${IB_SWEEP_LAMBDAS:-1 10 100}"
read -r -a RHO_LOG_MUS <<< "${IB_SWEEP_RHO_LOG_MU_VALUES:--2.5 -2.0 -1.5}"
read -r -a SIGMA_LOG_MUS <<< "${IB_SWEEP_SIGMA_LOG_MU_VALUES:--0.5 0.0 0.5}"

python tests/split-lambda-hyperparam-sweep/run_hyperparam_sweep.py \
    --prepare-only \
    --config "${IB_SWEEP_CONFIG:-synthetic_datasets/ib_multivariate_surface_truth/x_z_dependent_kappa/config.json}" \
    --output-dir "${IB_SWEEP_OUTPUT_DIR:-results/ib_split_lambda_hyperparam_sweep}" \
    --lambdas "${LAMBDAS[@]}" \
    --rho-log-mu "${RHO_LOG_MUS[@]}" \
    --sigma-log-mu "${SIGMA_LOG_MUS[@]}" \
    --rho-log-sigma "${IB_SWEEP_RHO_LOG_SIGMA:-0.75}" \
    --sigma-log-sigma "${IB_SWEEP_SIGMA_LOG_SIGMA:-0.75}" \
    --n-mcmc "${IB_SWEEP_N_MCMC:-20000}" \
    --burn-in "${IB_SWEEP_BURN_IN:-1000}" \
    --n-chains "${IB_SWEEP_N_CHAINS:-3}" \
    --seed "${IB_SWEEP_SEED:-2025}"
