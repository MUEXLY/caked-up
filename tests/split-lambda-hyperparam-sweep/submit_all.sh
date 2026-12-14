#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
N_MCMC="${1:-20000}"
BURN_IN="${2:-1000}"
N_CHAINS="${3:-3}"
SEED="${4:-2025}"
MAX_CONCURRENT="${5:-8}"
LAMBDAS="${IB_SWEEP_LAMBDAS:-1 10 100}"
RHO_LOG_MUS="${IB_SWEEP_RHO_LOG_MU_VALUES:--2.5 -2.0 -1.5}"
SIGMA_LOG_MUS="${IB_SWEEP_SIGMA_LOG_MU_VALUES:--0.5 0.0 0.5}"
RHO_LOG_SIGMA="${IB_SWEEP_RHO_LOG_SIGMA:-0.75}"
SIGMA_LOG_SIGMA="${IB_SWEEP_SIGMA_LOG_SIGMA:-0.75}"
OUTPUT_DIR="${IB_SWEEP_OUTPUT_DIR:-results/ib_split_lambda_hyperparam_sweep}"
CONFIG="${IB_SWEEP_CONFIG:-synthetic_datasets/ib_multivariate_surface_truth/x_z_dependent_kappa/config.json}"

for value in "$N_MCMC" "$BURN_IN" "$N_CHAINS" "$SEED" "$MAX_CONCURRENT"; do
    if [[ ! "$value" =~ ^[0-9]+$ ]]; then
        echo "Expected non-negative integers: N_MCMC BURN_IN N_CHAINS SEED MAX_CONCURRENT" >&2
        exit 2
    fi
done
if (( N_MCMC < 1 || N_CHAINS < 2 || BURN_IN > N_MCMC || MAX_CONCURRENT < 1 )); then
    echo "Require N_MCMC >= 1, N_CHAINS >= 2, BURN_IN <= N_MCMC, and MAX_CONCURRENT >= 1." >&2
    exit 2
fi

read -r -a LAMBDA_ARRAY <<< "$LAMBDAS"
read -r -a RHO_ARRAY <<< "$RHO_LOG_MUS"
read -r -a SIGMA_ARRAY <<< "$SIGMA_LOG_MUS"
if (( ${#LAMBDA_ARRAY[@]} == 0 || ${#RHO_ARRAY[@]} == 0 || ${#SIGMA_ARRAY[@]} == 0 )); then
    echo "Lambda and hyperprior grids must each contain at least one value." >&2
    exit 2
fi
CASE_COUNT=$(( ${#LAMBDA_ARRAY[@]} * ${#RHO_ARRAY[@]} * ${#SIGMA_ARRAY[@]} ))
LAST_CASE=$(( CASE_COUNT - 1 ))

cd "$PROJECT_ROOT"
mkdir -p tests/split-lambda-hyperparam-sweep/logs
EXPORTS="ALL,IB_SWEEP_N_MCMC=$N_MCMC,IB_SWEEP_BURN_IN=$BURN_IN,IB_SWEEP_N_CHAINS=$N_CHAINS,IB_SWEEP_SEED=$SEED,IB_SWEEP_LAMBDAS=$LAMBDAS,IB_SWEEP_RHO_LOG_MU_VALUES=$RHO_LOG_MUS,IB_SWEEP_SIGMA_LOG_MU_VALUES=$SIGMA_LOG_MUS,IB_SWEEP_RHO_LOG_SIGMA=$RHO_LOG_SIGMA,IB_SWEEP_SIGMA_LOG_SIGMA=$SIGMA_LOG_SIGMA,IB_SWEEP_OUTPUT_DIR=$OUTPUT_DIR,IB_SWEEP_CONFIG=$CONFIG"

PREPARE_JOB="$(sbatch --parsable --export="$EXPORTS" \
    tests/split-lambda-hyperparam-sweep/prepare.sbatch)"
PREPARE_JOB="${PREPARE_JOB%%;*}"

CASE_JOB="$(sbatch --parsable \
    --dependency="afterok:$PREPARE_JOB" \
    --array="0-${LAST_CASE}%${MAX_CONCURRENT}" \
    --export="$EXPORTS" \
    tests/split-lambda-hyperparam-sweep/case.sbatch)"
CASE_JOB="${CASE_JOB%%;*}"

# Rank all successful cases and mark missing/failed cases incomplete.
POST_JOB="$(sbatch --parsable \
    --dependency="afterany:$CASE_JOB" \
    --export="$EXPORTS" \
    tests/split-lambda-hyperparam-sweep/postprocess.sbatch)"
POST_JOB="${POST_JOB%%;*}"

printf 'Prepared sweep: %s\n' "$PREPARE_JOB"
printf 'Case array (%s configurations): %s\n' "$CASE_COUNT" "$CASE_JOB"
printf 'Ranking job (after array completion): %s\n' "$POST_JOB"
printf 'Output directory: %s\n' "$OUTPUT_DIR"
