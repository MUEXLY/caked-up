#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
SEED="${1:-2028}"
N_MCMC="${2:-20000}"
BURN_IN="${3:-1000}"
N_CHAINS="${4:-3}"

for value in "$SEED" "$N_MCMC" "$BURN_IN" "$N_CHAINS"; do
    if [[ ! "$value" =~ ^[0-9]+$ ]]; then
        echo "Expected non-negative integer arguments: SEED [N_MCMC [BURN_IN [N_CHAINS]]]" >&2
        exit 2
    fi
done
if (( N_MCMC < 1 || N_CHAINS < 1 || BURN_IN > N_MCMC )); then
    echo "Require N_MCMC >= 1, N_CHAINS >= 1, and BURN_IN <= N_MCMC." >&2
    exit 2
fi

cd "$PROJECT_ROOT"
mkdir -p \
    tests/ib_data_volume_sensitivity/logs \
    tests/ib_data_volume_sensitivity/x_z_dependent_kappa/logs

EXPORTS="ALL,IB_STUDY_SEED=$SEED,IB_STUDY_N_MCMC=$N_MCMC,IB_STUDY_BURN_IN=$BURN_IN,IB_STUDY_N_CHAINS=$N_CHAINS"
PREPARE_JOB="$(sbatch --parsable --export="$EXPORTS" \
    tests/ib_data_volume_sensitivity/prepare.sbatch)"
PREPARE_JOB="${PREPARE_JOB%%;*}"

ARRAY_JOB="$(sbatch --parsable \
    --dependency="afterok:$PREPARE_JOB" \
    --array=0-15 \
    --export="$EXPORTS" \
    tests/ib_data_volume_sensitivity/x_z_dependent_kappa/run.sbatch)"
ARRAY_JOB="${ARRAY_JOB%%;*}"

POST_JOB="$(sbatch --parsable \
    --dependency="afterok:$ARRAY_JOB" \
    --export="$EXPORTS" \
    tests/ib_data_volume_sensitivity/postprocess.sbatch)"
POST_JOB="${POST_JOB%%;*}"

printf 'Preparation job: %s\n' "$PREPARE_JOB"
printf 'x-z dataset array job: %s\n' "$ARRAY_JOB"
printf 'Post-processing job (after all arrays succeed): %s\n' "$POST_JOB"
