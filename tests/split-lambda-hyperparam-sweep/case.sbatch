#!/bin/bash
#SBATCH --job-name=ib-hyperprior-case
#SBATCH --output=tests/split-lambda-hyperparam-sweep/logs/case_%A_%a.out
#SBATCH --error=tests/split-lambda-hyperparam-sweep/logs/case_%A_%a.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$PROJECT_ROOT"
if [[ -f "$PROJECT_ROOT/venv/bin/activate" ]]; then
    source "$PROJECT_ROOT/venv/bin/activate"
fi

: "${SLURM_ARRAY_TASK_ID:?Submit this script as a Slurm array job}"
python tests/split-lambda-hyperparam-sweep/run_hyperparam_sweep.py \
    --case-index "$SLURM_ARRAY_TASK_ID" \
    --output-dir "${IB_SWEEP_OUTPUT_DIR:-results/ib_split_lambda_hyperparam_sweep}"
