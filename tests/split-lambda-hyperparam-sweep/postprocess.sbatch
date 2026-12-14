#!/bin/bash
#SBATCH --job-name=ib-hyperprior-rank
#SBATCH --output=tests/split-lambda-hyperparam-sweep/logs/postprocess_%j.out
#SBATCH --error=tests/split-lambda-hyperparam-sweep/logs/postprocess_%j.err
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$PROJECT_ROOT"
if [[ -f "$PROJECT_ROOT/venv/bin/activate" ]]; then
    source "$PROJECT_ROOT/venv/bin/activate"
fi

python tests/split-lambda-hyperparam-sweep/run_hyperparam_sweep.py \
    --post-process \
    --output-dir "${IB_SWEEP_OUTPUT_DIR:-results/ib_split_lambda_hyperparam_sweep}"
