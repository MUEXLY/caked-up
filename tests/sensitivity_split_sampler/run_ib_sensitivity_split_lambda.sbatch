#!/bin/bash
#SBATCH --job-name=ib-sensitivity-lambda
#SBATCH --output=tests/sensitivity_split_sampler/slurm_lambda_%j.out
#SBATCH --error=tests/sensitivity_split_sampler/slurm_lambda_%j.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$PROJECT_ROOT"

if [[ -f "$PROJECT_ROOT/venv/bin/activate" ]]; then
    source "$PROJECT_ROOT/venv/bin/activate"
fi

python tests/sensitivity_split_sampler/run_ib_sensitivity_split_lambda.py "$@"
