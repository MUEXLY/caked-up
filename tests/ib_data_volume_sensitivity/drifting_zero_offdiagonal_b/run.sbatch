#!/bin/bash
#SBATCH --job-name=ib-zero-b-drift
#SBATCH --array=0-27
#SBATCH --output=tests/ib_data_volume_sensitivity/drifting_zero_offdiagonal_b/logs/%x_%A_%a.out
#SBATCH --error=tests/ib_data_volume_sensitivity/drifting_zero_offdiagonal_b/logs/%x_%A_%a.err
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
cd "$PROJECT_ROOT"

if [[ -f "$PROJECT_ROOT/venv/bin/activate" ]]; then
    source "$PROJECT_ROOT/venv/bin/activate"
fi

python tests/ib_data_volume_sensitivity/run_ib_data_volume_sensitivity.py \
    --run-task "$SLURM_ARRAY_TASK_ID" \
    --datasets drifting_zero_offdiagonal_b \
    --seed "${IB_STUDY_SEED:-2028}" \
    --lambdas none 1 10 100 1000
