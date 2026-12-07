#!/bin/bash
#SBATCH --job-name=ib-volume-prepare
#SBATCH --output=tests/ib_data_volume_sensitivity/logs/prepare_%j.out
#SBATCH --error=tests/ib_data_volume_sensitivity/logs/prepare_%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$PROJECT_ROOT"

if [[ -f "$PROJECT_ROOT/venv/bin/activate" ]]; then
    source "$PROJECT_ROOT/venv/bin/activate"
fi

python tests/ib_data_volume_sensitivity/run_ib_data_volume_sensitivity.py \
    --prepare-only \
    --seed "${IB_STUDY_SEED:-2028}" \
    --n-mcmc "${IB_STUDY_N_MCMC:-20000}" \
    --burn-in "${IB_STUDY_BURN_IN:-1000}" \
    --n-chains "${IB_STUDY_N_CHAINS:-3}" \
    --lambdas none 1 10 100 1000
