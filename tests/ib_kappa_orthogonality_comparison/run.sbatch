#!/bin/bash
#SBATCH --job-name=ib-kappa-orthog
#SBATCH --output=tests/ib_kappa_orthogonality_comparison/slurm_%j.out
#SBATCH --error=tests/ib_kappa_orthogonality_comparison/slurm_%j.err
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$PROJECT_ROOT"

if [[ -f "$PROJECT_ROOT/venv/bin/activate" ]]; then
    source "$PROJECT_ROOT/venv/bin/activate"
fi

python tests/ib_kappa_orthogonality_comparison/run_ib_kappa_orthogonality_comparison.py \
    "$@"
