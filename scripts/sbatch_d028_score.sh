#!/bin/bash
#SBATCH --job-name=d028score
#SBATCH -p intel
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --output=logs/d028_score_%j.log

unset LD_PRELOAD
export TMPDIR=/tmp
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
set -euo pipefail
REPO_ROOT="/rhome/ssing226/MastersThesis"
# shellcheck disable=SC1091
source "${REPO_ROOT}/scripts/batch_env.sh"
cd "$REPO_ROOT"
exec "$PYTHON" -m eval.score_d028
