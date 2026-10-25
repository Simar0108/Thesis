#!/bin/bash
#SBATCH --job-name=h2lstmscore
#SBATCH -p intel
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=logs/h2lstm_score_%j.log

# Score the five finished H2 LSTMs. No training.

unset LD_PRELOAD
export TMPDIR=/tmp
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
set -euo pipefail
REPO_ROOT="/rhome/ssing226/MastersThesis"
# shellcheck disable=SC1091
source "${REPO_ROOT}/scripts/batch_env.sh"
cd "$REPO_ROOT"
exec "$PYTHON" -m eval.score_h2_lstm \
  --holdout ARTVU --holdout GALAP --holdout CHEAL --holdout STEME --holdout ALOMY \
  --device cpu
