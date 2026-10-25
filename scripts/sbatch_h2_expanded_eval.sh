#!/bin/bash
#SBATCH --job-name=h2exp-eval
#SBATCH -p intel
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=logs/h2exp_eval_%j.log

# Score the expansion wave. No training. Writes eval.json under
# checkpoints/h2_expanded/ only.

unset LD_PRELOAD
export TMPDIR=/tmp
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
set -euo pipefail
set -x
REPO_ROOT="/rhome/ssing226/MastersThesis"
# shellcheck disable=SC1091
source "${REPO_ROOT}/scripts/batch_env.sh"
cd "$REPO_ROOT"
for holdout in ARTVU GALAP CHEAL STEME ALOMY; do
  "$PYTHON" -m eval.evaluate_h2 \
    --holdout "$holdout" \
    --device cpu \
    --ckpt-root checkpoints/h2_expanded &
done
wait
