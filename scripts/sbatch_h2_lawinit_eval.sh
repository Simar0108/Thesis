#!/bin/bash
#SBATCH --job-name=h2law-eval
#SBATCH -p intel
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=logs/h2law_eval_%j.log

# Score law-init checkpoints. Does not train. Writes eval.json under
# checkpoints/h2_lawinit/ only. ARTVU seed 2 has best.ckpt and no COMPLETE;
# --allow-incomplete scores that file and tags it.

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
    --ckpt-root checkpoints/h2_lawinit \
    --allow-incomplete &
done
wait
