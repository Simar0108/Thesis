#!/bin/bash
# Submit the 25 H2 jobs: five LOSO holdouts, seeds 0..4, one seed per sbatch.
# CPU smoke uses euler for one batch. GPU jobs keep dopri5.
set -euo pipefail
unset LD_PRELOAD
export TMPDIR=/tmp
REPO_ROOT="/rhome/ssing226/MastersThesis"
# shellcheck disable=SC1091
source "${REPO_ROOT}/scripts/batch_env.sh"
cd "$REPO_ROOT"

CUDA_VISIBLE_DEVICES="" "$PYTHON" -m ode.train_h2 --smoke --holdout ARTVU --seed 0
unset CUDA_VISIBLE_DEVICES

for holdout in ARTVU GALAP CHEAL STEME ALOMY; do
  for seed in 0 1 2 3 4; do
    sbatch --job-name="h2-${holdout}-s${seed}" --export=ALL,H2_PREFLIGHT=ok \
      "${REPO_ROOT}/scripts/sbatch_h2.sh" "$holdout" "$seed"
  done
done
