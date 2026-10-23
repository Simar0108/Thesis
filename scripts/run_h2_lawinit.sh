#!/bin/bash
# Smoke the offline-law init, then submit 25 CPU seeds.
set -euo pipefail
unset LD_PRELOAD
export TMPDIR=/tmp
REPO_ROOT="/rhome/ssing226/MastersThesis"
cd "$REPO_ROOT"

sbatch --wait --job-name=h2law-smoke --export=ALL,H2_LAW_SMOKE=1 \
  "${REPO_ROOT}/scripts/sbatch_h2_lawinit.sh" ARTVU 0

for holdout in ARTVU GALAP CHEAL STEME ALOMY; do
  for seed in 0 1 2 3 4; do
    sbatch --job-name="h2law-${holdout}-s${seed}" \
      "${REPO_ROOT}/scripts/sbatch_h2_lawinit.sh" "$holdout" "$seed"
  done
done
