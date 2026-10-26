#!/bin/bash
#SBATCH --job-name=h2sparse
#SBATCH -p intel
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=logs/h2_sparsity_%j.log

# Eval only. Reads checkpoints and writes figures/h2_sparsity/.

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
HEARTBEAT="${REPO_ROOT}/logs/h2_sparsity_heartbeat.log"
printf '%s job=%s state=start\n' "$(date -Is)" "${SLURM_JOB_ID:-local}" >> "$HEARTBEAT"
EXTRA=()
if [[ "${1:-}" == "--pertrack-full" ]]; then
  EXTRA=(--pertrack-full)
fi
for holdout in ARTVU GALAP CHEAL STEME ALOMY; do
  "$PYTHON" -m eval.sparsity_stress --holdout "$holdout" --device cpu "${EXTRA[@]}" &
done
wait
printf '%s job=%s state=done\n' "$(date -Is)" "${SLURM_JOB_ID:-local}" >> "$HEARTBEAT"
