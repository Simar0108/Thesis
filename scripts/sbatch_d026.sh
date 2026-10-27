#!/bin/bash
#SBATCH --job-name=d026score
#SBATCH -p intel
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=logs/d026_%j.log

# Eval only. Reads checkpoints. Writes figures/d026/.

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
HEARTBEAT="${REPO_ROOT}/logs/d026_heartbeat.log"
printf '%s job=%s state=start\n' "$(date -Is)" "${SLURM_JOB_ID:-local}" >> "$HEARTBEAT"
MODE=()
if [[ "${1:-}" == "--indist-only" ]]; then
  MODE=(--indist-only)
fi
pids=()
for holdout in ARTVU GALAP CHEAL STEME ALOMY; do
  extra=()
  if [[ "$holdout" == "ARTVU" && ${#MODE[@]} -eq 0 ]]; then
    extra=(--decompose)
  fi
  "$PYTHON" -m eval.d026_discrepancy --holdout "$holdout" --device cpu "${MODE[@]}" "${extra[@]}" &
  pids+=("$!")
done
fail=0
for pid in "${pids[@]}"; do
  wait "$pid" || fail=1
done
printf '%s job=%s state=done fail=%s\n' "$(date -Is)" "${SLURM_JOB_ID:-local}" "$fail" >> "$HEARTBEAT"
exit "$fail"
