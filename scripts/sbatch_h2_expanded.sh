#!/bin/bash
#SBATCH --job-name=h2exp
#SBATCH -p intel
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=10:00:00
#SBATCH --output=logs/h2exp_%j.log

# One expansion seed. Fresh 13-species init. Writes checkpoints/h2_expanded/ only.

unset LD_PRELOAD
export TMPDIR=/tmp
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
set -euo pipefail
HOLDOUT="${1:?holdout species}"
SEED="${2:?seed}"
REPO_ROOT="/rhome/ssing226/MastersThesis"
# shellcheck disable=SC1091
source "${REPO_ROOT}/scripts/batch_env.sh"
cd "$REPO_ROOT"
HEARTBEAT="${REPO_ROOT}/logs/h2_expanded_heartbeat.log"
(
  while true; do
    printf '%s job=%s holdout=%s seed=%s state=running\n' "$(date -Is)" "${SLURM_JOB_ID:-local}" "$HOLDOUT" "$SEED" >> "$HEARTBEAT"
    sleep 300
  done
) &
BEAT_PID=$!
trap 'kill "$BEAT_PID" 2>/dev/null || true' EXIT
"$PYTHON" -m ode.train_h2_expanded \
  --holdout "$HOLDOUT" \
  --seed "$SEED" \
  --epochs 400 \
  --accelerator cpu \
  --wandb
printf '%s job=%s holdout=%s seed=%s state=done\n' "$(date -Is)" "${SLURM_JOB_ID:-local}" "$HOLDOUT" "$SEED" >> "$HEARTBEAT"
