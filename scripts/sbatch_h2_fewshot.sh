#!/bin/bash
#SBATCH --job-name=h2few
#SBATCH -p intel
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --output=logs/h2few_%j.log

# One few-shot seed. Reads checkpoints/h2/ and writes checkpoints/h2_fewshot/ only.

unset LD_PRELOAD
export TMPDIR=/tmp
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
set -euo pipefail
set -x
HOLDOUT="${1:?holdout species}"
SEED="${2:?seed}"
REPO_ROOT="/rhome/ssing226/MastersThesis"
# shellcheck disable=SC1091
source "${REPO_ROOT}/scripts/batch_env.sh"
cd "$REPO_ROOT"
HEARTBEAT="${REPO_ROOT}/logs/h2_fewshot_heartbeat.log"
(
  while true; do
    printf '%s job=%s holdout=%s seed=%s state=running\n' "$(date -Is)" "${SLURM_JOB_ID:-local}" "$HOLDOUT" "$SEED" >> "$HEARTBEAT"
    sleep 300
  done
) &
BEAT_PID=$!
trap 'kill "$BEAT_PID" 2>/dev/null || true' EXIT
SMOKE_FLAG=()
if [[ "${H2_FEWSHOT_SMOKE:-}" == "1" ]]; then
  SMOKE_FLAG=(--smoke)
fi
"$PYTHON" -m ode.train_h2_fewshot \
  --holdout "$HOLDOUT" \
  --seed "$SEED" \
  --epochs 20 \
  --accelerator cpu \
  --wandb \
  "${SMOKE_FLAG[@]}"
printf '%s job=%s holdout=%s seed=%s state=done\n' "$(date -Is)" "${SLURM_JOB_ID:-local}" "$HOLDOUT" "$SEED" >> "$HEARTBEAT"
