#!/bin/bash
#SBATCH --job-name=d027score
#SBATCH -p intel
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=08:00:00
#SBATCH --output=logs/d027_wave2_score_%j.log

# Own-timestamps score of the D-027 wave-2 checkpoints. Writes
# checkpoints/h2resreg/wave2/score/ only. Wave 1 summary is a raw record.

unset LD_PRELOAD
export TMPDIR=/tmp
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
set -euo pipefail
REPO_ROOT="/rhome/ssing226/MastersThesis"
# shellcheck disable=SC1091
source "${REPO_ROOT}/scripts/batch_env.sh"
cd "$REPO_ROOT"
WAVE="${1:?wave 2}"
if [[ "$WAVE" != "2" ]]; then
  echo "REFUSE: D-027 wave 1 score is a raw record" >&2
  exit 1
fi
HEARTBEAT="${REPO_ROOT}/logs/d027_wave2_heartbeat.log"
(
  while true; do
    printf '%s job=%s wave=%s state=scoring\n' "$(date -Is)" "${SLURM_JOB_ID:-local}" "$WAVE" >> "$HEARTBEAT"
    sleep 300
  done
) &
BEAT_PID=$!
trap 'kill "$BEAT_PID" 2>/dev/null || true' EXIT
exec "$PYTHON" -m eval.score_d027 --wave "$WAVE"
