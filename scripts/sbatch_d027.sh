#!/bin/bash
#SBATCH --job-name=d027
#SBATCH -p intel
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --output=logs/d027_wave2_%j.log

# One D-027 CHEAL seed, wave 2 only. Submit through scripts/run_d027_wave2.sh.
# Writes checkpoints/h2resreg/wave2/ only. Wave 1 is a raw record.

unset LD_PRELOAD
export TMPDIR=/tmp
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
set -euo pipefail
if [[ "${D027_PREFLIGHT:-}" != "ok" ]]; then
  echo "REFUSE: run scripts/run_d027_wave2.sh so the smoke runs before sbatch" >&2
  exit 1
fi
ARM="${1:?arm l1|activity}"
LEVEL="${2:?beta level 1|10}"
SEED="${3:?seed}"
WAVE="${4:?wave 2}"
if [[ "$WAVE" != "2" ]]; then
  echo "REFUSE: D-027 wave 1 is read-only" >&2
  exit 1
fi
REPO_ROOT="/rhome/ssing226/MastersThesis"
# shellcheck disable=SC1091
source "${REPO_ROOT}/scripts/batch_env.sh"
cd "$REPO_ROOT"
HEARTBEAT="${REPO_ROOT}/logs/d027_wave2_heartbeat.log"
(
  while true; do
    printf '%s job=%s arm=%s level=%s seed=%s wave=%s state=running\n' \
      "$(date -Is)" "${SLURM_JOB_ID:-local}" "$ARM" "$LEVEL" "$SEED" "$WAVE" >> "$HEARTBEAT"
    sleep 300
  done
) &
BEAT_PID=$!
cleanup() {
  kill "$BEAT_PID" 2>/dev/null || true
  shopt -s nullglob
  for exc in "${TMPDIR}/d027_exc_${SLURM_JOB_ID:-local}"_*.log; do
    cp -f "$exc" "${REPO_ROOT}/logs/d027_wave2_exc_${SLURM_JOB_ID:-local}.log" || true
  done
}
trap cleanup EXIT
BETA="$("$PYTHON" -c "
import json
from pathlib import Path
p = json.loads(Path('research/log/d027_beta.json').read_text())
print(format(p['${ARM}']['beta'] * int('${LEVEL}'), '.16g'))
")"
set +e
"$PYTHON" -m ode.train_d027 \
  --arm "$ARM" \
  --level "$LEVEL" \
  --beta "$BETA" \
  --seed "$SEED" \
  --wave "$WAVE" \
  --epochs 400 \
  --accelerator cpu \
  --wandb
status=$?
set -e
exit "$status"
