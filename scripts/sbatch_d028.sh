#!/bin/bash
#SBATCH --job-name=d028
#SBATCH -p intel
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --output=logs/d028_%j.log

# One D-028 CHEAL seed. Submit through scripts/run_d028.sh.

unset LD_PRELOAD
export TMPDIR=/tmp
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
set -euo pipefail
if [[ "${D028_PREFLIGHT:-}" != "ok" ]]; then
  echo "REFUSE: run scripts/run_d028.sh so the smoke runs before sbatch" >&2
  exit 1
fi
ARM="${1:?arm param|gate|stage}"
SEED="${2:?seed}"
REPO_ROOT="/rhome/ssing226/MastersThesis"
# shellcheck disable=SC1091
source "${REPO_ROOT}/scripts/batch_env.sh"
cd "$REPO_ROOT"
HEARTBEAT="${REPO_ROOT}/logs/d028_heartbeat.log"
(
  while true; do
    printf '%s job=%s arm=%s seed=%s state=running\n' \
      "$(date -Is)" "${SLURM_JOB_ID:-local}" "$ARM" "$SEED" >> "$HEARTBEAT"
    sleep 300
  done
) &
BEAT_PID=$!
cleanup() {
  kill "$BEAT_PID" 2>/dev/null || true
  shopt -s nullglob
  for exc in "${TMPDIR}/d028_exc_${SLURM_JOB_ID:-local}"_*.log; do
    cp -f "$exc" "${REPO_ROOT}/logs/d028_exc_${SLURM_JOB_ID:-local}.log" || true
  done
}
trap cleanup EXIT
LAM_ARGS=()
if [[ "$ARM" == "param" ]]; then
  LAM="$("$PYTHON" -c "
import json
from pathlib import Path
p = json.loads(Path('research/log/d028_lambda.json').read_text())
print(format(p['lambda'], '.16g'))
")"
  LAM_ARGS=(--lambda "$LAM")
fi
set +e
"$PYTHON" -m ode.train_d028 \
  --arm "$ARM" \
  --seed "$SEED" \
  "${LAM_ARGS[@]}" \
  --epochs 400 \
  --accelerator cpu \
  --wandb
status=$?
set -e
exit "$status"
