#!/bin/bash -l
#SBATCH --job-name=h1bctx
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=08:00:00
#SBATCH --mail-user=ssing226@ucr.edu
#SBATCH --mail-type=ALL
#SBATCH --output=logs/h1bctx_%j.log

# D-023 Phase B GPU seed. Submit only through scripts/run_h1bctx.sh.
# Locked stab recipe, n_context_frames=9 only. No --allow-dirty.
# Does not write checkpoints/h1_final_best/.

unset LD_PRELOAD
export TMPDIR=/tmp
set -euo pipefail
if [[ "${H1BCTX_PREFLIGHT:-}" != "ok" ]]; then
  echo "REFUSE: run scripts/run_h1bctx.sh so the CPU smoke test runs before sbatch" >&2
  exit 1
fi
REPO_ROOT="/rhome/ssing226/MastersThesis"
# shellcheck disable=SC1091
source "${REPO_ROOT}/scripts/batch_env.sh"
cd "$REPO_ROOT"

if [[ "$(date +%Y-%m-%d)" > "2026-10-25" ]]; then
  echo "REFUSE: D-023 kill date 2026-10-25 has passed" >&2
  exit 1
fi

PARQUET="${1:-}"
if [[ -z "${PARQUET}" ]]; then
  echo "Usage: $0 /path/to/metrics.parquet --seed N --name h1bctxK-seedN" >&2
  exit 1
fi
shift
if [[ ! -f "${PARQUET}" ]]; then
  echo "File not found: ${PARQUET}" >&2
  exit 1
fi

EXTRA=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --allow-dirty)
      echo "REFUSE: D-023 does not accept --allow-dirty" >&2
      exit 1
      ;;
    *)
      EXTRA+=("$1")
      shift
      ;;
  esac
done

mkdir -p logs checkpoints/h1bctxK
export WANDB_PROJECT="${WANDB_PROJECT:-latent-ode-maize-100}"

echo "[h1bctx] python=${PYTHON} tmp=${TMPDIR} wandb=${WANDB_DIR}"
exec "${PYTHON}" -m ode.train_h1_seed \
  --parquet "${PARQUET}" \
  --wandb \
  --project "${WANDB_PROJECT}" \
  --species Maize \
  --max-tracks 100 \
  --epochs 400 \
  --run-tag h1bctxK/seed \
  --n-context-frames 9 \
  --ema-decay 0.999 \
  --fixed-horizon-val-every 1 \
  --nfe-limit 150 \
  --nfe-sustain 3 \
  "${EXTRA[@]}"
