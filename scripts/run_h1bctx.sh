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

# D-023 Phase B. Locked stab recipe, context length K=9 only.
# Does not write checkpoints/h1_final_best/.
#
# Usage:
#   sbatch scripts/run_h1bctx.sh metrics_with_features.parquet --seed 0 --name h1bctxK-seed0

conda activate venv
set -euo pipefail
PYTHON="${CONDA_PREFIX}/bin/python"
REPO_ROOT="/rhome/ssing226/MastersThesis"
cd "$REPO_ROOT"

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

mkdir -p logs checkpoints/h1bctxK
export PYTHONPATH="${REPO_ROOT}"
export WANDB_PROJECT="${WANDB_PROJECT:-latent-ode-maize-100}"
export WANDB_DIR="${WANDB_DIR:-/scratch/ssing226/wandb}"
export WANDB_CACHE_DIR="${WANDB_CACHE_DIR:-/scratch/ssing226/wandb-cache}"
export WANDB_ARTIFACT_DIR="${WANDB_ARTIFACT_DIR:-/scratch/ssing226/wandb-artifacts}"
mkdir -p "${WANDB_DIR}" "${WANDB_CACHE_DIR}" "${WANDB_ARTIFACT_DIR}"
export MPLBACKEND=Agg
export MPLCONFIGDIR="${REPO_ROOT}/.mplconfig"

# Tree is dirty from the D-023 probe script and the concurrent D-024
# files. Checkpoints go under gitignored checkpoints/h1bctxK/.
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
  --allow-dirty \
  "$@"
