#!/bin/bash -l
#SBATCH --job-name=h1-d024
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=16:00:00
#SBATCH --mail-user=ssing226@ucr.edu
#SBATCH --mail-type=ALL
#SBATCH --output=logs/d024_%j.log

# One D-024 seed. In-window, or prefix-60 when --train-time-frac 0.6 is passed.
# Does not pass --allow-dirty. Does not write h1_final_best or h1_stab_seed.
#
#   sbatch scripts/run_d024.sh Thesis/metrics_with_features.parquet --seed 0
#   sbatch scripts/run_d024.sh Thesis/metrics_with_features.parquet --seed 0 --train-time-frac 0.6

conda activate venv
set -euo pipefail
PYTHON="${CONDA_PREFIX}/bin/python"
REPO_ROOT="/rhome/ssing226/MastersThesis"
cd "$REPO_ROOT"

PARQUET="${1:-}"
if [[ -z "${PARQUET}" ]]; then
  echo "Usage: $0 /path/to/metrics.parquet --seed N [--train-time-frac 0.6]" >&2
  exit 1
fi
shift
if [[ ! -f "${PARQUET}" ]]; then
  echo "File not found: ${PARQUET}" >&2
  exit 1
fi

SEED=""
EXTRA=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --allow-dirty)
      echo "REFUSE: D-024 does not accept --allow-dirty" >&2
      exit 1
      ;;
    --seed)
      SEED="$2"
      EXTRA+=("$1" "$2")
      shift 2
      ;;
    *)
      EXTRA+=("$1")
      shift
      ;;
  esac
done
if [[ -z "${SEED}" ]]; then
  echo "REFUSE: --seed is required (one GPU per seed)." >&2
  exit 1
fi

mkdir -p logs checkpoints
export PYTHONPATH="${REPO_ROOT}"
export WANDB_PROJECT="${WANDB_PROJECT:-latent-ode-maize-100}"
export WANDB_DIR="${WANDB_DIR:-${REPO_ROOT}/wandb}"
export WANDB_CACHE_DIR="${WANDB_CACHE_DIR:-${REPO_ROOT}/wandb/cache}"
export WANDB_ARTIFACT_DIR="${WANDB_ARTIFACT_DIR:-${REPO_ROOT}/wandb/artifacts}"
mkdir -p "${WANDB_DIR}" "${WANDB_CACHE_DIR}" "${WANDB_ARTIFACT_DIR}"
export MPLBACKEND=Agg
export MPLCONFIGDIR="${REPO_ROOT}/.mplconfig"

echo "[d024] seed=${SEED} extra=${EXTRA[*]:-}"
"${PYTHON}" -m ode.train_d024 \
  --parquet "${PARQUET}" \
  --wandb \
  --project "${WANDB_PROJECT}" \
  --species Maize \
  --max-tracks 100 \
  --epochs 400 \
  --ema-decay 0.999 \
  --fixed-horizon-val-every 1 \
  --nfe-limit 150 \
  --nfe-sustain 3 \
  --run-tag h1_d024_seed \
  "${EXTRA[@]}"
echo "[d024] seed ${SEED} trainer-exit"
