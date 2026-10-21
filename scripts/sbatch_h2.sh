#!/bin/bash
#SBATCH --job-name=h2
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --mail-user=ssing226@ucr.edu
#SBATCH --mail-type=FAIL,END
#SBATCH --output=logs/h2_%j.log

# One H2 LOSO seed. Submit only through scripts/run_h2.sh.
# Writes checkpoints/h2/loso_<HOLDOUT>/seed<SEED>/ only.

unset LD_PRELOAD
export TMPDIR=/tmp
set -euo pipefail
if [[ "${H2_PREFLIGHT:-}" != "ok" ]]; then
  echo "REFUSE: run scripts/run_h2.sh so the CPU smoke runs before sbatch" >&2
  exit 1
fi
HOLDOUT="${1:?holdout species}"
SEED="${2:?seed}"
REPO_ROOT="/rhome/ssing226/MastersThesis"
# shellcheck disable=SC1091
source "${REPO_ROOT}/scripts/batch_env.sh"
cd "$REPO_ROOT"
exec "$PYTHON" -m ode.train_h2 \
  --holdout "$HOLDOUT" \
  --seed "$SEED" \
  --wandb \
  --epochs 400
