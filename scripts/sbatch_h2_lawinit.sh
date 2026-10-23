#!/bin/bash
#SBATCH --job-name=h2law
#SBATCH -p intel
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --output=logs/h2law_%j.log

# One H2 law-init seed. The GPU queue was days out, so this wave uses idle
# CPU nodes. Same dopri5 tolerances as the GPU wave. Writes only
# checkpoints/h2_lawinit/.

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
FITS="${REPO_ROOT}/checkpoints/h2/h2_gompertz_sensitivity.json"
test -f "$FITS"
SMOKE_FLAG=()
if [[ "${H2_LAW_SMOKE:-}" == "1" ]]; then
  SMOKE_FLAG=(--smoke)
fi
exec "$PYTHON" -m ode.train_h2 \
  --holdout "$HOLDOUT" \
  --seed "$SEED" \
  --epochs 400 \
  --accelerator cpu \
  --ckpt-root checkpoints/h2_lawinit \
  --init-offline-law "$FITS" \
  --residual-freeze-epochs 50 \
  --wandb \
  "${SMOKE_FLAG[@]}"
