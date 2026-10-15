#!/bin/bash -l
#SBATCH --job-name=h1bctx-eval
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --mail-user=ssing226@ucr.edu
#SBATCH --mail-type=ALL
#SBATCH --output=logs/h1bctx_eval_%j.log

# D-023 Phase B receipt. Scores COMPLETE seeds only.
# Writes figures/encoder_probes/d023/. Does not write h1_final_best.

unset LD_PRELOAD
export TMPDIR=/tmp
set -euo pipefail
REPO_ROOT="/rhome/ssing226/MastersThesis"
# shellcheck disable=SC1091
source "${REPO_ROOT}/scripts/batch_env.sh"
cd "$REPO_ROOT"
mkdir -p figures/encoder_probes/d023/battery logs

"${PYTHON}" -m eval.report_d023 --device auto
"${PYTHON}" -m eval.evaluateh1 \
  --device auto \
  --ckpt-dir "${REPO_ROOT}/checkpoints" \
  --run-tag h1bctxK/seed \
  --n-seeds 3 \
  --require-complete \
  --out-dir "${REPO_ROOT}/figures/encoder_probes/d023/battery"
