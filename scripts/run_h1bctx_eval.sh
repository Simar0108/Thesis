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

# D-023 Phase B receipt. Runs after the three seed jobs.
# Writes figures/encoder_probes/d023/ only. Does not write h1_final_best.

conda activate venv
set -euo pipefail
PYTHON="${CONDA_PREFIX}/bin/python"
REPO_ROOT="/rhome/ssing226/MastersThesis"
cd "$REPO_ROOT"
export PYTHONPATH="${REPO_ROOT}"
export MPLBACKEND=Agg
export MPLCONFIGDIR="${REPO_ROOT}/.mplconfig"
mkdir -p figures/encoder_probes/d023/battery logs

"${PYTHON}" -m eval.report_d023 --device auto
"${PYTHON}" -m eval.evaluateh1 \
  --device auto \
  --ckpt-dir "${REPO_ROOT}/checkpoints" \
  --run-tag h1bctxK/seed \
  --n-seeds 3 \
  --out-dir "${REPO_ROOT}/figures/encoder_probes/d023/battery"
