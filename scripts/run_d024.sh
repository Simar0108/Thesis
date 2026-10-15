#!/bin/bash -l
# CPU preflight, then one sbatch. Do not sbatch this file.
#   bash scripts/run_d024.sh Thesis/metrics_with_features.parquet --seed 0
#   bash scripts/run_d024.sh Thesis/metrics_with_features.parquet --seed 0 --train-time-frac 0.6

set -euo pipefail
REPO_ROOT="/rhome/ssing226/MastersThesis"
cd "$REPO_ROOT"
unset LD_PRELOAD
export TMPDIR=/tmp
REPO_ROOT="${REPO_ROOT:-/rhome/ssing226/MastersThesis}"
# shellcheck disable=SC1091
source "${REPO_ROOT}/scripts/batch_env.sh"
export PYTHONPATH="${REPO_ROOT}"
export MPLBACKEND=Agg

echo "[d024] preflight smoke"
CUDA_VISIBLE_DEVICES="" "${PYTHON}" -m ode.smoke_d024
echo "[d024] smoke passed; submitting"
unset CUDA_VISIBLE_DEVICES
export D024_PREFLIGHT=ok
exec sbatch --export=ALL,D024_PREFLIGHT=ok "${REPO_ROOT}/scripts/sbatch_d024.sh" "$@"
