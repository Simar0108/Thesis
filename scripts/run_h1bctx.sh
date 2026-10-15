#!/bin/bash -l
# CPU preflight, then three K=9 seeds and the afterok eval.
# Do not sbatch this file.
#   bash scripts/run_h1bctx.sh metrics_with_features.parquet

set -euo pipefail
unset LD_PRELOAD
export TMPDIR=/tmp
export CUDA_VISIBLE_DEVICES=""
REPO_ROOT="/rhome/ssing226/MastersThesis"
cd "$REPO_ROOT"
# shellcheck disable=SC1091
source "${REPO_ROOT}/scripts/batch_env.sh"

PARQUET="${1:-metrics_with_features.parquet}"
if [[ "${PARQUET}" != /* ]]; then
  PARQUET="${REPO_ROOT}/${PARQUET}"
fi
if [[ ! -f "${PARQUET}" ]]; then
  echo "File not found: ${PARQUET}" >&2
  exit 1
fi
if [[ "$(date +%Y-%m-%d)" > "2026-10-25" ]]; then
  echo "REFUSE: D-023 kill date 2026-10-25 has passed" >&2
  exit 1
fi

echo "[h1bctx] preflight interpreter ${PYTHON}"
"${PYTHON}" -c 'import sys; print(sys.executable)'
echo "[h1bctx] preflight smoke"
"${PYTHON}" -m ode.smoke_h1bctx
echo "[h1bctx] smoke passed; submitting"
unset CUDA_VISIBLE_DEVICES
export H1BCTX_PREFLIGHT=ok

ids=()
for seed in 0 1 2; do
  ids+=("$(sbatch --parsable --export=ALL,H1BCTX_PREFLIGHT=ok \
    "${REPO_ROOT}/scripts/sbatch_h1bctx.sh" \
    "${PARQUET}" --seed "${seed}" --name "h1bctxK-seed${seed}")")
done
eval_id="$(sbatch --parsable --dependency=afterok:${ids[0]}:${ids[1]}:${ids[2]} \
  --export=ALL,H1BCTX_PREFLIGHT=ok \
  "${REPO_ROOT}/scripts/sbatch_h1bctx_eval.sh")"
echo "[h1bctx] seeds ${ids[*]} eval ${eval_id}"
