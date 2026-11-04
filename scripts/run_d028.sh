#!/bin/bash
# D-028 launch. Smoke the three arms, then submit nine CHEAL jobs.
# Run this on an intel node. The login node kills a full-table torch process.

unset LD_PRELOAD
export TMPDIR=/tmp
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
set -euo pipefail
REPO_ROOT="/rhome/ssing226/MastersThesis"
# shellcheck disable=SC1091
source "${REPO_ROOT}/scripts/batch_env.sh"
cd "$REPO_ROOT"

if [[ ! -f research/log/d028_lambda.json || ! -f research/log/d028_receipt.md ]]; then
  echo "REFUSE: the lambda file and the receipt must already be committed" >&2
  exit 1
fi
if [[ -d checkpoints/h2aug ]]; then
  echo "REFUSE: checkpoints/h2aug already exists" >&2
  exit 1
fi
if ! git diff --quiet || ! git diff --cached --quiet || [[ -n "$(git status --porcelain)" ]]; then
  echo "REFUSE: git tree is dirty" >&2
  exit 1
fi

read -r used quota < <(mmlsquota -u "$(whoami)" home | awk '/^home/ {print $3, $4}')
free=$((quota - used))
echo "[d028] quota used_kb=${used} quota_kb=${quota} free_kb=${free}"
if (( free < 5242880 )); then
  echo "REFUSE: less than 5 GiB free on home" >&2
  exit 1
fi

bash "${REPO_ROOT}/scripts/smoke_d028.sh"

mkdir -p logs
ids=()
for arm in param gate stage; do
  for seed in 0 1 2; do
    id=$(sbatch --parsable \
      --export=ALL,D028_PREFLIGHT=ok \
      scripts/sbatch_d028.sh "$arm" "$seed")
    echo "[d028] submitted ${id} ${arm} seed ${seed}"
    ids+=("$id")
  done
done
dep=$(IFS=:; echo "${ids[*]}")
score=$(sbatch --parsable --dependency=afterany:"${dep}" scripts/sbatch_d028_score.sh)
echo "[d028] score ${score} afterany ${dep}"
printf '%s\n' "${ids[@]}" "$score" > logs/d028_jobs.txt
echo "[d028] ids written to logs/d028_jobs.txt"
