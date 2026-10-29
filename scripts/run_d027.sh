#!/bin/bash
# D-027 launch. Smoke both arms, then twelve intel jobs, then the scorer.
# The receipt and research/log/d027_beta.json are already committed.
set -euo pipefail
unset LD_PRELOAD
export TMPDIR=/tmp
REPO_ROOT="/rhome/ssing226/MastersThesis"
# shellcheck disable=SC1091
source "${REPO_ROOT}/scripts/batch_env.sh"
cd "$REPO_ROOT"

if [[ -n "$(git status --porcelain)" ]]; then
  echo "REFUSE: dirty tree. Commit the receipt before sbatch." >&2
  exit 1
fi
test -f "${REPO_ROOT}/research/log/d027_beta.json"

beta_of() {
  "$PYTHON" -c "
import json
from pathlib import Path
p = json.loads(Path('research/log/d027_beta.json').read_text())
print(format(p['$1']['beta'] * int('$2'), '.16g'))
"
}

export CUDA_VISIBLE_DEVICES=""
"$PYTHON" -m ode.train_d027 --smoke --arm l1 --level 1 --beta "$(beta_of l1 1)" --seed 0
"$PYTHON" -m ode.train_d027 --smoke --arm activity --level 1 --beta "$(beta_of activity 1)" --seed 0
unset CUDA_VISIBLE_DEVICES

JOBS="${REPO_ROOT}/logs/d027_jobs.txt"
: > "$JOBS"
ids=()
for arm in l1 activity; do
  for level in 1 10; do
    for seed in 0 1 2; do
      jid="$(sbatch --parsable --job-name="d027-${arm}-b${level}-s${seed}" \
        --export=ALL,D027_PREFLIGHT=ok \
        "${REPO_ROOT}/scripts/sbatch_d027.sh" "$arm" "$level" "$seed")"
      printf '%s %s %s %s\n' "$jid" "$arm" "$level" "$seed" >> "$JOBS"
      ids+=("$jid")
      echo "[d027] submitted ${jid} ${arm} x${level} seed ${seed}"
    done
  done
done
dep="$(IFS=:; echo "${ids[*]}")"
score_jid="$(sbatch --parsable --dependency="afterany:${dep}" \
  --export=ALL \
  "${REPO_ROOT}/scripts/sbatch_d027_score.sh")"
printf '%s score\n' "$score_jid" >> "$JOBS"
echo "[d027] submitted score ${score_jid} afterany:${dep}"
