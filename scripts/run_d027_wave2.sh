#!/bin/bash
# D-027 wave 2. One relaunch: smoke both arms, then twelve intel jobs, then the scorer.
# research/log/d027amendment.md is committed before this script is submitted.
# Job ids go to logs/d027_wave2_jobs.txt. They are not written into a tracked file.
set -euo pipefail
unset LD_PRELOAD
export TMPDIR=/tmp
REPO_ROOT="/rhome/ssing226/MastersThesis"
# shellcheck disable=SC1091
source "${REPO_ROOT}/scripts/batch_env.sh"
cd "$REPO_ROOT"

if [[ -n "$(git status --porcelain)" ]]; then
  echo "REFUSE: dirty tree. Commit the amendment before sbatch." >&2
  exit 1
fi
test -f "${REPO_ROOT}/research/log/d027amendment.md"
test -f "${REPO_ROOT}/research/log/d027forensics.md"
test -f "${REPO_ROOT}/research/log/d027_beta.json"
if [[ -e "${REPO_ROOT}/checkpoints/h2resreg/wave2" ]]; then
  echo "REFUSE: checkpoints/h2resreg/wave2 already exists. This is the one relaunch." >&2
  exit 1
fi

beta_of() {
  "$PYTHON" -c "
import json
from pathlib import Path
p = json.loads(Path('research/log/d027_beta.json').read_text())
print(format(p['$1']['beta'] * int('$2'), '.16g'))
"
}

export CUDA_VISIBLE_DEVICES=""
"$PYTHON" -m ode.train_d027 --smoke --arm l1 --level 1 --beta "$(beta_of l1 1)" --seed 0 --wave 2
"$PYTHON" -m ode.train_d027 --smoke --arm activity --level 1 --beta "$(beta_of activity 1)" --seed 0 --wave 2
unset CUDA_VISIBLE_DEVICES

JOBS="${REPO_ROOT}/logs/d027_wave2_jobs.txt"
: > "$JOBS"
ids=()
for arm in l1 activity; do
  for level in 1 10; do
    for seed in 0 1 2; do
      jid="$(sbatch --parsable --job-name="d027w2-${arm}-b${level}-s${seed}" \
        --export=ALL,D027_PREFLIGHT=ok \
        "${REPO_ROOT}/scripts/sbatch_d027.sh" "$arm" "$level" "$seed" 2)"
      printf '%s %s %s %s wave2\n' "$jid" "$arm" "$level" "$seed" >> "$JOBS"
      ids+=("$jid")
      echo "[d027-wave2] submitted ${jid} ${arm} x${level} seed ${seed}"
    done
  done
done
dep="$(IFS=:; echo "${ids[*]}")"
score_jid="$(sbatch --parsable --dependency="afterany:${dep}" \
  --export=ALL \
  "${REPO_ROOT}/scripts/sbatch_d027_score.sh" 2)"
printf '%s score wave2\n' "$score_jid" >> "$JOBS"
echo "[d027-wave2] submitted score ${score_jid} afterany:${dep}"
