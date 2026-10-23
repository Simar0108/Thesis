#!/bin/bash
#SBATCH --job-name=h2eval
#SBATCH -p intel
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --output=logs/h2_eval_%j.log

# Score the finished H2 checkpoints, then the offline-parameter counterfactual.
# Does not train. Does not write under checkpoints/h1_*.

unset LD_PRELOAD
export TMPDIR=/tmp
set -euo pipefail
REPO_ROOT="/rhome/ssing226/MastersThesis"
# shellcheck disable=SC1091
source "${REPO_ROOT}/scripts/batch_env.sh"
cd "$REPO_ROOT"
FITS="${REPO_ROOT}/checkpoints/h2/h2_gompertz_sensitivity.json"
test -f "$FITS"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
for holdout in ARTVU GALAP CHEAL STEME ALOMY; do
  "$PYTHON" -m eval.evaluate_h2 --holdout "$holdout" --device cpu &
done
wait

for holdout in ARTVU GALAP CHEAL STEME ALOMY; do
  "$PYTHON" -m eval.h2_counterfactual --holdout "$holdout" --device cpu --fits "$FITS" &
done
wait

"$PYTHON" - <<'PY'
import json
from pathlib import Path
root = Path("/rhome/ssing226/MastersThesis/checkpoints/h2")
folds = []
for name in ("ARTVU", "GALAP", "CHEAL", "STEME", "ALOMY"):
    folds.append(json.loads((root / f"loso_{name}" / "counterfactual.json").read_text()))
mean_drop = sum(f["mean_pure_size_drop"] for f in folds) / len(folds)
payload = {
    "fits": "median_bin_24h",
    "decision_metric": "validation size MSE, nine training species, full horizon",
    "structural_comparison": "offline (r, K, lam_zw) with residual last layer zeroed",
    "literal_comparison": "offline (r, K, lam_zw) with the trained residual left on",
    "mean_pure_size_drop": mean_drop,
    "passes": mean_drop > 0.0,
    "folds": folds,
}
(root / "counterfactual.json").write_text(json.dumps(payload) + "\n")
print(f"[h2-cf] merged mean pure size drop={mean_drop:.4f} passes={payload['passes']}", flush=True)
PY
