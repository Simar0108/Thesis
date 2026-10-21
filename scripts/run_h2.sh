#!/bin/bash
# Submit the 25 H2 jobs: five LOSO holdouts, seeds 0..4, one seed per sbatch.
# CPU smoke uses euler for one batch. GPU jobs keep dopri5.
set -euo pipefail
unset LD_PRELOAD
export TMPDIR=/tmp
REPO_ROOT="/rhome/ssing226/MastersThesis"
# shellcheck disable=SC1091
source "${REPO_ROOT}/scripts/batch_env.sh"
cd "$REPO_ROOT"

# Torch-free split check. Importing the trainer pulls torch in and the
# login node kills a full-table load.
"$PYTHON" - <<'PY'
import pandas as pd
from pathlib import Path
repo = Path("/rhome/ssing226/MastersThesis")
split = pd.read_csv(repo / "logs" / "h2_tray_split_by_species.csv")
split["tray_id"] = split["tray_id"].astype(int)
included = ("AGRRE","ALOMY","ARTVU","CHEAL","ECHCG","GALAP","POAAN","SOLNI","SORFR","STEME")
rows = []
for name in included:
    df = pd.read_parquet(
        repo / "data" / "h2_extract" / f"{name}.parquet",
        columns=["track_id", "tray_id", "valid_track"],
    )
    df = df[df["valid_track"]]
    counts = df.groupby("track_id").size()
    df = df[df["track_id"].isin(counts[counts >= 15].index)]
    df["species"] = name
    df["tray_id"] = df["tray_id"].astype(int)
    rows.append(df.drop_duplicates("track_id"))
tracks = pd.concat(rows, ignore_index=True)
merged = tracks.merge(split[["tray_id", "species", "split"]], on=["tray_id", "species"], how="inner")
print("[h2] usable tracks", len(merged), flush=True)
for holdout in ("ARTVU", "GALAP", "CHEAL", "STEME", "ALOMY"):
    sub = merged[merged["species"] != holdout]
    held = merged[merged["species"] == holdout]
    print(
        f"[h2] holdout={holdout} train={ (sub['split']=='train').sum() } "
        f"val={(sub['split']=='val').sum()} test={(sub['split']=='test').sum()} "
        f"heldout={len(held)}",
        flush=True,
    )
    if (sub["split"] == "train").sum() == 0 or (sub["split"] == "val").sum() == 0 or len(held) == 0:
        raise SystemExit(f"REFUSE: empty split for {holdout}")
PY

CUDA_VISIBLE_DEVICES="" "$PYTHON" -m ode.train_h2 --smoke --holdout ARTVU --seed 0
unset CUDA_VISIBLE_DEVICES

for holdout in ARTVU GALAP CHEAL STEME ALOMY; do
  for seed in 0 1 2 3 4; do
    sbatch --job-name="h2-${holdout}-s${seed}" --export=ALL,H2_PREFLIGHT=ok \
      "${REPO_ROOT}/scripts/sbatch_h2.sh" "$holdout" "$seed"
  done
done
