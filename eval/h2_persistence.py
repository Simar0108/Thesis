"""Persistence baseline on the H2 held-out species. No training.

After the three context frames, size stays at the last context frame.
Sigma is the train-only z-score of that LOSO fold, the same transform
as eval/evaluate_h2.py. Context frames contribute zero error, so the
all-frame number is the one matched to the ODE scorer.
"""

from __future__ import annotations

import json
import os

os.environ.setdefault("MPLBACKEND", "Agg")

from ode._pyc_bootstrap import bootstrap

bootstrap()

import torch

from ode.data.transforms import GaussianStateTransformer
from ode.train_h2 import LOSO, REPO, load_frames
from eval.evaluate_h2 import _loader

CONTEXT = 3
SIZE = slice(2, 4)
BASE = {
    "ARTVU": 0.4308,
    "GALAP": 0.4955,
    "CHEAL": 0.6699,
    "STEME": 0.3265,
    "ALOMY": 1.1850,
}


def score_holdout(holdout: str) -> dict:
    frames = load_frames(holdout)
    transformer = GaussianStateTransformer(sigma_mode="z_score").fit(frames["train"])
    loader = _loader(frames["heldout"], transformer)
    sse = 0.0
    sae = 0.0
    n_all = 0
    n_post = 0
    n_tracks = 0
    with torch.no_grad():
        for batch in loader:
            states = batch["states_5d"]
            lengths = batch["track_lengths"].tolist()
            for i, length in enumerate(lengths):
                if length <= CONTEXT:
                    continue
                y = states[i, :length, SIZE]
                future = y[CONTEXT:] - y[CONTEXT - 1]
                sse += float(future.pow(2).sum())
                sae += float(future.abs().sum())
                n_post += int(future.numel())
                n_all += int(y.numel())
                n_tracks += 1
    row = {
        "holdout": holdout,
        "all_frame_mse": sse / max(n_all, 1),
        "all_frame_mae": sae / max(n_all, 1),
        "post_context_mse": sse / max(n_post, 1),
        "post_context_mae": sae / max(n_post, 1),
        "n_all": n_all,
        "n_post": n_post,
        "n_tracks": n_tracks,
        "base_wave_mse": BASE[holdout],
        "caveat": (
            "all-frame counts the three context frames as zero error; "
            "the ODE scorer does not"
        ),
    }
    print(
        f"[persist] {holdout} all={row['all_frame_mse']:.4f} "
        f"post={row['post_context_mse']:.4f} tracks={n_tracks} "
        f"base={BASE[holdout]:.4f}",
        flush=True,
    )
    return row


def main() -> None:
    rows = [score_holdout(name) for name in LOSO]
    out = REPO / "checkpoints" / "h2_baselines" / "persistence.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"[persist] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
