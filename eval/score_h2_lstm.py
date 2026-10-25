"""Score a finished H2 LSTM with the held-out size MSE.

Context frames are copied from the observation, so they contribute
zero error. The all-frame number is the one beside the ODE table.
The post-context number is the forecast the LSTM actually makes.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

from ode._pyc_bootstrap import bootstrap

bootstrap()

import torch

from ode.data.transforms import GaussianStateTransformer
from ode.train_baselines import BaselineLightning
from ode.train_h2 import LOSO, REPO, load_frames
from eval.evaluate_h2 import _loader
from eval.h2_persistence import BASE, CONTEXT, SIZE


def score_holdout(holdout: str, device: torch.device) -> dict:
    frames = load_frames(holdout)
    ckpt = REPO / "checkpoints" / "h2_baselines" / f"loso_{holdout}" / "lstm_seed0" / "best.ckpt"
    if not ckpt.is_file():
        raise SystemExit(f"REFUSE: missing {ckpt}")
    module = BaselineLightning.load_from_checkpoint(ckpt, map_location=device)
    module.eval()
    transformer = GaussianStateTransformer(sigma_mode="z_score").fit(frames["train"])
    loader = _loader(frames["heldout"], transformer)
    sse = 0.0
    sae = 0.0
    n_all = 0
    n_post = 0
    n_tracks = 0
    with torch.no_grad():
        for batch in loader:
            states = batch["states_5d"].to(device)
            t = batch["t_absolute"].to(device)
            lengths = batch["track_lengths"].to(device)
            pred = module.model.autoregressive_rollout(states, t, lengths)
            for i, length in enumerate(lengths.tolist()):
                if length <= CONTEXT:
                    continue
                future_len = length - CONTEXT
                err = pred[i, :future_len, :2] - states[i, CONTEXT:length, SIZE]
                sse += float(err.pow(2).sum())
                sae += float(err.abs().sum())
                n_post += int(err.numel())
                n_all += int(length * 2)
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
        f"[h2-lstm-score] {holdout} all={row['all_frame_mse']:.4f} "
        f"post={row['post_context_mse']:.4f} base={BASE[holdout]:.4f}",
        flush=True,
    )
    out = REPO / "checkpoints" / "h2_baselines" / f"loso_{holdout}" / "lstm_score.json"
    out.write_text(json.dumps(row, indent=2) + "\n")
    return row


def main() -> None:
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--holdout", action="append", choices=LOSO, required=True)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    device = torch.device(args.device)
    for holdout in args.holdout:
        score_holdout(holdout, device)


if __name__ == "__main__":
    main()
