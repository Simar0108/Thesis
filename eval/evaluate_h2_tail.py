"""Held-out size error on the last 40% of each track.

Uses the finished full-horizon H2 checkpoints. The cut is the same
0.6 span used by eval/evaluate_extrap.py. It does not retrain.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

from ode._pyc_bootstrap import bootstrap

bootstrap()

import numpy as np
import torch

from ode.data.transforms import GaussianStateTransformer
from ode.train_h2 import LOSO, REPO, load_frames
from ode.train_multi import MultiTrackLightning
from eval.evaluate_h2 import _loader

SIZE = slice(2, 4)
TAIL_AFTER = 0.6


def _tail_score(module, loader) -> dict:
    module.eval()
    device = next(module.parameters()).device
    sse = 0.0
    sae = 0.0
    n = 0
    n_tracks = 0
    with torch.no_grad():
        for batch in loader:
            states = batch["states_5d"].to(device)
            t = batch["t_absolute"].to(device)
            lengths = batch["track_lengths"]
            pred, _ = module.model(
                states,
                t[int(lengths.argmax().item())],
                return_aux=True,
                species_index=batch["species_index"].to(device),
                t_hours=t,
            )
            pred = pred.permute(1, 0, 2)
            err = pred[:, :, SIZE] - states[:, :, SIZE]
            for i, length in enumerate(lengths.tolist()):
                if length < 2:
                    continue
                times = t[i, :length]
                cut = times[0] + TAIL_AFTER * (times[length - 1] - times[0])
                mask = times > cut
                if int(mask.sum()) == 0:
                    continue
                e = err[i, :length][mask]
                sse += float(e.pow(2).sum())
                sae += float(e.abs().sum())
                n += int(e.numel())
                n_tracks += 1
    return {
        "mse": sse / max(n, 1),
        "mae": sae / max(n, 1),
        "n_size": n,
        "n_tracks": n_tracks,
        "window": "t > t0 + 0.6 * (t_last - t0), size channels only",
    }


def score_holdout(holdout: str, device: torch.device) -> dict:
    frames = load_frames(holdout)
    root = REPO / "checkpoints" / "h2" / f"loso_{holdout}"
    transformer = GaussianStateTransformer(sigma_mode="z_score").fit(frames["train"])
    loader = _loader(frames["heldout"], transformer)
    seeds = []
    for seed in range(5):
        ckpt = root / f"seed{seed}" / "best.ckpt"
        complete = root / f"seed{seed}" / "COMPLETE"
        if not ckpt.is_file() or not complete.is_file():
            seeds.append({"seed": seed, "status": "missing"})
            continue
        module = MultiTrackLightning.load_from_checkpoint(ckpt, map_location=device)
        module.model.set_sigma_stats(
            transformer._mean_sigma_w, transformer._std_sigma_w,
            transformer._mean_sigma_h, transformer._std_sigma_h,
        )
        tail = _tail_score(module, loader)
        seeds.append({"seed": seed, "status": "scored", "tail": tail})
        print(
            f"[h2-tail] {holdout} seed {seed} mse={tail['mse']:.4f} mae={tail['mae']:.4f}",
            flush=True,
        )
        del module
    scored = [s for s in seeds if s["status"] == "scored"]
    payload = {"holdout": holdout, "seeds": seeds}
    if scored:
        payload["tail_mse_mean"] = float(np.mean([s["tail"]["mse"] for s in scored]))
        payload["tail_mae_mean"] = float(np.mean([s["tail"]["mae"] for s in scored]))
    out = REPO / "checkpoints" / "h2_prefix60" / f"loso_{holdout}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload) + "\n")
    print(f"[h2-tail] {holdout} mean={payload.get('tail_mse_mean')} wrote {out}", flush=True)
    return payload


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
