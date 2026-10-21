"""Score finished H2 checkpoints. Do not run this until jobs COMPLETE.

Writes one JSON per holdout under checkpoints/h2/loso_<SPECIES>/eval.json.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

from ode._pyc_bootstrap import bootstrap

bootstrap()

import torch
from torch.utils.data import DataLoader

from ode.data.datamodule import _collate_variable_length_tracks
from ode.data.dataset import PlantTrackStateDataset
from ode.data.transforms import GaussianStateTransformer
from ode.train_h2 import INCLUDED, LOSO, REPO, SPECIES_INDEX, load_frames
from ode.train_multi import MultiTrackLightning

SIZE = slice(2, 4)


def _loader(df, transformer, batch_size: int = 32) -> DataLoader:
    ds = PlantTrackStateDataset(
        REPO / "data" / "h2_extract" / f"{INCLUDED[0]}.parquet",
        transformer, dataframe=df, valid_track_only=True, min_observations=15,
    )
    return DataLoader(
        ds, batch_size=batch_size, shuffle=False, num_workers=0,
        collate_fn=_collate_variable_length_tracks,
    )


def _score(module, loader) -> dict:
    module.eval()
    sse = 0.0
    sae = 0.0
    n = 0
    with torch.no_grad():
        for batch in loader:
            states = batch["states_5d"]
            t = batch["t_absolute"]
            lengths = batch["track_lengths"]
            pred, _ = module.model(
                states, t[int(lengths.argmax().item())], return_aux=True,
                species_index=batch["species_index"], t_hours=t,
            )
            pred = pred.permute(1, 0, 2)
            err = pred[:, :, SIZE] - states[:, :, SIZE]
            for i, length in enumerate(lengths.tolist()):
                e = err[i, :length]
                sse += float(e.pow(2).sum())
                sae += float(e.abs().sum())
                n += int(e.numel())
    return {"mse": sse / max(n, 1), "mae": sae / max(n, 1), "n_size": n}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--holdout", action="append", choices=LOSO, required=True)
    args = p.parse_args()
    for holdout in args.holdout:
        frames = load_frames(holdout)
        root = REPO / "checkpoints" / "h2" / f"loso_{holdout}"
        seeds = []
        for seed in range(5):
            ckpt = root / f"seed{seed}" / "best.ckpt"
            complete = root / f"seed{seed}" / "COMPLETE"
            if not ckpt.is_file() or not complete.is_file():
                seeds.append({"seed": seed, "status": "missing"})
                continue
            module = MultiTrackLightning.load_from_checkpoint(ckpt, map_location="cpu")
            transformer = GaussianStateTransformer(sigma_mode="z_score").fit(frames["train"])
            module.model.set_sigma_stats(
                transformer._mean_sigma_w, transformer._std_sigma_w,
                transformer._mean_sigma_h, transformer._std_sigma_h,
            )
            indist = _score(module, _loader(frames["test"], transformer))
            held = _score(module, _loader(frames["heldout"], transformer))
            idx = torch.arange(len(INCLUDED))
            params = module.model.species_law_params(idx).detach()
            rows = []
            for name, i in SPECIES_INDEX.items():
                rows.append({
                    "species": name,
                    "held_out": name == holdout,
                    "r_w_per_day": float(params[i, 0] * 24),
                    "K_w": float(params[i, 1]),
                    "lam_w": float(params[i, 2]),
                    "r_h_per_day": float(params[i, 3] * 24),
                    "K_h": float(params[i, 4]),
                    "lam_h": float(params[i, 5]),
                })
            seeds.append({
                "seed": seed, "status": "scored",
                "in_distribution_test": indist, "heldout": held,
                "species_law": rows,
            })
        payload = {"holdout": holdout, "seeds": seeds}
        out = root / "eval.json"
        out.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"[h2-eval] wrote {out}")


if __name__ == "__main__":
    main()
