"""Score finished H2 checkpoints.

Held-out size MSE and MAE are the LOSO endpoint. Coverage is the
fraction of held-out size observations that fall inside the cross-seed
min/max of the five predictions. Per-track size MSE is written beside
the aggregate.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

from ode._pyc_bootstrap import bootstrap

bootstrap()

import numpy as np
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


def _score(module, loader) -> tuple[dict, list[dict], dict]:
    """Return aggregate size error, per-track rows, and predictions keyed by track."""
    module.eval()
    device = next(module.parameters()).device
    sse = 0.0
    sae = 0.0
    n = 0
    per_track: list[dict] = []
    curves: dict[int, dict] = {}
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
            track_ids = batch["track_ids"].tolist()
            species = batch["species_index"].tolist()
            for i, length in enumerate(lengths.tolist()):
                e = err[i, :length]
                sse += float(e.pow(2).sum())
                sae += float(e.abs().sum())
                n_i = int(e.numel())
                n += n_i
                tid = int(track_ids[i])
                per_track.append({
                    "track_id": tid,
                    "species_index": int(species[i]),
                    "mse": float(e.pow(2).mean()),
                    "mae": float(e.abs().mean()),
                    "n": n_i,
                })
                curves[tid] = {
                    "true": states[i, :length, SIZE].detach().float().cpu().numpy(),
                    "pred": pred[i, :length, SIZE].detach().float().cpu().numpy(),
                }
    summary = {"mse": sse / max(n, 1), "mae": sae / max(n, 1), "n_size": n, "n_tracks": len(per_track)}
    return summary, per_track, curves


def _coverage(seed_curves: list[dict[int, dict]]) -> dict:
    """Fraction of held-out size points inside the five-seed prediction band."""
    if len(seed_curves) < 2:
        return {"coverage": None, "n_points": 0, "n_tracks": 0}
    ids = set(seed_curves[0])
    for other in seed_curves[1:]:
        ids &= set(other)
    inside = 0
    total = 0
    for tid in ids:
        true = seed_curves[0][tid]["true"]
        preds = [sc[tid]["pred"] for sc in seed_curves]
        length = min(true.shape[0], *(p.shape[0] for p in preds))
        stack = np.stack([p[:length] for p in preds], axis=0)
        lo = stack.min(axis=0)
        hi = stack.max(axis=0)
        y = true[:length]
        inside += int(np.logical_and(y >= lo, y <= hi).sum())
        total += int(y.size)
    return {
        "coverage": inside / max(total, 1),
        "n_points": total,
        "n_tracks": len(ids),
        "definition": (
            "fraction of held-out size observations, both channels, "
            "lying inside the min/max of the five seeds' predictions"
        ),
    }


def _law_rows(module, holdout: str) -> list[dict]:
    idx = torch.arange(len(INCLUDED), device=next(module.parameters()).device)
    params = module.model.species_law_params(idx).detach().cpu()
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
    return rows


def score_holdout(
    holdout: str,
    device: torch.device,
    ckpt_root: Path | None = None,
    allow_incomplete: bool = False,
) -> dict:
    frames = load_frames(holdout)
    root = Path(ckpt_root) if ckpt_root is not None else REPO / "checkpoints" / "h2"
    if not root.is_absolute():
        root = REPO / root
    root = root / f"loso_{holdout}"
    transformer = GaussianStateTransformer(sigma_mode="z_score").fit(frames["train"])
    test_loader = _loader(frames["test"], transformer)
    held_loader = _loader(frames["heldout"], transformer)
    seeds = []
    held_curves = []
    complete_curves = []
    for seed in range(5):
        ckpt = root / f"seed{seed}" / "best.ckpt"
        complete = root / f"seed{seed}" / "COMPLETE"
        if not ckpt.is_file() or not (complete.is_file() or allow_incomplete):
            seeds.append({"seed": seed, "status": "missing"})
            continue
        incomplete = not complete.is_file()
        module = MultiTrackLightning.load_from_checkpoint(ckpt, map_location=device)
        module.model.set_sigma_stats(
            transformer._mean_sigma_w, transformer._std_sigma_w,
            transformer._mean_sigma_h, transformer._std_sigma_h,
        )
        module.eval()
        indist, _, _ = _score(module, test_loader)
        held, per_track, curves = _score(module, held_loader)
        per_track.sort(key=lambda row: row["mse"], reverse=True)
        seeds.append({
            "seed": seed,
            "status": "scored_without_complete" if incomplete else "scored",
            "in_distribution_test": indist,
            "heldout": held,
            "heldout_per_track": per_track,
            "species_law": _law_rows(module, holdout),
        })
        held_curves.append(curves)
        if not incomplete:
            complete_curves.append(curves)
        print(
            f"[h2-eval] {holdout} seed {seed} "
            f"status={'incomplete' if incomplete else 'complete'} "
            f"heldout_mse={held['mse']:.4f} mae={held['mae']:.4f} "
            f"indist_mse={indist['mse']:.4f}",
            flush=True,
        )
        del module
        if device.type == "cuda":
            torch.cuda.empty_cache()
    payload = {
        "holdout": holdout,
        "seeds": seeds,
        "heldout_coverage": _coverage(held_curves),
    }
    scored = [s for s in seeds if s["status"] in ("scored", "scored_without_complete")]
    official = [s for s in seeds if s["status"] == "scored"]
    if scored:
        payload["heldout_mse_mean"] = float(np.mean([s["heldout"]["mse"] for s in scored]))
        payload["heldout_mae_mean"] = float(np.mean([s["heldout"]["mae"] for s in scored]))
        payload["indist_mse_mean"] = float(np.mean([s["in_distribution_test"]["mse"] for s in scored]))
        payload["n_scored"] = len(scored)
    if official:
        payload["heldout_mse_mean_complete_only"] = float(np.mean([s["heldout"]["mse"] for s in official]))
        payload["heldout_mae_mean_complete_only"] = float(np.mean([s["heldout"]["mae"] for s in official]))
        payload["n_scored_complete"] = len(official)
        payload["heldout_coverage_complete_only"] = _coverage(complete_curves)
    out = root / "eval.json"
    out.write_text(json.dumps(payload) + "\n")
    print(
        f"[h2-eval] {holdout} mean heldout mse={payload.get('heldout_mse_mean')} "
        f"mae={payload.get('heldout_mae_mean')} "
        f"coverage={payload['heldout_coverage'].get('coverage')} wrote {out}",
        flush=True,
    )
    return payload


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--holdout", action="append", choices=LOSO, required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--ckpt-root", type=Path, default=Path("checkpoints/h2"))
    p.add_argument("--allow-incomplete", action="store_true")
    args = p.parse_args()
    device = torch.device(args.device)
    print(f"[h2-eval] device={device} root={args.ckpt_root} allow_incomplete={args.allow_incomplete}", flush=True)
    for holdout in args.holdout:
        score_holdout(holdout, device, ckpt_root=args.ckpt_root, allow_incomplete=args.allow_incomplete)


if __name__ == "__main__":
    main()
