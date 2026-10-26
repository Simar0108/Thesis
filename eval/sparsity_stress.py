"""Sparsity stress on the finished H2 ODE and LSTM checkpoints.

The default path reads full cadence from the published JSON.
`--pertrack-full` rescores full cadence on the one-track path and
writes a separate JSON. Downsampled frames keep the first three
observations. The forward
call matches eval/evaluate_h2.py, one track at a time, so the time
vector is that track's own retained timestamps.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

from ode._pyc_bootstrap import bootstrap

bootstrap()

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ode.data.datamodule import _collate_variable_length_tracks
from ode.data.dataset import PlantTrackStateDataset
from ode.data.transforms import GaussianStateTransformer
from ode.train_baselines import BaselineLightning
from ode.train_h2 import INCLUDED, LOSO, REPO, load_frames
from ode.train_multi import MultiTrackLightning
from eval.evaluate_h2 import SIZE

CONTEXT = 3
LEVELS = ("stride2", "stride3", "random50")
OUT_DIR = REPO / "figures" / "h2_sparsity"
FINITE = (
    "timestamp", "centroid_x", "centroid_y", "width", "height",
    "time_since_germination_hours",
)


def _published(holdout: str) -> dict:
    ode = json.loads((REPO / "checkpoints" / "h2" / f"loso_{holdout}" / "eval.json").read_text())
    lstm = json.loads(
        (REPO / "checkpoints" / "h2_baselines" / f"loso_{holdout}" / "lstm_score.json").read_text()
    )
    return {
        "ode_all": float(ode["heldout_mse_mean"]),
        "lstm_all": float(lstm["all_frame_mse"]),
        "lstm_post": float(lstm["post_context_mse"]),
    }


def _keep_index(n: int, level: str, rng: np.random.Generator) -> list[int]:
    if n <= CONTEXT:
        return list(range(n))
    keep = {0, 1, 2}
    if level == "stride2":
        keep.update(range(0, n, 2))
    elif level == "stride3":
        keep.update(range(0, n, 3))
    elif level == "random50":
        for i in range(CONTEXT, n):
            if float(rng.random()) < 0.5:
                keep.add(i)
    else:
        raise SystemExit(f"REFUSE: unknown level {level}")
    return sorted(keep)


def _downsample(held, level: str) -> tuple[object, dict]:
    rng = np.random.default_rng(0)
    parts = []
    kept = 0
    total = 0
    for track_id in sorted(held["track_id"].unique()):
        g = held[held["track_id"] == track_id].dropna(subset=list(FINITE))
        g = g.sort_values("timestamp")
        idx = _keep_index(len(g), level, rng)
        parts.append(g.iloc[idx])
        kept += len(idx)
        total += len(g)
    frame = pd.concat(parts, ignore_index=True)
    return frame, {"frames_kept": kept, "frames_full": total, "density": kept / max(total, 1)}


def _loader(df, transformer) -> DataLoader:
    ds = PlantTrackStateDataset(
        REPO / "data" / "h2_extract" / f"{INCLUDED[0]}.parquet",
        transformer, dataframe=df, valid_track_only=True, min_observations=CONTEXT,
    )
    return DataLoader(
        ds, batch_size=1, shuffle=False, num_workers=0,
        collate_fn=_collate_variable_length_tracks,
    )


def _accumulate(err_post, err_all, n_post, n_all) -> dict:
    return {
        "post_context_mse": err_post[0] / max(n_post, 1),
        "all_frame_mse": err_all[0] / max(n_all, 1),
        "n_post": n_post,
        "n_all": n_all,
    }


def _score_ode(module, loader) -> dict:
    module.eval()
    device = next(module.parameters()).device
    sse_post = 0.0
    sse_all = 0.0
    n_post = 0
    n_all = 0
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
            length = int(lengths[0].item())
            e = err[0, :length]
            sse_all += float(e.pow(2).sum())
            n_all += int(e.numel())
            if length > CONTEXT:
                future = e[CONTEXT:]
                sse_post += float(future.pow(2).sum())
                n_post += int(future.numel())
            n_tracks += 1
    out = _accumulate([sse_post], [sse_all], n_post, n_all)
    out["n_tracks"] = n_tracks
    return out


def _score_lstm(module, loader) -> dict:
    module.eval()
    device = next(module.parameters()).device
    sse_post = 0.0
    n_post = 0
    n_all = 0
    n_tracks = 0
    with torch.no_grad():
        for batch in loader:
            states = batch["states_5d"].to(device)
            t = batch["t_absolute"].to(device)
            lengths = batch["track_lengths"].to(device)
            pred = module.model.autoregressive_rollout(states, t, lengths)
            length = int(lengths[0].item())
            if length <= CONTEXT:
                n_all += int(length * 2)
                n_tracks += 1
                continue
            future_len = length - CONTEXT
            err = pred[0, :future_len, :2] - states[0, CONTEXT:length, SIZE]
            sse_post += float(err.pow(2).sum())
            n_post += int(err.numel())
            n_all += int(length * 2)
            n_tracks += 1
    out = _accumulate([sse_post], [sse_post], n_post, n_all)
    out["n_tracks"] = n_tracks
    out["all_frame_note"] = "context frames contribute zero error"
    return out


def score_holdout(holdout: str, device: torch.device) -> dict:
    frames = load_frames(holdout)
    published = _published(holdout)
    transformer = GaussianStateTransformer(sigma_mode="z_score").fit(frames["train"])
    levels = {}
    for level in LEVELS:
        sparse, density = _downsample(frames["heldout"], level)
        loader = _loader(sparse, transformer)
        ode_seeds = []
        root = REPO / "checkpoints" / "h2" / f"loso_{holdout}"
        for seed in range(5):
            ckpt = root / f"seed{seed}" / "best.ckpt"
            complete = root / f"seed{seed}" / "COMPLETE"
            if not ckpt.is_file() or not complete.is_file():
                raise SystemExit(f"REFUSE: missing COMPLETE base checkpoint {ckpt}")
            module = MultiTrackLightning.load_from_checkpoint(ckpt, map_location=device)
            module.model.set_sigma_stats(
                transformer._mean_sigma_w, transformer._std_sigma_w,
                transformer._mean_sigma_h, transformer._std_sigma_h,
            )
            row = _score_ode(module, loader)
            row["seed"] = seed
            ode_seeds.append(row)
            print(
                f"[sparse] {holdout} {level} ode seed {seed} "
                f"post={row['post_context_mse']:.4f} all={row['all_frame_mse']:.4f}",
                flush=True,
            )
            del module
        lstm_ckpt = REPO / "checkpoints" / "h2_baselines" / f"loso_{holdout}" / "lstm_seed0" / "best.ckpt"
        if not lstm_ckpt.is_file():
            raise SystemExit(f"REFUSE: missing {lstm_ckpt}")
        lstm = BaselineLightning.load_from_checkpoint(lstm_ckpt, map_location=device)
        lstm_row = _score_lstm(lstm, loader)
        del lstm
        posts = [r["post_context_mse"] for r in ode_seeds]
        alls = [r["all_frame_mse"] for r in ode_seeds]
        ode_post = float(np.mean(posts))
        ode_all = float(np.mean(alls))
        levels[level] = {
            "density": density,
            "ode_seeds": ode_seeds,
            "ode_post_mean": ode_post,
            "ode_post_min": float(np.min(posts)),
            "ode_post_max": float(np.max(posts)),
            "ode_all_mean": ode_all,
            "ode_all_min": float(np.min(alls)),
            "ode_all_max": float(np.max(alls)),
            "lstm": lstm_row,
            "ode_all_ratio": ode_all / published["ode_all"],
            "lstm_all_ratio": lstm_row["all_frame_mse"] / published["lstm_all"],
            "lstm_post_ratio": lstm_row["post_context_mse"] / published["lstm_post"],
        }
        print(
            f"[sparse] {holdout} {level} ode_all={ode_all:.4f} "
            f"lstm_post={lstm_row['post_context_mse']:.4f} "
            f"density={density['density']:.3f}",
            flush=True,
        )
    payload = {"holdout": holdout, "published": published, "levels": levels}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"loso_{holdout}.json"
    out.write_text(json.dumps(payload) + "\n")
    print(f"[sparse] wrote {out}", flush=True)
    return payload


def _full_frames(held) -> pd.DataFrame:
    parts = []
    for track_id in sorted(held["track_id"].unique()):
        g = held[held["track_id"] == track_id].dropna(subset=list(FINITE))
        parts.append(g.sort_values("timestamp"))
    return pd.concat(parts, ignore_index=True)


def score_pertrack_full(holdout: str, device: torch.device) -> dict:
    """Full cadence through the same one-track path as the sparse levels."""
    frames = load_frames(holdout)
    transformer = GaussianStateTransformer(sigma_mode="z_score").fit(frames["train"])
    loader = _loader(_full_frames(frames["heldout"]), transformer)
    root = REPO / "checkpoints" / "h2" / f"loso_{holdout}"
    ode_seeds = []
    for seed in range(5):
        ckpt = root / f"seed{seed}" / "best.ckpt"
        complete = root / f"seed{seed}" / "COMPLETE"
        if not ckpt.is_file() or not complete.is_file():
            raise SystemExit(f"REFUSE: missing COMPLETE base checkpoint {ckpt}")
        module = MultiTrackLightning.load_from_checkpoint(ckpt, map_location=device)
        module.model.set_sigma_stats(
            transformer._mean_sigma_w, transformer._std_sigma_w,
            transformer._mean_sigma_h, transformer._std_sigma_h,
        )
        row = _score_ode(module, loader)
        row["seed"] = seed
        ode_seeds.append(row)
        print(
            f"[sparse-full] {holdout} seed {seed} "
            f"post={row['post_context_mse']:.4f} all={row['all_frame_mse']:.4f}",
            flush=True,
        )
        del module
    posts = [r["post_context_mse"] for r in ode_seeds]
    alls = [r["all_frame_mse"] for r in ode_seeds]
    payload = {
        "holdout": holdout,
        "mode": "pertrack_full",
        "ode_seeds": ode_seeds,
        "ode_post_mean": float(np.mean(posts)),
        "ode_post_min": float(np.min(posts)),
        "ode_post_max": float(np.max(posts)),
        "ode_all_mean": float(np.mean(alls)),
        "ode_all_min": float(np.min(alls)),
        "ode_all_max": float(np.max(alls)),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"loso_{holdout}_pertrack_full.json"
    out.write_text(json.dumps(payload) + "\n")
    print(
        f"[sparse-full] {holdout} post={payload['ode_post_mean']:.4f} "
        f"all={payload['ode_all_mean']:.4f} wrote {out}",
        flush=True,
    )
    return payload


def main() -> None:
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--holdout", action="append", choices=LOSO, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--pertrack-full", action="store_true")
    args = p.parse_args()
    device = torch.device(args.device)
    for holdout in args.holdout:
        if args.pertrack_full:
            score_pertrack_full(holdout, device)
        else:
            score_holdout(holdout, device)


if __name__ == "__main__":
    main()
