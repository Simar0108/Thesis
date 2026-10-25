"""One H2 LOSO LSTM, seed 0. The H1 discrete-baseline recipe.

Hidden 64, 2 layers, 3 context frames, context width 256, Adam 5e-4,
300 epochs, batch 32, z-scored sigma, the plateau schedule in
BaselineLightning. Weights go to checkpoints/h2_baselines/ only.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

from ode._pyc_bootstrap import bootstrap

bootstrap()

import lightning as L
import pandas as pd
import torch
from lightning import Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from torch.utils.data import DataLoader

from ode.data.datamodule import _collate_variable_length_tracks
from ode.data.dataset import PlantTrackStateDataset
from ode.data.transforms import GaussianStateTransformer
from ode.repro import assert_clean_or_allowed, write_complete
from ode.train_baselines import BaselineLightning
from ode.train_h2 import FORBIDDEN, KEEP_COLUMNS, LOSO, REPO, SPECIES_INDEX, load_frames

CONTEXT = 3


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--holdout", required=True, choices=LOSO)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--project", default="latent-ode-h2-baselines")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--accelerator", default="cpu")
    args = p.parse_args()
    if args.seed != 0:
        raise SystemExit("REFUSE: the H2 LSTM is seed 0 only")
    if not args.smoke and args.epochs != 300:
        raise SystemExit("REFUSE: the H2 LSTM is 300 epochs")

    git = assert_clean_or_allowed(REPO, allow_dirty=False)
    L.seed_everything(args.seed, workers=True)
    if args.smoke:
        path = REPO / "data" / "h2_extract" / "GALAP.parquet"
        raw = pd.read_parquet(path, columns=list(KEEP_COLUMNS))
        raw = raw[raw["valid_track"]].copy()
        ids = raw["track_id"].drop_duplicates().head(2)
        train_df = raw[raw["track_id"].isin(ids)].groupby("track_id", group_keys=False).head(20)
        train_df["species"] = "GALAP"
        train_df["species_index"] = SPECIES_INDEX["GALAP"]
        val_df = train_df
        print(
            f"[h2-lstm] smoke holdout={args.holdout} tracks={train_df['track_id'].nunique()} "
            f"git={git['git_hash'][:12]} dirty={git['git_dirty']}",
            flush=True,
        )
    else:
        frames = load_frames(args.holdout)
        train_df, val_df = frames["train"], frames["val"]
        print(
            f"[h2-lstm] holdout={args.holdout} seed=0 "
            f"train_tracks={train_df['track_id'].nunique()} "
            f"val_tracks={val_df['track_id'].nunique()} "
            f"git={git['git_hash'][:12]} dirty={git['git_dirty']}",
            flush=True,
        )

    out_dir = REPO / "checkpoints" / "h2_baselines" / f"loso_{args.holdout}" / "lstm_seed0"
    rendered = str(out_dir)
    for token in FORBIDDEN:
        if token in rendered:
            raise SystemExit(f"REFUSE: output path contains {token}")
    if "/checkpoints/h2_baselines/" not in rendered:
        raise SystemExit("REFUSE: LSTM checkpoints must live under checkpoints/h2_baselines/")
    if "/checkpoints/h2/" in rendered:
        raise SystemExit("REFUSE: LSTM must not write under checkpoints/h2/")

    transformer = GaussianStateTransformer(sigma_mode="z_score").fit(train_df)
    dummy = REPO / "data" / "h2_extract" / f"{args.holdout}.parquet"
    train_ds = PlantTrackStateDataset(
        dummy, transformer, dataframe=train_df, valid_track_only=True, min_observations=15,
    )
    val_ds = PlantTrackStateDataset(
        dummy, transformer, dataframe=val_df, valid_track_only=True, min_observations=15,
    )
    train_loader = DataLoader(
        train_ds, batch_size=min(args.batch_size, len(train_ds)), shuffle=True,
        num_workers=0, collate_fn=_collate_variable_length_tracks,
    )
    val_loader = DataLoader(
        val_ds, batch_size=max(1, len(val_ds)), shuffle=False,
        num_workers=0, collate_fn=_collate_variable_length_tracks,
    )
    module = BaselineLightning(model_type="lstm", lr=5e-4, n_context_frames=CONTEXT)
    if module.model.hidden_dim != 64 or module.model.num_layers != 2:
        raise SystemExit("REFUSE: LSTM recipe drifted from hidden 64, 2 layers")

    if args.smoke:
        module.train()
        batch = next(iter(train_loader))
        loss, _, _ = module._step(batch, "train", teacher_forcing=True)
        loss.backward()
        print(f"[h2-lstm] smoke loss={float(loss.detach()):.4f}", flush=True)
        return

    if not args.wandb:
        raise SystemExit(
            "REFUSE: the H2 LSTM logs to Weights and Biases only. "
            "Lightning's default CSV logger writes a shared lightning_logs/."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"h2_loso_{args.holdout}_lstm_seed0"
    logger = WandbLogger(project=args.project, name=name)
    try:
        logger.experiment.config.update({
            "git_hash": git["git_hash"], "git_dirty": git["git_dirty"],
            "seed": 0, "holdout": args.holdout, "recipe": "h1-lstm",
            "epochs": 300, "hidden": 64, "layers": 2, "context": CONTEXT,
        }, allow_val_change=True)
    except Exception as exc:
        print(f"[h2-lstm] wandb config skipped: {exc}")
    best_cb = ModelCheckpoint(
        dirpath=str(out_dir), filename="best",
        monitor="val_track_mse_mean", mode="min", save_top_k=1,
    )
    trainer = Trainer(
        max_epochs=args.epochs, logger=logger, callbacks=[best_cb],
        enable_progress_bar=True, accelerator=args.accelerator, devices=1,
        gradient_clip_val=1.0, log_every_n_steps=1,
    )
    trainer.fit(module, train_dataloaders=train_loader, val_dataloaders=val_loader)
    best_ckpt = out_dir / "best.ckpt"
    if best_ckpt.is_file():
        write_complete(
            out_dir,
            extra=(
                f"holdout={args.holdout} seed=0 model=lstm epochs=300 "
                f"git={git['git_hash']} dirty={git['git_dirty']}\n"
            ),
        )
        print(f"[h2-lstm] wrote COMPLETE {out_dir / 'COMPLETE'}")
    else:
        print("[h2-lstm] no COMPLETE (best.ckpt missing)")


if __name__ == "__main__":
    main()
