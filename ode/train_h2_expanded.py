"""H2 LOSO with PLAMA, PULDY, and VIOAR added to training only.

Fresh initialization. The species table is 13 rows. The five LOSO
folds and the locked recipe are unchanged. Checkpoints go to
checkpoints/h2_expanded/ only.
"""

from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("MPLBACKEND", "Agg")

from ode._pyc_bootstrap import bootstrap

bootstrap()

import lightning as L
import pandas as pd
import torch
from lightning import Trainer
from lightning.pytorch.callbacks import EMAWeightAveraging, ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger

from ode.callbacks_h1 import (
    BestEpochGateCallback,
    FixedHorizonValCallback,
    NFEBudgetCallback,
)
from ode.data.datamodule import PlantTrackDataModule, audit_z_coverage
from ode.data.dataset import PlantTrackStateDataset
from ode.data.transforms import GaussianStateTransformer
from ode.repro import assert_clean_or_allowed, write_complete
from ode.train_h1_seed import H1_HP
from ode.train_h2 import (
    FORBIDDEN,
    KEEP_COLUMNS,
    LOSO,
    REPO,
    SPECIES_INDEX,
    _freeze_row,
    load_frames,
)
from ode.train_multi import EpochGatedModelCheckpoint, MultiTrackLightning

EXTRA = ("PLAMA", "PULDY", "VIOAR")
EXPECTED_USABLE = {"PLAMA": 116, "PULDY": 109, "VIOAR": 107}
EXPANDED_INDEX = dict(SPECIES_INDEX)
EXPANDED_INDEX.update({name: 10 + i for i, name in enumerate(EXTRA)})


def _usable(df: pd.DataFrame, species: str) -> pd.DataFrame:
    bad = set(df["label_id"].astype(str).unique()) - {species}
    if bad:
        raise SystemExit(f"REFUSE: {species} parquet labels {bad}")
    df = df.copy()
    df["species"] = species
    df["species_index"] = EXPANDED_INDEX[species]
    df["tray_id"] = df["tray_id"].astype(int)
    if "valid_track" in df.columns:
        df = df[df["valid_track"]].copy()
    counts = df.groupby("track_id").size()
    return df[df["track_id"].isin(counts[counts >= 15].index)].copy()


def load_expanded(holdout: str) -> dict[str, pd.DataFrame]:
    frames = load_frames(holdout)
    extras = []
    for name in EXTRA:
        path = REPO / "data" / "h2_extract" / f"{name}.parquet"
        if not path.is_file():
            raise FileNotFoundError(path)
        part = _usable(pd.read_parquet(path, columns=list(KEEP_COLUMNS)), name)
        n = int(part["track_id"].nunique())
        if n != EXPECTED_USABLE[name]:
            raise SystemExit(f"REFUSE: {name} usable tracks {n} != {EXPECTED_USABLE[name]}")
        extras.append(part)
    extra = pd.concat(extras, ignore_index=True)
    ids = pd.concat(
        [frames["train"][["species", "track_id"]], extra[["species", "track_id"]]],
        ignore_index=True,
    )
    if ids["track_id"].nunique() != len(ids.groupby(["species", "track_id"])):
        raise SystemExit("REFUSE: track_id collision across species")
    frames["train"] = pd.concat([frames["train"], extra], ignore_index=True)
    return frames


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--holdout", required=True, choices=LOSO)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--project", default="latent-ode-h2-expanded")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--accelerator", default="cpu")
    args = p.parse_args()
    if args.seed < 0 or args.seed > 4:
        raise SystemExit("REFUSE: seeds are 0..4, one seed per process")
    if not args.smoke and args.epochs != 400:
        raise SystemExit("REFUSE: the expansion wave is 400 epochs")

    git = assert_clean_or_allowed(REPO, allow_dirty=False)
    L.seed_everything(args.seed, workers=True)
    if args.smoke:
        picked = []
        for name in ("GALAP", "PLAMA"):
            path = REPO / "data" / "h2_extract" / f"{name}.parquet"
            raw = pd.read_parquet(path, columns=list(KEEP_COLUMNS))
            raw = raw[raw["valid_track"]].copy()
            ids = raw["track_id"].drop_duplicates().head(2)
            part = raw[raw["track_id"].isin(ids)].groupby("track_id", group_keys=False).head(20)
            part["species"] = name
            part["species_index"] = EXPANDED_INDEX[name]
            picked.append(part)
        train_df = pd.concat(picked, ignore_index=True)
        val_df = train_df
        print(
            f"[h2-exp] smoke holdout={args.holdout} seed={args.seed} "
            f"tracks={train_df['track_id'].nunique()} "
            f"git={git['git_hash'][:12]} dirty={git['git_dirty']}",
            flush=True,
        )
    else:
        frames = load_expanded(args.holdout)
        train_df, val_df = frames["train"], frames["val"]
        extra_n = int(train_df[train_df["species"].isin(EXTRA)]["track_id"].nunique())
        print(
            f"[h2-exp] holdout={args.holdout} seed={args.seed} "
            f"train_tracks={train_df['track_id'].nunique()} extra_tracks={extra_n} "
            f"val_tracks={val_df['track_id'].nunique()} "
            f"heldout_tracks={frames['heldout']['track_id'].nunique()} "
            f"n_species={len(EXPANDED_INDEX)} "
            f"git={git['git_hash'][:12]} dirty={git['git_dirty']}",
            flush=True,
        )
        if extra_n != sum(EXPECTED_USABLE.values()):
            raise SystemExit(f"REFUSE: extra train tracks {extra_n}")

    out_dir = REPO / "checkpoints" / "h2_expanded" / f"loso_{args.holdout}" / f"seed{args.seed}"
    rendered = str(out_dir)
    for token in FORBIDDEN:
        if token in rendered:
            raise SystemExit(f"REFUSE: output path contains {token}")
    if "/checkpoints/h2_expanded/" not in rendered:
        raise SystemExit("REFUSE: expansion checkpoints must live under checkpoints/h2_expanded/")
    if "/checkpoints/h2/" in rendered:
        raise SystemExit("REFUSE: expansion must not write under checkpoints/h2/")

    transformer = GaussianStateTransformer(sigma_mode="z_score").fit(train_df)
    dummy = REPO / "data" / "h2_extract" / f"{args.holdout}.parquet"
    train_ds = PlantTrackStateDataset(
        dummy, transformer, dataframe=train_df, valid_track_only=True, min_observations=15,
    )
    val_ds = PlantTrackStateDataset(
        dummy, transformer, dataframe=val_df, valid_track_only=True, min_observations=15,
    )
    dm = PlantTrackDataModule(
        parquet_path=dummy,
        batch_size=min(args.batch_size, len(train_ds)),
        num_workers=0,
        sigma_mode="z_score",
    )
    dm._transformer = transformer
    dm._train_ds = train_ds
    dm._val_ds = val_ds
    dm.lock_setup()
    audit_z_coverage(dm, label=f"h2exp {args.holdout} s{args.seed}", n_tracks=min(10, len(train_ds)))

    hp = dict(H1_HP)
    hp["species_gompertz"] = True
    hp["n_species"] = len(EXPANDED_INDEX)
    hp["use_track_embed"] = False
    module = MultiTrackLightning(**hp)
    if module.model.species_law.num_embeddings != 13:
        raise SystemExit("REFUSE: species table is not 13 rows")
    module.model.set_sigma_stats(
        transformer._mean_sigma_w, transformer._std_sigma_w,
        transformer._mean_sigma_h, transformer._std_sigma_h,
    )
    held = SPECIES_INDEX[args.holdout]
    _freeze_row(held, module.model.species_law.weight)
    _freeze_row(held, module.model.species_embedding.table.weight)

    if args.smoke:
        module.model.solver = "euler"
        batch = next(iter(dm.train_dataloader()))
        module.train()
        loss, logs, _ = module._step(batch, "train")
        loss.backward()
        law_grad = module.model.species_law.weight.grad
        if law_grad is None:
            raise SystemExit("REFUSE: species law received no gradient")
        row = float(law_grad[held].abs().sum().item())
        extra = float(law_grad[10:].abs().sum().item())
        print(
            f"[h2-exp] smoke loss={float(loss.detach()):.4f} "
            f"heldout_law_grad={row:.3e} extra_law_grad={extra:.3e}",
            flush=True,
        )
        if row > 0:
            raise SystemExit("REFUSE: held-out species law received a gradient")
        if extra <= 0:
            raise SystemExit("REFUSE: added species law received no gradient")
        return

    if not args.wandb:
        raise SystemExit(
            "REFUSE: the expansion wave logs to Weights and Biases only. "
            "Lightning's default CSV logger writes a shared lightning_logs/."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "species_index.json").write_text(json.dumps(EXPANDED_INDEX, indent=2) + "\n")
    name = f"h2exp_loso_{args.holdout}_seed{args.seed}"
    monitor = "val_full_horizon_mse"
    logger = WandbLogger(project=args.project, name=name)
    try:
        logger.experiment.config.update({
            "git_hash": git["git_hash"], "git_dirty": git["git_dirty"],
            "seed": args.seed, "holdout": args.holdout,
            "ckpt_monitor": monitor, "design": "species-expansion",
            "n_species": 13, "extra": list(EXTRA),
        }, allow_val_change=True)
    except Exception as exc:
        print(f"[h2-exp] wandb config skipped: {exc}")
    art_cb = ModelCheckpoint(
        dirpath=str(out_dir), filename="geo", monitor="val_geo_loss", mode="min", save_top_k=1,
    )
    best_cb = EpochGatedModelCheckpoint(
        min_epoch=0, dirpath=str(out_dir), filename="best",
        monitor=monitor, mode="min", save_top_k=1,
    )
    nfe_cb = NFEBudgetCallback(limit=150, sustain_epochs=3, out_dir=out_dir)
    callbacks = [
        FixedHorizonValCallback(every_n_epochs=1),
        nfe_cb,
        EMAWeightAveraging(decay=0.999),
        art_cb,
        best_cb,
        BestEpochGateCallback(best_cb, min_epoch=20),
    ]
    trainer = Trainer(
        max_epochs=args.epochs, logger=logger, callbacks=callbacks,
        enable_progress_bar=True, accelerator=args.accelerator, devices=1,
        gradient_clip_val=1.0, log_every_n_steps=1,
    )
    trainer.fit(module, datamodule=dm)
    metrics = trainer.callback_metrics
    print(f"[h2-exp] done {name} val={metrics.get(monitor)}")
    for key in (
        "train_dz_dt_size_std_epoch",
        "train_dz_dt_size_std",
        "z_traj/acceleration_ratio",
        "val_track_mse_mean",
        "species/r_std",
        "species/K_std",
        "species/lam_std",
        "ode_nfe",
    ):
        if key in metrics:
            print(f"[h2-exp] {key}={metrics[key]}")
    best_ckpt = out_dir / "best.ckpt"
    nfe_paused = nfe_cb.paused or (out_dir / "NFE_PAUSE").is_file()
    if best_ckpt.is_file() and not nfe_paused:
        write_complete(
            out_dir,
            extra=(
                f"holdout={args.holdout} seed={args.seed} monitor={monitor} "
                f"extra=PLAMA,PULDY,VIOAR git={git['git_hash']} dirty={git['git_dirty']}\n"
            ),
        )
        print(f"[h2-exp] wrote COMPLETE {out_dir / 'COMPLETE'}")
    else:
        print(f"[h2-exp] no COMPLETE (best={best_ckpt.is_file()} nfe_paused={nfe_paused})")


if __name__ == "__main__":
    main()
