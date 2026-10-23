"""H2 LOSO trainer. One species held out, one seed per process.

Species embedding plus one Gompertz (r, K, λ) row per species. The
held-out row is frozen at initialization. Track embeddings stay off.
Checkpoints go under checkpoints/h2/loso_<SPECIES>/seed<N>/ only.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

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
from ode.train_multi import EpochGatedModelCheckpoint, MultiTrackLightning

REPO = Path(__file__).resolve().parent.parent
INCLUDED = (
    "AGRRE", "ALOMY", "ARTVU", "CHEAL", "ECHCG",
    "GALAP", "POAAN", "SOLNI", "SORFR", "STEME",
)
LOSO = ("ARTVU", "GALAP", "CHEAL", "STEME", "ALOMY")
SPECIES_INDEX = {name: i for i, name in enumerate(INCLUDED)}
FORBIDDEN = (
    "h1_final_best", "h1_stab_seed", "h1bctxK", "h1_d024", "h1bctx",
)
KEEP_COLUMNS = (
    "track_id", "label_id", "tray_id", "timestamp", "centroid_x", "centroid_y",
    "width", "height", "xmax", "ymax", "time_since_germination_hours",
    "edge_density", "greenness", "valid_track",
)


def load_frames(holdout: str) -> dict[str, pd.DataFrame]:
    if holdout not in LOSO:
        raise SystemExit(f"REFUSE: {holdout} is not a LOSO holdout {LOSO}")
    split_path = REPO / "logs" / "h2_tray_split_by_species.csv"
    split = pd.read_csv(split_path)
    split["tray_id"] = split["tray_id"].astype(int)
    split["species"] = split["species"].astype(str)
    frames = []
    for name in INCLUDED:
        path = REPO / "data" / "h2_extract" / f"{name}.parquet"
        if not path.is_file():
            raise FileNotFoundError(path)
        df = pd.read_parquet(path, columns=list(KEEP_COLUMNS))
        bad = set(df["label_id"].astype(str).unique()) - {name}
        if bad:
            raise SystemExit(f"REFUSE: {name} parquet labels {bad}")
        df["species"] = name
        df["species_index"] = SPECIES_INDEX[name]
        df["tray_id"] = df["tray_id"].astype(int)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    del frames
    if df["track_id"].nunique() != len(df.groupby(["species", "track_id"])):
        raise SystemExit("REFUSE: track_id collision across species")
    if "valid_track" in df.columns:
        df = df[df["valid_track"]].copy()
    counts = df.groupby("track_id").size()
    df = df[df["track_id"].isin(counts[counts >= 15].index)].copy()
    df = df.merge(
        split[["tray_id", "species", "split"]],
        on=["tray_id", "species"],
        how="inner",
    )
    train = df[(df["split"] == "train") & (df["species"] != holdout)].copy()
    val = df[(df["split"] == "val") & (df["species"] != holdout)].copy()
    test = df[(df["split"] == "test") & (df["species"] != holdout)].copy()
    held = df[df["species"] == holdout].copy()
    if train.empty or val.empty or held.empty:
        raise SystemExit(
            f"REFUSE: empty split train={len(train)} val={len(val)} held={len(held)}"
        )
    return {"train": train, "val": val, "test": test, "heldout": held}


class ResidualWarmup(L.Callback):
    """Keep the size residual frozen so the species law has to fit first."""

    def __init__(self, epochs: int) -> None:
        super().__init__()
        self.epochs = int(epochs)

    def on_train_epoch_start(self, trainer, pl_module) -> None:
        trainable = trainer.current_epoch >= self.epochs
        for param in pl_module.model.size_residual.parameters():
            param.requires_grad_(trainable)
        if trainer.current_epoch == self.epochs:
            print(f"[h2] size residual unfrozen at epoch {trainer.current_epoch}", flush=True)


def _freeze_row(index: int, param: torch.nn.Parameter) -> None:
    def hook(grad: torch.Tensor) -> torch.Tensor:
        grad = grad.clone()
        grad[index] = 0
        return grad

    param.register_hook(hook)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--holdout", required=True, choices=LOSO)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--project", default="latent-ode-h2")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--accelerator", default="auto")
    p.add_argument("--ckpt-root", default="checkpoints/h2")
    p.add_argument("--init-offline-law", type=Path, default=None)
    p.add_argument("--residual-freeze-epochs", type=int, default=0)
    args = p.parse_args()
    if args.seed < 0 or args.seed > 4:
        raise SystemExit("REFUSE: H2 seeds are 0..4, one seed per process")

    git = assert_clean_or_allowed(REPO, allow_dirty=False)
    L.seed_everything(args.seed, workers=True)
    if args.smoke:
        # Full-table load is the GPU job's job. The login node is killed
        # if this process reads every species after torch is imported.
        picked = []
        for name in ("GALAP", "ALOMY"):
            path = REPO / "data" / "h2_extract" / f"{name}.parquet"
            raw = pd.read_parquet(path, columns=list(KEEP_COLUMNS))
            raw = raw[raw["valid_track"]].copy()
            ids = raw["track_id"].drop_duplicates().head(2)
            part = raw[raw["track_id"].isin(ids)].groupby("track_id", group_keys=False).head(20)
            part["species"] = name
            part["species_index"] = SPECIES_INDEX[name]
            picked.append(part)
        train_df = pd.concat(picked, ignore_index=True)
        val_df = train_df
        print(
            f"[h2] smoke holdout={args.holdout} seed={args.seed} "
            f"tracks={train_df['track_id'].nunique()} rows={len(train_df)} "
            f"git={git['git_hash'][:12]} dirty={git['git_dirty']}",
            flush=True,
        )
    else:
        frames = load_frames(args.holdout)
        train_df, val_df = frames["train"], frames["val"]
        print(
            f"[h2] holdout={args.holdout} seed={args.seed} "
            f"train_tracks={train_df['track_id'].nunique()} "
            f"val_tracks={val_df['track_id'].nunique()} "
            f"test_tracks={frames['test']['track_id'].nunique()} "
            f"heldout_tracks={frames['heldout']['track_id'].nunique()} "
            f"git={git['git_hash'][:12]} dirty={git['git_dirty']}",
            flush=True,
        )

    ckpt_root = Path(args.ckpt_root)
    if not ckpt_root.is_absolute():
        ckpt_root = REPO / ckpt_root
    out_dir = ckpt_root / f"loso_{args.holdout}" / f"seed{args.seed}"
    rendered = str(out_dir)
    for token in FORBIDDEN:
        if token in rendered:
            raise SystemExit(f"REFUSE: output path contains {token}")
    if "/checkpoints/h2/" not in rendered and "/checkpoints/h2_lawinit/" not in rendered:
        raise SystemExit("REFUSE: H2 checkpoints must live under checkpoints/h2/ or checkpoints/h2_lawinit/")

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
    audit_z_coverage(dm, label=f"h2 {args.holdout} s{args.seed}", n_tracks=min(10, len(train_ds)))

    hp = dict(H1_HP)
    hp["species_gompertz"] = True
    hp["n_species"] = len(INCLUDED)
    hp["use_track_embed"] = False
    module = MultiTrackLightning(**hp)
    module.model.set_sigma_stats(
        transformer._mean_sigma_w, transformer._std_sigma_w,
        transformer._mean_sigma_h, transformer._std_sigma_h,
    )
    held = SPECIES_INDEX[args.holdout]
    _freeze_row(held, module.model.species_law.weight)
    _freeze_row(held, module.model.species_embedding.table.weight)
    if args.init_offline_law is not None:
        from eval.h2_counterfactual import _law_weight, load_offline_24h

        weight = _law_weight(load_offline_24h(args.init_offline_law))
        with torch.no_grad():
            module.model.species_law.weight.copy_(weight)
            # The held-out species' offline fit includes its own tracks.
            # Leave that row at initialization so the LOSO test does not see it.
            module.model.species_law.weight[held].zero_()
        print(
            f"[h2] offline law init heldout_row_zero={float(module.model.species_law.weight[held].abs().sum()):.3e}",
            flush=True,
        )
    if args.residual_freeze_epochs > 0 and args.smoke:
        for param in module.model.size_residual.parameters():
            param.requires_grad_(False)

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
        other = float(law_grad.abs().sum().item()) - row
        print(
            f"[h2] smoke loss={float(loss.detach()):.4f} "
            f"heldout_law_grad={row:.3e} other_law_grad={other:.3e} "
            f"r_per_day={float(logs['species/r_per_day_mean']):.4f} "
            f"K_mean={float(logs['species/K_mean']):.4f}",
            flush=True,
        )
        if row > 0:
            raise SystemExit("REFUSE: held-out species law received a gradient")
        if other <= 0:
            raise SystemExit("REFUSE: trained species law received no gradient")
        if args.residual_freeze_epochs > 0:
            residual_grad = 0.0
            for param in module.model.size_residual.parameters():
                if param.grad is not None:
                    residual_grad += float(param.grad.abs().sum())
            if residual_grad > 0:
                raise SystemExit("REFUSE: frozen residual received a gradient")
            galap = module.model.species_law_params(torch.tensor([SPECIES_INDEX["GALAP"]]))
            if float(galap[0, 1]) < 10.0:
                raise SystemExit("REFUSE: offline K is still on the softplus(0) scale")
        # The sanity check also runs this plot forward. It must see the species index.
        module.eval()
        with torch.no_grad():
            module.model(
                batch["states_5d"],
                batch["t_absolute"][int(batch["track_lengths"].argmax().item())],
                return_aux=False,
                track_ids=batch.get("track_ids"),
                t_hours=batch["t_absolute"],
                species_index=batch["species_index"],
            )
        print("[h2] smoke validation forward ok", flush=True)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "species_index.json").write_text(json.dumps(SPECIES_INDEX, indent=2) + "\n")
    name = f"h2_loso_{args.holdout}_seed{args.seed}"
    monitor = "val_full_horizon_mse"
    if args.wandb:
        logger = WandbLogger(project=args.project, name=name)
        try:
            logger.experiment.config.update({
                "git_hash": git["git_hash"], "git_dirty": git["git_dirty"],
                "seed": args.seed, "holdout": args.holdout,
                "ckpt_monitor": monitor, "design": "D-020",
            }, allow_val_change=True)
        except Exception as exc:
            print(f"[h2] wandb config skipped: {exc}")
    else:
        raise SystemExit(
            "REFUSE: H2 logs to Weights and Biases only. "
            "Lightning's default CSV logger writes a shared lightning_logs/ "
            "and crashed this wave under concurrent jobs."
        )
    art_cb = ModelCheckpoint(
        dirpath=str(out_dir), filename="geo", monitor="val_geo_loss", mode="min", save_top_k=1,
    )
    best_cb = EpochGatedModelCheckpoint(
        min_epoch=0, dirpath=str(out_dir), filename="best",
        monitor=monitor, mode="min", save_top_k=1,
    )
    nfe_cb = NFEBudgetCallback(limit=150, sustain_epochs=3, out_dir=out_dir)
    callbacks = []
    if args.residual_freeze_epochs > 0:
        callbacks.append(ResidualWarmup(args.residual_freeze_epochs))
    callbacks.extend([
        FixedHorizonValCallback(every_n_epochs=1),
        nfe_cb,
        EMAWeightAveraging(decay=0.999),
        art_cb,
        best_cb,
        BestEpochGateCallback(best_cb, min_epoch=20),
    ])
    trainer = Trainer(
        max_epochs=args.epochs, logger=logger, callbacks=callbacks,
        enable_progress_bar=True, accelerator=args.accelerator, devices=1,
        gradient_clip_val=1.0, log_every_n_steps=1,
    )
    trainer.fit(module, datamodule=dm)
    metrics = trainer.callback_metrics
    print(f"[h2] done {name} val={metrics.get(monitor)}")
    for key in (
        "train_dz_dt_size_std_epoch",
        "train_dz_dt_size_std",
        "z_traj/acceleration_ratio",
        "val_track_mse_mean",
        "species/r_per_day_mean",
        "species/r_std",
        "species/K_mean",
        "species/K_std",
        "species/lam_std",
        "ode_nfe",
    ):
        if key in metrics:
            print(f"[h2] {key}={metrics[key]}")
    best_ckpt = out_dir / "best.ckpt"
    nfe_paused = nfe_cb.paused or (out_dir / "NFE_PAUSE").is_file()
    if best_ckpt.is_file() and not nfe_paused:
        write_complete(
            out_dir,
            extra=(
                f"holdout={args.holdout} seed={args.seed} monitor={monitor} "
                f"git={git['git_hash']} dirty={git['git_dirty']}\n"
            ),
        )
        print(f"[h2] wrote COMPLETE {out_dir / 'COMPLETE'}")
    else:
        print(f"[h2] no COMPLETE (best={best_ckpt.is_file()} nfe_paused={nfe_paused})")


if __name__ == "__main__":
    main()
