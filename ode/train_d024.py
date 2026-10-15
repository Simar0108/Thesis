"""D-024 Gompertz readout on the locked H1 recipe.

Writes only checkpoints/h1_d024_seed{0,1,2}/ and
checkpoints/h1_d024_seed{0,1,2}_extrap60/. Does not accept --allow-dirty.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

from ode._pyc_bootstrap import bootstrap

bootstrap()

import lightning as L
import pandas as pd
from lightning import Trainer
from lightning.pytorch.callbacks import EMAWeightAveraging, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, WandbLogger
from torch.utils.data import DataLoader

from ode.callbacks_h1 import BestEpochGateCallback, FixedHorizonValCallback, NFEBudgetCallback
from ode.data.datamodule import (
    PlantTrackDataModule,
    _collate_variable_length_tracks,
    audit_z_coverage,
)
from ode.data.dataset import PlantTrackStateDataset
from ode.repro import assert_clean_or_allowed, write_complete
from ode.train_baselines import clip_tracks_to_time_frac, select_discrete_tracks
from ode.train_h1_seed import H1_HP
from ode.train_multi import EpochGatedModelCheckpoint, MultiTrackLightning

REPO = Path(__file__).resolve().parent.parent
KILL_DATE = "2026-10-25"


def bind_train_sigma_stats(module, transformer) -> None:
    """Copy train-only σ mean/std onto the model before any validation step.

    Lightning runs sanity validation before ``on_fit_start``, so this has to
    happen at construction. The Gompertz branch still refuses to run if the
    buffers were never set.
    """
    if not getattr(transformer, "_fitted", False):
        raise RuntimeError("train sigma stats require a fitted GaussianStateTransformer")
    module.model.set_sigma_stats(
        transformer._mean_sigma_w,
        transformer._std_sigma_w,
        transformer._mean_sigma_h,
        transformer._std_sigma_h,
    )


def _refuse_lock_paths(run_tag: str, out_dir: Path) -> None:
    text = f"{run_tag} {out_dir}"
    if "h1_final_best" in text:
        raise SystemExit("REFUSE: will not write under h1_final_best")
    if "h1_stab_seed" in text or "h1_stab" in run_tag:
        raise SystemExit("REFUSE: will not write under h1_stab checkpoints")


def _write_provenance(out_dir: Path, payload: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "provenance.json").write_text(json.dumps(payload, indent=2) + "\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--parquet", type=Path, required=True)
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--project", default="latent-ode-maize-100")
    p.add_argument("--name", type=str, default=None)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-tracks", type=int, default=100)
    p.add_argument("--species", type=str, default="Maize")
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--test-frac", type=float, default=0.15)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--accelerator", default="auto")
    p.add_argument("--train-time-frac", type=float, default=1.0)
    p.add_argument("--run-tag", type=str, default="h1_d024_seed")
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--fixed-horizon-val-every", type=int, default=1)
    p.add_argument("--nfe-limit", type=int, default=150)
    p.add_argument("--nfe-sustain", type=int, default=3)
    args = p.parse_args()

    git = assert_clean_or_allowed(REPO, allow_dirty=False)
    L.seed_everything(args.seed, workers=True)

    parquet = args.parquet.expanduser()
    if not parquet.is_absolute():
        parquet = REPO / parquet
    if not parquet.is_file():
        raise FileNotFoundError(parquet)

    name = args.name or f"{args.run_tag}{args.seed}"
    if args.train_time_frac < 1.0:
        name = f"{name}_extrap60"
    train_ids, val_ids, test_ids = select_discrete_tracks(
        parquet, max_tracks=args.max_tracks, species=args.species,
        min_observations=15, val_frac=args.val_frac, test_frac=args.test_frac,
    )
    print(
        f"[d024] seed={args.seed} name={name} train={len(train_ids)} "
        f"val={len(val_ids)} test={len(test_ids)} time_frac={args.train_time_frac} "
        f"git={git['git_hash']} dirty={git['git_dirty']}"
    )

    df = pd.read_parquet(parquet)
    if "valid_track" in df.columns:
        df = df[df["valid_track"]].copy()
    if args.species and "species" in df.columns:
        df = df[df["species"] == args.species].copy()
    train_df = df[df["track_id"].isin(train_ids)].copy()
    val_df = df[df["track_id"].isin(val_ids)].copy()
    if args.train_time_frac < 1.0:
        train_df = clip_tracks_to_time_frac(train_df, train_ids, args.train_time_frac)
        val_df = clip_tracks_to_time_frac(val_df, val_ids, args.train_time_frac)

    dm = PlantTrackDataModule(
        parquet_path=parquet, batch_size=min(args.batch_size, len(train_ids)),
        num_workers=0, sigma_mode="z_score",
    )
    dm.setup()
    dm._train_ds = PlantTrackStateDataset(
        dm.parquet_path, dm.transformer, track_ids=train_ids,
        dataframe=train_df, valid_track_only=True, min_observations=8,
    )
    dm._val_ds = PlantTrackStateDataset(
        dm.parquet_path, dm.transformer, track_ids=val_ids,
        dataframe=val_df, valid_track_only=True, min_observations=8,
    )
    dm.lock_setup()
    audit_z_coverage(dm, label=f"d024 {name}", n_tracks=len(train_ids))
    dm.val_dataloader = lambda: DataLoader(
        dm._val_ds, batch_size=len(val_ids), shuffle=False, num_workers=0,
        collate_fn=_collate_variable_length_tracks,
    )

    hp = dict(H1_HP)
    hp["gompertz_readout"] = True
    cfg = {
        "H1_HP": H1_HP,
        "arm": "d024_gompertz",
        "gompertz_readout": True,
        "solver": "dopri5",
        "ema": args.ema_decay,
        "monitor": "val_full_horizon_mse",
        "train_time_frac": args.train_time_frac,
        "nfe_limit": args.nfe_limit,
        "nfe_sustain": args.nfe_sustain,
        "kill_date": KILL_DATE,
    }
    cfg_hash = hashlib.sha256(
        json.dumps(cfg, sort_keys=True, default=str).encode()
    ).hexdigest()

    out_dir = REPO / "checkpoints" / f"{args.run_tag}{args.seed}"
    if args.train_time_frac < 1.0:
        out_dir = REPO / "checkpoints" / f"{args.run_tag}{args.seed}_extrap60"
    _refuse_lock_paths(args.run_tag, out_dir)
    _write_provenance(out_dir, {
        "arm": "d024_gompertz",
        "seed": int(args.seed),
        "run_tag": args.run_tag,
        "config_hash": cfg_hash,
        "git_hash": git["git_hash"],
        "git_dirty": git["git_dirty"],
        "solver": "dopri5",
        "ode_rtol": 1e-6,
        "ode_atol": 1e-6,
        "ema_decay": float(args.ema_decay),
        "checkpoint_selection": "min val_full_horizon_mse, EMA state_dict",
        "epochs": int(args.epochs),
        "train_time_frac": float(args.train_time_frac),
        "normalize_z0": True,
        "xy_loss_weight": 0.0,
        "gompertz_readout": True,
        "kill_date": KILL_DATE,
        "nfe_limit": int(args.nfe_limit),
        "nfe_sustain": int(args.nfe_sustain),
    })

    module = MultiTrackLightning(**hp)
    bind_train_sigma_stats(module, dm.transformer)
    monitor = "val_full_horizon_mse"
    loggers: list = [CSVLogger(save_dir=str(out_dir), name="csv")]
    if args.wandb:
        wb = WandbLogger(project=args.project, name=name)
        try:
            wb.experiment.config.update({
                "git_hash": git["git_hash"],
                "git_dirty": git["git_dirty"],
                "seed": args.seed,
                "train_time_frac": args.train_time_frac,
                "arm": "d024_gompertz",
                "config_hash": cfg_hash,
                "ema_decay": args.ema_decay,
                "ckpt_monitor": monitor,
                "kill_date": KILL_DATE,
                "nfe_limit": args.nfe_limit,
            }, allow_val_change=True)
        except Exception as exc:
            print(f"[d024] wandb config skipped: {exc}")
        loggers.append(wb)

    art_cb = ModelCheckpoint(
        dirpath=str(out_dir), filename="geo",
        monitor="val_geo_loss", mode="min", save_top_k=1,
    )
    best_cb = EpochGatedModelCheckpoint(
        min_epoch=0, dirpath=str(out_dir), filename="best",
        monitor=monitor, mode="min", save_top_k=1,
    )
    nfe_cb = NFEBudgetCallback(
        limit=int(args.nfe_limit),
        sustain_epochs=int(args.nfe_sustain),
        out_dir=out_dir,
    )
    callbacks = [
        FixedHorizonValCallback(every_n_epochs=max(int(args.fixed_horizon_val_every), 1)),
        nfe_cb,
        EMAWeightAveraging(decay=float(args.ema_decay)),
        art_cb,
        best_cb,
        BestEpochGateCallback(best_cb, min_epoch=20),
    ]
    trainer = Trainer(
        max_epochs=args.epochs, logger=loggers, callbacks=callbacks,
        enable_progress_bar=True, accelerator=args.accelerator, devices=1,
        gradient_clip_val=1.0, log_every_n_steps=1,
    )
    trainer.fit(module, datamodule=dm)
    metrics = trainer.callback_metrics
    print(f"[d024] done {name} val={metrics.get(monitor)}")
    for key in (
        "train_dz_dt_size_std_epoch",
        "train_dz_dt_size_std",
        "z_traj/acceleration_ratio",
        "val_track_mse_mean",
        "gompertz/r_per_day_std",
        "gompertz/K_std",
        "ode_nfe",
    ):
        if key in metrics:
            print(f"[d024] {key}={metrics[key]}")
    print(f"[d024] ckpt dir {out_dir} monitor={monitor} git={git['git_hash']} dirty={git['git_dirty']}")
    best_ckpt = out_dir / "best.ckpt"
    nfe_paused = nfe_cb.paused or (out_dir / "NFE_PAUSE").is_file()
    if best_ckpt.is_file() and not nfe_paused:
        write_complete(
            out_dir,
            extra=(
                f"seed={args.seed} monitor={monitor} git={git['git_hash']} "
                f"dirty={git['git_dirty']}\n"
            ),
        )
        print(f"[d024] wrote COMPLETE {out_dir / 'COMPLETE'}")
    else:
        print(
            f"[d024] COMPLETE withheld best_ckpt={best_ckpt.is_file()} "
            f"nfe_paused={nfe_paused}"
        )
    if args.wandb:
        try:
            import wandb
            if wandb.run is not None:
                wandb.summary["git_hash"] = git["git_hash"]
                wandb.summary["git_dirty"] = git["git_dirty"]
                wandb.summary["arm"] = "d024_gompertz"
                wandb.summary["nfe_paused"] = bool(nfe_cb.paused)
                wandb.finish()
        except ImportError:
            pass
    if nfe_paused:
        raise SystemExit(
            f"PAUSE: ode_nfe sustained > {args.nfe_limit} "
            f"for {args.nfe_sustain} epochs"
        )


if __name__ == "__main__":
    main()
