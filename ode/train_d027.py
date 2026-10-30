"""D-027 CHEAL residual-regularization trainer.

Base-wave initialization. Writes ``checkpoints/h2resreg/`` only.
Does not load the offline law. ``hybrid_loss`` is not edited here.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import traceback
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

from ode._pyc_bootstrap import bootstrap

bootstrap()

import lightning as L
import pandas as pd
import torch
from lightning import Trainer
from lightning.pytorch.callbacks import Callback, EMAWeightAveraging, ModelCheckpoint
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
from ode.residual_penalty import (
    activity_l2,
    frozen_beta,
    install_reference,
    last_layer_l1,
    reference_last_layer,
    zero_last_layer,
)
from ode.train_h1_seed import H1_HP
from ode.train_h2 import (
    KEEP_COLUMNS,
    REPO,
    SPECIES_INDEX,
    _freeze_row,
    load_frames,
)
from ode.train_multi import EpochGatedModelCheckpoint, MultiTrackLightning

HOLDOUT = "CHEAL"
ARMS = ("l1", "activity")
LEVELS = (1, 10)
ROOT_NAME = "h2resreg"
_RECORD_NAMES = (
    "best.ckpt",
    "geo.ckpt",
    "COMPLETE",
    "NFE_PAUSE",
    "penalty.json",
    "nfe_history.jsonl",
    "epoch_markers.log",
)


def install_exc_hook() -> Path:
    """Write the traceback to ``$TMPDIR`` and to the original stderr.

    W&B wraps the logging stack. A hook that only logs can lose the
    message. The file is the copy that survives that wrapper.
    """
    tmp = Path(os.environ.get("TMPDIR") or "/tmp")
    job = os.environ.get("SLURM_JOB_ID", "local")
    path = tmp / f"d027_exc_{job}_{os.getpid()}.log"
    previous = sys.excepthook

    def hook(exc_type, exc, tb):
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        if not text.endswith("\n"):
            text += "\n"
        try:
            path.write_text(text)
        except Exception:
            pass
        seen: set[int] = set()
        for stream in (getattr(sys, "__stderr__", None), sys.stderr):
            if stream is None or id(stream) in seen:
                continue
            seen.add(id(stream))
            try:
                stream.write(text)
                stream.flush()
            except Exception:
                pass
        if previous not in (hook, sys.excepthook, sys.__excepthook__):
            try:
                previous(exc_type, exc, tb)
            except Exception:
                pass

    sys.excepthook = hook
    return path


class EpochMarkerCallback(Callback):
    """One flushed marker per validation epoch, plus a one-line side file."""

    def __init__(self, out_dir: Path):
        super().__init__()
        self.out_dir = Path(out_dir)

    def on_validation_epoch_end(self, trainer, pl_module) -> None:
        if trainer.sanity_checking:
            return
        line = f"[d027-epoch] epoch={int(trainer.current_epoch)} validation_end\n"
        sys.stdout.write(line)
        sys.stdout.flush()
        try:
            sys.stderr.flush()
        except Exception:
            pass
        marker = self.out_dir / "epoch_markers.log"
        with marker.open("a") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())


def _refuse_output(out_dir: Path) -> Path:
    resolved = out_dir.resolve()
    parts = resolved.parts
    if ROOT_NAME not in parts:
        raise SystemExit(f"REFUSE: D-027 writes only checkpoints/{ROOT_NAME}/ ({resolved})")
    if "h2" in parts or "h2_lawinit" in parts:
        raise SystemExit(f"REFUSE: output path enters a read-only checkpoint tree ({resolved})")
    rendered = str(resolved)
    for token in ("h1_final_best", "h1_stab_seed", "h1_d024", "h1bctx"):
        if token in rendered:
            raise SystemExit(f"REFUSE: output path contains {token}")
    return resolved


def build_cheal(batch_size: int, seed: int, smoke: bool = False):
    """CHEAL holdout loaders. Smoke keeps one 20-frame track from each trained species."""
    if smoke:
        picked = []
        for name, index in SPECIES_INDEX.items():
            if name == HOLDOUT:
                continue
            path = REPO / "data" / "h2_extract" / f"{name}.parquet"
            raw = pd.read_parquet(path, columns=list(KEEP_COLUMNS))
            raw = raw[raw["valid_track"]].copy()
            counts = raw.groupby("track_id").size()
            track_id = counts[counts >= 20].index[0]
            part = raw[raw["track_id"] == track_id].head(20)
            part["species"] = name
            part["species_index"] = index
            picked.append(part)
        train_df = pd.concat(picked, ignore_index=True)
        val_df = train_df
        frames = {"train": train_df, "val": val_df}
    else:
        frames = load_frames(HOLDOUT)
        train_df, val_df = frames["train"], frames["val"]
    transformer = GaussianStateTransformer(sigma_mode="z_score").fit(train_df)
    dummy = REPO / "data" / "h2_extract" / f"{HOLDOUT}.parquet"
    train_ds = PlantTrackStateDataset(
        dummy, transformer, dataframe=train_df, valid_track_only=True, min_observations=15,
    )
    val_ds = PlantTrackStateDataset(
        dummy, transformer, dataframe=val_df, valid_track_only=True, min_observations=15,
    )
    dm = PlantTrackDataModule(
        parquet_path=dummy,
        batch_size=min(batch_size, len(train_ds)),
        num_workers=0,
        sigma_mode="z_score",
    )
    dm._transformer = transformer
    dm._train_ds = train_ds
    dm._val_ds = val_ds
    dm.lock_setup()
    if not smoke:
        audit_z_coverage(dm, label=f"d027 CHEAL s{seed}", n_tracks=min(10, len(train_ds)))
    return frames, dm, transformer


def build_module(transformer) -> MultiTrackLightning:
    hp = dict(H1_HP)
    hp["species_gompertz"] = True
    hp["n_species"] = len(SPECIES_INDEX)
    hp["use_track_embed"] = False
    module = MultiTrackLightning(**hp)
    module.model.set_sigma_stats(
        transformer._mean_sigma_w, transformer._std_sigma_w,
        transformer._mean_sigma_h, transformer._std_sigma_h,
    )
    held = SPECIES_INDEX[HOLDOUT]
    _freeze_row(held, module.model.species_law.weight)
    _freeze_row(held, module.model.species_embedding.table.weight)
    module.residual_penalty_mode = None
    module.residual_penalty_beta = 0.0
    return module


def _check_close(name: str, got: float, expected: float) -> None:
    if not math.isclose(got, expected, rel_tol=1e-5, abs_tol=1e-6):
        raise SystemExit(f"REFUSE: smoke {name} got {got} expected {expected}")


def _activity_on_batch(module, batch) -> torch.Tensor:
    states = batch["states_5d"]
    t_abs = batch["t_absolute"]
    lengths = batch["track_lengths"]
    t_vec = t_abs[int(lengths.argmax().item())]
    _pred, aux = module.model(
        states, t_vec, return_aux=True,
        t_hours=t_abs, species_index=batch["species_index"],
    )
    t_span = (t_vec[-1] - t_vec[0]).clamp(min=0.001)
    t_norm = (t_vec - t_vec[0]) / t_span
    horizon_t = max(
        module._n_context_frames + 1,
        int(states.shape[1] * module._get_horizon_fraction()),
    )
    idx = torch.arange(horizon_t)
    pad = (idx.unsqueeze(0) < lengths.unsqueeze(1))[:, :horizon_t]
    return activity_l2(module.model, aux.ht, t_norm, pad, horizon_t)


def _run_smoke(module, batch, arm: str, beta: float) -> None:
    """Four checks from research/log/d027design.md. No checkpoint, no fit."""
    module.model.solver = "euler"
    module.residual_penalty_mode = arm
    module.residual_penalty_beta = beta
    module.train()
    zero_last_layer(module.model)
    _loss, logs, _count = module._step(batch, "train")
    penalty0 = float(logs["train_residual_penalty"])
    print(f"[d027-smoke] check1 penalty={penalty0:.6g}", flush=True)
    if penalty0 != 0.0:
        raise SystemExit(f"REFUSE: smoke check1 penalty at init is {penalty0}")

    weight, bias = reference_last_layer()
    install_reference(module.model, weight, bias)
    module.zero_grad(set_to_none=True)
    _loss, logs, _count = module._step(batch, "train")
    penalty = float(logs["train_residual_penalty"])
    term = float(logs["train_residual_penalty_term"])
    print(
        f"[d027-smoke] check2 penalty={penalty:.6g} term={term:.6g} beta={beta:.6g}",
        flush=True,
    )
    if penalty <= 0.0:
        raise SystemExit("REFUSE: smoke check2 penalty is not positive")
    _check_close("check2 term", term, beta * penalty)

    zero_last_layer(module.model)
    module.zero_grad(set_to_none=True)
    if arm == "l1":
        pen0 = last_layer_l1(module.model)
    else:
        pen0 = _activity_on_batch(module, batch)
    grad_zero = torch.autograd.grad(
        pen0, module.model.size_residual.fc2.weight, allow_unused=False,
    )[0]
    penalty_grad_at_zero = float(grad_zero.abs().sum())
    module.zero_grad(set_to_none=True)
    loss, logs, _count = module._step(batch, "train")
    loss.backward()
    held = SPECIES_INDEX[HOLDOUT]
    law_grad = module.model.species_law.weight.grad
    if law_grad is None:
        raise SystemExit("REFUSE: smoke check3 species law has no gradient")
    held_grad = float(law_grad[held].abs().sum())
    other = []
    for name, index in SPECIES_INDEX.items():
        if name == HOLDOUT:
            continue
        other.append(float(law_grad[index].abs().sum()))
    fc2_grad = module.model.size_residual.fc2.weight.grad
    fc2_norm = 0.0 if fc2_grad is None else float(fc2_grad.norm())
    print(
        f"[d027-smoke] check3 heldout_grad={held_grad:.3e} "
        f"other_min={min(other):.3e} fc2_grad={fc2_norm:.3e} "
        f"penalty_grad_at_zero={penalty_grad_at_zero}",
        flush=True,
    )
    if held_grad != 0.0:
        raise SystemExit("REFUSE: smoke check3 held-out law gradient is not zero")
    if min(other) <= 0.0:
        raise SystemExit("REFUSE: smoke check3 a trained species law received no gradient")
    if fc2_norm <= 0.0:
        raise SystemExit("REFUSE: smoke check3 fc2 received no reconstruction gradient")
    if penalty_grad_at_zero != 0.0:
        raise SystemExit("REFUSE: smoke check3 penalty gradient at zero fc2 is not zero")

    install_reference(module.model, weight, bias)
    module.zero_grad(set_to_none=True)
    if arm == "l1":
        pen = last_layer_l1(module.model)
    else:
        pen = _activity_on_batch(module, batch)
    pen.backward()
    alone = module.model.size_residual.fc2.weight.grad
    alone_norm = 0.0 if alone is None else float(alone.norm())
    print(f"[d027-smoke] check4 fc2_grad={alone_norm:.6g}", flush=True)
    if alone_norm <= 0.0:
        raise SystemExit("REFUSE: smoke check4 penalty did not reach fc2")
    zero_last_layer(module.model)
    print(f"[d027-smoke] ok arm={arm}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--level", type=int, choices=LEVELS, default=1)
    p.add_argument("--beta", type=float, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--project", default="latent-ode-h2")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--accelerator", default="cpu")
    p.add_argument("--wave", type=int, choices=(1, 2), default=1)
    args = p.parse_args()
    install_exc_hook()
    if args.seed < 0 or args.seed > 2:
        raise SystemExit("REFUSE: D-027 seeds are 0, 1, 2")
    if not math.isfinite(args.beta) or args.beta <= 0.0:
        raise SystemExit("REFUSE: beta must be a positive finite number")
    if not args.smoke:
        expected = frozen_beta(args.arm, args.level)
        if not math.isclose(args.beta, expected, rel_tol=1e-6, abs_tol=0.0):
            raise SystemExit(
                f"REFUSE: --beta {args.beta} != receipt {expected} for {args.arm} x{args.level}"
            )

    git = assert_clean_or_allowed(REPO, allow_dirty=False)
    L.seed_everything(args.seed, workers=True)
    frames, dm, transformer = build_cheal(args.batch_size, args.seed, smoke=args.smoke)
    module = build_module(transformer)
    module.residual_penalty_mode = args.arm
    module.residual_penalty_beta = float(args.beta)
    if args.smoke:
        batch = next(iter(dm.train_dataloader()))
        print(
            f"[d027] smoke arm={args.arm} seed={args.seed} "
            f"tracks={frames['train']['track_id'].nunique()} "
            f"git={git['git_hash'][:12]} dirty={git['git_dirty']}",
            flush=True,
        )
        _run_smoke(module, batch, args.arm, float(args.beta))
        return

    if args.wave != 2:
        raise SystemExit("REFUSE: D-027 wave 1 checkpoints are read-only. Pass --wave 2.")
    tag = f"{args.arm}_b{args.level}"
    out_dir = _refuse_output(
        REPO / "checkpoints" / ROOT_NAME / "wave2" / f"loso_{HOLDOUT}" / tag / f"seed{args.seed}"
    )
    present = [name for name in _RECORD_NAMES if (out_dir / name).exists()]
    if present:
        raise SystemExit(f"REFUSE: {out_dir} already has a record ({', '.join(present)})")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "penalty.json").write_text(json.dumps({
        "design": "D-027",
        "arm": args.arm,
        "level": args.level,
        "beta": args.beta,
        "holdout": HOLDOUT,
        "init": "base-wave",
        "wave": args.wave,
        "nfe_measure": "mean",
        "git_hash": git["git_hash"],
    }, indent=2) + "\n")
    name = f"h2resreg_wave2_{HOLDOUT}_{args.arm}_b{args.level}_seed{args.seed}"
    print(
        f"[d027] holdout={HOLDOUT} arm={args.arm} level={args.level} "
        f"beta={args.beta:.8g} seed={args.seed} "
        f"train_tracks={frames['train']['track_id'].nunique()} "
        f"val_tracks={frames['val']['track_id'].nunique()} "
        f"git={git['git_hash'][:12]} dirty={git['git_dirty']}",
        flush=True,
    )
    if not args.wandb:
        raise SystemExit(
            "REFUSE: D-027 logs to Weights and Biases only. "
            "Lightning's default CSV logger is not used."
        )
    logger = WandbLogger(project=args.project, name=name)
    try:
        logger.experiment.config.update({
            "git_hash": git["git_hash"],
            "git_dirty": git["git_dirty"],
            "seed": args.seed,
            "holdout": HOLDOUT,
            "arm": args.arm,
            "beta": args.beta,
            "beta_level": args.level,
            "design": "D-027",
            "ckpt_monitor": "val_full_horizon_mse",
            "init": "base-wave",
            "wave": args.wave,
            "nfe_measure": "mean",
        }, allow_val_change=True)
    except Exception as exc:
        print(f"[d027] wandb config skipped: {exc}")
    install_exc_hook()
    monitor = "val_full_horizon_mse"
    art_cb = ModelCheckpoint(
        dirpath=str(out_dir), filename="geo", monitor="val_geo_loss", mode="min", save_top_k=1,
    )
    best_cb = EpochGatedModelCheckpoint(
        min_epoch=0, dirpath=str(out_dir), filename="best",
        monitor=monitor, mode="min", save_top_k=1,
    )
    nfe_cb = NFEBudgetCallback(
        limit=150, sustain_epochs=3, out_dir=out_dir, measure="mean",
    )
    trainer = Trainer(
        max_epochs=args.epochs,
        logger=logger,
        callbacks=[
            FixedHorizonValCallback(every_n_epochs=1),
            EpochMarkerCallback(out_dir),
            nfe_cb,
            EMAWeightAveraging(decay=0.999),
            art_cb,
            best_cb,
            BestEpochGateCallback(best_cb, min_epoch=20),
        ],
        enable_progress_bar=True,
        accelerator=args.accelerator,
        devices=1,
        gradient_clip_val=1.0,
        log_every_n_steps=1,
    )
    trainer.fit(module, datamodule=dm)
    metrics = trainer.callback_metrics
    print(f"[d027] done {name} val={metrics.get(monitor)}")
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
            print(f"[d027] {key}={metrics[key]}")
    best_ckpt = out_dir / "best.ckpt"
    nfe_paused = nfe_cb.paused or (out_dir / "NFE_PAUSE").is_file()
    if best_ckpt.is_file() and not nfe_paused:
        write_complete(
            out_dir,
            extra=(
                f"holdout={HOLDOUT} arm={args.arm} level={args.level} "
                f"beta={args.beta} seed={args.seed} monitor={monitor} "
                f"git={git['git_hash']} dirty={git['git_dirty']}\n"
            ),
        )
        print(f"[d027] wrote COMPLETE {out_dir / 'COMPLETE'}")
    else:
        print(f"[d027] no COMPLETE (best={best_ckpt.is_file()} nfe_paused={nfe_paused})")


if __name__ == "__main__":
    main()
