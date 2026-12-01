"""D-028 CHEAL augmentation battery.

Three arms, three seeds. Writes ``checkpoints/h2aug/`` only.
There is no follow-up wave. ``hybrid_loss`` is not edited here.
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
from ode.law_supervision import HOLDOUT, frozen_lambda, match_lambda, offline_theta
from ode.repro import assert_clean_or_allowed, write_complete
from ode.residual_penalty import install_reference, reference_last_layer, zero_last_layer
from ode.train_h1_seed import H1_HP
from ode.train_h2 import KEEP_COLUMNS, REPO, SPECIES_INDEX, _freeze_row, load_frames
from ode.train_multi import EpochGatedModelCheckpoint, MultiTrackLightning

ARMS = ("param", "gate", "stage")
ROOT_NAME = "h2aug"
SWITCH_EPOCH = 100
_FORBIDDEN_PARTS = ("h2", "h2_lawinit", "h2resreg")
_RECORD_NAMES = (
    "best.ckpt",
    "geo.ckpt",
    "COMPLETE",
    "NFE_PAUSE",
    "arm.json",
    "nfe_history.jsonl",
    "epoch_markers.log",
    "gate_last.json",
)


def install_exc_hook() -> None:
    """Write the traceback to $TMPDIR before anything else can swallow it."""
    previous = sys.excepthook

    def _hook(exc_type, exc, tb) -> None:
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        job = os.environ.get("SLURM_JOB_ID", "local")
        dest = Path(os.environ.get("TMPDIR", "/tmp")) / f"d028_exc_{job}_{os.getpid()}.log"
        try:
            dest.write_text(text)
            dest.chmod(0o644)
        except OSError:
            pass
        streams = []
        for stream in (sys.__stderr__, sys.stderr):
            if stream is not None and all(stream is not seen for seen in streams):
                streams.append(stream)
        for stream in streams:
            try:
                stream.write(text)
                stream.flush()
            except Exception:
                pass
        if (
            previous is not None
            and previous is not _hook
            and previous is not sys.excepthook
            and previous is not sys.__excepthook__
        ):
            previous(exc_type, exc, tb)

    sys.excepthook = _hook


class EpochMarkerCallback(Callback):
    """One flushed line per validation epoch, in the Slurm log and on disk."""

    def __init__(self, out_dir: Path) -> None:
        self.path = Path(out_dir) / "epoch_markers.log"

    def on_validation_epoch_end(self, trainer, pl_module) -> None:
        epoch = int(trainer.current_epoch)
        line = f"[d028-epoch] epoch={epoch} validation_end\n"
        print(line, end="", flush=True)
        with self.path.open("a") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())


class TwoStageSchedule(Callback):
    """Law first, residual second. The switch is the start of epoch 100."""

    def __init__(self, switch_epoch: int = SWITCH_EPOCH) -> None:
        self.switch_epoch = int(switch_epoch)
        self._residual_init: dict[str, torch.Tensor] = {}
        self._law_snapshot: torch.Tensor | None = None

    def on_fit_start(self, trainer, pl_module) -> None:
        self._capture_residual(pl_module)

    def _capture_residual(self, pl_module) -> None:
        if self._residual_init:
            return
        self._residual_init = {
            name: param.detach().cpu().clone()
            for name, param in pl_module.model.size_residual.named_parameters()
        }

    def on_train_epoch_start(self, trainer, pl_module) -> None:
        self._capture_residual(pl_module)
        epoch = int(trainer.current_epoch)
        residual = pl_module.model.size_residual
        law = pl_module.model.species_law.weight
        if epoch < self.switch_epoch:
            for name, param in residual.named_parameters():
                param.requires_grad_(False)
                with torch.no_grad():
                    param.copy_(self._residual_init[name].to(device=param.device, dtype=param.dtype))
            law.requires_grad_(True)
            return
        if self._law_snapshot is None:
            self._law_snapshot = law.detach().cpu().clone()
            print(
                f"\n[Epoch {epoch}] D-028 stage 2 — species_law frozen, residual training.\n",
                flush=True,
            )
        law.requires_grad_(False)
        with torch.no_grad():
            law.copy_(self._law_snapshot.to(device=law.device, dtype=law.dtype))
        for param in residual.parameters():
            param.requires_grad_(True)


def _refuse_output(path: Path) -> Path:
    resolved = path.resolve()
    parts = set(resolved.parts)
    if ROOT_NAME not in parts:
        raise SystemExit(f"REFUSE: D-028 output must be under {ROOT_NAME}/ ({resolved})")
    for name in _FORBIDDEN_PARTS:
        if name in parts:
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
        frames = {"train": train_df, "val": train_df}
    else:
        frames = load_frames(HOLDOUT)
        train_df = frames["train"]
    transformer = GaussianStateTransformer(sigma_mode="z_score").fit(train_df)
    dummy = REPO / "data" / "h2_extract" / f"{HOLDOUT}.parquet"
    val_df = frames["val"]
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
        audit_z_coverage(dm, label=f"d028 CHEAL s{seed}", n_tracks=min(10, len(train_ds)))
    return frames, dm, transformer


def build_module(transformer, arm: str, lam: float | None) -> MultiTrackLightning:
    hp = dict(H1_HP)
    hp["species_gompertz"] = True
    hp["n_species"] = len(SPECIES_INDEX)
    hp["use_track_embed"] = False
    hp["residual_gate"] = arm == "gate"
    module = MultiTrackLightning(**hp)
    module.model.set_sigma_stats(
        transformer._mean_sigma_w, transformer._std_sigma_w,
        transformer._mean_sigma_h, transformer._std_sigma_h,
    )
    held = SPECIES_INDEX[HOLDOUT]
    if arm == "stage":
        with torch.no_grad():
            module.model.species_law.weight.copy_(offline_theta())
    _freeze_row(held, module.model.species_law.weight)
    _freeze_row(held, module.model.species_embedding.table.weight)
    module.residual_penalty_mode = None
    module.residual_penalty_beta = 0.0
    module.law_supervision_lambda = float(lam) if arm == "param" else None
    module.law_supervision_held = held
    if arm == "param":
        module.register_buffer("law_supervision_theta", offline_theta())
    return module


def _grad_norm(param) -> float:
    grad = param.grad
    if grad is None:
        return 0.0
    return float(grad.detach().norm())


def _row_grad_norm(weight: torch.Tensor, index: int) -> float:
    grad = weight.grad
    if grad is None:
        return 0.0
    return float(grad[index].detach().norm())


def _run_smoke(module, batch, arm: str, lam: float | None) -> None:
    """The checks in research/log/d028design.md. No checkpoint and no fit."""
    module.model.solver = "euler"
    module.train()
    held = SPECIES_INDEX[HOLDOUT]
    if arm == "param":
        _loss, logs, _count = module._step(batch, "train")
        distance = float(logs["train_law_supervision"])
        term = float(logs["train_law_supervision_term"])
        expected = match_lambda()
        print(
            f"[d028-smoke] param distance={distance:.8g} term={term:.8g} "
            f"L0={expected['L0']:.8g}",
            flush=True,
        )
        if not math.isclose(term, expected["L0"], rel_tol=1e-5, abs_tol=1e-6):
            raise SystemExit(f"REFUSE: smoke supervision term {term} != L0 {expected['L0']}")
        if not math.isclose(distance, expected["P"], rel_tol=1e-5, abs_tol=1e-4):
            raise SystemExit(f"REFUSE: smoke distance {distance} != P {expected['P']}")
        module.zero_grad(set_to_none=True)
        _loss.backward()
        law = module.model.species_law.weight
        held_norm = _row_grad_norm(law, held)
        others = [
            _row_grad_norm(law, index)
            for index in range(law.shape[0]) if index != held
        ]
        print(
            f"[d028-smoke] param held_grad={held_norm:.6g} other_min={min(others):.6g}",
            flush=True,
        )
        if held_norm != 0.0 or min(others) <= 0.0:
            raise SystemExit("REFUSE: smoke param gradient check failed")
    elif arm == "gate":
        gate = module.model.residual_gate
        if float(gate.detach().abs().sum()) != 0.0:
            raise SystemExit("REFUSE: smoke gate is not zero at init")
        zero_last_layer(module.model)
        states = batch["states_5d"]
        t_abs = batch["t_absolute"]
        lengths = batch["track_lengths"]
        t_vec = t_abs[int(lengths.argmax().item())]
        module.model.residual_gate = None
        ungated, _aux = module.model(
            states, t_vec, return_aux=True,
            t_hours=t_abs, species_index=batch["species_index"],
        )
        module.model.residual_gate = gate
        if not any(param is gate for param in module.model.parameters()):
            raise SystemExit("REFUSE: smoke gate dropped the parameter")
        gated, _aux = module.model(
            states, t_vec, return_aux=True,
            t_hours=t_abs, species_index=batch["species_index"],
        )
        size_gap = float((gated[:, :, 2:4] - ungated[:, :, 2:4]).abs().max())
        print(f"[d028-smoke] gate init size_gap={size_gap:.6g}", flush=True)
        if size_gap != 0.0:
            raise SystemExit("REFUSE: smoke gate init does not match the ungated curve")
        weight, bias = reference_last_layer()
        install_reference(module.model, weight, bias)
        module.zero_grad(set_to_none=True)
        loss, _logs, _count = module._step(batch, "train")
        loss.backward()
        gate_norm = _grad_norm(gate)
        held_norm = _row_grad_norm(module.model.species_law.weight, held)
        print(
            f"[d028-smoke] gate grad={gate_norm:.6g} held_grad={held_norm:.6g}",
            flush=True,
        )
        if gate_norm <= 0.0 or held_norm != 0.0:
            raise SystemExit("REFUSE: smoke gate gradient check failed")
        zero_last_layer(module.model)
        with torch.no_grad():
            gate.zero_()
    elif arm == "stage":
        law = module.model.species_law.weight
        if float(law[held].abs().sum()) != 0.0:
            raise SystemExit("REFUSE: smoke stage left the CHEAL row nonzero")
        with torch.no_grad():
            params = module.model.species_law_params(torch.arange(law.shape[0]))
            galap_k = float(params[SPECIES_INDEX["GALAP"], 1])
        print(f"[d028-smoke] stage galap_K={galap_k:.6g}", flush=True)
        if galap_k < 10.0:
            raise SystemExit(f"REFUSE: smoke stage GALAP width K is {galap_k}")
        schedule = TwoStageSchedule()
        trainer = type("T", (), {"current_epoch": 0})()
        schedule.on_train_epoch_start(trainer, module)
        module.zero_grad(set_to_none=True)
        loss, _logs, _count = module._step(batch, "train")
        loss.backward()
        residual_norm = sum(
            _grad_norm(param) for param in module.model.size_residual.parameters()
        )
        others = [
            _row_grad_norm(law, index)
            for index in range(law.shape[0]) if index != held
        ]
        print(
            f"[d028-smoke] stage1 residual_grad={residual_norm:.6g} "
            f"law_min={min(others):.6g}",
            flush=True,
        )
        if residual_norm != 0.0 or min(others) <= 0.0:
            raise SystemExit("REFUSE: smoke stage 1 gradient check failed")
        trainer.current_epoch = SWITCH_EPOCH
        schedule.on_train_epoch_start(trainer, module)
        if law.requires_grad:
            raise SystemExit("REFUSE: smoke stage 2 left species_law trainable")
        if not all(param.requires_grad for param in module.model.size_residual.parameters()):
            raise SystemExit("REFUSE: smoke stage 2 left the residual frozen")
        module.zero_grad(set_to_none=True)
        loss, _logs, _count = module._step(batch, "train")
        loss.backward()
        residual_norm = sum(
            _grad_norm(param) for param in module.model.size_residual.parameters()
        )
        print(f"[d028-smoke] stage2 residual_grad={residual_norm:.6g}", flush=True)
        if residual_norm <= 0.0:
            raise SystemExit("REFUSE: smoke stage 2 residual gradient is zero")
    else:
        raise SystemExit(f"REFUSE: unknown arm {arm}")
    print(f"[d028-smoke] ok arm={arm}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--lambda", dest="lam", type=float, default=None)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--project", default="latent-ode-h2")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--accelerator", default="cpu")
    args = p.parse_args()
    install_exc_hook()
    if args.seed < 0 or args.seed > 2:
        raise SystemExit("REFUSE: D-028 seeds are 0, 1, 2")
    if args.arm == "param":
        expected = frozen_lambda()
        if args.lam is None or not math.isclose(args.lam, expected, rel_tol=1e-12, abs_tol=0.0):
            raise SystemExit(f"REFUSE: --lambda {args.lam} != receipt {expected}")
    elif args.lam is not None:
        raise SystemExit("REFUSE: --lambda is only for the param arm")

    git = assert_clean_or_allowed(REPO, allow_dirty=bool(args.smoke))
    L.seed_everything(args.seed, workers=True)
    frames, dm, transformer = build_cheal(args.batch_size, args.seed, smoke=args.smoke)
    module = build_module(transformer, args.arm, args.lam)
    if args.smoke:
        batch = next(iter(dm.train_dataloader()))
        print(
            f"[d028] smoke arm={args.arm} seed={args.seed} "
            f"tracks={frames['train']['track_id'].nunique()} "
            f"git={git['git_hash'][:12]} dirty={git['git_dirty']}",
            flush=True,
        )
        _run_smoke(module, batch, args.arm, args.lam)
        return

    out_dir = _refuse_output(
        REPO / "checkpoints" / ROOT_NAME / f"loso_{HOLDOUT}" / args.arm / f"seed{args.seed}"
    )
    present = [name for name in _RECORD_NAMES if (out_dir / name).exists()]
    if present:
        raise SystemExit(f"REFUSE: {out_dir} already has a record ({', '.join(present)})")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "arm.json").write_text(json.dumps({
        "design": "D-028",
        "arm": args.arm,
        "lambda": args.lam,
        "holdout": HOLDOUT,
        "init": "law-init" if args.arm == "stage" else "base-wave",
        "switch_epoch": SWITCH_EPOCH if args.arm == "stage" else None,
        "nfe_measure": "mean",
        "git_hash": git["git_hash"],
        "reporting_rule": (
            "No GO criterion and no follow-up wave. Cooperation is descriptive."
        ),
    }, indent=2) + "\n")
    name = f"h2aug_{HOLDOUT}_{args.arm}_seed{args.seed}"
    print(
        f"[d028] holdout={HOLDOUT} arm={args.arm} seed={args.seed} "
        f"lambda={args.lam} train_tracks={frames['train']['track_id'].nunique()} "
        f"val_tracks={frames['val']['track_id'].nunique()} "
        f"git={git['git_hash'][:12]} dirty={git['git_dirty']}",
        flush=True,
    )
    if not args.wandb:
        raise SystemExit(
            "REFUSE: D-028 logs to Weights and Biases only. "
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
            "lambda": args.lam,
            "design": "D-028",
            "ckpt_monitor": "val_full_horizon_mse",
            "init": "law-init" if args.arm == "stage" else "base-wave",
            "nfe_measure": "mean",
            "follow_up_wave": False,
        }, allow_val_change=True)
    except Exception as exc:
        print(f"[d028] wandb config skipped: {exc}")
    install_exc_hook()
    monitor = "val_full_horizon_mse"
    callbacks = [
        FixedHorizonValCallback(every_n_epochs=1),
        EpochMarkerCallback(out_dir),
        NFEBudgetCallback(limit=150, sustain_epochs=3, out_dir=out_dir, measure="mean"),
        EMAWeightAveraging(decay=0.999),
        ModelCheckpoint(
            dirpath=str(out_dir), filename="geo", monitor="val_geo_loss", mode="min", save_top_k=1,
        ),
    ]
    best_cb = EpochGatedModelCheckpoint(
        min_epoch=0, dirpath=str(out_dir), filename="best",
        monitor=monitor, mode="min", save_top_k=1,
    )
    callbacks.append(best_cb)
    callbacks.append(BestEpochGateCallback(best_cb, min_epoch=20))
    if args.arm == "stage":
        callbacks.insert(0, TwoStageSchedule())
    nfe_cb = next(cb for cb in callbacks if isinstance(cb, NFEBudgetCallback))
    trainer = Trainer(
        max_epochs=args.epochs,
        logger=logger,
        callbacks=callbacks,
        enable_progress_bar=True,
        accelerator=args.accelerator,
        devices=1,
        gradient_clip_val=1.0,
        log_every_n_steps=1,
    )
    trainer.fit(module, datamodule=dm)
    metrics = trainer.callback_metrics
    print(f"[d028] done {name} val={metrics.get(monitor)}")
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
        "train_residual_gate_w_epoch",
        "train_residual_gate_h_epoch",
    ):
        if key in metrics:
            print(f"[d028] {key}={metrics[key]}")
    gate = getattr(module.model, "residual_gate", None)
    if gate is not None:
        (out_dir / "gate_last.json").write_text(json.dumps({
            "width": float(gate[0].detach().cpu()),
            "height": float(gate[1].detach().cpu()),
        }, indent=2) + "\n")
    best_ckpt = out_dir / "best.ckpt"
    nfe_paused = nfe_cb.paused or (out_dir / "NFE_PAUSE").is_file()
    if best_ckpt.is_file() and not nfe_paused:
        write_complete(
            out_dir,
            extra=(
                f"holdout={HOLDOUT} arm={args.arm} seed={args.seed} "
                f"lambda={args.lam} monitor={monitor} "
                f"git={git['git_hash']} dirty={git['git_dirty']}\n"
            ),
        )
        print(f"[d028] wrote COMPLETE {out_dir / 'COMPLETE'}")
    else:
        print(f"[d028] no COMPLETE (best={best_ckpt.is_file()} nfe_paused={nfe_paused})")


if __name__ == "__main__":
    main()
