"""20-epoch adaptation of one held-out species row.

The protocol is research/log/h2_fewshot_design.md. The body stays
frozen. Only the held-out species-embedding row and species-law row
train. Both scores use the held-out species' existing test trays.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from lightning.pytorch import Trainer
from lightning.pytorch.loggers import WandbLogger

from ode.data.datamodule import PlantTrackDataModule
from ode.data.dataset import PlantTrackStateDataset
from ode.data.transforms import GaussianStateTransformer
from ode.repro import assert_clean_or_allowed
from ode.train_h2 import INCLUDED, LOSO, REPO, SPECIES_INDEX, load_frames
from ode.train_multi import MultiTrackLightning
from eval.evaluate_h2 import _loader, _score

ADAPT_TRAYS = {
    "ARTVU": (132801, 132803),
    "GALAP": (109801, 109802),
    "CHEAL": (103801, 103803),
    "STEME": (117801, 117802),
    "ALOMY": (101801, 101802),
}
EXPECTED_ADAPT = {"ARTVU": 10, "GALAP": 35, "CHEAL": 14, "STEME": 24, "ALOMY": 28}
EXPECTED_TEST = {"ARTVU": 35, "GALAP": 31, "CHEAL": 19, "STEME": 23, "ALOMY": 25}
FORBIDDEN = ("h1_final_best", "h1_stab_seed", "h1bctx", "h1_d024")


def _only_row(index: int, param: torch.nn.Parameter) -> None:
    def hook(grad: torch.Tensor) -> torch.Tensor:
        mask = torch.zeros_like(grad)
        mask[index] = 1
        return grad * mask

    param.register_hook(hook)


def _subset(held, tray_ids: tuple[int, ...] | None, split: str):
    part = held[held["split"] == split]
    if tray_ids is not None:
        part = part[part["tray_id"].isin(tray_ids)]
    return part.copy()


def main() -> None:
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--holdout", required=True, choices=LOSO)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--project", default="latent-ode-h2-fewshot")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--accelerator", default="cpu")
    args = p.parse_args()
    if args.seed < 0 or args.seed > 4:
        raise SystemExit("REFUSE: seeds are 0..4")
    if not args.smoke and not args.wandb:
        raise SystemExit("REFUSE: few-shot logs to Weights and Biases only. Pass --wandb.")
    if args.epochs != 20 and not args.smoke:
        raise SystemExit("REFUSE: the approved run is 20 epochs")

    git = assert_clean_or_allowed(REPO, allow_dirty=False)
    source = REPO / "checkpoints" / "h2" / f"loso_{args.holdout}" / f"seed{args.seed}" / "best.ckpt"
    out_dir = REPO / "checkpoints" / "h2_fewshot" / f"loso_{args.holdout}" / f"seed{args.seed}"
    rendered = str(out_dir)
    for token in FORBIDDEN:
        if token in rendered or token in str(source):
            raise SystemExit(f"REFUSE: path contains {token}")
    if "/checkpoints/h2_fewshot/" not in rendered:
        raise SystemExit("REFUSE: adapted weights must live under checkpoints/h2_fewshot/")
    if not source.is_file():
        raise SystemExit(f"REFUSE: missing base checkpoint {source}")

    frames = load_frames(args.holdout)
    adapt = _subset(frames["heldout"], ADAPT_TRAYS[args.holdout], "train")
    test = _subset(frames["heldout"], None, "test")
    n_adapt = int(adapt["track_id"].nunique())
    n_test = int(test["track_id"].nunique())
    print(
        f"[h2-fewshot] holdout={args.holdout} seed={args.seed} "
        f"adapt_tracks={n_adapt} test_tracks={n_test} "
        f"git={git['git_hash'][:12]} dirty={git['git_dirty']}",
        flush=True,
    )
    if n_adapt != EXPECTED_ADAPT[args.holdout] or n_test != EXPECTED_TEST[args.holdout]:
        raise SystemExit(
            f"REFUSE: tray counts adapt={n_adapt} test={n_test} "
            f"expected {EXPECTED_ADAPT[args.holdout]}/{EXPECTED_TEST[args.holdout]}"
        )
    if set(adapt["tray_id"].unique()) != set(ADAPT_TRAYS[args.holdout]):
        raise SystemExit("REFUSE: adaptation trays do not match the design file")

    transformer = GaussianStateTransformer(sigma_mode="z_score").fit(frames["train"])
    dummy = REPO / "data" / "h2_extract" / f"{args.holdout}.parquet"
    adapt_ds = PlantTrackStateDataset(
        dummy, transformer, dataframe=adapt, valid_track_only=True, min_observations=15,
    )
    dm = PlantTrackDataModule(
        parquet_path=dummy, batch_size=min(32, len(adapt_ds)), num_workers=0, sigma_mode="z_score",
    )
    dm._transformer = transformer
    dm._train_ds = adapt_ds
    dm._val_ds = adapt_ds
    dm.lock_setup()

    module = MultiTrackLightning.load_from_checkpoint(source, map_location="cpu")
    module.model.set_sigma_stats(
        transformer._mean_sigma_w, transformer._std_sigma_w,
        transformer._mean_sigma_h, transformer._std_sigma_h,
    )
    # A fresh Trainer epoch would otherwise sit at the curriculum start.
    module.horizon_start_frac = 1.0
    module.horizon_ramp_start = 0
    module.horizon_ramp_end = 0
    held = SPECIES_INDEX[args.holdout]
    law = module.model.species_law.weight
    emb = module.model.species_embedding.table.weight
    for param in module.parameters():
        param.requires_grad_(False)
    law.requires_grad_(True)
    emb.requires_grad_(True)
    _only_row(held, law)
    _only_row(held, emb)
    law_before = law.detach().clone()
    emb_before = emb.detach().clone()

    def _optimizers():
        return torch.optim.Adam([law, emb], lr=5e-4)

    module.configure_optimizers = _optimizers  # type: ignore[method-assign]

    test_loader = _loader(test, transformer)
    cold, cold_tracks, _ = _score(module, test_loader)
    print(
        f"[h2-fewshot] cold mse={cold['mse']:.4f} mae={cold['mae']:.4f} n={cold['n_tracks']}",
        flush=True,
    )
    if args.smoke:
        module.train()
        batch = next(iter(dm.train_dataloader()))
        loss, _, _ = module._step(batch, "train")
        loss.backward()
        other = float(law.grad.abs().sum() - law.grad[held].abs().sum())
        if law.grad is None or float(law.grad[held].abs().sum()) <= 0 or other > 1e-8:
            raise SystemExit("REFUSE: held-out row did not receive the only law gradient")
        if any(param.requires_grad for param in module.model.size_residual.parameters()):
            raise SystemExit("REFUSE: residual is trainable")
        print("[h2-fewshot] smoke ok", flush=True)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    logger = WandbLogger(project=args.project, name=f"h2_fewshot_{args.holdout}_seed{args.seed}")
    trainer = Trainer(
        max_epochs=args.epochs,
        logger=logger,
        enable_checkpointing=False,
        enable_progress_bar=True,
        accelerator=args.accelerator,
        devices=1,
        num_sanity_val_steps=0,
        limit_val_batches=0,
        gradient_clip_val=1.0,
        log_every_n_steps=1,
    )
    trainer.fit(module, datamodule=dm)
    with torch.no_grad():
        law_other = (law - law_before).clone()
        law_other[held] = 0
        emb_other = (emb - emb_before).clone()
        emb_other[held] = 0
    moved = float(law_other.abs().sum() + emb_other.abs().sum())
    if moved > 1e-6:
        raise SystemExit(f"REFUSE: a frozen species row moved by {moved:.3e}")
    adapted, adapted_tracks, _ = _score(module, test_loader)
    print(
        f"[h2-fewshot] adapted mse={adapted['mse']:.4f} mae={adapted['mae']:.4f}",
        flush=True,
    )
    ckpt_path = out_dir / "epoch20.ckpt"
    trainer.save_checkpoint(str(ckpt_path))
    payload = {
        "holdout": args.holdout,
        "seed": args.seed,
        "git": git["git_hash"],
        "source": str(source),
        "adapt_trays": list(ADAPT_TRAYS[args.holdout]),
        "adapt_tracks": n_adapt,
        "test_tracks": n_test,
        "epochs": args.epochs,
        "horizon": "full",
        "cold_start": cold,
        "cold_start_per_track": cold_tracks,
        "fewshot": adapted,
        "fewshot_per_track": adapted_tracks,
        "frozen_row_move": moved,
    }
    (out_dir / "score.json").write_text(json.dumps(payload) + "\n")
    print(f"[h2-fewshot] wrote {out_dir / 'score.json'}", flush=True)


if __name__ == "__main__":
    main()
