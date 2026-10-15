"""CPU preflight for D-023 Phase B. One validation step, no GPU, no checkpoint.

K=9 locked stab hyperparameters. Euler stands in for dopri5 so the
login node can finish one step; training stays dopri5.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from ode._pyc_bootstrap import bootstrap

bootstrap()

import torch
from lightning import Trainer
from torch.utils.data import DataLoader, Dataset

from ode.train_h1_seed import H1_HP
from ode.train_multi import MultiTrackLightning


class _OneBatch(Dataset):
    def __init__(self, batch: dict) -> None:
        self.batch = batch

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> dict:
        return self.batch


def _batch() -> dict:
    steps = 12
    t = torch.linspace(100.0, 400.0, steps)
    return {
        "states_5d": torch.zeros(2, steps, 5),
        "t_absolute": t.unsqueeze(0).expand(2, -1).clone(),
        "color_mask": torch.zeros(2, steps, dtype=torch.bool),
        "track_lengths": torch.tensor([steps, steps]),
        "track_ids": torch.tensor([1, 2]),
    }


def _loader(batch: dict) -> DataLoader:
    return DataLoader(
        _OneBatch(batch),
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=lambda items: items[0],
    )


def main() -> None:
    print(f"[h1bctx-smoke] executable={sys.executable}", flush=True)
    torch.set_num_threads(2)
    torch.manual_seed(0)
    hp = dict(H1_HP)
    hp["n_context_frames"] = 9
    if hp["xy_loss_weight"] != 0.0 or hp["normalize_z0"] is not True:
        raise SystemExit("REFUSE: K=9 smoke config left the locked loss")
    module = MultiTrackLightning(**hp)
    encoder = module.model.context_encoder
    if int(encoder.n_context_frames) != 9:
        raise SystemExit(f"REFUSE: context length is {encoder.n_context_frames}, not 9")
    module.model.solver = "euler"
    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        max_epochs=1,
        limit_val_batches=1,
    )
    metrics = trainer.validate(module, dataloaders=_loader(_batch()), verbose=False)
    if not metrics:
        raise SystemExit("REFUSE: validation_step returned no metrics")
    loss = metrics[0].get("val_loss")
    if loss is None or not torch.isfinite(torch.tensor(float(loss))):
        raise SystemExit(f"REFUSE: validation loss is not finite: {loss}")
    print(f"[h1bctx-smoke] validation_step ok val_loss={float(loss):.6f} K=9")


if __name__ == "__main__":
    main()
