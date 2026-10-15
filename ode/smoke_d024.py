"""CPU preflight for D-024. One validation step, no GPU, no checkpoint.

Fails if the Gompertz branch is reachable before train-only sigma stats
are bound, and fails if a validation step does not finish after binding.
The integration uses Euler so this stays a CPU check; training stays dopri5.
"""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from ode._pyc_bootstrap import bootstrap

bootstrap()

import torch
from lightning import Trainer
from torch.utils.data import DataLoader, Dataset

from ode.train_d024 import bind_train_sigma_stats
from ode.train_h1_seed import H1_HP
from ode.train_multi import MultiTrackLightning


class _FittedStats:
    _fitted = True
    _mean_sigma_w = 120.0
    _std_sigma_w = 25.0
    _mean_sigma_h = 110.0
    _std_sigma_h = 22.0


class _OneBatch(Dataset):
    def __init__(self, batch: dict) -> None:
        self.batch = batch

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> dict:
        return self.batch


def _batch() -> dict:
    steps = 6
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


def _trainer() -> Trainer:
    return Trainer(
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


def _module() -> MultiTrackLightning:
    hp = dict(H1_HP)
    hp["gompertz_readout"] = True
    module = MultiTrackLightning(**hp)
    module.model.solver = "euler"
    return module


def _guard_text(exc: BaseException) -> str:
    parts = [str(exc)]
    seen = {id(exc)}
    current = exc
    while True:
        nxt = current.__cause__ or current.__context__
        if nxt is None or id(nxt) in seen:
            break
        seen.add(id(nxt))
        parts.append(str(nxt))
        current = nxt
    return " ".join(parts)


def main() -> None:
    torch.set_num_threads(2)
    torch.manual_seed(0)
    batch = _batch()
    bare = _module()
    try:
        _trainer().validate(bare, dataloaders=_loader(batch), verbose=False)
    except Exception as exc:
        if "set_sigma_stats" not in _guard_text(exc):
            raise
        print("[d024-smoke] tripwire fired before sigma stats were bound")
    else:
        raise SystemExit("REFUSE: sigma-stats tripwire did not fire")

    module = _module()
    bind_train_sigma_stats(module, _FittedStats())
    metrics = _trainer().validate(module, dataloaders=_loader(batch), verbose=False)
    if not metrics:
        raise SystemExit("REFUSE: validation_step returned no metrics")
    loss = metrics[0].get("val_loss")
    if loss is None or not torch.isfinite(torch.tensor(float(loss))):
        raise SystemExit(f"REFUSE: validation loss is not finite: {loss}")
    print(f"[d024-smoke] validation_step ok val_loss={float(loss):.6f}")


if __name__ == "__main__":
    main()
