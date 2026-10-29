"""D-027 residual penalties and the one-time magnitude match.

Arm A is the L1 norm of the residual last layer. Arm B is the squared
residual output summed along each scored trajectory. Both are zero when
``fc2`` is the zero initialization, so the match uses a reference
``Linear(64, 2)`` drawn under ``manual_seed(0)`` and never installed
for training.

``hybrid_loss`` is not in this module.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ode.training_loop import LOG_SIZE_EPS, hybrid_loss

REPO = Path(__file__).resolve().parent.parent
BETA_PATH = REPO / "research" / "log" / "d027_beta.json"
PROBE_PATH = REPO / "checkpoints" / "h2resreg" / "beta_probe.json"
HORIZON_FRAC = 0.3
N_CONTEXT = 3


def last_layer_l1(model) -> torch.Tensor:
    """L1 of ``SizeResidualMLP.fc2`` weight and bias."""
    layer = model.size_residual.fc2
    return layer.weight.abs().sum() + layer.bias.abs().sum()


def activity_l2(
    model,
    ht: torch.Tensor,
    t_norm: torch.Tensor,
    pad_mask: torch.Tensor,
    horizon_t: int,
) -> torch.Tensor:
    """Mean over tracks of the sum of squared residual outputs on scored frames.

    ``ht`` is ``(T, B, D)``. The sum is restricted to the loss horizon and
    to frames ``pad_mask`` marks as real.
    """
    residual = model.size_residual(ht, t_norm)
    residual = residual.permute(1, 0, 2)[:, :horizon_t, :]
    if pad_mask.shape[0] != residual.shape[0] or pad_mask.shape[1] != residual.shape[1]:
        raise RuntimeError(
            f"pad_mask {tuple(pad_mask.shape)} != residual {(residual.shape[0], residual.shape[1])}"
        )
    per_frame = residual.pow(2).sum(dim=-1)
    return (per_frame * pad_mask.to(dtype=per_frame.dtype)).sum(dim=-1).mean()


def reference_last_layer() -> tuple[torch.Tensor, torch.Tensor]:
    """Default ``Linear(64, 2)`` under ``manual_seed(0)``. RNG is restored."""
    state = torch.random.get_rng_state()
    torch.manual_seed(0)
    layer = nn.Linear(64, 2)
    weight = layer.weight.detach().cpu().clone()
    bias = layer.bias.detach().cpu().clone()
    torch.random.set_rng_state(state)
    return weight, bias


def install_reference(model, weight: torch.Tensor, bias: torch.Tensor) -> None:
    layer = model.size_residual.fc2
    with torch.no_grad():
        layer.weight.copy_(weight.to(device=layer.weight.device, dtype=layer.weight.dtype))
        layer.bias.copy_(bias.to(device=layer.bias.device, dtype=layer.bias.dtype))


def zero_last_layer(model) -> None:
    layer = model.size_residual.fc2
    with torch.no_grad():
        layer.weight.zero_()
        layer.bias.zero_()


def horizon_length(t_full: int) -> int:
    """Epoch-0 curriculum slice. Matches ``_step`` at epoch 0."""
    return max(N_CONTEXT + 1, int(t_full * HORIZON_FRAC))


def _epoch0_size_loss(batch, mean_w, std_w, mean_h, std_h) -> tuple[torch.Tensor, int]:
    """``geo_size_loss`` of the zero-law Gompertz on this batch. No ODE."""
    from ode.gompertz_head import gompertz_curve

    states = batch["states_5d"]
    hours_full = batch["t_absolute"]
    color = batch["color_mask"]
    lengths = batch["track_lengths"]
    horizon_t = horizon_length(states.shape[1])
    states = states[:, :horizon_t, :]
    hours = hours_full[:, :horizon_t]
    color = color[:, :horizon_t]
    idx = torch.arange(horizon_t)
    pad = (idx.unsqueeze(0) < lengths.unsqueeze(1))[:, :horizon_t]
    batch_size = states.shape[0]
    r = F.softplus(torch.zeros(batch_size))
    k = F.softplus(torch.zeros(batch_size))
    lam = torch.zeros(batch_size)
    raw_w = gompertz_curve(hours, k, r, lam)
    raw_h = gompertz_curve(hours, k, r, lam)
    raw = torch.stack([raw_w, raw_h], dim=-1)
    mean = torch.tensor([mean_w, mean_h], dtype=raw.dtype)
    std = torch.tensor([std_w, std_h], dtype=raw.dtype).clamp(min=1e-8)
    z = (raw - mean.view(1, 1, 2)) / std.view(1, 1, 2)
    pred = torch.zeros(states.shape[0], horizon_t, states.shape[-1], dtype=states.dtype)
    pred[:, :, 2:4] = z
    _total, _geo, _phys, diag = hybrid_loss(
        pred, states, color,
        size_loss="log",
        log_eps=LOG_SIZE_EPS,
        linear_size_weight=0.0,
        xy_loss_weight=0.0,
        size_loss_weight=1.0,
        phys_loss_weight=0.2,
        pad_mask=pad,
    )
    return diag["geo_size_loss"], batch_size


def _weighted_mean(pairs: list[tuple[float, int]]) -> float:
    num = sum(value * count for value, count in pairs)
    den = sum(count for _, count in pairs)
    if den <= 0:
        raise RuntimeError("magnitude match saw no tracks")
    return num / den


def match_beta() -> dict:
    """One CHEAL training pass. Writes the gitignored probe JSON and returns it."""
    from ode.train_d027 import build_cheal, build_module

    torch.manual_seed(0)
    frames, dm, transformer = build_cheal(batch_size=32, seed=0)
    del frames
    mean_w = float(transformer._mean_sigma_w)
    std_w = float(transformer._std_sigma_w)
    mean_h = float(transformer._mean_sigma_h)
    std_h = float(transformer._std_sigma_h)
    size_rows: list[tuple[float, int]] = []
    for batch in dm.train_dataloader():
        loss, count = _epoch0_size_loss(batch, mean_w, std_w, mean_h, std_h)
        size_rows.append((float(loss.detach()), count))
    l0 = _weighted_mean(size_rows)

    weight, bias = reference_last_layer()
    p_a = float(weight.abs().sum() + bias.abs().sum())
    if p_a <= 0.0:
        raise RuntimeError("reference last-layer L1 is zero")
    beta_a = l0 / p_a

    import lightning as L

    L.seed_everything(0, workers=True)
    module = build_module(transformer)
    if float(last_layer_l1(module.model).detach()) != 0.0:
        raise RuntimeError("training fc2 is not the zero initialization")
    install_reference(module.model, weight, bias)
    module.residual_penalty_mode = "activity"
    module.residual_penalty_beta = 0.0
    module.eval()
    activity_rows: list[tuple[float, int]] = []
    with torch.no_grad():
        for i, batch in enumerate(dm.train_dataloader()):
            _loss, logs, count = module._step(batch, "train")
            activity_rows.append((float(logs["train_residual_penalty"]), count))
            if i % 10 == 0:
                print(
                    f"[d027-beta] activity batch={i} "
                    f"penalty={activity_rows[-1][0]:.6g}",
                    flush=True,
                )
    zero_last_layer(module.model)
    p_b = _weighted_mean(activity_rows)
    if not math.isfinite(p_b) or p_b <= 0.0:
        raise RuntimeError(f"reference activity penalty is {p_b}")
    beta_b = l0 / p_b
    payload = {
        "design": "D-027",
        "holdout": "CHEAL",
        "horizon_frac": HORIZON_FRAC,
        "L0": l0,
        "reference_seed": 0,
        "l1": {"P": p_a, "beta": beta_a},
        "activity": {"P": p_b, "beta": beta_b},
        "n_train_batches": len(size_rows),
    }
    PROBE_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROBE_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"[d027-beta] L0={l0:.8g} P_A={p_a:.8g} beta_A={beta_a:.8g} "
        f"P_B={p_b:.8g} beta_B={beta_b:.8g} wrote {PROBE_PATH}",
        flush=True,
    )
    return payload


def frozen_beta(arm: str, level: int) -> float:
    """1× or 10× value from the committed match. Missing file is a refuse."""
    if arm not in ("l1", "activity"):
        raise SystemExit(f"REFUSE: unknown arm {arm}")
    if level not in (1, 10):
        raise SystemExit(f"REFUSE: beta level {level} is not 1 or 10")
    if not BETA_PATH.is_file():
        raise SystemExit(f"REFUSE: missing {BETA_PATH}")
    payload = json.loads(BETA_PATH.read_text())
    base = float(payload[arm]["beta"])
    if not math.isfinite(base) or base <= 0.0:
        raise SystemExit(f"REFUSE: frozen beta for {arm} is {base}")
    return base * level


def main() -> None:
    match_beta()


if __name__ == "__main__":
    main()
