"""Decoder-side Gompertz readout for D-024.

The locked ODE right-hand side is not this module. Parameters are read
from normalized z0. The curve is in raw px/4 on hours since germination,
then z-scored with the train-only sigma statistics. The size residual
starts at zero, so the size channels begin as that pure Gompertz.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def gompertz_curve(
    t_hours: torch.Tensor,
    K: torch.Tensor,
    r: torch.Tensor,
    lam_zw: torch.Tensor,
) -> torch.Tensor:
    """Gompertz in raw px/4. ``lam_zw`` is the Zwietering lag (hours).

    Matches ``eval/fit_growth_curves_d024.py``: ``λ_inf = λ_zw + 1/r`` and
    ``K exp(−exp(−r (t − λ_inf)))``. ``t_hours`` is (B, T) or (T,).
    ``K``, ``r``, ``lam_zw`` are (B,). Returns (B, T).
    """
    if t_hours.dim() == 1:
        t_hours = t_hours.unsqueeze(0).expand(K.shape[0], -1)
    r_safe = r.clamp(min=1e-8)
    lam_inf = lam_zw + 1.0 / r_safe
    z = (-r_safe.unsqueeze(-1) * (t_hours - lam_inf.unsqueeze(-1))).clamp(-60.0, 60.0)
    return K.unsqueeze(-1) * torch.exp(-torch.exp(z))


class GompertzHead(nn.Module):
    """Six outputs from z0: r, K, λ per size channel.

    r = softplus, 1/hour (report 24r per day). K = softplus, px/4, no
    ceiling. λ is unbounded Zwietering hours.
    """

    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(latent_dim, 6)

    def forward(self, z0: torch.Tensor) -> torch.Tensor:
        raw = self.linear(z0)
        r_w = F.softplus(raw[:, 0])
        k_w = F.softplus(raw[:, 1])
        lam_w = raw[:, 2]
        r_h = F.softplus(raw[:, 3])
        k_h = F.softplus(raw[:, 4])
        lam_h = raw[:, 5]
        return torch.stack([r_w, k_w, lam_w, r_h, k_h, lam_h], dim=-1)


class SizeResidualMLP(nn.Module):
    """Residual on the two size channels. Last layer is zero at init."""

    def __init__(self, latent_dim: int, hidden: int = 64) -> None:
        super().__init__()
        self.fc1 = nn.Linear(latent_dim + 1, hidden)
        self.fc2 = nn.Linear(hidden, 2)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, ht: torch.Tensor, t_norm: torch.Tensor) -> torch.Tensor:
        steps, batch, _ = ht.shape
        t = t_norm.reshape(steps, 1, 1).expand(steps, batch, 1).to(dtype=ht.dtype)
        return self.fc2(F.silu(self.fc1(torch.cat([ht, t], dim=-1))))
