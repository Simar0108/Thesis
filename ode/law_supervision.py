"""D-028 direct supervision of the species-law embedding.

The target is the raw row ``_law_weight`` writes. The CHEAL row is
excluded. ``hybrid_loss`` is not in this module.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from eval.h2_counterfactual import _law_weight, load_offline_24h
from ode.train_h2 import REPO, SPECIES_INDEX

HOLDOUT = "CHEAL"
FITS = REPO / "checkpoints" / "h2" / "h2_gompertz_sensitivity.json"
BETA_PATH = REPO / "research" / "log" / "d027_beta.json"
LAMBDA_PATH = REPO / "research" / "log" / "d028_lambda.json"


def offline_theta(path: Path = FITS, holdout: str = HOLDOUT) -> torch.Tensor:
    """Full embedding table. The held-out row is zero."""
    weight = _law_weight(load_offline_24h(path)).detach().clone()
    weight[SPECIES_INDEX[holdout]].zero_()
    return weight


def squared_distance(weight: torch.Tensor, theta: torch.Tensor, held: int) -> torch.Tensor:
    """Sum of squares over every row except ``held``."""
    if weight.shape != theta.shape:
        raise RuntimeError(f"law {tuple(weight.shape)} != theta {tuple(theta.shape)}")
    rows = [index for index in range(weight.shape[0]) if index != int(held)]
    if not rows:
        raise RuntimeError("law supervision has no training rows")
    diff = weight[rows] - theta[rows].to(device=weight.device, dtype=weight.dtype)
    return diff.pow(2).sum()


def match_lambda(path: Path = FITS) -> dict:
    """λ* = L0 / ||θ_train||². L0 is the frozen D-027 reconstruction scale."""
    beta = json.loads(BETA_PATH.read_text())
    l0 = float(beta["L0"])
    theta = offline_theta(path)
    held = SPECIES_INDEX[HOLDOUT]
    distance = float(squared_distance(theta, torch.zeros_like(theta), held))
    if not math.isfinite(distance) or distance <= 0.0:
        raise SystemExit(f"REFUSE: supervision distance at init is {distance}")
    lam = l0 / distance
    return {
        "design": "D-028",
        "holdout": HOLDOUT,
        "L0": l0,
        "L0_source": "research/log/d027_beta.json",
        "P": distance,
        "lambda": lam,
        "fits": str(FITS.relative_to(REPO)),
        "method": "median_bin_24h",
    }


def frozen_lambda() -> float:
    payload = json.loads(LAMBDA_PATH.read_text())
    lam = float(payload["lambda"])
    if not math.isfinite(lam) or lam <= 0.0:
        raise SystemExit(f"REFUSE: frozen lambda is {lam}")
    return lam


def write_lambda(path: Path = LAMBDA_PATH) -> dict:
    payload = match_lambda()
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return payload
