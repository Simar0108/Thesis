"""Swap offline 24 h pooled Gompertz parameters into a trained H2 checkpoint.

The decision comparison is validation size MSE on the nine training
species. Two substitutions are scored against the trained checkpoint:

- offline law, trained residual left in place
- offline law, residual last layer zeroed

The zero-residual number is the structural test. The trained residual
was fit on top of a K near 0.7 px/4, so leaving it on mixes that bypass
into the offline curve. A drop in the zero-residual MSE means the
parametric readout can represent the validation canopies better than
the trained checkpoint did.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

from ode._pyc_bootstrap import bootstrap

bootstrap()

import torch

from ode.data.transforms import GaussianStateTransformer
from ode.train_h2 import INCLUDED, LOSO, REPO, SPECIES_INDEX, load_frames
from ode.train_multi import MultiTrackLightning
from eval.evaluate_h2 import _loader, _score

FITS = Path("/tmp/h2_gompertz_sensitivity.json")
SIZE_CHANNELS = ("sigma_w", "sigma_h")


def _inv_softplus(value: float) -> float:
    y = float(value)
    if y > 20.0:
        return y
    return math.log(math.expm1(max(y, 1e-12)))


def load_offline_24h(path: Path) -> dict[str, dict[str, dict]]:
    payload = json.loads(path.read_text())
    out: dict[str, dict[str, dict]] = {}
    for rec in payload["fits"]:
        if rec.get("method") != "median_bin_24h" or not rec.get("ok"):
            continue
        out.setdefault(rec["species"], {})[rec["channel"]] = rec
    missing = [
        f"{sp}:{ch}"
        for sp in INCLUDED
        for ch in SIZE_CHANNELS
        if ch not in out.get(sp, {})
    ]
    if missing:
        raise SystemExit(f"REFUSE: offline 24h fits missing {missing}")
    return out


def _law_weight(fits: dict[str, dict[str, dict]]) -> torch.Tensor:
    """Rows are (r_w, K_w, λzw_w, r_h, K_h, λzw_h), matching species_law_params."""
    weight = torch.zeros(len(INCLUDED), 6)
    for name, index in SPECIES_INDEX.items():
        for offset, channel in ((0, "sigma_w"), (3, "sigma_h")):
            rec = fits[name][channel]
            r_hour = float(rec["r_per_day"]) / 24.0
            r_hour = max(r_hour, 1e-8)
            lam_inf = float(rec["lambda_h"])
            lam_zw = lam_inf - 1.0 / r_hour
            weight[index, offset] = _inv_softplus(r_hour)
            weight[index, offset + 1] = _inv_softplus(float(rec["K"]))
            weight[index, offset + 2] = lam_zw
    return weight


def _prepare(module, transformer) -> None:
    module.model.set_sigma_stats(
        transformer._mean_sigma_w, transformer._std_sigma_w,
        transformer._mean_sigma_h, transformer._std_sigma_h,
    )
    module.horizon_start_frac = 1.0
    module.horizon_ramp_start = 0
    module.horizon_ramp_end = 0
    module.eval()


def _val_loss(module, loader) -> float:
    """Full-horizon hybrid loss, mean over validation batches."""
    device = next(module.parameters()).device
    total = 0.0
    seen = 0
    with torch.no_grad():
        for batch in loader:
            moved = {
                "states_5d": batch["states_5d"].to(device),
                "t_absolute": batch["t_absolute"].to(device),
                "color_mask": batch["color_mask"].to(device),
                "track_lengths": batch["track_lengths"].to(device),
                "track_ids": batch["track_ids"].to(device),
                "species_index": batch["species_index"].to(device),
            }
            loss, _, batch_size = module._step(moved, "val")
            total += float(loss.detach()) * int(batch_size)
            seen += int(batch_size)
    return total / max(seen, 1)


def _zero_residual(module) -> None:
    layer = module.model.size_residual.fc2
    layer.weight.data.zero_()
    layer.bias.data.zero_()


def score_holdout(holdout: str, fits, device: torch.device) -> dict:
    frames = load_frames(holdout)
    transformer = GaussianStateTransformer(sigma_mode="z_score").fit(frames["train"])
    loader = _loader(frames["val"], transformer)
    weight = _law_weight(fits)
    root = REPO / "checkpoints" / "h2" / f"loso_{holdout}"
    seeds = []
    for seed in range(5):
        ckpt = root / f"seed{seed}" / "best.ckpt"
        module = MultiTrackLightning.load_from_checkpoint(ckpt, map_location=device)
        _prepare(module, transformer)
        base_size, _, _ = _score(module, loader)
        base_loss = _val_loss(module, loader)

        module.model.species_law.weight.data.copy_(weight.to(device))
        offline_size, _, _ = _score(module, loader)
        offline_loss = _val_loss(module, loader)

        _zero_residual(module)
        pure_size, _, _ = _score(module, loader)
        pure_loss = _val_loss(module, loader)

        row = {
            "seed": seed,
            "baseline_size_mse": base_size["mse"],
            "baseline_val_loss": base_loss,
            "offline_plus_residual_size_mse": offline_size["mse"],
            "offline_plus_residual_val_loss": offline_loss,
            "offline_pure_size_mse": pure_size["mse"],
            "offline_pure_val_loss": pure_loss,
        }
        row["pure_size_drop"] = row["baseline_size_mse"] - row["offline_pure_size_mse"]
        row["residual_size_drop"] = row["baseline_size_mse"] - row["offline_plus_residual_size_mse"]
        seeds.append(row)
        print(
            f"[h2-cf] {holdout} s{seed} "
            f"base={row['baseline_size_mse']:.4f} "
            f"offline+res={row['offline_plus_residual_size_mse']:.4f} "
            f"offline_pure={row['offline_pure_size_mse']:.4f} "
            f"pure_drop={row['pure_size_drop']:.4f}",
            flush=True,
        )
        del module
        if device.type == "cuda":
            torch.cuda.empty_cache()
    pure_drop = sum(r["pure_size_drop"] for r in seeds) / len(seeds)
    return {
        "holdout": holdout,
        "seeds": seeds,
        "mean_pure_size_drop": pure_drop,
        "mean_residual_size_drop": sum(r["residual_size_drop"] for r in seeds) / len(seeds),
        "pure_passes": pure_drop > 0.0,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fits", type=Path, default=FITS)
    p.add_argument("--holdout", action="append", choices=LOSO)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    fits = load_offline_24h(args.fits)
    device = torch.device(args.device)
    holdouts = args.holdout or list(LOSO)
    print(f"[h2-cf] device={device} fits={args.fits} holdouts={holdouts}", flush=True)
    folds = [score_holdout(holdout, fits, device) for holdout in holdouts]
    mean_drop = sum(f["mean_pure_size_drop"] for f in folds) / len(folds)
    payload = {
        "fits": "median_bin_24h",
        "decision_metric": "validation size MSE, nine training species, full horizon",
        "structural_comparison": "offline (r, K, λzw) with residual last layer zeroed",
        "literal_comparison": "offline (r, K, λzw) with the trained residual left on",
        "mean_pure_size_drop": mean_drop,
        "passes": mean_drop > 0.0,
        "folds": folds,
    }
    if len(holdouts) == 1:
        out = REPO / "checkpoints" / "h2" / f"loso_{holdouts[0]}" / "counterfactual.json"
    else:
        out = REPO / "checkpoints" / "h2" / "counterfactual.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload) + "\n")
    print(f"[h2-cf] mean pure size drop={mean_drop:.4f} passes={payload['passes']} wrote {out}", flush=True)


if __name__ == "__main__":
    main()
