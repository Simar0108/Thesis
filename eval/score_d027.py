"""D-027 endpoints. Own-timestamps size MSE only. No threshold changes."""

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
from scipy.stats import spearmanr

from eval.evaluate_h2 import _loader, _score
from eval.h2_counterfactual import _law_weight, load_offline_24h
from ode.data.transforms import GaussianStateTransformer
from ode.train_d027 import HOLDOUT, ROOT_NAME
from ode.train_h2 import INCLUDED, REPO, SPECIES_INDEX, load_frames
from ode.train_multi import MultiTrackLightning

SPEARMAN_BAR = 0.5
GUARDRAIL = 1.854
COLLAPSE = 0.033
K_INIT = math.log(2.0)
FITS = REPO / "checkpoints" / "h2" / "h2_gompertz_sensitivity.json"
TRAINED = tuple(name for name in INCLUDED if name != HOLDOUT)


def _wave_root(wave: int) -> Path:
    base = REPO / "checkpoints" / ROOT_NAME
    if wave == 2:
        return base / "wave2"
    return base


def _cell_dir(arm: str, level: int, wave: int) -> Path:
    return _wave_root(wave) / f"loso_{HOLDOUT}" / f"{arm}_b{level}"


def _law(module) -> dict[str, dict]:
    idx = torch.arange(len(INCLUDED))
    params = module.model.species_law_params(idx).detach().cpu()
    rows = {}
    for name, index in SPECIES_INDEX.items():
        rows[name] = {
            "r_w_per_day": float(params[index, 0] * 24.0),
            "r_h_per_day": float(params[index, 3] * 24.0),
            "K_w": float(params[index, 1]),
            "K_h": float(params[index, 4]),
        }
    return rows


def _spearman(rows: dict, fits: dict, key: str, channel: str) -> float:
    xs = [rows[name][key] for name in TRAINED]
    ys = [float(fits[name][channel]["r_per_day"]) for name in TRAINED]
    if len(set(xs)) < 2 or len(set(ys)) < 2:
        return float("nan")
    rho, _p = spearmanr(xs, ys)
    return float(rho)


def _gap(rows: dict, fits: dict) -> dict:
    out = {}
    for channel, key in (("sigma_w", "K_w"), ("sigma_h", "K_h")):
        closed = []
        disp = []
        for name in TRAINED:
            final = rows[name][key]
            offline = float(fits[name][channel]["K"])
            disp.append(final - K_INIT)
            denom = offline - K_INIT
            closed.append((final - K_INIT) / denom if denom != 0.0 else float("nan"))
        out[channel] = {
            "displacement_mean": sum(disp) / len(disp),
            "gap_closed_mean": sum(closed) / len(closed),
        }
    return out


def _prepare(module, transformer) -> None:
    module.model.set_sigma_stats(
        transformer._mean_sigma_w, transformer._std_sigma_w,
        transformer._mean_sigma_h, transformer._std_sigma_h,
    )
    module.eval()


def _counterfactual(module, loader, weight: torch.Tensor, device) -> dict:
    trained, _, _ = _score(module, loader)
    held = SPECIES_INDEX[HOLDOUT]
    with torch.no_grad():
        module.model.species_law.weight.copy_(weight.to(device))
        module.model.species_law.weight[held].zero_()
    offline_res, _, _ = _score(module, loader)
    with torch.no_grad():
        module.model.size_residual.fc2.weight.zero_()
        module.model.size_residual.fc2.bias.zero_()
    offline_pure, _, _ = _score(module, loader)
    return {
        "trained_mse": trained["mse"],
        "offline_plus_residual_mse": offline_res["mse"],
        "offline_pure_mse": offline_pure["mse"],
    }


def _mean(values: list[float]) -> float:
    if not values:
        return float("nan")
    return sum(values) / len(values)


def score_cell(arm: str, level: int, frames, transformer, fits, weight, device, wave: int) -> dict:
    root = _cell_dir(arm, level, wave)
    val_loader = _loader(frames["val"], transformer, batch_size=1)
    held_loader = _loader(frames["heldout"], transformer, batch_size=1)
    seeds = []
    eligible = True
    for seed in range(3):
        ckpt = root / f"seed{seed}" / "best.ckpt"
        complete = (root / f"seed{seed}" / "COMPLETE").is_file()
        paused = (root / f"seed{seed}" / "NFE_PAUSE").is_file()
        if not ckpt.is_file() or not complete or paused:
            eligible = False
            seeds.append({
                "seed": seed,
                "status": "nfe_pause" if paused else "missing",
                "complete": complete,
            })
            continue
        module = MultiTrackLightning.load_from_checkpoint(ckpt, map_location=device)
        _prepare(module, transformer)
        rows = _law(module)
        held, _, _ = _score(module, held_loader)
        cf = _counterfactual(module, val_loader, weight, device)
        seeds.append({
            "seed": seed,
            "status": "scored",
            "spearman_r_w": _spearman(rows, fits, "r_w_per_day", "sigma_w"),
            "spearman_r_h": _spearman(rows, fits, "r_h_per_day", "sigma_h"),
            "gap": _gap(rows, fits),
            "heldout_mse": held["mse"],
            "counterfactual": cf,
            "law": {name: rows[name] for name in TRAINED},
        })
        print(
            f"[d027-score] {arm} x{level} seed {seed} "
            f"heldout={held['mse']:.4f} "
            f"pure_drop={cf['trained_mse'] - cf['offline_pure_mse']:.4f}",
            flush=True,
        )
        del module
    scored = [row for row in seeds if row["status"] == "scored"]
    pure = [
        row["counterfactual"]["trained_mse"] - row["counterfactual"]["offline_pure_mse"]
        for row in scored
    ]
    gap = [
        row["counterfactual"]["offline_plus_residual_mse"] - row["counterfactual"]["offline_pure_mse"]
        for row in scored
    ]
    pure_drop = _mean(pure)
    residual_gap = _mean(gap)
    spearman = _mean([row["spearman_r_w"] for row in scored])
    heldout = _mean([row["heldout_mse"] for row in scored])
    collapsed = (
        math.isfinite(pure_drop)
        and math.isfinite(residual_gap)
        and abs(pure_drop) <= COLLAPSE
        and abs(residual_gap) <= COLLAPSE
    )
    passes = (
        eligible
        and math.isfinite(spearman)
        and spearman >= SPEARMAN_BAR
        and math.isfinite(heldout)
        and heldout <= GUARDRAIL
        and collapsed
    )
    return {
        "arm": arm,
        "level": level,
        "eligible": eligible,
        "n_scored": len(scored),
        "spearman_r_w_mean": spearman,
        "spearman_r_h_mean": _mean([row["spearman_r_h"] for row in scored]),
        "gap_closed_w": _mean([row["gap"]["sigma_w"]["gap_closed_mean"] for row in scored]),
        "gap_closed_h": _mean([row["gap"]["sigma_h"]["gap_closed_mean"] for row in scored]),
        "displacement_w": _mean([row["gap"]["sigma_w"]["displacement_mean"] for row in scored]),
        "displacement_h": _mean([row["gap"]["sigma_h"]["displacement_mean"] for row in scored]),
        "heldout_mse_mean": heldout,
        "pure_drop_mean": pure_drop,
        "residual_gap_mean": residual_gap,
        "collapsed": collapsed,
        "passes_decision": passes,
        "seeds": seeds,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wave", type=int, choices=(1, 2), default=1)
    args = parser.parse_args(argv)
    if args.wave != 2:
        raise SystemExit("REFUSE: D-027 wave 1 score is a raw record. Pass --wave 2.")
    fits = load_offline_24h(FITS)
    weight = _law_weight(fits)
    frames = load_frames(HOLDOUT)
    transformer = GaussianStateTransformer(sigma_mode="z_score").fit(frames["train"])
    device = torch.device("cpu")
    cells = [
        score_cell(arm, level, frames, transformer, fits, weight, device, args.wave)
        for arm in ("l1", "activity")
        for level in (1, 10)
    ]
    go = any(cell["passes_decision"] for cell in cells)
    payload = {
        "design": "D-027",
        "wave": args.wave,
        "decision_rule": (
            "GO to a full five-fold LOSO wave only if at least one arm/beta "
            "clears the 0.5 Spearman bar, holds the 1.854 guardrail, and shows "
            "the collapsed counterfactual pattern. Otherwise NO-GO."
        ),
        "verdict": "GO" if go else "NO-GO",
        "bars": {
            "spearman_r_w": SPEARMAN_BAR,
            "heldout_mse": GUARDRAIL,
            "collapse_abs": COLLAPSE,
        },
        "cells": cells,
    }
    out = _wave_root(args.wave) / "score" / "summary.json"
    if out.is_file():
        raise SystemExit(f"REFUSE: {out} already exists")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[d027-score] verdict={payload['verdict']} wrote {out}", flush=True)
    for cell in cells:
        print(
            f"[d027-score] {cell['arm']} x{cell['level']} "
            f"eligible={cell['eligible']} spearman={cell['spearman_r_w_mean']:.4f} "
            f"heldout={cell['heldout_mse_mean']:.4f} "
            f"pure_drop={cell['pure_drop_mean']:.4f} "
            f"residual_gap={cell['residual_gap_mean']:.4f} "
            f"collapsed={cell['collapsed']} pass={cell['passes_decision']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
