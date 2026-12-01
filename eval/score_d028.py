"""D-028 report. Own-timestamps size MSE. No launch bit and no follow-up wave."""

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

from eval.evaluate_h2 import _loader, _score
from eval.h2_counterfactual import _law_weight, load_offline_24h
from eval.score_d027 import (
    COLLAPSE,
    GUARDRAIL,
    _counterfactual,
    _gap,
    _law,
    _mean,
    _prepare,
    _spearman,
)
from ode.data.transforms import GaussianStateTransformer
from ode.train_d028 import HOLDOUT, ROOT_NAME
from ode.train_h2 import REPO, load_frames
from ode.train_multi import MultiTrackLightning

ARMS = ("param", "gate", "stage")
FITS = REPO / "checkpoints" / "h2" / "h2_gompertz_sensitivity.json"
REPORTING_RULE = (
    "No GO criterion and no follow-up wave, whatever these numbers are. "
    "Cooperation is descriptive: both contrasts inside 0.033 on the three-seed "
    "means, and all three seeds COMPLETE with no NFE_PAUSE. An arm with fewer "
    "than three scored seeds is incomplete and is not called restored. "
    "The param Spearman is supervised, not discovered."
)


def _label(arm: str) -> str:
    if arm == "param":
        return "supervised, not discovered"
    return "not supervised"


def _gate(module, seed_dir: Path) -> dict:
    live = getattr(module.model, "residual_gate", None)
    best = None
    if live is not None:
        best = {
            "width": float(live[0].detach().cpu()),
            "height": float(live[1].detach().cpu()),
        }
    last_path = seed_dir / "gate_last.json"
    last = json.loads(last_path.read_text()) if last_path.is_file() else None
    return {"best_ckpt": best, "last_epoch": last}


def score_arm(arm: str, frames, transformer, fits, weight, device) -> dict:
    root = REPO / "checkpoints" / ROOT_NAME / f"loso_{HOLDOUT}" / arm
    val_loader = _loader_for(frames, transformer, "val")
    held_loader = _loader_for(frames, transformer, "heldout")
    seeds = []
    for seed in range(3):
        seed_dir = root / f"seed{seed}"
        ckpt = seed_dir / "best.ckpt"
        complete = (seed_dir / "COMPLETE").is_file()
        paused = (seed_dir / "NFE_PAUSE").is_file()
        if not ckpt.is_file() or not complete or paused:
            seeds.append({
                "seed": seed,
                "status": "nfe_pause" if paused else "missing",
                "complete": complete,
            })
            continue
        module = MultiTrackLightning.load_from_checkpoint(
            ckpt, map_location=device, strict=False,
        )
        _prepare(module, transformer)
        rows = _law(module)
        held, _, _ = _score(module, held_loader)
        cf = _counterfactual(module, val_loader, weight, device)
        row = {
            "seed": seed,
            "status": "scored",
            "spearman_r_w": _spearman(rows, fits, "r_w_per_day", "sigma_w"),
            "spearman_r_h": _spearman(rows, fits, "r_h_per_day", "sigma_h"),
            "gap": _gap(rows, fits),
            "heldout_mse": held["mse"],
            "counterfactual": cf,
            "law": rows,
        }
        if arm == "gate":
            row["gate"] = _gate(module, seed_dir)
        seeds.append(row)
        print(
            f"[d028-score] {arm} seed {seed} heldout={held['mse']:.4f} "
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
    complete = len(scored) == 3
    restored = (
        complete
        and math.isfinite(pure_drop)
        and math.isfinite(residual_gap)
        and abs(pure_drop) <= COLLAPSE
        and abs(residual_gap) <= COLLAPSE
    )
    heldout = _mean([row["heldout_mse"] for row in scored])
    return {
        "arm": arm,
        "spearman_label": _label(arm),
        "complete": complete,
        "n_scored": len(scored),
        "cooperation_restored": restored,
        "spearman_r_w_mean": _mean([row["spearman_r_w"] for row in scored]),
        "spearman_r_h_mean": _mean([row["spearman_r_h"] for row in scored]),
        "gap_closed_w": _mean([row["gap"]["sigma_w"]["gap_closed_mean"] for row in scored]),
        "gap_closed_h": _mean([row["gap"]["sigma_h"]["gap_closed_mean"] for row in scored]),
        "displacement_w": _mean([row["gap"]["sigma_w"]["displacement_mean"] for row in scored]),
        "displacement_h": _mean([row["gap"]["sigma_h"]["displacement_mean"] for row in scored]),
        "heldout_mse_mean": heldout,
        "heldout_within_guardrail": bool(math.isfinite(heldout) and heldout <= GUARDRAIL),
        "pure_drop_mean": pure_drop,
        "residual_gap_mean": residual_gap,
        "seeds": seeds,
    }


def _loader_for(frames, transformer, split: str):
    return _loader(frames[split], transformer, batch_size=1)


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser().parse_args(argv)
    fits = load_offline_24h(FITS)
    weight = _law_weight(fits)
    frames = load_frames(HOLDOUT)
    transformer = GaussianStateTransformer(sigma_mode="z_score").fit(frames["train"])
    device = torch.device("cpu")
    arms = [
        score_arm(arm, frames, transformer, fits, weight, device)
        for arm in ARMS
    ]
    payload = {
        "design": "D-028",
        "reporting_rule": REPORTING_RULE,
        "follow_up_wave": False,
        "bars": {
            "cooperation_abs": COLLAPSE,
            "heldout_mse_reported": GUARDRAIL,
        },
        "arms": arms,
    }
    out = REPO / "checkpoints" / ROOT_NAME / "score" / "summary.json"
    if out.is_file():
        raise SystemExit(f"REFUSE: {out} already exists")
    if ROOT_NAME not in out.resolve().parts:
        raise SystemExit(f"REFUSE: score path left {ROOT_NAME}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[d028-score] wrote {out}", flush=True)
    for arm in arms:
        print(
            f"[d028-score] {arm['arm']} complete={arm['complete']} "
            f"restored={arm['cooperation_restored']} "
            f"spearman={arm['spearman_r_w_mean']:.4f} ({arm['spearman_label']}) "
            f"heldout={arm['heldout_mse_mean']:.4f} "
            f"pure_drop={arm['pure_drop_mean']:.4f} "
            f"residual_gap={arm['residual_gap_mean']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
