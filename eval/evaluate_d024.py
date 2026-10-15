"""D-024 endpoints. Run only after COMPLETE checkpoints exist.

E1: 3-seed mean prefix-60 tail test MSE < 1.869.
E2: mean per-seed Spearman > 0.5 on r and K, both channels, all
successfully fit tracks. Test-only Spearman is reported and is not the gate.
LSTM tail mean 1.014 is a stretch comparison. The bar stays 1.869.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ode._pyc_bootstrap import bootstrap

bootstrap()

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from eval.evaluate_extrap import _pred_ode, _score_track
from eval.evaluateh1 import _per_track_size_mse_ode
from ode.compare_models import _build_context_only_query
from ode.pathreg import load_ode_module, pairwise_z0_cosine
from ode.train_baselines import build_baseline_datasets

E1_BAR = 1.869
LSTM_STRETCH = 1.014
E2_BAR = 0.5
TRAIN_FRAC = 0.6
OUT = REPO / "figures" / "d024" / "phaseb.json"


def _parquet() -> Path:
    p = REPO / "metrics_with_features.parquet"
    return p if p.is_file() else REPO / "Thesis" / "metrics_with_features.parquet"


def _best(directory: Path) -> Path | None:
    if not (directory / "COMPLETE").is_file():
        return None
    cands = [p for p in directory.glob("best*.ckpt") if p.is_file()]
    if not cands:
        return None
    cands.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return cands[0]


def _tail_rows(module, dataset, device):
    rows = []
    predict = lambda qs, qt, m=module: _pred_ode(m, qs, qt)
    for sample in dataset:
        states = sample["states_5d"].to(device)
        t_abs = sample["t_absolute"].to(device)
        tid = int(sample["track_id"].item())
        t = t_abs.detach().cpu().numpy()
        cut = float(t[0] + TRAIN_FRAC * (t[-1] - t[0]))
        ctx_idx = np.where(t <= cut + 1e-9)[0]
        tail_idx = np.where(t > cut + 1e-9)[0]
        if tail_idx.size == 0:
            continue
        context = torch.as_tensor(ctx_idx, device=device, dtype=torch.long)
        future = torch.as_tensor(tail_idx, device=device, dtype=torch.long)
        q_states, q_times = _build_context_only_query(
            states, t_abs, context_indices=context, prediction_indices=future,
        )
        pred = predict(q_states, q_times)
        target = states[future][:, 2:4]
        pred_wh = pred[:, 2:4]
        n = min(pred_wh.shape[0], target.shape[0])
        err = pred_wh[:n] - target[:n]
        rows.append({
            "track_id": tid,
            "mse": float(err.pow(2).mean().item()),
            "mae": float(err.abs().mean().item()),
            "pred": pred_wh[:n].detach().cpu(),
            "target": target[:n].detach().cpu(),
        })
    return rows


def _decode(module, dataset, device) -> dict[int, np.ndarray]:
    module.eval()
    out = {}
    with torch.no_grad():
        for sample in dataset:
            states = sample["states_5d"].to(device)
            t_abs = sample["t_absolute"].to(device)
            tid = int(sample["track_id"].item())
            _pred, aux = module.model(
                states.unsqueeze(0), t_abs, return_aux=True, t_hours=t_abs.unsqueeze(0),
            )
            out[tid] = aux.gompertz[0].detach().cpu().numpy()
    return out


def _spearman(decoded, fits, track_ids) -> dict:
    cols = {
        "r_w": (0, "sigma_w", "r_per_h"),
        "K_w": (1, "sigma_w", "K_px"),
        "r_h": (3, "sigma_h", "r_per_h"),
        "K_h": (4, "sigma_h", "K_px"),
    }
    report = {}
    for name, (idx, channel, col) in cols.items():
        xs, ys = [], []
        sub = fits[(fits.channel == channel) & (fits.ok == True)]  # noqa: E712
        ref = {int(r.track_id): float(getattr(r, col)) for r in sub.itertuples()}
        for tid in track_ids:
            if tid not in decoded or tid not in ref or not np.isfinite(ref[tid]):
                continue
            xs.append(float(decoded[tid][idx]))
            ys.append(ref[tid])
        if len(xs) < 3:
            report[name] = {"n": len(xs), "rho": float("nan")}
            continue
        rho, p = spearmanr(xs, ys)
        report[name] = {"n": len(xs), "rho": float(rho), "p": float(p)}
    return report


def _coverage(per_seed_rows) -> float:
    by_track: dict[int, list] = {}
    for rows in per_seed_rows:
        for row in rows:
            by_track.setdefault(row["track_id"], []).append(row)
    inside = 0
    total = 0
    n_seeds = len(per_seed_rows)
    for rows in by_track.values():
        if len(rows) != n_seeds:
            continue
        preds = torch.stack([r["pred"] for r in rows], dim=0)
        target = rows[0]["target"]
        n = min(preds.shape[1], target.shape[0])
        lo = preds[:, :n].min(dim=0).values
        hi = preds[:, :n].max(dim=0).values
        tgt = target[:n]
        inside += int(((tgt >= lo) & (tgt <= hi)).sum().item())
        total += int(tgt.numel())
    return float(inside / total) if total else float("nan")


def _cell(e1_pass: bool | None, e2_pass: bool | None) -> str:
    if e1_pass is None or e2_pass is None:
        return "unmeasured"
    if e1_pass and e2_pass:
        return "full success"
    if e1_pass and not e2_pass:
        return "structure without identity"
    if not e1_pass and e2_pass:
        return "parameters real but closed form constrains"
    return "arm closed"


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parquet = _parquet()
    ckpt = REPO / "checkpoints"
    _, train_ds, val_ds, test_ds = build_baseline_datasets(
        parquet, sigma_mode="z_score", max_tracks=100, species="Maize",
        val_frac=0.15, test_frac=0.15,
    )
    fits = pd.read_csv(REPO / "figures" / "d024" / "curve_fits.csv")
    fits = fits[fits.family == "gompertz"]
    all_ds = list(train_ds) + list(val_ds) + list(test_ds)
    test_ids = [int(s["track_id"].item()) for s in test_ds]
    all_ids = [int(s["track_id"].item()) for s in all_ds]

    extrap_rows = []
    extrap_detail = []
    for seed in (0, 1, 2):
        path = _best(ckpt / f"h1_d024_seed{seed}_extrap60")
        if path is None:
            print(f"[d024-eval] extrap seed {seed} unmeasured (no COMPLETE)")
            continue
        module = load_ode_module(path, device, strict=False)
        rows = _tail_rows(module, test_ds, device)
        extrap_detail.append(rows)
        extrap_rows.append({
            "seed": seed,
            "git_hash": json.loads((path.parent / "provenance.json").read_text()).get("git_hash"),
            "test_tail_mse": float(np.mean([r["mse"] for r in rows])),
            "test_tail_mae": float(np.mean([r["mae"] for r in rows])),
            "n": len(rows),
            "ckpt": str(path),
        })
        print(f"[d024-eval] extrap seed {seed} tail_mse={extrap_rows[-1]['test_tail_mse']:.4f}")

    e1_mean = float(np.mean([r["test_tail_mse"] for r in extrap_rows])) if len(extrap_rows) == 3 else None
    e1_pass = None if e1_mean is None else bool(e1_mean < E1_BAR)

    in_rows = []
    spearmans = []
    z0_reports = []
    in_test = []
    for seed in (0, 1, 2):
        path = _best(ckpt / f"h1_d024_seed{seed}")
        if path is None:
            print(f"[d024-eval] in-window seed {seed} unmeasured (no COMPLETE)")
            continue
        module = load_ode_module(path, device, strict=False)
        decoded = _decode(module, all_ds, device)
        sp_all = _spearman(decoded, fits, all_ids)
        sp_test = _spearman(decoded, fits, test_ids)
        spearmans.append({"seed": seed, "all": sp_all, "test": sp_test})
        mse_rows = _per_track_size_mse_ode(module, test_ds, device)
        in_test.append({
            "seed": seed,
            "test_mse": float(np.mean([r["size_mse"] for r in mse_rows])),
        })
        z0s = []
        with torch.no_grad():
            for sample in all_ds:
                states = sample["states_5d"].to(device)
                t_abs = sample["t_absolute"].to(device)
                _pred, aux = module.model(states.unsqueeze(0), t_abs, return_aux=True)
                z0s.append(aux.z0[0].detach().cpu())
        z0_reports.append({"seed": seed, "z0": pairwise_z0_cosine(torch.stack(z0s))})
        prov = json.loads((path.parent / "provenance.json").read_text())
        in_rows.append({"seed": seed, "git_hash": prov.get("git_hash"), "ckpt": str(path)})
        print(f"[d024-eval] in-window seed {seed} spearman={sp_all}")

    e2_pass = None
    e2_mean = {}
    if len(spearmans) == 3:
        e2_pass = True
        for key in ("r_w", "K_w", "r_h", "K_h"):
            rhos = [s["all"][key]["rho"] for s in spearmans]
            e2_mean[key] = float(np.mean(rhos))
            if not (e2_mean[key] > E2_BAR):
                e2_pass = False

    payload = {
        "e1_bar": E1_BAR,
        "lstm_stretch": LSTM_STRETCH,
        "e1_mean_tail_mse": e1_mean,
        "e1_pass": e1_pass,
        "extrap_seeds": extrap_rows,
        "seed_band_coverage": _coverage(extrap_detail) if len(extrap_detail) == 3 else None,
        "e2_bar": E2_BAR,
        "e2_mean_spearman": e2_mean,
        "e2_pass": e2_pass,
        "e2_per_seed": spearmans,
        "in_window_test_mse": in_test,
        "z0_cosine": z0_reports,
        "in_window_seeds": in_rows,
        "outcome_cell": _cell(e1_pass, e2_pass),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"[d024-eval] E1={e1_mean} pass={e1_pass} (bar {E1_BAR}, stretch {LSTM_STRETCH}) "
        f"E2={e2_mean} pass={e2_pass} cell={payload['outcome_cell']}"
    )
    print(f"[d024-eval] wrote {OUT}")


if __name__ == "__main__":
    main()
