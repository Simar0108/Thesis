"""D-023 Phase B receipt metrics.

Gates stay the pre-registered in-window test MSE band. Test MAE and
seed-ensemble interval coverage are descriptive and are not pass/fail.
Does not write under checkpoints/h1_final_best/.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

REPO = Path(__file__).resolve().parent.parent

from ode._pyc_bootstrap import bootstrap

bootstrap()

import numpy as np
import torch

from ode.data.datamodule import PlantTrackDataModule
from ode.data.dataset import PlantTrackStateDataset
from ode.pathreg import collect_z0_and_dz, load_ode_module
from ode.repro import git_status
from ode.train_baselines import select_discrete_tracks

LSTM_BAND = (0.194, 0.246)
OUT = REPO / "figures" / "encoder_probes" / "d023" / "phaseb.json"


def _parquet() -> Path:
    p = REPO / "metrics_with_features.parquet"
    return p if p.is_file() else REPO / "Thesis" / "metrics_with_features.parquet"


def _predict_size(module, sample, device: torch.device):
    states = sample["states_5d"].to(device)
    t_abs = sample["t_absolute"].to(device)
    track_ids = sample["track_id"].reshape(1).to(device)
    pred = module.model(states.unsqueeze(0), t_abs, return_aux=False, track_ids=track_ids)
    if pred.dim() == 3:
        pred_b = pred[:, 0, :] if pred.shape[0] == states.shape[0] else pred[0]
    else:
        pred_b = pred
    hat = pred_b[:, 2:4].detach().cpu().numpy()
    y = states[:, 2:4].detach().cpu().numpy()
    return hat, y


def _per_track(module, dataset, device: torch.device) -> dict[int, dict]:
    module.eval()
    out = {}
    with torch.no_grad():
        for sample in dataset:
            tid = int(sample["track_id"].item())
            hat, y = _predict_size(module, sample, device)
            err = hat - y
            out[tid] = {
                "mse": float(np.mean(err ** 2)),
                "mae": float(np.mean(np.abs(err))),
                "hat": hat,
                "y": y,
            }
    return out


def _mean(rows: dict[int, dict], key: str) -> float:
    vals = [r[key] for r in rows.values()]
    return float(np.mean(vals)) if vals else float("nan")


def _accel_and_heads(module, dataset, device: torch.device) -> dict:
    module.eval()
    accels = []
    r_track = []
    k_track = []
    ode = module.model.ode_func
    with torch.no_grad():
        for sample in dataset:
            states = sample["states_5d"].to(device)
            t_abs = sample["t_absolute"].to(device)
            track_ids = sample["track_id"].reshape(1).to(device)
            pred = module.model(
                states.unsqueeze(0), t_abs, return_aux=True, track_ids=track_ids,
            )
            traj, aux = pred
            if traj.dim() == 3:
                size = (traj[:, 0, 2:4] if traj.shape[0] == states.shape[0] else traj[0, :, 2:4])
            else:
                size = traj[:, 2:4]
            t_half = int(size.shape[0] // 2)
            if t_half > 1:
                g1 = (size[t_half] - size[0]).mean()
                g2 = (size[-1] - size[t_half]).mean()
                accels.append(float((g2 / (g1.abs() + 1e-6)).item()))
            if hasattr(ode, "rate_net") and hasattr(ode, "saturation_net"):
                z0 = aux.z0.detach()
                t_z = torch.zeros(z0.shape[0], 1, device=z0.device, dtype=z0.dtype)
                shared = ode.shared(torch.cat([z0, t_z], dim=-1))
                rate = ode._bound_rate(ode.rate_net(shared))
                sat = ode._bound_sat(ode.saturation_net(shared))
                r_track.append(float(rate.mean().item()))
                k_track.append(float(sat.mean().item()))
    def _std(xs: list[float]) -> float:
        if len(xs) < 2:
            return float("nan")
        return float(np.std(np.asarray(xs, dtype=np.float64), ddof=0))
    return {
        "z_traj_acceleration_ratio_mean": float(np.mean(accels)) if accels else float("nan"),
        "per_track_r_std": _std(r_track),
        "per_track_K_std": _std(k_track),
        "n_train_scored": len(accels),
    }


def _coverage(seed_rows: list[dict[int, dict]]) -> dict:
    if len(seed_rows) < 2:
        return {"coverage": None, "n_observations": 0, "n_seeds": len(seed_rows)}
    ids = set(seed_rows[0])
    for rows in seed_rows[1:]:
        ids &= set(rows)
    n_in = 0
    n = 0
    for tid in sorted(ids):
        hats = [rows[tid]["hat"] for rows in seed_rows]
        y = seed_rows[0][tid]["y"]
        if any(h.shape != y.shape for h in hats):
            continue
        stack = np.stack(hats, axis=0)
        lo = stack.min(axis=0)
        hi = stack.max(axis=0)
        inside = (y >= lo) & (y <= hi)
        n_in += int(inside.sum())
        n += int(inside.size)
    return {
        "coverage": (n_in / n) if n else None,
        "n_inside": n_in,
        "n_observations": n,
        "n_seeds": len(seed_rows),
        "definition": "fraction of test (frame, channel) pairs inside the cross-seed min/max band",
    }


def main() -> None:
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="auto")
    p.add_argument("--n-seeds", type=int, default=3)
    args = p.parse_args()
    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else (
            "cpu" if args.device == "auto" else args.device
        )
    )
    parquet = _parquet()
    train_ids, val_ids, test_ids = select_discrete_tracks(
        parquet, max_tracks=100, species="Maize",
        min_observations=15, val_frac=0.15, test_frac=0.15,
    )
    dm = PlantTrackDataModule(
        parquet_path=parquet, batch_size=32, num_workers=0, sigma_mode="z_score",
    )
    dm.setup()

    def _ds(ids):
        return PlantTrackStateDataset(
            dm.parquet_path, dm.transformer, track_ids=ids,
            valid_track_only=True, min_observations=8,
        )

    train_ds, val_ds, test_ds = _ds(train_ids), _ds(val_ids), _ds(test_ids)
    seeds = []
    test_rows = []
    for seed in range(args.n_seeds):
        ckpt_dir = REPO / "checkpoints" / "h1bctxK" / f"seed{seed}"
        ckpt = ckpt_dir / "best.ckpt"
        if "h1_final_best" in str(ckpt):
            raise SystemExit("REFUSE: will not score h1_final_best as a D-023 seed")
        if not (ckpt_dir / "COMPLETE").is_file() or not ckpt.is_file():
            print(f"[d023] skip seed {seed}: no COMPLETE+best.ckpt ({ckpt_dir})", flush=True)
            continue
        module = load_ode_module(ckpt, device, strict=False)
        k = int(getattr(module.model.context_encoder, "n_context_frames", -1))
        te = _per_track(module, test_ds, device)
        va = _per_track(module, val_ds, device)
        diag = collect_z0_and_dz(module, train_ds, device)
        heads = _accel_and_heads(module, train_ds, device)
        diag.pop("z0", None)
        diag.pop("dz", None)
        row = {
            "seed": seed,
            "ckpt": str(ckpt),
            "n_context_frames": k,
            "test_mse": _mean(te, "mse"),
            "test_mae": _mean(te, "mae"),
            "val_track_mse_mean": _mean(va, "mse"),
            "z0_cosine_mean": diag["z0_cosine"]["mean_offdiag"],
            "train_dz_dt_size_std": diag["train_dz_dt_size_std"],
            **heads,
        }
        # Drop arrays before the coverage pass keeps them.
        test_rows.append(te)
        seeds.append(row)
        print(
            f"[d023] seed {seed} test_mse={row['test_mse']:.4f} "
            f"test_mae={row['test_mae']:.4f} z0={row['z0_cosine_mean']:.4f}",
            flush=True,
        )
    mses = [r["test_mse"] for r in seeds]
    mean_mse = float(np.mean(mses)) if mses else float("nan")
    lo, hi = LSTM_BAND
    gate_pass = bool(mses) and len(mses) == args.n_seeds and lo <= mean_mse <= hi
    payload = {
        "label": "D-023 Phase B. MSE gate unchanged. MAE and coverage are reporting-only.",
        "git": git_status(REPO),
        "lstm_band": list(LSTM_BAND),
        "gate": "3-seed mean in-window test MSE inside [0.194, 0.246]",
        "gate_pass": gate_pass,
        "test_mse_mean": mean_mse,
        "seeds": seeds,
        "test_mae_per_seed": {str(r["seed"]): r["test_mae"] for r in seeds},
        "ensemble_interval_coverage": _coverage(test_rows),
        "z0_cosine_reported_not_gated": [r["z0_cosine_mean"] for r in seeds],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2))
    print(f"[d023] gate_pass={gate_pass} mean_test_mse={mean_mse:.4f} wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
