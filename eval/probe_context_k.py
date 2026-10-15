"""D-023 Phase A: Step-15 probe suite at context lengths K in {3, 6, 9}.

No ODE training. Same classifiers, targets, and splits as
eval/probe_encoder_collapse.py. Tracks with fewer than K+15 frames are
dropped per K after the official 100-track split is fixed. Writes
figures/encoder_probes/d023/.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
print("[d023] boot", flush=True)

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import subprocess

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn import functional as F

print("[d023] torch imported", flush=True)

LABEL = "D-023 context-length probe. Not a lock headline. No ODE training."
KS = (3, 6, 9)
# D-023 gate, stated in the arm: val R^2 >= 0.20 or early-window test acc >= 0.20.
LATE_R2_BAR = 0.20
TRACK_TEST_BAR = 0.20
# D-019 succeed bars, reported beside the gate and not used to open Phase B.
D019_EARLY_BAR = 0.10
D019_INSAMPLE_BAR = 0.20


def _parquet() -> Path:
    p = REPO / "metrics_with_features.parquet"
    return p if p.is_file() else REPO / "Thesis" / "metrics_with_features.parquet"


def _git_status(repo: Path) -> dict:
    out = {"git_hash": "NO_REPO", "git_dirty": True}
    hash_p = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=False,
    )
    if hash_p.returncode != 0:
        return out
    dirty_p = subprocess.run(
        ["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True, check=False,
    )
    out["git_hash"] = hash_p.stdout.strip()
    out["git_dirty"] = bool(dirty_p.stdout.strip())
    return out


def _resolve_split_sizes(n_tracks: int, val_frac: float, test_frac: float):
    n_val = max(1, int(round(n_tracks * val_frac)))
    n_test = max(1, int(round(n_tracks * test_frac)))
    n_train = n_tracks - n_val - n_test
    while n_train < 1:
        if n_val >= n_test and n_val > 1:
            n_val -= 1
        elif n_test > 1:
            n_test -= 1
        else:
            raise ValueError("Split fractions leave no training tracks.")
        n_train = n_tracks - n_val - n_test
    return n_train, n_val, n_test


def _select_ids(df: pd.DataFrame):
    """Official H1 length split. Same rule as select_discrete_tracks."""
    counts = df.groupby("track_id").size()
    counts = counts[counts >= 15]
    top_ids = counts.nlargest(100).index.tolist()
    n_train, n_val, n_test = _resolve_split_sizes(len(top_ids), 0.15, 0.15)
    sorted_ids = counts.loc[top_ids].sort_values(ascending=True).index.tolist()
    val_ids = [int(i) for i in sorted_ids[:n_val]]
    test_ids = [int(i) for i in sorted_ids[n_val:n_val + n_test]]
    train_ids = [int(i) for i in sorted_ids[n_val + n_test:]]
    return train_ids, val_ids, test_ids, n_train, n_val, n_test


def _stratify_trays(df: pd.DataFrame):
    """Tray split used by PlantTrackDataModule.setup to fit sigma z-scores."""
    tray_coverage = df.groupby("tray_id")["time_since_germination_hours"].max()
    sorted_trays = tray_coverage.sort_values().index.tolist()
    n = len(sorted_trays)
    n_train = max(1, int(n * 0.7))
    n_val = max(0, int(n * 0.15))
    n_test = max(0, n - n_train - n_val)
    train_ids, val_ids, test_ids = [], [], []
    for i, tid in enumerate(sorted_trays):
        if i % 3 == 0 and len(train_ids) < n_train:
            train_ids.append(int(tid))
        elif i % 3 == 1 and len(val_ids) < n_val:
            val_ids.append(int(tid))
        elif len(test_ids) < n_test:
            test_ids.append(int(tid))
        elif len(train_ids) < n_train:
            train_ids.append(int(tid))
        elif len(val_ids) < n_val:
            val_ids.append(int(tid))
        else:
            test_ids.append(int(tid))
    return train_ids


def _sigma_stats(df: pd.DataFrame) -> tuple[float, float, float, float]:
    train_trays = _stratify_trays(df)
    train_tracks = df[df["tray_id"].isin(train_trays)]["track_id"].unique().tolist()
    train_df = df[df["track_id"].isin(train_tracks)]
    sigma_w = (train_df["width"] / 4.0).replace([np.inf, -np.inf], np.nan).dropna()
    sigma_h = (train_df["height"] / 4.0).replace([np.inf, -np.inf], np.nan).dropna()
    sd_w = float(sigma_w.std()) or 1e-8
    sd_h = float(sigma_h.std()) or 1e-8
    return float(sigma_w.mean()), sd_w, float(sigma_h.mean()), sd_h


def late_targets(states: np.ndarray, t: np.ndarray) -> tuple[float, float]:
    size = 0.5 * (states[:, 2] + states[:, 3])
    final_size = float(size[-1])
    if size.shape[0] < 2:
        return final_size, 0.0
    inc = np.diff(size)
    i = int(np.argmax(inc)) + 1
    span = float(t[-1] - t[0])
    t_norm = float((t[i] - t[0]) / span) if span > 1e-8 else 0.0
    return final_size, t_norm


def _standardize(X_train: np.ndarray, X: np.ndarray) -> np.ndarray:
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return (X - mu) / sd


def _accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float((y_true == y_pred).mean()) if y_true.size else float("nan")


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    if ss_tot < 1e-12:
        return 0.0
    return 1.0 - ss_res / ss_tot


def _train_test_split_stratified(X, y, test_size: float, seed: int):
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    tr_idx, te_idx = [], []
    for c in classes:
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n_te = max(1, int(round(len(idx) * test_size))) if len(idx) > 1 else 0
        if n_te >= len(idx):
            n_te = len(idx) - 1
        te_idx.extend(idx[:n_te].tolist())
        tr_idx.extend(idx[n_te:].tolist())
    return X[tr_idx], X[te_idx], y[tr_idx], y[te_idx]


def _fit_cls(X, y, seed: int, kind: str):
    classes, y_idx = np.unique(y, return_inverse=True)
    Xs = _standardize(X, X)
    xt = torch.tensor(Xs, dtype=torch.float32)
    yt = torch.tensor(y_idx, dtype=torch.long)
    torch.manual_seed(seed)
    n_in, n_out = xt.shape[1], int(classes.size)
    if kind == "logreg":
        net = nn.Linear(n_in, n_out)
        epochs, lr = 400, 0.2
    else:
        net = nn.Sequential(nn.Linear(n_in, 32), nn.ReLU(), nn.Linear(32, n_out))
        epochs, lr = 400, 1e-2
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    net.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = F.cross_entropy(net(xt), yt)
        loss.backward()
        opt.step()
    net.eval()

    def predict(Xq: np.ndarray) -> np.ndarray:
        Xqs = _standardize(X, Xq)
        with torch.no_grad():
            pred = net(torch.tensor(Xqs, dtype=torch.float32)).argmax(dim=1).numpy()
        return classes[pred]

    return predict


def _fit_reg(X, y, seed: int, kind: str):
    Xs = _standardize(X, X)
    if kind == "ridge":
        xt = np.concatenate([Xs, np.ones((Xs.shape[0], 1))], axis=1)
        a = xt.T @ xt + 1.0 * np.eye(xt.shape[1])
        w = np.linalg.solve(a, xt.T @ y)

        def predict(Xq: np.ndarray) -> np.ndarray:
            Xqs = _standardize(X, Xq)
            xq = np.concatenate([Xqs, np.ones((Xqs.shape[0], 1))], axis=1)
            return xq @ w

        return predict
    torch.manual_seed(seed)
    xt = torch.tensor(Xs, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32).reshape(-1, 1)
    net = nn.Sequential(nn.Linear(xt.shape[1], 32), nn.ReLU(), nn.Linear(32, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    net.train()
    for _ in range(400):
        opt.zero_grad()
        loss = F.mse_loss(net(xt), yt)
        loss.backward()
        opt.step()
    net.eval()

    def predict(Xq: np.ndarray) -> np.ndarray:
        Xqs = _standardize(X, Xq)
        with torch.no_grad():
            return net(torch.tensor(Xqs, dtype=torch.float32)).reshape(-1).numpy()

    return predict


def context_feature(states: np.ndarray, t: np.ndarray, start: int, k: int) -> np.ndarray:
    """K frames of [sigma_w, sigma_h, delta_t_hours], flattened."""
    sl = slice(start, start + k)
    sw = states[sl, 2]
    sh = states[sl, 3]
    tt = t[sl]
    if sw.shape[0] != k or tt.shape[0] != k:
        raise ValueError(f"context slice {start}:{start + k} has length {sw.shape[0]}")
    dt = np.zeros(k, dtype=np.float64)
    dt[1:] = np.diff(tt)
    return np.stack([sw, sh, dt], axis=1).reshape(-1)


def _windows(states: np.ndarray, t: np.ndarray, k: int) -> list[np.ndarray]:
    """Consecutive K-frames inside the first 20% of the timeline.

    Same rule as the K=3 probe: the cut is at least K, so a track that
    passes the length filter always contributes one window.
    """
    n = int(states.shape[0])
    cut = max(k, int(np.ceil(0.20 * n)))
    if cut > n:
        cut = n
    out = []
    for start in range(0, max(1, cut - k + 1)):
        if start + k > n:
            break
        out.append(context_feature(states, t, start, k))
    return out


def _load_rows(parquet: Path) -> tuple[list[dict], dict]:
    df = pd.read_parquet(parquet)
    if "valid_track" in df.columns:
        df = df[df["valid_track"]].copy()
    if "species" in df.columns:
        raise SystemExit("REFUSE: species column appeared; D-021 no-op assumption is false")
    train_ids, val_ids, test_ids, n_train, n_val, n_test = _select_ids(df)
    split_of = {int(i): "train" for i in train_ids}
    split_of.update({int(i): "val" for i in val_ids})
    split_of.update({int(i): "test" for i in test_ids})
    all_ids = train_ids + val_ids + test_ids
    mu_w, sd_w, mu_h, sd_h = _sigma_stats(df)
    print(
        f"[d023] split train={n_train} val={n_val} test={n_test} "
        f"sigma_w mean={mu_w:.4f} sd={sd_w:.4f}",
        flush=True,
    )
    sub = df[df["track_id"].isin(all_ids)].copy()
    sub = sub.dropna(subset=[
        "timestamp", "centroid_x", "centroid_y",
        "width", "height", "time_since_germination_hours",
    ])
    counts = sub.groupby("track_id").size()
    sub = sub[sub["track_id"].isin(counts[counts >= 8].index)].copy()
    rows = []
    for tid in sub["track_id"].unique().tolist():
        g = sub[sub["track_id"] == tid].sort_values("timestamp")
        sw = ((g["width"].to_numpy(dtype=np.float64) / 4.0) - mu_w) / sd_w
        sh = ((g["height"].to_numpy(dtype=np.float64) / 4.0) - mu_h) / sd_h
        states = np.column_stack([
            np.zeros(len(g)), np.zeros(len(g)), sw, sh,
        ])
        t = g["time_since_germination_hours"].fillna(0.0).to_numpy(dtype=np.float64)
        final_size, t_max = late_targets(states, t)
        rows.append({
            "track_id": int(tid),
            "states": states,
            "t": t,
            "n_frames": int(states.shape[0]),
            "final_size": final_size,
            "t_max_growth": t_max,
            "split": split_of.get(int(tid), "dropped"),
        })
    meta = {
        "n_official_split": {
            "train": n_train, "val": n_val, "test": n_test, "total": len(all_ids),
        },
        "n_loaded": len(rows),
        "species_arg": "Maize",
        "species_note": "D-021: --species Maize is a no-op; rows are ACHMI.",
        "sigma_zscore": {
            "mean_w": mu_w, "std_w": sd_w, "mean_h": mu_h, "std_h": sd_h,
            "fit": "PlantTrackDataModule tray-stratified train, sigma_mode=z_score",
        },
    }
    return rows, meta


def _split_counts(rows: list[dict]) -> dict:
    counts = {s: 0 for s in ("train", "val", "test", "dropped")}
    for r in rows:
        counts[r["split"]] = counts.get(r["split"], 0) + 1
    return counts


def _probe_k(rows: list[dict], k: int, seed: int, min_frames: int) -> dict:
    kept, excluded = [], []
    for r in rows:
        rec = {
            "track_id": int(r["track_id"]),
            "split": r["split"],
            "n_frames": int(r["n_frames"]),
        }
        if r["n_frames"] < min_frames or r["split"] == "dropped":
            rec["reason"] = "short" if r["n_frames"] < min_frames else "not_in_split"
            excluded.append(rec)
        else:
            kept.append(r)
    usable_counts = _split_counts(kept)
    excluded_counts = _split_counts(excluded)
    lengths = [int(r["n_frames"]) for r in kept]
    n_tracks = len(kept)
    chance = 1.0 / n_tracks if n_tracks else float("nan")

    if n_tracks == 0:
        return {
            "k": k,
            "min_frames": min_frames,
            "n_usable": 0,
            "usable_by_split": usable_counts,
            "n_excluded": len(excluded),
            "excluded_by_split": excluded_counts,
            "excluded_tracks": excluded,
            "gate_pass": False,
            "error": "no usable tracks",
        }

    X_off = np.stack([
        context_feature(r["states"], r["t"], 0, k) for r in kept
    ])
    y_id = np.array([r["track_id"] for r in kept])
    id_in = {}
    for kind in ("logreg", "mlp"):
        predict = _fit_cls(X_off, y_id, seed, kind)
        acc = _accuracy(y_id, predict(X_off))
        id_in[kind] = acc
        print(f"[d023] K={k} 1a in-sample {kind} acc={acc:.4f} chance={chance:.4f}", flush=True)

    win_X, win_y = [], []
    n_single_window = 0
    for r in kept:
        windows = _windows(r["states"], r["t"], k)
        if len(windows) <= 1:
            n_single_window += 1
        for w in windows:
            win_X.append(w)
            win_y.append(r["track_id"])
    win_X = np.stack(win_X)
    win_y = np.array(win_y)
    Xtr, Xte, ytr, yte = _train_test_split_stratified(
        win_X, win_y, test_size=0.30, seed=seed,
    )
    id_early = {}
    for kind in ("logreg", "mlp"):
        predict = _fit_cls(Xtr, ytr, seed, kind)
        tr = _accuracy(ytr, predict(Xtr))
        te = _accuracy(yte, predict(Xte))
        id_early[kind] = {
            "train": tr,
            "test": te,
            "n_train": int(len(ytr)),
            "n_test": int(len(yte)),
        }
        print(
            f"[d023] K={k} 1a early-window {kind} "
            f"train={tr:.4f} test={te:.4f} n_test={len(yte)}",
            flush=True,
        )

    def split_xy(target: str):
        X = {s: [] for s in ("train", "val", "test")}
        y = {s: [] for s in ("train", "val", "test")}
        for r in kept:
            if r["split"] not in X:
                continue
            X[r["split"]].append(context_feature(r["states"], r["t"], 0, k))
            y[r["split"]].append(r[target])
        packed_x, packed_y = {}, {}
        for s in X:
            if len(y[s]) == 0:
                packed_x[s] = np.zeros((0, 3 * k))
                packed_y[s] = np.zeros((0,), dtype=np.float64)
            else:
                packed_x[s] = np.stack(X[s])
                packed_y[s] = np.array(y[s], dtype=np.float64)
        return packed_x, packed_y

    late = {}
    for target in ("final_size", "t_max_growth"):
        Xs, ys = split_xy(target)
        late[target] = {}
        if ys["train"].size < 2:
            for kind in ("ridge", "mlp"):
                late[target][kind] = {
                    s: {"r2": None, "n": int(ys[s].size)} for s in ("train", "val", "test")
                }
            print(f"[d023] K={k} 1b {target} skipped: n_train={ys['train'].size}", flush=True)
            continue
        for kind in ("ridge", "mlp"):
            predict = _fit_reg(Xs["train"], ys["train"], seed, kind)
            block = {}
            for split in ("train", "val", "test"):
                n = int(ys[split].size)
                if n == 0:
                    block[split] = {"r2": None, "n": 0}
                    continue
                pred = predict(Xs[split])
                block[split] = {"r2": _r2(ys[split], pred), "n": n}
            late[target][kind] = block
            val_r = block["val"]["r2"]
            te_r = block["test"]["r2"]
            val_s = "nan" if val_r is None else f"{val_r:.4f}"
            te_s = "nan" if te_r is None else f"{te_r:.4f}"
            print(f"[d023] K={k} 1b {target} {kind} val_R2={val_s} test_R2={te_s}", flush=True)

    best_in = max(id_in.values())
    early_tests = [v["test"] for v in id_early.values() if v["test"] == v["test"]]
    best_early_te = max(early_tests) if early_tests else float("nan")
    val_r2s = []
    for target in late:
        for kind in late[target]:
            r2 = late[target][kind]["val"]["r2"]
            if r2 is not None:
                val_r2s.append(float(r2))
    best_val_r2 = max(val_r2s) if val_r2s else float("nan")
    late_pass = bool(best_val_r2 == best_val_r2 and best_val_r2 >= LATE_R2_BAR)
    id_pass = bool(best_early_te == best_early_te and best_early_te >= TRACK_TEST_BAR)
    return {
        "k": k,
        "feature_dim": 3 * k,
        "min_frames": min_frames,
        "length_rule": f"exclude n_frames < {min_frames} (K+15)" if min_frames == k + 15 else f"exclude n_frames < {min_frames}",
        "n_usable": n_tracks,
        "chance_1a": chance,
        "usable_by_split": usable_counts,
        "length_usable": {
            "min": int(min(lengths)),
            "median": float(np.median(lengths)),
            "max": int(max(lengths)),
        },
        "n_excluded": len(excluded),
        "excluded_by_split": excluded_counts,
        "excluded_tracks": excluded,
        "n_tracks_single_early_window": n_single_window,
        "official_in_sample_acc": id_in,
        "early_window": id_early,
        "late_stage": late,
        "best_official_in_sample_acc": best_in,
        "best_early_window_test_acc": best_early_te,
        "best_val_r2": best_val_r2,
        "gate_late_r2": late_pass,
        "gate_track_id_test": id_pass,
        "gate_pass": bool(late_pass or id_pass),
        "d019_1a_would_succeed": bool(
            best_in >= D019_INSAMPLE_BAR or (
                best_early_te == best_early_te and best_early_te >= D019_EARLY_BAR
            )
        ),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=REPO / "figures" / "encoder_probes" / "d023")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ks", type=int, nargs="+", default=list(KS))
    args = p.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    parquet = _parquet()
    git = _git_status(REPO)
    rows, meta = _load_rows(parquet)
    print(
        f"[d023] loaded={meta['n_loaded']} official={meta['n_official_split']} {LABEL}",
        flush=True,
    )
    # Unfiltered K=3 is a protocol check against D-019. It is not a gate arm.
    protocol = _probe_k(rows, k=3, seed=args.seed, min_frames=3)
    protocol["role"] = "D-019 reproduction check; length filter off; not a gate arm"
    arms = []
    for k in args.ks:
        arms.append(_probe_k(rows, k=k, seed=args.seed, min_frames=k + 15))
    passing = [a["k"] for a in arms if a.get("gate_pass")]
    verdict = "PHASE_B" if passing else "CEILING_CLOSE"
    payload = {
        "label": LABEL,
        "git_hash": git["git_hash"],
        "git_dirty": git["git_dirty"],
        "seed": args.seed,
        "parquet": str(parquet),
        "split": meta,
        "gate": {
            "late_phenotype_val_r2": LATE_R2_BAR,
            "track_id_early_window_test_acc": TRACK_TEST_BAR,
            "rule": "Phase B iff some K has best val R2 >= 0.20 or best early-window test acc >= 0.20",
            "passing_k": passing,
            "verdict": verdict,
        },
        "protocol_check_k3_unfiltered": {
            "n_tracks": protocol["n_usable"],
            "best_early_window_test_acc": protocol["best_early_window_test_acc"],
            "early_window": protocol["early_window"],
            "best_val_r2": protocol["best_val_r2"],
            "late_stage_val": {
                t: {knd: protocol["late_stage"][t][knd]["val"] for knd in protocol["late_stage"][t]}
                for t in protocol["late_stage"]
            },
            "official_in_sample_acc": protocol["official_in_sample_acc"],
            "role": protocol["role"],
            "d019_reference": {
                "early_test_logreg": 0.050,
                "early_test_mlp": 0.118,
                "n_test": 440,
                "val_r2_final_size_ridge": -1.58,
                "val_r2_final_size_mlp": -12.7,
                "val_r2_t_max_ridge": -0.54,
                "val_r2_t_max_mlp": -17.7,
            },
        },
        "arms": arms,
        "verdict": verdict,
    }
    dest = out / "probe_k.json"
    dest.write_text(json.dumps(payload, indent=2))
    print(f"[d023] {verdict} passing_k={passing} wrote {dest}", flush=True)


if __name__ == "__main__":
    main()
