"""D-024 Phase A: offline growth-curve battery on the H1 100 tracks.

No training. Forms: Verhulst, Gompertz, Yin beta-sigmoid, Liu NSG.
Each form is fit twice: full series (parameter reference, in-sample R2)
and prefix-60 only (held-out tail MSE/MAE). Selection uses the tail.

Size is sigma = bbox/4 (px). Time is hours since germination.
"""

from __future__ import annotations

import json
import sys
from multiprocessing import Pool, cpu_count
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "figures" / "d024"
MIN_OBS = 15
PREFIX_FRAC = 0.6
K_HI_MULT = 12.0
R2_POOR = 0.80
EARLY_FRAC = 0.40
DECLINE_FRAC = 0.15
MIN_PREFIX = 8
MIN_TAIL = 4


def _parquet() -> Path:
    for p in (REPO / "metrics_with_features.parquet", REPO / "Thesis" / "metrics_with_features.parquet"):
        if p.is_file():
            return p
    raise FileNotFoundError("metrics_with_features.parquet")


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


def select_h1_ids(df: pd.DataFrame):
    """Same rule as ode.train_baselines.select_discrete_tracks (100, 15, 0.15, 0.15)."""
    if "valid_track" in df.columns:
        df = df[df["valid_track"]]
    counts = df.groupby("track_id").size()
    counts = counts[counts >= MIN_OBS]
    top_ids = counts.nlargest(100).index.tolist()
    n_train, n_val, n_test = _resolve_split_sizes(len(top_ids), 0.15, 0.15)
    sorted_ids = counts.loc[top_ids].sort_values(ascending=True).index.tolist()
    val_ids = sorted_ids[:n_val]
    test_ids = sorted_ids[n_val : n_val + n_test]
    train_ids = sorted_ids[n_val + n_test :]
    return train_ids, val_ids, test_ids


def logistic(t, K, r, lam):
    z = np.clip(-r * (np.asarray(t, dtype=float) - lam), -60.0, 60.0)
    return K / (1.0 + np.exp(z))


def gompertz(t, K, r, lam):
    z = np.clip(-r * (np.asarray(t, dtype=float) - lam), -60.0, 60.0)
    return K * np.exp(-np.exp(z))


def beta_sigmoid(t, w_max, t_m, delta):
    """Yin et al. 2003 three-parameter beta sigmoid. t_e = t_m + delta.

    w = 0 for t <= 0, w_max for t >= t_e, otherwise
    w_max * (1 + (t_e - t)/(t_e - t_m)) * (t/t_e)**(t_e/(t_e - t_m)).
    """
    t = np.asarray(t, dtype=float)
    t_e = t_m + delta
    out = np.full(t.shape, np.nan, dtype=float)
    if not np.isfinite(w_max) or delta <= 1.0 or t_e <= 1.0 or t_m <= 0.0:
        return np.full(t.shape, 1e6, dtype=float)
    ratio = t_e / delta
    out[t <= 0.0] = 0.0
    out[t >= t_e] = w_max
    mid = (t > 0.0) & (t < t_e)
    if np.any(mid):
        tt = t[mid]
        out[mid] = w_max * (1.0 + (t_e - tt) / delta) * np.power(tt / t_e, ratio)
    return out


def _nsg_F(t, tb, te, k):
    """Antiderivative of (t-tb)^2 * (1 - exp(k(t-te)))^2, up to the c^2 factor."""
    t = np.asarray(t, dtype=float)
    s = t - tb
    a1 = k
    a2 = 2.0 * k

    def piece(a):
        expo = np.exp(np.clip(a * (t - te), -80.0, 40.0))
        return expo * (s * s / a - 2.0 * s / (a * a) + 2.0 / (a ** 3))

    return (s ** 3) / 3.0 - 2.0 * piece(a1) + piece(a2)


def nsg_curve(t, c_sq, k, tb, delta):
    """Liu et al. 2018 NSG. Rate is the squared Ratkowsky factor on (t_b, t_e).

    t_e = t_b + delta. w(t_b) = 0, w is flat at w(t_e) after t_e.
    """
    t = np.asarray(t, dtype=float)
    te = tb + delta
    if c_sq <= 0.0 or k <= 1e-8 or delta <= 1.0:
        return np.full(t.shape, 1e6, dtype=float)
    f_b = float(_nsg_F(np.array([tb]), tb, te, k)[0])
    f_e = float(_nsg_F(np.array([te]), tb, te, k)[0])
    w_end = c_sq * (f_e - f_b)
    out = np.empty(t.shape, dtype=float)
    out[t <= tb] = 0.0
    out[t >= te] = w_end
    mid = (t > tb) & (t < te)
    if np.any(mid):
        out[mid] = c_sq * (_nsg_F(t[mid], tb, te, k) - f_b)
    return out


def _self_test() -> None:
    tb, te, k, c_sq = 10.0, 80.0, 0.05, 1e-4
    grid = np.linspace(tb, te, 400)
    pred = nsg_curve(grid, c_sq, k, tb, te - tb)
    s = grid - tb
    rate = c_sq * s ** 2 * (1.0 - np.exp(k * (grid - te))) ** 2
    num = np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(grid))
    if not np.isfinite(pred).all():
        raise RuntimeError("NSG self-test produced non-finite values")
    err = float(np.max(np.abs(pred[1:] - num)))
    scale = float(np.max(np.abs(num))) + 1e-12
    if err / scale > 1e-3:
        raise RuntimeError(f"NSG integral mismatch rel={err / scale:.3e}")
    # Beta endpoint constraints.
    tt = np.array([0.0, 20.0, 50.0])
    bb = beta_sigmoid(tt, 10.0, 20.0, 30.0)
    if abs(bb[0]) > 1e-8 or abs(bb[2] - 10.0) > 1e-6:
        raise RuntimeError(f"beta endpoints failed: {bb}")


def _r2(y, pred) -> float:
    if not np.isfinite(pred).all():
        return float("nan")
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    if ss_tot < 1e-8:
        return float("nan")
    return 1.0 - ss_res / ss_tot


def _fit(fn, t, y, starts, lo, hi):
    lo_a = np.asarray(lo, dtype=float)
    hi_a = np.asarray(hi, dtype=float)
    y = np.asarray(y, dtype=float)
    best = None
    best_sse = np.inf
    err = ""

    def resid(p):
        pred = fn(t, *p)
        if pred.shape != y.shape or not np.isfinite(pred).all():
            return np.full(y.shape, 1e3)
        return pred - y

    for p0 in starts:
        p0c = np.minimum(np.maximum(np.asarray(p0, dtype=float), lo_a + 1e-8), hi_a - 1e-8)
        try:
            res = least_squares(
                resid, p0c, bounds=(lo_a, hi_a), method="trf",
                max_nfev=40, ftol=1e-8, xtol=1e-8, gtol=1e-8,
            )
        except Exception as exc:
            err = str(exc)
            continue
        sse = float(np.dot(res.fun, res.fun))
        if sse < best_sse and np.isfinite(sse):
            best_sse = sse
            best = res.x.copy()
    if best is None:
        return None, err
    return best, ""


def _pack_bounds(family: str, t: np.ndarray, y: np.ndarray):
    ymax = float(np.max(y))
    t0 = float(t[0])
    t1 = float(t[-1])
    span = max(t1 - t0, 1.0)
    k_lo = max(ymax * 0.8, 1.0)
    k_hi = max(ymax * K_HI_MULT, ymax + 50.0, k_lo + 1.0)
    half = float(np.min(y) + 0.5 * (ymax - np.min(y)))
    cross = t[y >= half]
    t_half = float(cross[0]) if cross.size else 0.5 * (t0 + t1)
    if family in ("verhulst", "gompertz"):
        lo = (k_lo, 1e-6, t0 - 3000.0)
        hi = (k_hi, 0.1, t1 + 5000.0)
        starts = [
            (min(max(1.5 * ymax, k_lo + 0.1), k_hi * 0.9), 0.003, t_half),
            (min(max(3.0 * ymax, k_lo + 0.1), k_hi * 0.9), 0.001, 0.5 * (t0 + t1)),
            (min(max(1.05 * ymax, k_lo + 0.1), k_hi * 0.5), 0.01, t0),
        ]
        return lo, hi, starts, k_hi
    if family == "beta":
        # (w_max, t_m, delta), t_e = t_m + delta
        lo = (k_lo, 1.0, 24.0)
        hi = (k_hi, max(t1, t0) + 4000.0, max(8000.0, 3.0 * span))
        tm0 = float(np.clip(t_half, lo[1] + 1.0, hi[1] - 1.0))
        d0 = float(np.clip(max(48.0, t1 - tm0 + 24.0), 25.0, hi[2] - 1.0))
        starts = [
            (min(max(1.2 * ymax, k_lo + 0.1), k_hi * 0.9), tm0, d0),
            (min(max(2.0 * ymax, k_lo + 0.1), k_hi * 0.9), max(tm0 * 0.7, 2.0), d0 * 1.4),
            (min(max(1.05 * ymax, k_lo + 0.1), k_hi * 0.5), min(t0, hi[1] - 1), max(span, 48.0)),
        ]
        return lo, hi, starts, k_hi
    # NSG: (c_sq, k, t_b, delta)
    lo = (1e-14, 1e-4, t0 - 4000.0, 24.0)
    hi = (1e-2, 0.5, t1 - 1.0, max(8000.0, 3.0 * span))
    tb0 = float(np.clip(min(0.0, t0 - 24.0), lo[2] + 1.0, hi[2] - 1.0))
    d0 = float(np.clip(max(48.0, t1 - tb0 + 48.0), 25.0, hi[3] - 1.0))
    # Scale c_sq so w(t_e) is near ymax.
    probe = nsg_curve(np.array([tb0 + d0]), 1.0, 0.01, tb0, d0)
    base = float(probe[0]) if np.isfinite(probe[0]) and probe[0] > 1e-8 else 1.0
    c0 = float(np.clip(1.2 * ymax / base, lo[0] * 10, hi[0] * 0.5))
    starts = [
        (c0, 0.01, tb0, d0),
        (c0 * 0.3, 0.05, t0 - 48.0, max(span, 48.0)),
        (min(c0 * 3.0, hi[0] * 0.5), 0.002, tb0, min(d0 * 1.5, hi[3] * 0.9)),
    ]
    return lo, hi, starts, k_hi


FORMS = {
    "verhulst": logistic,
    "gompertz": gompertz,
    "beta": beta_sigmoid,
    "nsg": nsg_curve,
}


def _params(family: str, popt) -> dict:
    nan = float("nan")
    out = {
        "K_px": nan, "r_per_h": nan, "lambda_inf_h": nan, "lambda_zw_h": nan,
        "t_m_h": nan, "t_e_h": nan, "t_b_h": nan, "c_sq": nan, "k_per_h": nan,
        "delta_h": nan,
    }
    if family == "verhulst":
        K, r, lam = [float(v) for v in popt]
        out.update(K_px=K, r_per_h=r, lambda_inf_h=lam, lambda_zw_h=lam - 2.0 / r)
    elif family == "gompertz":
        K, r, lam = [float(v) for v in popt]
        out.update(K_px=K, r_per_h=r, lambda_inf_h=lam, lambda_zw_h=lam - 1.0 / r)
    elif family == "beta":
        w_max, t_m, delta = [float(v) for v in popt]
        out.update(K_px=w_max, t_m_h=t_m, delta_h=delta, t_e_h=t_m + delta)
    else:
        c_sq, k, tb, delta = [float(v) for v in popt]
        te = tb + delta
        w_end = float(nsg_curve(np.array([te]), c_sq, k, tb, delta)[0])
        out.update(K_px=w_end, t_b_h=tb, delta_h=delta, t_e_h=te, c_sq=c_sq, k_per_h=k)
    return out


def _shape_flags(t: np.ndarray, y: np.ndarray) -> dict:
    from scipy.signal import find_peaks, savgol_filter

    span = float(t[-1] - t[0])
    yrange = float(np.max(y) - np.min(y))
    imax = int(np.argmax(y))
    t_peak_frac = float((t[imax] - t[0]) / span) if span > 1.0 else float("nan")
    end_drop = float((np.max(y) - y[-1]) / yrange) if yrange > 1e-6 else 0.0
    end_decline = bool(imax < len(y) - 1 and end_drop >= DECLINE_FRAC)
    early = bool(end_decline and np.isfinite(t_peak_frac) and t_peak_frac <= EARLY_FRAC)
    spurt = False
    n_peaks = 0
    if span > 48.0 and len(t) >= 9:
        grid = np.arange(t[0], t[-1], 6.0)
        if grid.size >= 9:
            yg = np.interp(grid, t, y)
            win = min(9, (len(yg) // 2) * 2 - 1)
            if win >= 5:
                dy = savgol_filter(yg, window_length=win, polyorder=2, deriv=1, delta=6.0)
                prom = 0.30 * float(np.max(dy)) if np.max(dy) > 0 else 0.0
                if prom > 0:
                    peaks, _ = find_peaks(dy, height=prom)
                    n_peaks = int(peaks.size)
                    if peaks.size >= 2:
                        order = peaks[np.argsort(dy[peaks])[::-1]]
                        a, b = sorted((int(order[0]), int(order[1])))
                        gap = (grid[b] - grid[a]) / span
                        valley = float(np.min(dy[a : b + 1]))
                        smaller = float(min(dy[a], dy[b]))
                        spurt = bool(gap >= 0.20 and valley <= 0.50 * smaller)
    return {
        "t_span_h": span,
        "y_max": float(np.max(y)),
        "y_min": float(np.min(y)),
        "t_peak_frac": t_peak_frac,
        "end_drop_frac": end_drop,
        "end_decline": end_decline,
        "early_overshoot": early,
        "vegetative_spurt": spurt,
        "n_growth_peaks": n_peaks,
    }


def _quant(s: pd.Series) -> dict:
    x = s.to_numpy(dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"n": 0}
    return {
        "n": int(x.size),
        "mean": float(np.mean(x)),
        "p10": float(np.percentile(x, 10)),
        "p50": float(np.percentile(x, 50)),
        "p90": float(np.percentile(x, 90)),
    }


def _fit_one_series(task: tuple) -> list[dict]:
    tid, split, ch, tt, yy = task
    tt = np.asarray(tt, dtype=float)
    yy = np.asarray(yy, dtype=float)
    shape = _shape_flags(tt, yy)
    cut = float(tt[0] + PREFIX_FRAC * (tt[-1] - tt[0]))
    pref = tt <= cut + 1e-9
    tail = ~pref
    rows = []
    for family, fn in FORMS.items():
        lo, hi, starts, k_hi = _pack_bounds(family, tt, yy)
        popt, err = _fit(fn, tt, yy, starts, lo, hi)
        rec = {
            "track_id": int(tid),
            "split": split,
            "channel": ch,
            "family": family,
            "n_frames": int(tt.size),
            "n_prefix": int(pref.sum()),
            "n_tail": int(tail.sum()),
            **shape,
            "ok": popt is not None,
            "k_hi": float(k_hi),
            "error": err,
        }
        if popt is None:
            rec.update(
                K_px=np.nan, r_per_h=np.nan, r_per_day=np.nan,
                lambda_inf_h=np.nan, lambda_zw_h=np.nan,
                t_m_h=np.nan, t_e_h=np.nan, t_b_h=np.nan,
                c_sq=np.nan, k_per_h=np.nan, delta_h=np.nan,
                r2_insample=np.nan, rmse_insample=np.nan,
                k_at_bound=False, poor_r2=False,
                tail_mse=np.nan, tail_rmse=np.nan, tail_mae=np.nan, tail_r2=np.nan,
                tail_ok=False,
            )
        else:
            pars = _params(family, popt)
            pred = fn(tt, *popt)
            r2 = _r2(yy, pred)
            k_at = bool(np.isfinite(pars["K_px"]) and pars["K_px"] >= 0.98 * k_hi)
            rec.update(pars)
            rec["r_per_day"] = (
                float(pars["r_per_h"] * 24.0) if np.isfinite(pars["r_per_h"]) else float("nan")
            )
            rec["r2_insample"] = r2
            rec["rmse_insample"] = float(np.sqrt(np.mean((pred - yy) ** 2)))
            rec["k_at_bound"] = k_at
            rec["poor_r2"] = bool(np.isfinite(r2) and r2 < R2_POOR)
            if int(pref.sum()) >= MIN_PREFIX and int(tail.sum()) >= MIN_TAIL:
                lo_p, hi_p, starts_p, _ = _pack_bounds(family, tt[pref], yy[pref])
                p_pref, _ = _fit(fn, tt[pref], yy[pref], starts_p, lo_p, hi_p)
            else:
                p_pref = None
            if p_pref is None:
                rec.update(
                    tail_mse=np.nan, tail_rmse=np.nan, tail_mae=np.nan,
                    tail_r2=np.nan, tail_ok=False,
                )
            else:
                pred_tail = fn(tt[tail], *p_pref)
                if not np.isfinite(pred_tail).all():
                    rec.update(
                        tail_mse=np.nan, tail_rmse=np.nan, tail_mae=np.nan,
                        tail_r2=np.nan, tail_ok=False,
                    )
                else:
                    resid = yy[tail] - pred_tail
                    mse = float(np.mean(resid ** 2))
                    rec.update(
                        tail_mse=mse,
                        tail_rmse=float(np.sqrt(mse)),
                        tail_mae=float(np.mean(np.abs(resid))),
                        tail_r2=_r2(yy[tail], pred_tail),
                        tail_ok=True,
                    )
        rows.append(rec)
    return rows


def main() -> None:
    _self_test()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    parquet = _parquet()
    raw = pd.read_parquet(parquet)
    train_ids, val_ids, test_ids = select_h1_ids(raw)
    split_of = {int(i): "train" for i in train_ids}
    split_of.update({int(i): "val" for i in val_ids})
    split_of.update({int(i): "test" for i in test_ids})
    print(
        f"[d024] tracks train/val/test {len(train_ids)}/{len(val_ids)}/{len(test_ids)}",
        flush=True,
    )
    df = raw[raw["track_id"].isin(split_of)].copy()
    if "valid_track" in df.columns:
        df = df[df["valid_track"]].copy()

    tasks = []
    for tid, grp in df.groupby("track_id"):
        g = grp.sort_values("time_since_germination_hours")
        t_all = g["time_since_germination_hours"].to_numpy(dtype=float)
        channels = {
            "sigma_w": g["width"].to_numpy(dtype=float) / 4.0,
            "sigma_h": g["height"].to_numpy(dtype=float) / 4.0,
        }
        for ch, y_all in channels.items():
            finite = np.isfinite(t_all) & np.isfinite(y_all)
            tt, yy = t_all[finite], np.clip(y_all[finite], 1e-3, None)
            _, uniq = np.unique(tt, return_index=True)
            order = np.sort(uniq)
            tt, yy = tt[order], yy[order]
            if tt.size < MIN_OBS:
                continue
            tasks.append((int(tid), split_of[int(tid)], ch, tt, yy))
    n_workers = min(8, max(1, cpu_count() - 1))
    print(f"[d024] series={len(tasks)} workers={n_workers}", flush=True)
    rows = []
    with Pool(n_workers) as pool:
        for i, batch in enumerate(pool.imap_unordered(_fit_one_series, tasks, chunksize=4), start=1):
            rows.extend(batch)
            if i % 20 == 0 or i == len(tasks):
                print(f"[d024] {i}/{len(tasks)} series", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(OUT_DIR / "curve_fits.csv", index=False)

    summary = {
        "n_tracks": int(table.track_id.nunique()),
        "n_train": len(train_ids),
        "n_val": len(val_ids),
        "n_test": len(test_ids),
        "prefix_frac": PREFIX_FRAC,
        "selection_metric": "median tail_mse on prefix-60 fit, scored on the held-out tail",
        "forms": {
            "verhulst": "K / (1 + exp(-r (t - lambda_inf))); 3 params; explicit K",
            "gompertz": "K * exp(-exp(-r (t - lambda_inf))); 3 params; explicit K",
            "beta": "Yin et al. 2003 beta sigmoid; (w_max, t_m, t_e); 3 params; explicit w_max",
            "nsg": "Liu et al. 2018 Sci Rep NSG; (c^2, k, t_b, t_e); 4 params; w(t_e) calculated",
        },
    }
    rank_rows = []
    for family in FORMS:
        sub = table[table.family == family]
        block = {
            "n_ok": int(sub.ok.sum()),
            "n_tail_ok": int(sub.tail_ok.sum()),
            "r2_insample": _quant(sub.r2_insample),
            "tail_mse": _quant(sub.tail_mse),
            "tail_mae": _quant(sub.tail_mae),
            "K_px": _quant(sub.K_px),
            "frac_k_at_bound": float(sub.k_at_bound.mean()) if len(sub) else float("nan"),
            "frac_poor_r2": float(sub.poor_r2.mean()) if len(sub) else float("nan"),
        }
        for ch in ("sigma_w", "sigma_h"):
            chs = sub[sub.channel == ch]
            block[ch] = {
                "r2_insample": _quant(chs.r2_insample),
                "tail_mse": _quant(chs.tail_mse),
                "tail_mae": _quant(chs.tail_mae),
                "K_px": _quant(chs.K_px),
                "r_per_day": _quant(chs.r_per_day),
                "lambda_zw_h": _quant(chs.lambda_zw_h),
                "frac_k_at_bound": float(chs.k_at_bound.mean()) if len(chs) else float("nan"),
            }
        summary[family] = block
        rank_rows.append({
            "family": family,
            "median_r2_insample": block["r2_insample"].get("p50"),
            "median_tail_mse": block["tail_mse"].get("p50"),
            "median_tail_mae": block["tail_mae"].get("p50"),
        })
    summary["rank"] = rank_rows
    shape = table[table.family == "verhulst"]
    summary["shape"] = {
        "early_overshoot_either": int(shape.loc[shape.early_overshoot, "track_id"].nunique()),
        "early_overshoot_sigma_w": int(shape.loc[(shape.channel == "sigma_w") & shape.early_overshoot, "track_id"].nunique()),
        "early_overshoot_sigma_h": int(shape.loc[(shape.channel == "sigma_h") & shape.early_overshoot, "track_id"].nunique()),
        "spurt_either": int(shape.loc[shape.vegetative_spurt, "track_id"].nunique()),
        "spurt_sigma_w": int(shape.loc[(shape.channel == "sigma_w") & shape.vegetative_spurt, "track_id"].nunique()),
        "spurt_sigma_h": int(shape.loc[(shape.channel == "sigma_h") & shape.vegetative_spurt, "track_id"].nunique()),
        "end_decline_either": int(shape.loc[shape.end_decline, "track_id"].nunique()),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    print(f"[d024] wrote {OUT_DIR / 'curve_fits.csv'}", flush=True)


if __name__ == "__main__":
    main()
