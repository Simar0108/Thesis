"""GA3+ versus GA3- pooled Gompertz on the ten H2 species.

Digit 4 of tray_id is the inferred map in research/log/d020design.md.
The 24 h median-bin fit is the same function as the species
identifiability check. A species with fewer than 10 usable tracks in
either stratum is counted and not fit.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
INCLUDED = (
    "AGRRE", "ALOMY", "ARTVU", "CHEAL", "ECHCG",
    "GALAP", "POAAN", "SOLNI", "SORFR", "STEME",
)
TRAIN_ONLY_PLUS = {"ALOMY", "ECHCG"}
MIN_STRATUM = 10


def _fit_mod():
    path = REPO / "eval" / "fit_growth_curves_d024.py"
    spec = importlib.util.spec_from_file_location("d024fit", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ga3(tray_id: int) -> str:
    digit = f"{int(tray_id):06d}"[3]
    if digit == "8":
        return "minus"
    if digit == "9":
        return "plus"
    return f"unknown:{digit}"


def _usable(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "valid_track" in df.columns:
        df = df[df["valid_track"].astype(bool)]
    counts = df.groupby("track_id").size()
    return df[df["track_id"].isin(counts[counts >= 15].index)].copy()


def _series(df: pd.DataFrame, column: str) -> list[tuple[np.ndarray, np.ndarray]]:
    out = []
    for _, grp in df.groupby("track_id"):
        grp = grp.dropna(subset=["time_since_germination_hours", column])
        if len(grp) < 8:
            continue
        t = grp["time_since_germination_hours"].to_numpy(dtype=float)
        y = grp[column].to_numpy(dtype=float) / 4.0
        out.append((t, y))
    return out


def _describe(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"n_tracks": 0, "median_frames": None, "median_of_median_w": None, "median_of_max_w": None,
                "median_of_median_h": None, "median_of_max_h": None}
    g = df.groupby("track_id")
    return {
        "n_tracks": int(g.ngroups),
        "median_frames": float(g.size().median()),
        "median_of_median_w": float((g["width"].median() / 4.0).median()),
        "median_of_max_w": float((g["width"].max() / 4.0).median()),
        "median_of_median_h": float((g["height"].median() / 4.0).median()),
        "median_of_max_h": float((g["height"].max() / 4.0).median()),
    }


def _median_curve(series, width: float = 24.0):
    bins, values = [], []
    for t, y in series:
        bins.append(np.floor(np.asarray(t, dtype=float) / width) * width)
        values.append(np.asarray(y, dtype=float))
    frame = pd.DataFrame({"b": np.concatenate(bins), "y": np.concatenate(values)})
    grouped = frame.groupby("b", sort=True)["y"].median()
    return grouped.index.to_numpy(dtype=float), grouped.to_numpy(dtype=float)


def _fit_stratum(fit, df: pd.DataFrame) -> dict:
    out = {}
    for channel, column in (("sigma_w", "width"), ("sigma_h", "height")):
        curves = _series(df, column)
        if len(curves) < 8:
            out[channel] = {"ok": False, "n_series": len(curves)}
            continue
        t_med, y_med = _median_curve(curves)
        rec = fit(t_med, y_med)
        rec["n_series"] = len(curves)
        out[channel] = rec
    return out


def main() -> None:
    import sys
    sys.path.insert(0, str(REPO))
    # Reuse the sensitivity fitter's bounds by calling d024 through a local wrapper.
    d024 = _fit_mod()

    def fit_median(t, y):
        t = np.asarray(t, dtype=float)
        y = np.asarray(y, dtype=float)
        order = np.argsort(t, kind="mergesort")
        t, y = t[order], y[order]
        keep = np.ones(t.size, dtype=bool)
        if t.size:
            keep[1:] = t[1:] > t[:-1]
        t, y = t[keep], y[keep]
        if t.size < 8:
            return {"ok": False, "n": int(t.size)}
        lo, hi, starts, k_hi = d024._pack_bounds("gompertz", t, y)
        popt, err = d024._fit(d024.gompertz, t, y, starts, lo, hi)
        if popt is None:
            return {"ok": False, "n": int(t.size), "error": err}
        ymax = float(np.max(y))
        k_value = float(popt[0])
        return {
            "ok": True,
            "n": int(t.size),
            "K": k_value,
            "ymax": ymax,
            "ratio": k_value / ymax if ymax > 0 else float("nan"),
            "on_floor": bool(k_value <= float(lo[0]) * 1.001),
            "on_ceiling": bool(k_value >= 0.98 * float(k_hi)),
            "r_per_day": float(popt[1]) * 24.0,
            "lambda_h": float(popt[2]),
        }

    rows = []
    for species in INCLUDED:
        raw = pd.read_parquet(
            REPO / "data" / "h2_extract" / f"{species}.parquet",
            columns=["track_id", "tray_id", "width", "height", "time_since_germination_hours", "valid_track"],
        )
        df = _usable(raw)
        df["ga3"] = df["tray_id"].map(lambda t: _ga3(int(t)))
        strata = {}
        for name in ("minus", "plus"):
            part = df[df["ga3"] == name]
            info = _describe(part)
            strata[name] = info
        n_minus = strata["minus"]["n_tracks"]
        n_plus = strata["plus"]["n_tracks"]
        powered = n_minus >= MIN_STRATUM and n_plus >= MIN_STRATUM
        fits = {}
        if powered:
            for name in ("minus", "plus"):
                fits[name] = _fit_stratum(fit_median, df[df["ga3"] == name])
        rows.append({
            "species": species,
            "n_minus": n_minus,
            "n_plus": n_plus,
            "underpowered": not powered,
            "plus_is_train_only": species in TRAIN_ONLY_PLUS,
            "describe": strata,
            "fits": fits,
        })
        print(f"[ga3] {species} minus={n_minus} plus={n_plus} fit={powered}", flush=True)
        del raw, df
    out = REPO / "checkpoints" / "h2_ga3" / "effects.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows) + "\n")
    print(f"[ga3] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
