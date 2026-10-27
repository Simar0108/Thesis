"""D-026 own-timestamps rescore and the declared three-track decomposition.

The authoritative call is eval.evaluate_h2._score with batch size 1.
Shared-grid numbers are reproduced only for the three declared tracks.
Nothing under checkpoints/ is written.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

from ode._pyc_bootstrap import bootstrap

bootstrap()

import numpy as np
import torch

from ode.data.transforms import GaussianStateTransformer
from ode.train_baselines import BaselineLightning
from ode.train_h2 import LOSO, REPO, load_frames
from ode.train_h2_fewshot import EXPECTED_TEST, _subset
from ode.train_multi import MultiTrackLightning
from eval.evaluate_h2 import SIZE, _coverage, _loader, _score
from eval.h2_persistence import CONTEXT

OUT = REPO / "figures" / "d026"


def _fit(frames):
    return GaussianStateTransformer(sigma_mode="z_score").fit(frames["train"])


def _load_ode(path: Path, transformer, device: torch.device) -> MultiTrackLightning:
    module = MultiTrackLightning.load_from_checkpoint(path, map_location=device)
    module.model.set_sigma_stats(
        transformer._mean_sigma_w, transformer._std_sigma_w,
        transformer._mean_sigma_h, transformer._std_sigma_h,
    )
    module.eval()
    return module


def _post_mse(curves: dict) -> dict:
    sse = 0.0
    n = 0
    for row in curves.values():
        err = row["pred"][CONTEXT:] - row["true"][CONTEXT:]
        if err.size == 0:
            continue
        sse += float(np.square(err).sum())
        n += int(err.size)
    return {"post_context_mse": sse / max(n, 1), "n_post": n}


def _own(module, frame, transformer) -> dict:
    summary, per_track, curves = _score(module, _loader(frame, transformer, batch_size=1))
    summary.update(_post_mse(curves))
    return {"summary": summary, "per_track": per_track, "curves": curves}


def _seeds(root: Path, frame, transformer, device, allow_incomplete: bool) -> list[dict]:
    rows = []
    for seed in range(5):
        ckpt = root / f"seed{seed}" / "best.ckpt"
        complete = (root / f"seed{seed}" / "COMPLETE").is_file()
        if not ckpt.is_file() or not (complete or allow_incomplete):
            rows.append({"seed": seed, "status": "missing"})
            continue
        module = _load_ode(ckpt, transformer, device)
        scored = _own(module, frame, transformer)
        rows.append({
            "seed": seed,
            "status": "scored" if complete else "scored_without_complete",
            "summary": scored["summary"],
            "per_track": scored["per_track"],
            "curves": scored["curves"],
        })
        del module
        print(
            f"[d026] {root.parent.name}/{root.name} seed {seed} "
            f"mse={scored['summary']['mse']:.4f} mae={scored['summary']['mae']:.4f} "
            f"post={scored['summary']['post_context_mse']:.4f}",
            flush=True,
        )
    return rows


def _aggregate(rows: list[dict]) -> dict:
    scored = [r for r in rows if r["status"] in ("scored", "scored_without_complete")]
    if not scored:
        raise SystemExit("REFUSE: no scored seeds")
    curves = [r["curves"] for r in scored]
    payload = {
        "n_scored": len(scored),
        "mse_mean": float(np.mean([r["summary"]["mse"] for r in scored])),
        "mae_mean": float(np.mean([r["summary"]["mae"] for r in scored])),
        "post_mse_mean": float(np.mean([r["summary"]["post_context_mse"] for r in scored])),
        "mse_min": float(np.min([r["summary"]["mse"] for r in scored])),
        "mse_max": float(np.max([r["summary"]["mse"] for r in scored])),
        "n_size": int(scored[0]["summary"]["n_size"]),
        "n_tracks": int(scored[0]["summary"]["n_tracks"]),
        "coverage": _coverage(curves),
        "seeds": [],
    }
    by_track: dict[int, list[float]] = {}
    for r in scored:
        payload["seeds"].append({
            "seed": r["seed"],
            "status": r["status"],
            "mse": r["summary"]["mse"],
            "mae": r["summary"]["mae"],
            "post_context_mse": r["summary"]["post_context_mse"],
            "n_size": r["summary"]["n_size"],
            "n_tracks": r["summary"]["n_tracks"],
        })
        for track in r["per_track"]:
            by_track.setdefault(int(track["track_id"]), []).append(float(track["mse"]))
    means = {tid: float(np.mean(vals)) for tid, vals in by_track.items() if len(vals) == len(scored)}
    ordered = sorted(means.items(), key=lambda item: item[1], reverse=True)
    payload["median_track_mse"] = float(np.median(list(means.values()))) if means else None
    payload["worst_five"] = [{"track_id": tid, "mse": mse} for tid, mse in ordered[:5]]
    return payload


def _write(name: str, payload: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    path.write_text(json.dumps(payload) + "\n")
    print(f"[d026] wrote {path}", flush=True)


def score_ode_arm(holdout: str, arm: str, device: torch.device) -> None:
    frames = load_frames(holdout)
    transformer = _fit(frames)
    spec = {
        "base": (REPO / "checkpoints" / "h2" / f"loso_{holdout}", False),
        "lawinit": (REPO / "checkpoints" / "h2_lawinit" / f"loso_{holdout}", True),
        "expansion": (REPO / "checkpoints" / "h2_expanded" / f"loso_{holdout}", False),
    }[arm]
    root, allow_incomplete = spec
    held = _seeds(root, frames["heldout"], transformer, device, allow_incomplete)
    if any(row["status"] == "missing" for row in held):
        raise SystemExit(f"REFUSE: {arm} {holdout} is missing a seed")
    payload = {"holdout": holdout, "arm": arm, "heldout": _aggregate(held)}
    if arm == "base":
        indist = _seeds(root, frames["test"], transformer, device, allow_incomplete)
        payload["indist"] = _aggregate(indist)
        ref = REPO / "figures" / "h2_sparsity" / f"loso_{holdout}_pertrack_full.json"
        if ref.is_file():
            prior = json.loads(ref.read_text())
            payload["job_30833178_all"] = prior["ode_all_mean"]
            payload["job_30833178_post"] = prior["ode_post_mean"]
    for row in held:
        row.pop("curves", None)
    _write(f"{arm}_{holdout}.json", payload)


def score_fewshot(holdout: str, device: torch.device) -> None:
    frames = load_frames(holdout)
    transformer = _fit(frames)
    test = _subset(frames["heldout"], None, "test")
    n_test = int(test["track_id"].nunique())
    if n_test != EXPECTED_TEST[holdout]:
        raise SystemExit(f"REFUSE: {holdout} test tracks {n_test} != {EXPECTED_TEST[holdout]}")
    rows = []
    for seed in range(5):
        base = REPO / "checkpoints" / "h2" / f"loso_{holdout}" / f"seed{seed}" / "best.ckpt"
        adapted = REPO / "checkpoints" / "h2_fewshot" / f"loso_{holdout}" / f"seed{seed}" / "epoch20.ckpt"
        if not base.is_file() or not adapted.is_file():
            raise SystemExit(f"REFUSE: missing few-shot checkpoint seed {seed}")
        cold_mod = _load_ode(base, transformer, device)
        cold = _own(cold_mod, test, transformer)
        del cold_mod
        adapt_mod = _load_ode(adapted, transformer, device)
        few = _own(adapt_mod, test, transformer)
        del adapt_mod
        rows.append({
            "seed": seed,
            "status": "scored",
            "cold_mse": cold["summary"]["mse"],
            "cold_mae": cold["summary"]["mae"],
            "few_mse": few["summary"]["mse"],
            "few_mae": few["summary"]["mae"],
            "n_tracks": cold["summary"]["n_tracks"],
            "n_size": cold["summary"]["n_size"],
        })
        print(
            f"[d026] fewshot {holdout} seed {seed} "
            f"cold={cold['summary']['mse']:.4f} few={few['summary']['mse']:.4f}",
            flush=True,
        )
    _write(f"fewshot_{holdout}.json", {
        "holdout": holdout,
        "arm": "fewshot",
        "population": "held-out species test trays",
        "n_tracks": rows[0]["n_tracks"],
        "n_size": rows[0]["n_size"],
        "cold_mse_mean": float(np.mean([r["cold_mse"] for r in rows])),
        "few_mse_mean": float(np.mean([r["few_mse"] for r in rows])),
        "cold_mae_mean": float(np.mean([r["cold_mae"] for r in rows])),
        "few_mae_mean": float(np.mean([r["few_mae"] for r in rows])),
        "seeds": rows,
    })


def score_lstm(holdout: str, device: torch.device) -> None:
    frames = load_frames(holdout)
    ckpt = REPO / "checkpoints" / "h2_baselines" / f"loso_{holdout}" / "lstm_seed0" / "best.ckpt"
    if not ckpt.is_file():
        raise SystemExit(f"REFUSE: missing {ckpt}")
    module = BaselineLightning.load_from_checkpoint(ckpt, map_location=device)
    module.eval()
    transformer = _fit(frames)
    loader = _loader(frames["heldout"], transformer, batch_size=1)
    sse = sae = 0.0
    n_all = n_post = n_tracks = 0
    with torch.no_grad():
        for batch in loader:
            states = batch["states_5d"].to(device)
            t = batch["t_absolute"].to(device)
            lengths = batch["track_lengths"].to(device)
            pred = module.model.autoregressive_rollout(states, t, lengths)
            length = int(lengths[0].item())
            if length <= CONTEXT:
                continue
            err = pred[0, : length - CONTEXT, :2] - states[0, CONTEXT:length, SIZE]
            sse += float(err.pow(2).sum())
            sae += float(err.abs().sum())
            n_post += int(err.numel())
            n_all += int(length * 2)
            n_tracks += 1
    row = {
        "holdout": holdout,
        "arm": "lstm",
        "all_frame_mse": sse / max(n_all, 1),
        "all_frame_mae": sae / max(n_all, 1),
        "post_context_mse": sse / max(n_post, 1),
        "n_all": n_all,
        "n_post": n_post,
        "n_tracks": n_tracks,
        "context": "three context frames contribute zero error",
    }
    print(f"[d026] lstm {holdout} all={row['all_frame_mse']:.4f} post={row['post_context_mse']:.4f}", flush=True)
    _write(f"lstm_{holdout}.json", row)


def score_persistence(holdout: str) -> None:
    frames = load_frames(holdout)
    transformer = _fit(frames)
    loader = _loader(frames["heldout"], transformer, batch_size=1)
    sse = sae = 0.0
    n_all = n_post = n_tracks = 0
    with torch.no_grad():
        for batch in loader:
            states = batch["states_5d"]
            length = int(batch["track_lengths"][0].item())
            if length <= CONTEXT:
                continue
            y = states[0, :length, SIZE]
            future = y[CONTEXT:] - y[CONTEXT - 1]
            sse += float(future.pow(2).sum())
            sae += float(future.abs().sum())
            n_post += int(future.numel())
            n_all += int(y.numel())
            n_tracks += 1
    row = {
        "holdout": holdout,
        "arm": "persistence",
        "all_frame_mse": sse / max(n_all, 1),
        "all_frame_mae": sae / max(n_all, 1),
        "post_context_mse": sse / max(n_post, 1),
        "n_all": n_all,
        "n_post": n_post,
        "n_tracks": n_tracks,
        "context": "three context frames contribute zero error",
    }
    print(
        f"[d026] persistence {holdout} all={row['all_frame_mse']:.4f} "
        f"post={row['post_context_mse']:.4f}",
        flush=True,
    )
    _write(f"persistence_{holdout}.json", row)


def _select(batches: list[list[tuple[int, int]]]) -> dict:
    flat = [(b, i, tid, length) for b, batch in enumerate(batches) for i, (tid, length) in enumerate(batch)]
    longest = sorted(flat, key=lambda row: (-row[3], row[0], row[1]))[0]
    not_longest = []
    for b, batch in enumerate(batches):
        mx = max(length for _, length in batch)
        for i, (tid, length) in enumerate(batch):
            if length < mx:
                not_longest.append((b, i, tid, length))
    shortest = sorted(not_longest, key=lambda row: (row[3], row[0], row[1]))[0]
    first = batches[0]
    first_max = max(length for _, length in first)
    half = [
        (i, tid, length)
        for i, (tid, length) in enumerate(first)
        if length < first_max
    ]
    target = first_max / 2.0
    mid = sorted(half, key=lambda row: (abs(row[2] - target), row[0]))[0]
    return {
        "longest": {"batch": longest[0], "index": longest[1], "track_id": longest[2], "length": longest[3]},
        "shortest_sharing": {
            "batch": shortest[0], "index": shortest[1], "track_id": shortest[2], "length": shortest[3],
        },
        "half_first_batch": {"batch": 0, "index": mid[0], "track_id": mid[1], "length": mid[2]},
    }


def _frames_for(module, batch) -> list[dict]:
    device = next(module.parameters()).device
    states = batch["states_5d"].to(device)
    t = batch["t_absolute"].to(device)
    lengths = batch["track_lengths"]
    pred, _ = module.model(
        states,
        t[int(lengths.argmax().item())],
        return_aux=True,
        species_index=batch["species_index"].to(device),
        t_hours=t,
    )
    pred = pred.permute(1, 0, 2)[:, :, SIZE].detach().float().cpu().numpy()
    obs = states[:, :, SIZE].detach().float().cpu().numpy()
    clock = t[int(lengths.argmax().item())].detach().float().cpu().numpy()
    own_t = t.detach().float().cpu().numpy()
    ids = batch["track_ids"].tolist()
    out = []
    for i, length in enumerate(lengths.tolist()):
        out.append({
            "track_id": int(ids[i]),
            "length": int(length),
            "pred": pred[i, :length],
            "obs": obs[i, :length],
            "own_t": own_t[i, :length],
            "shared_t": clock[:length],
        })
    return out


def decompose(device: torch.device) -> None:
    holdout = "ARTVU"
    frames = load_frames(holdout)
    transformer = _fit(frames)
    loader = _loader(frames["heldout"], transformer, batch_size=32)
    batches = []
    raw = []
    for batch in loader:
        ids = [int(x) for x in batch["track_ids"].tolist()]
        lengths = [int(x) for x in batch["track_lengths"].tolist()]
        batches.append(list(zip(ids, lengths)))
        raw.append(batch)
    chosen = _select(batches)
    ckpt = REPO / "checkpoints" / "h2" / "loso_ARTVU" / "seed0" / "best.ckpt"
    module = _load_ode(ckpt, transformer, device)
    records = {}
    for name, spec in chosen.items():
        shared_rows = _frames_for(module, raw[spec["batch"]])
        shared = next(row for row in shared_rows if row["track_id"] == spec["track_id"])
        one = frames["heldout"][frames["heldout"]["track_id"] == spec["track_id"]]
        own_summary, _, own_curves = _score(module, _loader(one, transformer, batch_size=1))
        own = own_curves[spec["track_id"]]
        n = spec["length"]
        if own["pred"].shape[0] != n or shared["pred"].shape[0] != n:
            raise SystemExit(f"REFUSE: length mismatch on track {spec['track_id']}")
        diff = np.abs(own["pred"] - shared["pred"])
        shared_err = shared["pred"] - shared["obs"]
        frames_out = []
        for i in range(n):
            frames_out.append({
                "i": i,
                "own_t": float(shared["own_t"][i]),
                "shared_t": float(shared["shared_t"][i]),
                "obs_w": float(shared["obs"][i, 0]),
                "obs_h": float(shared["obs"][i, 1]),
                "own_w": float(own["pred"][i, 0]),
                "own_h": float(own["pred"][i, 1]),
                "shared_w": float(shared["pred"][i, 0]),
                "shared_h": float(shared["pred"][i, 1]),
                "abs_w": float(diff[i, 0]),
                "abs_h": float(diff[i, 1]),
            })
        batch_lengths = batches[spec["batch"]]
        mx = max(length for _, length in batch_lengths)
        records[name] = {
            **spec,
            "is_longest_in_batch": spec["length"] == mx,
            "batch_max_length": mx,
            "max_abs_diff": float(diff.max()),
            "mean_abs_diff": float(diff.mean()),
            "own_track_mse": own_summary["mse"],
            "shared_track_mse": float(np.square(shared_err).mean()),
            "frames": frames_out,
        }
        print(
            f"[d026] decompose {name} track={spec['track_id']} len={n} "
            f"batch={spec['batch']} max_abs={float(diff.max()):.6e}",
            flush=True,
        )
    del module
    _write("decompose_artvu_seed0.json", {
        "checkpoint": "checkpoints/h2/loso_ARTVU/seed0/best.ckpt",
        "selection": "lengths and batch position only",
        "tracks": records,
    })


def score_indist(holdout: str, arm: str, device: torch.device) -> None:
    """In-distribution test trays of the nine training species, own timestamps."""
    frames = load_frames(holdout)
    transformer = _fit(frames)
    spec = {
        "lawinit": (REPO / "checkpoints" / "h2_lawinit" / f"loso_{holdout}", True),
        "expansion": (REPO / "checkpoints" / "h2_expanded" / f"loso_{holdout}", False),
    }[arm]
    root, allow_incomplete = spec
    rows = _seeds(root, frames["test"], transformer, device, allow_incomplete)
    if any(row["status"] == "missing" for row in rows):
        raise SystemExit(f"REFUSE: {arm} {holdout} indist is missing a seed")
    _write(f"{arm}_indist_{holdout}.json", {
        "holdout": holdout,
        "arm": arm,
        "split": "test of the nine training species",
        "indist": _aggregate(rows),
    })


def main() -> None:
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--holdout", required=True, choices=LOSO)
    p.add_argument("--device", default="cpu")
    p.add_argument("--decompose", action="store_true")
    p.add_argument("--indist-only", action="store_true")
    args = p.parse_args()
    device = torch.device(args.device)
    if args.indist_only:
        for arm in ("lawinit", "expansion"):
            score_indist(args.holdout, arm, device)
        return
    if args.decompose:
        if args.holdout != "ARTVU":
            raise SystemExit("REFUSE: decomposition is ARTVU seed 0 only")
        decompose(device)
    for arm in ("base", "lawinit", "expansion"):
        score_ode_arm(args.holdout, arm, device)
    score_fewshot(args.holdout, device)
    score_lstm(args.holdout, device)
    score_persistence(args.holdout)


if __name__ == "__main__":
    main()
