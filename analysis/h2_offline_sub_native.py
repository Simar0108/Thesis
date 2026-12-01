"""Native-timestamp rescore of the H2 offline Gompertz substitution.

The shared-grid run is eval.h2_counterfactual (validation trays of the
nine training species, batch_size=32). This script repeats that
substitution and scores the same trays with eval.evaluate_h2._score at
batch_size=1, one track per batch, unshuffled.

Lambda. eval/fit_growth_curves_d024.py fits
K * exp(-exp(-r * (t - lam))) and names that lam lambda_inf_h. For the
Gompertz family it stores lambda_zw_h = lambda_inf_h - 1/r (the Verhulst
family uses 2/r; this table is Gompertz). eval/h2_ga3_effects.py records
popt[2] of that same curve as lambda_h, which is the field in
checkpoints/h2/h2_gompertz_sensitivity.json. gompertz_curve expects the
Zwietering lag and rebuilds the inflection as lambda_zw + 1/r. The
embedding row therefore stores lambda_zw = lambda_h - 1/r_hour.
"""

from __future__ import annotations

import copy
import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ode._pyc_bootstrap import bootstrap

bootstrap()

import torch
from torch.utils.data import SequentialSampler

from eval.evaluate_h2 import _loader, _score
from eval.h2_counterfactual import _law_weight, load_offline_24h
from ode.data.transforms import GaussianStateTransformer
from ode.train_h2 import INCLUDED, LOSO, SPECIES_INDEX, load_frames
from ode.train_multi import MultiTrackLightning

FITS = REPO / "checkpoints" / "h2" / "h2_gompertz_sensitivity.json"
OUT = REPO / "analysis" / "h2_offline_sub_native.csv"
TOL = 1e-4
SHARED_GRID_DROP = {
    "ARTVU": 0.0717,
    "GALAP": 0.1414,
    "CHEAL": 0.1527,
    "STEME": 0.1196,
    "ALOMY": 0.1742,
}
EXPECTED = {
    "species_gompertz": True,
    "gompertz_readout": False,
    "n_species": 10,
    "use_track_embed": False,
    "hybrid_decoder": True,
    "normalize_z0": True,
    "affine_decoder": True,
    "ode_type": "stable_sigmoidal",
    "xy_loss_weight": 0.0,
    "ode_solver": "dopri5",
    "latent_dim": 64,
    "encoder": "mlp",
    "phased_ode": False,
    "species_embed_dim": 16,
}


def _refuse(message: str) -> None:
    raise SystemExit(f"REFUSE: {message}")


def _assert_lambda(fits) -> torch.Tensor:
    """Lock the Zwietering conversion to the Gompertz fitter, then return the table."""
    weight = _law_weight(fits)
    rec = fits["AGRRE"]["sigma_w"]
    r_hour = max(float(rec["r_per_day"]) / 24.0, 1e-8)
    lam_inf = float(rec["lambda_h"])
    lam_zw = lam_inf - 1.0 / r_hour
    stored = float(weight[SPECIES_INDEX["AGRRE"], 2])
    if abs(stored - lam_zw) > 1e-5:
        _refuse(
            f"AGRRE width lambda stored {stored} vs Zwietering {lam_zw} "
            f"(inflection {lam_inf}). d024 Gompertz uses lambda_zw = lambda_inf - 1/r."
        )
    print(
        f"[native] lambda confirmed on AGRRE width: lambda_h={lam_inf:.6f} "
        f"is the fitted inflection, lambda_zw={lam_zw:.6f} = lambda_h - 1/r",
        flush=True,
    )
    return weight


def _expect(module, holdout: str) -> None:
    hp = dict(module.hparams)
    bad = []
    for key, value in EXPECTED.items():
        got = hp.get(key, "MISSING")
        if got != value:
            bad.append(f"{key}={got!r} expected {value!r}")
    gate = hp.get("residual_gate", False)
    if gate not in (False, None):
        bad.append(f"residual_gate={gate!r}")
    if module.model.residual_gate is not None:
        bad.append("model.residual_gate is set")
    law = module.model.species_law
    if law is None or tuple(law.weight.shape) != (10, 6):
        shape = None if law is None else tuple(law.weight.shape)
        bad.append(f"species_law shape {shape}")
        law = None
    layer = getattr(getattr(module.model, "size_residual", None), "fc2", None)
    if not isinstance(layer, torch.nn.Linear) or tuple(layer.weight.shape) != (2, 64):
        bad.append(f"size_residual.fc2 {type(layer).__name__}")
    if module.model.decoder.__class__.__name__ != "HybridDecoder":
        bad.append(f"decoder {type(module.model.decoder).__name__}")
    if "residual_gate" not in hp:
        if not getattr(_expect, "reported_gate", False):
            print(
                "[native] residual_gate hyperparameter is absent from the checkpoint; "
                "the loaded module has no gate parameter",
                flush=True,
            )
            _expect.reported_gate = True
    if law is not None:
        held = SPECIES_INDEX[holdout]
        row = law.weight[held].detach()
        if float(row.abs().max()) != 0.0:
            bad.append(f"held-out row max abs {float(row.abs().max())}")
    if bad:
        _refuse(f"{holdout} checkpoint config\n  " + "\n  ".join(bad))


def _prepare(module, transformer) -> None:
    module.model.set_sigma_stats(
        transformer._mean_sigma_w, transformer._std_sigma_w,
        transformer._mean_sigma_h, transformer._std_sigma_h,
    )
    module.eval()


def _substitute(module, template: torch.Tensor, holdout: str) -> None:
    """Write offline (r, K, lambda_zw) into the nine training rows and zero fc2.

    species_law_params applies softplus to r and K, so the embedding stores
    the inverse-softplus of those offline values. Lambda is already Zwietering
    and is stored raw. The held-out row stays at its zero initialization.
    fc2 is the last linear of SizeResidualMLP; with it at zero the painted
    size channels are the z-scored Gompertz.
    """
    held = SPECIES_INDEX[holdout]
    dest = module.model.species_law.weight
    with torch.no_grad():
        dest.copy_(template.to(device=dest.device, dtype=dest.dtype))
        dest[held].zero_()
        layer = module.model.size_residual.fc2
        layer.weight.zero_()
        layer.bias.zero_()
    if float(dest[held].abs().max()) != 0.0:
        _refuse(f"{holdout} held-out law row is not zero after substitution")
    layer = module.model.size_residual.fc2
    if float(layer.weight.abs().sum() + layer.bias.abs().sum()) != 0.0:
        _refuse(f"{holdout} residual last layer is not zero after substitution")
    for name, index in SPECIES_INDEX.items():
        if name == holdout:
            continue
        got = dest[index].detach().cpu()
        if not torch.allclose(got, template[index]):
            _refuse(f"{holdout} training row {name} does not match the offline table")


def _native_loader(frame, transformer):
    loader = _loader(frame, transformer, batch_size=1)
    if loader.batch_size != 1:
        _refuse(f"native batch_size={loader.batch_size}")
    if not isinstance(loader.sampler, SequentialSampler):
        _refuse(f"native sampler is {type(loader.sampler).__name__}")
    return loader


def _mse(module, loader) -> dict:
    summary, per_track, _curves = _score(module, loader)
    if summary["n_tracks"] != len(per_track) or summary["n_tracks"] != len(loader.dataset):
        _refuse(
            f"track count summary={summary['n_tracks']} rows={len(per_track)} "
            f"dataset={len(loader.dataset)}"
        )
    if loader.batch_size == 1 and summary["n_tracks"] != len(loader.dataset):
        _refuse("native score did not keep one track per batch")
    return summary


def _close(label: str, got: float, expected: float) -> None:
    diff = abs(got - expected)
    print(
        f"[sanity] {label} got={got:.10f} published={expected:.10f} abs={diff:.3e}",
        flush=True,
    )
    if diff > TOL:
        _refuse(f"{label} differs by {diff:.3e}, tolerance {TOL:.0e}")


def _seed_record(path: Path, seed: int, required: str) -> dict:
    payload = json.loads(path.read_text())
    found = []

    def walk(node) -> None:
        if isinstance(node, dict):
            if node.get("seed") == seed and required in node:
                found.append(node)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(payload)
    if len(found) != 1:
        _refuse(f"{path} has {len(found)} seed-{seed} records with {required}")
    return found[0]


def _sanity(control, treatment, frames, transformer, holdout: str) -> None:
    """ARTVU seed 0, batch_size=32, before any native score is kept."""
    if holdout != "ARTVU":
        _refuse("sanity checkpoint is ARTVU seed 0")
    published_cf = _seed_record(
        REPO / "checkpoints" / "h2" / "loso_ARTVU" / "counterfactual.json",
        0,
        "baseline_size_mse",
    )
    published_eval = _seed_record(
        REPO / "checkpoints" / "h2" / "loso_ARTVU" / "eval.json",
        0,
        "in_distribution_test",
    )
    val32 = _loader(frames["val"], transformer, batch_size=32)
    if val32.batch_size != 32 or not isinstance(val32.sampler, SequentialSampler):
        _refuse("shared-grid validation loader is not batch_size=32 unshuffled")
    base = _mse(control, val32)
    _close("ARTVU seed 0 control val batch 32", base["mse"], published_cf["baseline_size_mse"])
    test32 = _loader(frames["test"], transformer, batch_size=32)
    held32 = _loader(frames["heldout"], transformer, batch_size=32)
    indist = _mse(control, test32)
    held = _mse(control, held32)
    _close(
        "ARTVU seed 0 control test batch 32 (eval.json in_distribution_test)",
        indist["mse"],
        published_eval["in_distribution_test"]["mse"],
    )
    _close(
        "ARTVU seed 0 control heldout batch 32 (eval.json heldout)",
        held["mse"],
        published_eval["heldout"]["mse"],
    )
    pure = _mse(treatment, val32)
    _close(
        "ARTVU seed 0 substituted val batch 32",
        pure["mse"],
        published_cf["offline_pure_size_mse"],
    )


def _load(holdout: str, seed: int, transformer, device: torch.device):
    ckpt = REPO / "checkpoints" / "h2" / f"loso_{holdout}" / f"seed{seed}" / "best.ckpt"
    if not ckpt.is_file():
        _refuse(f"missing {ckpt}")
    module = MultiTrackLightning.load_from_checkpoint(ckpt, map_location=device)
    _expect(module, holdout)
    _prepare(module, transformer)
    return module


def _score_pair(control, treatment, loader) -> tuple[float, float]:
    if control.model.size_residual.fc2.weight.data_ptr() == treatment.model.size_residual.fc2.weight.data_ptr():
        _refuse("deepcopy aliased the residual last layer")
    base = _mse(control, loader)["mse"]
    subst = _mse(treatment, loader)["mse"]
    return base, subst


def main() -> None:
    torch.set_grad_enabled(False)
    device = torch.device("cpu")
    if not FITS.is_file():
        _refuse(f"missing offline fits {FITS}")
    fits = load_offline_24h(FITS)
    template = _assert_lambda(fits)
    print(f"[native] device={device} fits={FITS} method=median_bin_24h", flush=True)
    rows = []
    checked = False
    for holdout in LOSO:
        frames = load_frames(holdout)
        present = set(frames["val"]["species"].astype(str).unique())
        expected = set(INCLUDED) - {holdout}
        if present != expected:
            _refuse(f"{holdout} val species {sorted(present)} expected {sorted(expected)}")
        transformer = GaussianStateTransformer(sigma_mode="z_score").fit(frames["train"])
        native = _native_loader(frames["val"], transformer)
        for seed in range(5):
            control = _load(holdout, seed, transformer, device)
            treatment = copy.deepcopy(control)
            _substitute(treatment, template, holdout)
            if holdout == "ARTVU" and seed == 0:
                _sanity(control, treatment, frames, transformer, holdout)
                checked = True
                print("[sanity] passed; scoring native timestamps", flush=True)
            elif not checked:
                _refuse("native scoring started before the ARTVU seed 0 sanity check")
            base, subst = _score_pair(control, treatment, native)
            delta = subst - base
            rows.append({
                "fold": holdout,
                "seed": seed,
                "base_native_mse": base,
                "subst_native_mse": subst,
                "delta": delta,
            })
            print(
                f"[native] {holdout} seed {seed} base={base:.6f} subst={subst:.6f} "
                f"delta={delta:.6f} tracks={len(native.dataset)}",
                flush=True,
            )
            del control, treatment
    if len(rows) != 25:
        _refuse(f"scored {len(rows)} rows, expected 25")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["fold", "seed", "base_native_mse", "subst_native_mse", "delta"],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "fold": row["fold"],
                "seed": row["seed"],
                "base_native_mse": f"{row['base_native_mse']:.10f}",
                "subst_native_mse": f"{row['subst_native_mse']:.10f}",
                "delta": f"{row['delta']:.10f}",
            })
    print(f"[native] wrote {OUT}", flush=True)
    deltas = [row["delta"] for row in rows]
    print("[native] per-fold mean delta (subst minus base)", flush=True)
    print(
        f"{'fold':<8} {'mean_delta':>12} {'mean_drop':>12} {'shared_grid_drop':>18}",
        flush=True,
    )
    for fold, shared in SHARED_GRID_DROP.items():
        fold_delta = [row["delta"] for row in rows if row["fold"] == fold]
        mean_delta = sum(fold_delta) / len(fold_delta)
        mean_drop = -mean_delta
        print(
            f"{fold:<8} {mean_delta:12.6f} {mean_drop:12.6f} {shared:18.4f}",
            flush=True,
        )
    print(
        f"[native] overall delta mean={sum(deltas) / len(deltas):.6f} "
        f"min={min(deltas):.6f} max={max(deltas):.6f}",
        flush=True,
    )
    print(
        "[native] shared-grid fold means are baseline minus substituted, "
        "in fold order ARTVU GALAP CHEAL STEME ALOMY. "
        "mean_drop is the native quantity on that same scale.",
        flush=True,
    )


if __name__ == "__main__":
    main()
