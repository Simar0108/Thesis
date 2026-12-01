"""Pairwise cosine of H2 context encodings. Inference only.

For each LOSO checkpoint under checkpoints/h2/loso_<SPECIES>/seed<N>/best.ckpt,
encode every track in the held-out species and in the nine-species validation
trays. Two encoder stages are recorded:

  pre_embed   L2-normalized context vector, before the species embedding
  post_embed  that vector plus the species embedding

The null baseline is the pairwise cosine of the encoder's own 18-d input
(z-scored 3-frame context). It is written with stage=raw_context.

Timestamps follow LatentODE.forward for a single track: each track is
normalized by its own full duration, then ContextEncoderMLP builds the time
feature. A batched MLP on those per-track inputs is checked against
batch_size=1. The training step instead feeds every row the longest track's
timestamps; that shared-time difference is printed and is not what the table
uses.

Does not modify ode/, eval/, or data/.
"""

from __future__ import annotations

import csv
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ode._pyc_bootstrap import bootstrap

bootstrap()

import torch
from torch.utils.data import DataLoader

from ode.data.datamodule import _collate_variable_length_tracks
from ode.data.dataset import PlantTrackStateDataset
from ode.data.transforms import GaussianStateTransformer
from ode.model import ContextEncoderMLP
from ode.train_h1_seed import H1_HP
from ode.train_h2 import INCLUDED, LOSO, load_frames
from ode.train_multi import MultiTrackLightning

OUT_PATH = REPO / "analysis" / "h2_encoder_cosine.csv"
CKPT_ROOT = REPO / "checkpoints" / "h2"
NORM_TOL = 1e-5
BATCH_TOL = 1e-6
N_CHECK = 10
BATCH_SIZE = 32

# Keys save_hyperparameters wrote for train_h2's MultiTrackLightning(**H1_HP
# with the three H2 overrides). residual_gate is absent from these checkpoints.
_H2_DEFAULTS = {
    "time_conditioned_decoder": False,
    "time_weighted_loss": False,
    "ode_weight_decay": 0.0,
    "monotonicity_weight": 0.0,
    "curriculum_warmup_start": 50,
    "curriculum_warmup_end": 100,
    "ode_type": "stable_sigmoidal",
    "phased_ode": False,
    "ode_t_mid": 0.5,
    "curriculum_sigma_threshold": float("inf"),
    "z0_reg_scale": 1.0,
    "head_lr_mult": 1.0,
    "track_embed_dim": 16,
    "gompertz_readout": False,
    "species_embed_dim": 16,
}

_ENCODER_SHAPES = {
    "model.context_encoder.net.0.weight": (256, 18),
    "model.context_encoder.net.0.bias": (256,),
    "model.context_encoder.net.2.weight": (256, 256),
    "model.context_encoder.net.2.bias": (256,),
    "model.context_encoder.net.4.weight": (256, 256),
    "model.context_encoder.net.4.bias": (256,),
    "model.context_encoder.net.6.weight": (64, 256),
    "model.context_encoder.net.6.bias": (64,),
    "model.species_embedding.table.weight": (10, 16),
    "model.species_embedding.proj.weight": (64, 16),
}

COLUMNS = [
    "fold",
    "seed",
    "track_set",
    "stage",
    "pair_type",
    "n_pairs",
    "mean_cosine",
    "std_cosine",
]


def expected_hparams() -> dict:
    hp = dict(H1_HP)
    hp["species_gompertz"] = True
    hp["n_species"] = len(INCLUDED)
    hp["use_track_embed"] = False
    for key, value in _H2_DEFAULTS.items():
        if key in hp and hp[key] != value:
            raise SystemExit(f"REFUSE: H1_HP[{key!r}]={hp[key]!r} disagrees with the H2 default {value!r}")
        hp.setdefault(key, value)
    return hp


def _values_equal(saved, expected) -> bool:
    if isinstance(expected, bool):
        return isinstance(saved, bool) and saved == expected
    if isinstance(expected, str):
        return saved == expected
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if isinstance(saved, bool) or not isinstance(saved, (int, float)):
            return False
        saved_f = float(saved)
        expected_f = float(expected)
        if math.isnan(saved_f) or math.isnan(expected_f):
            return False
        if math.isinf(saved_f) or math.isinf(expected_f):
            return math.isinf(saved_f) and math.isinf(expected_f) and (saved_f > 0) == (expected_f > 0)
        return math.isclose(saved_f, expected_f, rel_tol=0.0, abs_tol=1e-9)
    return saved == expected


def _ckpt_path(fold: str, seed: int) -> Path:
    return CKPT_ROOT / f"loso_{fold}" / f"seed{seed}" / "best.ckpt"


def check_saved_config(path: Path) -> None:
    """Stop if this checkpoint was not trained as train_h2 describes."""
    try:
        blob = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        blob = torch.load(path, map_location="cpu")
    saved = blob.get("hyper_parameters")
    if not isinstance(saved, dict):
        raise SystemExit(f"REFUSE: {path} has no hyper_parameters dict")
    expected = expected_hparams()
    problems = []
    for key in sorted(set(saved) | set(expected)):
        if key not in saved:
            problems.append(f"missing {key}")
        elif key not in expected:
            problems.append(f"unexpected {key}={saved[key]!r}")
        elif not _values_equal(saved[key], expected[key]):
            problems.append(f"{key}: saved={saved[key]!r} expected={expected[key]!r}")
    state = blob.get("state_dict")
    if not isinstance(state, dict):
        problems.append("missing state_dict")
    else:
        for key, shape in _ENCODER_SHAPES.items():
            tensor = state.get(key)
            if tensor is None:
                problems.append(f"missing weight {key}")
            elif tuple(tensor.shape) != shape:
                problems.append(f"{key}: shape {tuple(tensor.shape)} expected {shape}")
        for key in state:
            if key.startswith("model.context_encoder.") and key not in _ENCODER_SHAPES:
                problems.append(f"unexpected encoder weight {key}")
            if key.startswith("model.species_embedding.") and key not in _ENCODER_SHAPES:
                problems.append(f"unexpected species-embedding weight {key}")
            if "track_embedding" in key or "gru" in key or "attn" in key:
                problems.append(f"unexpected weight {key}")
    if problems:
        detail = "\n  ".join(problems)
        raise SystemExit(f"REFUSE: {path} does not match the H2 encoder description:\n  {detail}")


def assert_loaded_module(module, path: Path) -> None:
    encoder = module.model.context_encoder
    if not isinstance(encoder, ContextEncoderMLP):
        raise SystemExit(f"REFUSE: {path} encoder is {type(encoder).__name__}, not ContextEncoderMLP")
    names = [type(layer).__name__ for layer in encoder.net]
    expected = ["Linear", "SiLU", "Linear", "SiLU", "Linear", "SiLU", "Linear"]
    if names != expected:
        raise SystemExit(f"REFUSE: {path} encoder stack is {names}")
    linear = [layer for layer in encoder.net if isinstance(layer, torch.nn.Linear)]
    shapes = [(layer.in_features, layer.out_features) for layer in linear]
    if shapes != [(18, 256), (256, 256), (256, 256), (256, 64)]:
        raise SystemExit(f"REFUSE: {path} encoder shapes {shapes}")
    if encoder.n_context_frames != 3:
        raise SystemExit(f"REFUSE: {path} n_context_frames={encoder.n_context_frames}")
    embedding = module.model.species_embedding
    if embedding is None or embedding.proj.bias is not None:
        raise SystemExit(f"REFUSE: {path} species projection is not a bias-free linear map")
    if tuple(embedding.table.weight.shape) != (10, 16):
        raise SystemExit(f"REFUSE: {path} species table shape {tuple(embedding.table.weight.shape)}")
    if tuple(embedding.proj.weight.shape) != (64, 16):
        raise SystemExit(f"REFUSE: {path} species projection shape {tuple(embedding.proj.weight.shape)}")
    if module.model.track_embedding is not None or module.model.use_track_embed:
        raise SystemExit(f"REFUSE: {path} has a track embedding")
    if not module.model.normalize_z0:
        raise SystemExit(f"REFUSE: {path} normalize_z0 is off")
    if not module.model.species_gompertz:
        raise SystemExit(f"REFUSE: {path} species_gompertz is off")


def load_module(path: Path) -> MultiTrackLightning:
    module = MultiTrackLightning.load_from_checkpoint(str(path), map_location="cpu")
    module.eval()
    assert_loaded_module(module, path)
    return module


def make_dataset(df, transformer) -> PlantTrackStateDataset:
    dummy = REPO / "data" / "h2_extract" / f"{INCLUDED[0]}.parquet"
    return PlantTrackStateDataset(
        dummy,
        transformer,
        dataframe=df,
        valid_track_only=True,
        min_observations=15,
    )


def make_loader(dataset, batch_size: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=_collate_variable_length_tracks,
    )


def _track_time_norm(t: torch.Tensor) -> torch.Tensor:
    """Match LatentODE.forward: one track's timestamps over its own duration."""
    t_span = (t[-1] - t[0]).clamp(min=0.001)
    return (t - t[0]) / t_span


def l2_normalize(hidden: torch.Tensor) -> torch.Tensor:
    """Same normalization LatentODE applies before the species embedding."""
    return hidden / hidden.norm(dim=-1, keepdim=True).clamp(min=1e-8)


@torch.no_grad()
def collect_raw(model, loader) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """18-d encoder inputs, in loader order, via the encoder's own framing."""
    raws: list[torch.Tensor] = []
    species: list[int] = []
    track_ids: list[int] = []
    boxed: dict[str, torch.Tensor] = {}

    def _capture(_module, inputs):
        boxed["x"] = inputs[0].detach()

    hook = model.context_encoder.net.register_forward_pre_hook(_capture)
    try:
        for batch in loader:
            if "species_index" not in batch:
                raise SystemExit("REFUSE: loader batch has no species_index")
            states = batch["states_5d"]
            times = batch["t_absolute"]
            lengths = batch["track_lengths"]
            for i in range(states.shape[0]):
                length = int(lengths[i].item())
                if length < 3:
                    raise SystemExit(f"REFUSE: track shorter than 3 frames (length={length})")
                t_norm = _track_time_norm(times[i, :length])
                model.context_encoder(states[i : i + 1, :length], t_norm)
                raw = boxed["x"].reshape(-1).cpu()
                if raw.numel() != 18:
                    raise SystemExit(f"REFUSE: encoder input has {raw.numel()} values, not 18")
                raws.append(raw)
                species.append(int(batch["species_index"][i].item()))
                track_ids.append(int(batch["track_ids"][i].item()))
    finally:
        hook.remove()
    if not raws:
        raise SystemExit("REFUSE: loader produced no tracks")
    return (
        torch.stack(raws, dim=0),
        torch.tensor(species, dtype=torch.long),
        torch.tensor(track_ids, dtype=torch.long),
    )


@torch.no_grad()
def encode_stages(model, raw: torch.Tensor, species: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched MLP on per-track 18-d inputs, then species embedding."""
    hidden = model.context_encoder.net(raw)
    pre = l2_normalize(hidden)
    post = model.species_embedding(pre, species)
    return pre.cpu(), post.cpu()


def _upper(sim: torch.Tensor) -> torch.Tensor:
    n = sim.shape[0]
    return torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)


def _summarize(values: torch.Tensor) -> tuple[int, float, float]:
    n_pairs = int(values.numel())
    if n_pairs == 0:
        return 0, float("nan"), float("nan")
    mean = float(values.mean())
    if n_pairs == 1:
        return n_pairs, mean, 0.0
    std = float(values.std(unbiased=False))
    return n_pairs, mean, std


def pairwise_reports(vectors: torch.Tensor, species: torch.Tensor, pair_types: tuple[str, ...]) -> dict:
    """Mean and population std of unordered pairwise cosine, self-pairs excluded."""
    if vectors.shape[0] != species.shape[0]:
        raise SystemExit("REFUSE: species labels do not align with vectors")
    z = vectors.double()
    z = z / z.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    sim = z @ z.T
    upper = _upper(sim)
    reports = {}
    if "all" in pair_types:
        reports["all"] = _summarize(sim[upper])
    if "same_species" in pair_types or "cross_species" in pair_types:
        same = species.unsqueeze(0) == species.unsqueeze(1)
        if "same_species" in pair_types:
            reports["same_species"] = _summarize(sim[upper & same])
        if "cross_species" in pair_types:
            reports["cross_species"] = _summarize(sim[upper & ~same])
    return reports


def _self_test() -> None:
    vectors = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    species = torch.tensor([0, 0, 1])
    reports = pairwise_reports(vectors, species, ("all", "same_species", "cross_species"))
    n_all, mean_all, std_all = reports["all"]
    if n_all != 3 or abs(mean_all - (1.0 / 3.0)) > 1e-12 or abs(std_all - math.sqrt(2.0 / 9.0)) > 1e-12:
        raise SystemExit(f"REFUSE: cosine self-test failed for all pairs: {reports['all']}")
    n_same, mean_same, std_same = reports["same_species"]
    if (n_same, mean_same, std_same) != (1, 1.0, 0.0):
        raise SystemExit(f"REFUSE: cosine self-test failed for same-species pairs: {reports['same_species']}")
    n_cross, mean_cross, std_cross = reports["cross_species"]
    if (n_cross, mean_cross, std_cross) != (2, 0.0, 0.0):
        raise SystemExit(f"REFUSE: cosine self-test failed for cross-species pairs: {reports['cross_species']}")
    one_pair = pairwise_reports(torch.eye(2), torch.tensor([0, 1]), ("all",))
    if one_pair["all"][0] != 1 or abs(one_pair["all"][1]) > 1e-12:
        raise SystemExit(f"REFUSE: cosine self-test counted self-pairs: {one_pair}")


@torch.no_grad()
def spot_check(model, dataset) -> None:
    """batch_size=1 against a batch of 32 on the first tracks of this loader."""
    loader1 = make_loader(dataset, 1)
    loader32 = make_loader(dataset, BATCH_SIZE)
    raw1, species1, ids1 = collect_raw(model, loader1)
    raw32, species32, ids32 = collect_raw(model, loader32)
    n = min(N_CHECK, raw1.shape[0], raw32.shape[0])
    if n < N_CHECK:
        raise SystemExit(f"REFUSE: spot-check needed {N_CHECK} tracks, found {n}")
    if BATCH_SIZE > raw1.shape[0]:
        raise SystemExit(f"REFUSE: spot-check needed a batch of {BATCH_SIZE}, found {raw1.shape[0]} tracks")
    if not torch.equal(ids1, ids32):
        raise SystemExit("REFUSE: batch_size=1 and batch_size=32 loader order disagree")
    raw_gap = float((raw1 - raw32).abs().max())
    if raw_gap > 0.0:
        raise SystemExit(f"REFUSE: padded batch changed the 18-d context (max abs {raw_gap:.3e})")

    hidden1 = []
    for states, t_norm in _iter_timed(loader1):
        hidden1.append(model.context_encoder(states, t_norm).reshape(-1).cpu())
        if len(hidden1) == BATCH_SIZE:
            break
    hidden1 = torch.stack(hidden1, dim=0)
    hidden32 = model.context_encoder.net(raw1[:BATCH_SIZE]).cpu()
    pre1 = l2_normalize(hidden1)
    pre32 = l2_normalize(hidden32)
    post1 = model.species_embedding(pre1, species1[:BATCH_SIZE]).cpu()
    post32 = model.species_embedding(pre32, species1[:BATCH_SIZE]).cpu()
    # The requested check is the first 10 tracks inside the batch of 32.
    gaps = {
        "pre_norm": float((hidden1[:N_CHECK] - hidden32[:N_CHECK]).abs().max()),
        "pre_embed": float((pre1[:N_CHECK] - pre32[:N_CHECK]).abs().max()),
        "post_embed": float((post1[:N_CHECK] - post32[:N_CHECK]).abs().max()),
    }
    gaps32 = float((pre1 - pre32).abs().max())
    worst = max(gaps.values())
    status = "PASS" if worst <= BATCH_TOL and gaps32 <= BATCH_TOL else "FAIL"
    print(
        "spot-check: 10 tracks, batch_size=1 context_encoder vs batch_size=32 MLP "
        f"max_abs pre_norm={gaps['pre_norm']:.3e} pre_embed={gaps['pre_embed']:.3e} "
        f"post_embed={gaps['post_embed']:.3e} (full batch of 32 pre_embed {gaps32:.3e}) {status}",
        flush=True,
    )
    if worst > BATCH_TOL or gaps32 > BATCH_TOL:
        raise SystemExit(f"REFUSE: batch_size=1 and batch_size=32 encoder outputs differ by more than {BATCH_TOL:.0e}")

    batch = next(iter(loader32))
    lengths = batch["track_lengths"]
    shared_t = batch["t_absolute"][int(lengths.argmax().item())]
    shared_norm = _track_time_norm(shared_t)
    shared = model.context_encoder(batch["states_5d"][:N_CHECK], shared_norm).cpu()
    shared_pre = l2_normalize(shared)
    shared_gap = float((shared_pre - pre1[:N_CHECK]).abs().max())
    print(
        "spot-check: training-style shared timestamps (longest track in the batch of 32) "
        f"vs per-track timestamps, max_abs pre_embed={shared_gap:.3e}. "
        "Table uses each track's own timestamps.",
        flush=True,
    )


def _iter_timed(loader):
    for batch in loader:
        states = batch["states_5d"]
        times = batch["t_absolute"]
        lengths = batch["track_lengths"]
        for i in range(states.shape[0]):
            length = int(lengths[i].item())
            yield states[i : i + 1, :length], _track_time_norm(times[i, :length])


def _row(fold, seed, track_set, stage, pair_type, summary) -> dict:
    n_pairs, mean, std = summary
    return {
        "fold": fold,
        "seed": seed,
        "track_set": track_set,
        "stage": stage,
        "pair_type": pair_type,
        "n_pairs": n_pairs,
        "mean_cosine": mean,
        "std_cosine": std,
    }


def main() -> None:
    _self_test()
    paths = [_ckpt_path(fold, seed) for fold in LOSO for seed in range(5)]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise SystemExit("REFUSE: missing checkpoints:\n  " + "\n  ".join(missing))
    if len(INCLUDED) != 10:
        raise SystemExit(f"REFUSE: expected 10 species, found {len(INCLUDED)}")
    for path in paths:
        check_saved_config(path)
    print(
        f"config: {len(paths)} checkpoints match H1_HP with species_gompertz=True, "
        "n_species=10, use_track_embed=False, MLP 18-256-256-256-64, species table 10x16",
        flush=True,
    )

    rows: list[dict] = []
    norm_failures: list[str] = []
    norm_max = 0.0
    checked = False

    for fold in LOSO:
        frames = load_frames(fold)
        transformer = GaussianStateTransformer(sigma_mode="z_score").fit(frames["train"])
        datasets = {
            "heldout": make_dataset(frames["heldout"], transformer),
            "val9": make_dataset(frames["val"], transformer),
        }
        cached: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for seed in range(5):
            path = _ckpt_path(fold, seed)
            module = load_module(path)
            model = module.model
            if not checked:
                spot_check(model, datasets["val9"])
                checked = True
            if seed == 0:
                for name, dataset in datasets.items():
                    raw, species, _ids = collect_raw(model, make_loader(dataset, BATCH_SIZE))
                    cached[name] = (raw, species)
                    print(
                        f"[h2-cosine] {fold} {name} tracks={raw.shape[0]} raw_dim={raw.shape[1]}",
                        flush=True,
                    )
            for name, (raw, species) in cached.items():
                pre, post = encode_stages(model, raw, species)
                deviation = float((pre.norm(dim=-1) - 1).abs().max())
                norm_max = max(norm_max, deviation)
                if deviation > NORM_TOL:
                    norm_failures.append(f"{fold} seed {seed} {name} max|norm-1|={deviation:.3e}")
                pair_types = ("all",) if name == "heldout" else ("all", "same_species", "cross_species")
                stages = {
                    "raw_context": raw,
                    "pre_embed": pre,
                    "post_embed": post,
                }
                for stage, vectors in stages.items():
                    reports = pairwise_reports(vectors, species, pair_types)
                    for pair_type in pair_types:
                        rows.append(_row(fold, seed, name, stage, pair_type, reports[pair_type]))
            held = next(r for r in rows if r["fold"] == fold and r["seed"] == seed and r["track_set"] == "heldout" and r["stage"] == "pre_embed" and r["pair_type"] == "all")
            val = next(r for r in rows if r["fold"] == fold and r["seed"] == seed and r["track_set"] == "val9" and r["stage"] == "pre_embed" and r["pair_type"] == "all")
            print(
                f"[h2-cosine] {fold} seed {seed} pre_embed heldout={held['mean_cosine']:.4f} "
                f"val9={val['mean_cosine']:.4f}",
                flush=True,
            )
            del module

    if norm_failures:
        print("pre_embed norms are not 1 within 1e-5:", flush=True)
        for failure in norm_failures:
            print(f"  {failure}", flush=True)
    else:
        print(f"pre_embed norms: max |norm-1|={norm_max:.3e} (within {NORM_TOL:.0e})", flush=True)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                **row,
                "mean_cosine": f"{row['mean_cosine']:.10f}",
                "std_cosine": f"{row['std_cosine']:.10f}",
            })
    print(f"wrote {OUT_PATH}", flush=True)

    print("\npre_embed pair_type=all", flush=True)
    print(f"{'fold':<8} {'seed':>4} {'heldout':>10} {'val9':>10}", flush=True)
    for fold in LOSO:
        for seed in range(5):
            held = _pick(rows, fold, seed, "heldout", "pre_embed", "all")
            val = _pick(rows, fold, seed, "val9", "pre_embed", "all")
            print(f"{fold:<8} {seed:4d} {held:10.4f} {val:10.4f}", flush=True)

    print("\nraw_context pair_type=all (null baseline)", flush=True)
    print(f"{'fold':<8} {'seed':>4} {'heldout':>10} {'val9':>10}", flush=True)
    for fold in LOSO:
        for seed in range(5):
            held = _pick(rows, fold, seed, "heldout", "raw_context", "all")
            val = _pick(rows, fold, seed, "val9", "raw_context", "all")
            print(f"{fold:<8} {seed:4d} {held:10.4f} {val:10.4f}", flush=True)

    print("\npost_embed pair_type=all", flush=True)
    print(f"{'fold':<8} {'seed':>4} {'heldout':>10} {'val9':>10}", flush=True)
    for fold in LOSO:
        for seed in range(5):
            held = _pick(rows, fold, seed, "heldout", "post_embed", "all")
            val = _pick(rows, fold, seed, "val9", "post_embed", "all")
            print(f"{fold:<8} {seed:4d} {held:10.4f} {val:10.4f}", flush=True)

    print("\nval9 same_species vs cross_species", flush=True)
    print(f"{'fold':<8} {'seed':>4} {'stage':<12} {'same':>10} {'cross':>10}", flush=True)
    for fold in LOSO:
        for seed in range(5):
            for stage in ("pre_embed", "post_embed"):
                same = _pick(rows, fold, seed, "val9", stage, "same_species")
                cross = _pick(rows, fold, seed, "val9", stage, "cross_species")
                print(f"{fold:<8} {seed:4d} {stage:<12} {same:10.4f} {cross:10.4f}", flush=True)


def _pick(rows, fold, seed, track_set, stage, pair_type) -> float:
    for row in rows:
        if (
            row["fold"] == fold
            and row["seed"] == seed
            and row["track_set"] == track_set
            and row["stage"] == stage
            and row["pair_type"] == pair_type
        ):
            return float(row["mean_cosine"])
    raise SystemExit(f"REFUSE: missing row {fold} seed {seed} {track_set} {stage} {pair_type}")


if __name__ == "__main__":
    main()
