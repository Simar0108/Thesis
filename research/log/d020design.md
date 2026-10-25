# D-020 — H2 design basis

**Status.** Approved 2026-10-21 for launch, with the two limitations
in the Limitations section. The prior status line on this file was
"Not approved for launch." That gate is now open. Checkpoints go
under `checkpoints/h2/` only.
`h1_final_best` and `checkpoints/h1_stab_seed*` stay read-only.
SHA256 of `h1_final_best` remains
`2498d033ea02e2df1e312a58179226b649a9d3d5c7143b2d040fc9341ef86222`.

**Evidence.** Extract re-audit `fc7ace8`. Pooled-K sensitivity
`logs/h2_gompertzsensitivity.md`. Tray assignment
`logs/h2_tray_split.csv` and `logs/h2_tray_split_by_species.csv`.
H1b mechanism: `research/conclusions/growth_lawdecoding.md`,
`research/conclusions/contextceiling.md`.

## What this does not claim

HINTS (arXiv:2507.06336) already predicts growth-curve parameters.
This design does not claim that idea. The H2 question is whether one
species-level Gompertz `(r, K, λ)`, conditioned by a species
embedding, is identifiable on MFWD canopy size where a per-track head
on z0 was not.

## Inclusion

Usable means `valid_track` and at least 15 frames, counted after
extraction.

**In.** ARTVU 229, GALAP 201, POAAN 169, SOLNI 169, CHEAL 164,
ALOMY 163, STEME 150, ECHCG 139, SORFR 137, AGRRE 124. Total 1,645
usable tracks, 226 trays.

**Out.** PLAMA 116, PULDY 109, ACHMI 105 (the H1 species), and `Weed`.
Every other label is also out. `Weed` is not a species.

**VICVI tray 119901** is excluded from all H2 analysis
(`research/log/decisions.md`). It is one track, 32/32 frames named
`VEROF`. It would not have cleared ≥120 (VICVI usable = 1). Dropping
the tray leaves 0 VICVI tracks. VEROF itself stays out (82 usable).

## LOSO five

ARTVU, GALAP, CHEAL, STEME, ALOMY. Each clears ≥120, and the five
cover four eudicot families plus one grass. A LOSO run holds out one
of these five and trains on the other nine included species. POAAN,
SOLNI, ECHCG, SORFR, and AGRRE are never the held-out species.

The interpretability readout is the species-level `r` and `λ` against
the offline species Gompertz. **`K` recovery is not a pass/fail** for
a species that is ceiling-adjacent track by track (GALAP 0.62–0.64 of
tracks, CHEAL 0.59–0.63, ARTVU height 0.52, all at the 12× bound) or
bound-adjacent in the pooled sensitivity (the floor cases in
`logs/h2_gompertzsensitivity.md`). `K` is still estimated and still
reported.

## GA3

Stratify. Do not pool GA3+ with GA3− in a reported species parameter
or in a split that ignores the stratum. Digit 4 of `tray_id` is
**inferred**: `8` = minus, `9` = plus. Genze et al. 2024
(doi:10.1038/s41597-024-02945-6) says the barcode encodes species,
GA3 treatment, and replicate, and does not publish the digit map.
In these parquets digit 4 takes no other value. That is a supporting
observation, not a verification.

GA3− only, among the included species: ARTVU, POAAN, AGRRE, SORFR.
Mixed: GALAP, CHEAL, ALOMY, STEME, ECHCG, SOLNI. Several GA3+ strata
have one to four trays, so they do not all receive a test tray
(ALOMY plus 8 tracks, all train; ECHCG plus 13, all train; CHEAL plus
and SOLNI plus have train and val only).

## Split

Tray-disjoint. The H1 length split shared 12 trays between train and
test. An H2 tray id is in one split only, across species.

**Rule.** Inside each species and each inferred GA3 stratum, sort
trays by usable-track count descending, then `tray_id` ascending.
Assign each tray to the split whose usable-track count is farthest
below its target (train 0.70, val 0.15, test 0.15). One tray,
`121807`, holds both SORFR (5 usable) and GALAP (1). SORFR's proposal
wins, so that tray is train and the GALAP track inherits train.

| Split | Trays | Usable tracks | Share |
|---|---:|---:|---:|
| train | 129 | 1151 | 0.700 |
| val | 47 | 253 | 0.154 |
| test | 50 | 241 | 0.146 |

GA3− usable tracks: train 1030 (115 trays), val 225 (42), test 227
(46). GA3+: train 121 (14), val 28 (5), test 14 (4).

Usable tracks by species:

| Species | Train | Val | Test |
|---|---:|---:|---:|
| AGRRE | 88 | 19 | 17 |
| ALOMY | 111 | 27 | 25 |
| ARTVU | 160 | 34 | 35 |
| CHEAL | 116 | 29 | 19 |
| ECHCG | 103 | 18 | 18 |
| GALAP | 140 | 30 | 31 |
| POAAN | 116 | 23 | 30 |
| SOLNI | 119 | 27 | 23 |
| SORFR | 95 | 22 | 20 |
| STEME | 103 | 24 | 23 |

## Species-level growth law

Estimate **one** `(r, K, λ)` per species per size channel. Not one
vector per track, and not a head read from z0. D-024 closed that
head: it stayed at softplus initialization (`K` about 0.7 px/4
against an offline median near 1302), and the zero-init residual did
the fitting (`research/conclusions/growth_lawdecoding.md`).

`r` and `λ` are the identifiable species parameters. `K` is partially
identified. Per-track fits still pin to the 12× ceiling at the rates
above. Pooled median curves are not on that ceiling, but many sit on
the `0.8 y_max` floor, and that floor is stable under 12 h / 24 h /
48 h bins and under a stacked fit
(`logs/h2_gompertzsensitivity.md`). Two pooled values leave the floor
under one alternative only: SOLNI width at 48 h (0.924) and CHEAL
height when stacked (0.933).

## Evaluation battery

Reported for every COMPLETE seed, in-window and on the prefix-60 tail
when that protocol is run:

- MSE
- MAE beside MSE
- fraction of held-out observations inside the cross-seed min/max band
- per-track size error

The LOSO species readout reports `r` and `λ`. It does not treat `K`
agreement as pass/fail for the ceiling-adjacent and floor-adjacent
cases named above.

## Inherited H1 recipe

From `ode/train_h1_seed.py` `H1_HP` and `scripts/run_h1_stab.sh`. Not
a new search.

| Piece | Value |
|---|---|
| Latent size | 64 |
| Context frames | 3 |
| Horizon curriculum | 0.3 to 1.0, epochs 100–250 |
| EMA | 0.999 |
| Checkpoint | minimum `val_full_horizon_mse` |
| Solver | `dopri5`, rtol = atol = 1e-6 |
| NFE | pause when `ode_nfe` stays above 150 for 3 epochs |
| Epochs | 400 |
| Track embedding | off (`use_track_embed=False`, D-019) |
| `normalize_z0` | on |
| `xy_loss_weight` | 0 |

Species enters as a **species embedding**. There is no track-id
table. `hybrid_loss` masking is unchanged.

## Checkpoints

New runs write under `checkpoints/h2/` only. They do not write
`checkpoints/h1_stab_seed*`, `checkpoints/h1_final_best/`,
`checkpoints/h1bctxK/`, or `checkpoints/h1_d024_seed*`.

Batch scripts source `scripts/batch_env.sh` (`LD_PRELOAD` unset,
full-path interpreter, `TMPDIR=/tmp`, W&B under the repo `wandb/`
tree). A long queue keeps the heartbeat in
`scripts/run_queue.sh`.

## Limitations

Two facts are part of the approved design, not defects to retune
after jobs start.

1. Tray `121807` is a stated shared-train exception. The tray holds
   6 usable tracks: SORFR 5 and GALAP 1. Both species proposed the
   same tray, and the inherited split keeps all 6 tracks in train.
   The tray is not cut in half.

2. ALOMY-plus and ECHCG-plus are train-only strata. ALOMY-plus is 8
   tracks, all train. ECHCG-plus is 13 tracks, all train. Neither
   stratum has a val tray or a test tray, so a GA3+ error for those
   two species is not estimable from a held-out tray. Digit 4 of
   `tray_id` remains an inference.

3. A species whose offline rate is near zero makes the Zwietering lag
   explode (`λ_zw = λ_inf − 1/r`); ECHCG's law-init value, about
   −1,003,120 h, is that initialization artifact and is not a fitted
   lag or a pass/fail quantity (D-025 outcome).

## Seeds

Five seeds, 0 through 4, one seed per `sbatch`, matching the H1 lock.
Five LOSO holdouts give 25 jobs. Prefix-60 is not part of this launch.
The tail protocol is scored only if a later run trains it.

Launch follows this file. Do not retune thresholds after jobs start.
