# Few-shot held-out adaptation — design only

**Status.** Approved 2026-10-25 for one run of the protocol below.
Adapted weights go to `checkpoints/h2_fewshot/` only.
`checkpoints/h2/` is read-only. A fresh Trainer would otherwise leave
all 20 epochs at the curriculum start of 0.3, so this approved run
sets the horizon fraction to 1.0 for the adaptation and for both
scores. The tray table is unchanged.

## Question

The base-wave LOSO row for the held-out species stays at
initialization. This arm asks whether a short update of that row, on
a small pre-registered set of its trays, lowers size MSE on the
remaining test trays. It is a cold-start versus few-shot comparison.
It is not a new training wave and it does not open `checkpoints/h2/`
for writing.

## Checkpoint and what is allowed to move

Start from the base-wave file
`checkpoints/h2/loso_{holdout}/seed{n}/best.ckpt`. One job per
existing seed. Eval-only fine-tune.

Trainable parameters: the held-out row of `species_embedding` and the
held-out row of `species_law`. Every other parameter stays frozen,
including `size_residual`, the affine decoder, and the other nine
species rows. No `K` loss. The loss stays `hybrid_loss` with the
existing weights. Learning rate `5e-4`, 20 epochs, no early stopping
on the test trays, no learning-rate search. `dopri5` tolerances stay
`1e-6`. Log to Weights & Biases only.

The adaptation set is not used to pick the epoch. There is no val
peek. Epoch 20 is the scored checkpoint. If that is too crude, the
revision has to be written here before any job, not after the first
loss curve.

## Which trays

The tray list is the existing split
`logs/h2_tray_split_by_species.csv`. For each LOSO species, sort its
train trays by `tray_id` and take the shortest prefix of at most two
trays whose usable-track count reaches `ceil(0.10 × species usable)`,
or two trays if that count is still short. Test trays are the score
set. Val trays are unused.

| Species | Adaptation trays (tracks, GA3) | Adaptation tracks | Test tracks |
| --- | --- | ---: | ---: |
| ARTVU | 132801 (4, minus), 132803 (6, minus) | 10 | 35 |
| GALAP | 109801 (18, minus), 109802 (17, minus) | 35 | 31 |
| CHEAL | 103801 (8, minus), 103803 (6, minus) | 14 | 19 |
| STEME | 117801 (14, minus), 117802 (10, minus) | 24 | 23 |
| ALOMY | 101801 (13, minus), 101802 (15, minus) | 28 | 25 |

The two-tray cap is why ARTVU and CHEAL stay under 10%. The prefix
is tray-id order from the split file. It was not chosen from
`eval.json`.

## Score

Both arms are scored on the test trays only.

- Cold start: the saved checkpoint, no gradient step, test-tray size
  MSE, MAE, and per-track size MSE.
- Few-shot: the same checkpoint after the 20 frozen-body epochs,
  same test trays.

The published LOSO means (ARTVU 0.4308 and the rest, the shared-grid score) cover every
usable track of the held-out species. They are a different denominator
and are not the baseline of this arm. D-026 moves the full-species denominator to the own-timestamps means in `research/log/d026_scorer.md`. That denominator is still not the baseline of this arm. Spearman of `r` is not an
endpoint here: the held-out row would be fit on that species's own
trays, so agreement with the offline fit of those same plants is not
a transfer result.

## What this file does not authorize

The 2026-10-25 approval is one 25-seed run under the receipt
`research/log/h2_fewshot_receipt.md`. It does not authorize a second
wave, a learning-rate change, or a different tray list. H1 and H1b
stay unread for writing.
