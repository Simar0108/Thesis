# D-026 — Scorer discrepancy

**Date.** 2026-10-26. Eval only. No training. No threshold change. Checkpoints are read, not written.

This file states the authoritative semantics, the mechanism of the shared-grid call, and the tracks the decomposition will use. It is written before that decomposition and before the rescore. Outcome numbers do not belong in this section.

## Authoritative semantics

The quantity this model class is accountable for is the size error of one track integrated on that track's own timestamps. Frame *i* is the model's output at that track's time *t_i*, compared with the observation at *t_i*. A batch is a way to run several of those integrals. It is not allowed to change the time argument of any track.

The per-track, own-timestamps path is the definition. The batched shared-grid path in `eval/evaluate_h2.py` was an optimization: one `odeint` per batch of 32, on `t[lengths.argmax()]`, with the padded batch tensor passed as `t_hours`. That call is not the definition. The same forward is in `eval/evaluate_h2_tail.py` and in the few-shot cold and adapted scores (`ode/train_h2_fewshot.py` calls `_score`).

The own-timestamps call is `_score` with batch size 1, so `lengths.argmax()` is the track itself and `t` is that track's timestamps. Same dataset, same `min_observations=15`, same train-only z-score. Job `30833178` already produced the base-wave all-frame and post-context MSE on this call. Those are the authoritative base-wave denominators. This rescore checks them and adds MAE, cross-seed coverage, per-track MSE, and the in-distribution test. The published `eval.json` figures stay on record as the shared-grid score.

## What the shared grid changes, before any number is read

`LatentODE.forward` builds `t_norm` from the single vector it is given. In a batch that vector is the longest track's clock.

- The context encoder reads the scored track's first three states and the first three entries of that shared clock. A track that is not the longest in its batch is encoded against another track's times.
- `odeint` evaluates the latent state on the shared clock. Frame *i* of a shorter track is read out at the longest track's normalized time *i*, which is not the shorter track's own fraction of its own span.
- Species Gompertz is painted in absolute hours. For valid frames those hours are the scored track's own timestamps, because the collate pads by repeating the last real timestamp and the score slices at the true length. The residual is added at the shared `t_norm`.
- A track that is the longest in its batch is integrated on its own grid. The two paths are the same forward call. Any difference there is numerical. Divergence is a property of tracks that are not the longest in the batch the unshuffled loader put them in. Loader order is `shuffle=False`, batch 32, dataset order.

## Other scores

LSTM `_normalise_timestamps` already divides each row by that row's own first and last valid timestamp. The published LSTM score is own-timestamps inside the batch. Persistence copies the last context size and does not read time. Both are still rescored at batch size 1, so the ODE-versus-baseline table is one path. If they reproduce the published numbers, the table can still move, because the ODE side moves. The context caveat stays: LSTM and persistence all-frame columns count the three context frames as zero error, and the ODE all-frame column does not.

Law-init, the species expansion, and few-shot were scored with `_score`. Law-init versus base, and expansion versus base, used the shared grid on both sides. That is internally consistent on the old path. Both sides are rescored on the own-timestamps path before any statement that the verdict survives. Few-shot stays the held-out species' existing test trays, cold start and adapted, not the full held-out species. ARTVU law-init seed 2 is included without a `COMPLETE` file, the same inclusion as D-025.

The prefix-60 tail uses the shared-grid forward. It is not in this rescore. Its tail-to-full ratio is internally consistent on the shared grid and stays labeled as that. It is not recomputed against the own-timestamps full-horizon number.

## Decomposition, tracks fixed before the run

One checkpoint: `checkpoints/h2/loso_ARTVU/seed0/best.ckpt`. Same held-out loader as `evaluate_h2`. Tracks are chosen from lengths and batch position, not from error.

1. The longest held-out track. Ties take the earlier track in dataset order, which is the track `lengths.argmax()` returns in its batch. The framewise absolute difference of the two predictions is a numerical zero.
2. The shortest track that shares a batch with a strictly longer track. Ties take the earlier track.
3. In the first batch, the track whose length is closest to half the longest length in that batch, and whose length is strictly shorter. Ties take the earlier track.

For each frame, both size channels: the observation, the own-grid prediction, the shared-grid prediction, the absolute difference of the predictions, the track's own timestamp, and the shared clock's timestamp at that index. No track is added after the differences are seen.

## Rescore

One eval job. Outputs under `figures/d026/`. Nothing under `checkpoints/` is overwritten.

- Base wave, five folds, five `COMPLETE` seeds. Held-out and in-distribution test.
- Law-init, five folds, five seeds, seed 2 included as above.
- Expansion, five folds, five `COMPLETE` seeds. Sigma fit on the nine-species train split, matching the published expansion score.
- Few-shot, cold start from the base checkpoint and adapted from `epoch20.ckpt`, test trays only.
- LSTM seed 0 and persistence, batch size 1, published context convention.

## What this investigation is

The sparsity stress was a secondary hypothesis. Its sparse scores used one track at a time and its full-cadence denominator used the shared grid. Re-deriving that denominator the second way, in job `30833178`, moved four of the five headline folds. Aggregation and path differences silently change what a number means, and the change shows up only when the number is derived a second way. The receipts were on disk before the jobs, which is what they are for. The mechanism chapter of the thesis has a section on evaluation integrity still to be written. The framing document and the writeup are not edited in this step.
