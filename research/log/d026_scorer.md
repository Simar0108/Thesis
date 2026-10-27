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

## Results

Job `30847467` on intel, exit 0, 7 min 40 s, code `c2728df`. Held-out size counts match the published score: 25090, 10850, 10382, 11528, 10092 values and 229, 201, 164, 150, 163 tracks. Base-wave all-frame MSE matches job `30833178` exactly. Post-context MSE matches within `4e-9`.

### Where the two paths diverge

Same checkpoint, `checkpoints/h2/loso_ARTVU/seed0/best.ckpt`. The three tracks are the ones named above.

Track 5499 is the longest held-out track, length 97, batch 5, and it is the first maximum in that batch. The two clocks are the same timestamp at every frame. The largest absolute difference of the two size predictions is `4.3e-6`. Both track MSEs are 2.1614.

Track 5426 is the shortest track sharing a batch with a longer one, length 19 in a batch whose maximum is 90. The predictions differ at frame 0, by 0.119 and 0.128 on the two size channels. The mean of the larger channel gap is 0.246 in the first third, 0.877 in the middle third, and 1.705 in the last third. The last frame differs by 2.139 and 2.114. The track's own first timestamp is −48.0 h. The shared clock's first timestamp is 0.0 h. The largest clock gap on the track is 55.1 h. Own-grid track MSE is 1.743. Shared-grid track MSE is 0.025.

Track 5283 is the half-length track in the first batch, length 45 against a batch maximum of 77. The predictions differ at frame 0, by 0.076 and 0.077. The absolute gap passes 0.1 at frame 8 and is 0.988 and 0.980 at the last frame. Own-grid track MSE is 0.492. Shared-grid track MSE is 0.089.

On these two tracks the shared grid reports a smaller error than the track's own clock, and the two predictions are already apart at the first frame. The fold means below move in that same direction on four of the five species. ALOMY's two full-cadence denominators stay close (1.1850 and 1.2006).

### Base wave, own timestamps

| Holdout | MSE (min–max) | MAE | Post-context MSE | Coverage | Median track | In-distribution MSE |
|---|---:|---:|---:|---:|---:|---:|
| ARTVU | 0.8849 (0.7117–1.0532) | 0.7762 | 0.9358 | 0.0541 | 0.8412 | 0.8152 |
| GALAP | 0.9993 (0.7981–1.1775) | 0.7869 | 1.1217 | 0.1033 | 0.8593 | 0.8165 |
| CHEAL | 1.4829 (1.1421–2.3555) | 1.0141 | 1.6365 | 0.0510 | 1.4018 | 0.8604 |
| STEME | 0.6482 (0.3552–0.8698) | 0.6449 | 0.7022 | 0.1134 | 0.5541 | 0.6447 |
| ALOMY | 1.2006 (1.0916–1.2699) | 0.8273 | 1.3284 | 0.0985 | 0.9758 | 0.5718 |

The shared-grid held-out means were 0.4308, 0.4955, 0.6699, 0.3265, 1.1850. Mean track MSE remains above the median on every fold. The gap is smaller than in the shared-grid diagnostic. In-distribution seeds now span 0.7013–0.8775, 0.7799–0.8657, 0.8275–0.8844, 0.6221–0.6686, and 0.5529–0.5870. STEME held-out seeds are 0.3552, 0.4942, 0.7024, 0.8195, 0.8698, so two sit below that fold's in-distribution band and three sit above. ALOMY seeds run from 1.0916 to 1.2699. CHEAL seed 4 is 2.3555 against 1.1421–1.3561 for the other four. The worst five tracks, mean across seeds, are ARTVU 7691, 5397, 5501, 5396, 5499; GALAP 7049, 7816, 7849, 7842, 7955; CHEAL 7937, 5547, 5562, 7935, 6942; STEME 5101, 8181, 5133, 5099, 8203; ALOMY 8856, 6431, 8512, 3991, 6338. Their widths were not re-read. The canopy notes in `h2_losodiagnostic.md` stay with the shared-grid ranking.

### Law-init against the base wave

Both columns are own-timestamps. Delta is law-init minus base. The shared-grid verdict in D-025 was higher on four folds and lower on CHEAL.

| Holdout | Law-init MSE | Base MSE | Delta | MAE | Coverage | Median track |
|---|---:|---:|---:|---:|---:|---:|
| ARTVU | 0.6545 | 0.8849 | −0.230 | 0.6299 | 0.0396 | 0.4775 |
| GALAP | 1.0027 | 0.9993 | +0.003 | 0.6810 | 0.0159 | 0.5212 |
| CHEAL | 0.4785 | 1.4829 | −1.004 | 0.5494 | 0.0508 | 0.3412 |
| STEME | 0.8844 | 0.6482 | +0.236 | 0.7026 | 0.0421 | 0.6771 |
| ALOMY | 2.4917 | 1.2006 | +1.291 | 1.0364 | 0.0538 | 1.1497 |

ARTVU seed 2 is included and marked `scored_without_complete`. Law-init is lower on ARTVU and CHEAL, higher on STEME and ALOMY, and higher by 0.003 on GALAP. The shift from the shared grid is fold-dependent, so the four-fold count does not carry over.

### Expansion against the base wave

Sigma is still the nine-species train split. Delta is expanded minus base, both own-timestamps. The shared-grid deltas were −0.033, +0.010, −0.239, +0.010, +0.234.

| Holdout | Expanded MSE | Base MSE | Delta | MAE | Coverage |
|---|---:|---:|---:|---:|---:|
| ARTVU | 1.0106 | 0.8849 | +0.126 | 0.8081 | 0.0749 |
| GALAP | 0.8681 | 0.9993 | −0.131 | 0.7147 | 0.0648 |
| CHEAL | 1.3141 | 1.4829 | −0.169 | 0.9494 | 0.0296 |
| STEME | 0.5990 | 0.6482 | −0.049 | 0.6165 | 0.0809 |
| ALOMY | 1.1593 | 1.2006 | −0.041 | 0.7838 | 0.0998 |

Expanded MSE is higher on ARTVU and lower on the other four folds. Seed ranges are ARTVU 0.5744–1.7010, GALAP 0.7477–1.0562, CHEAL 1.0958–1.5014, STEME 0.4280–0.8344, ALOMY 1.1060–1.2308.

### Few-shot, test trays

The population is unchanged: 35, 31, 19, 23, 25 tracks. This is still not the full-species LOSO mean.

| Holdout | Cold MSE | Few-shot MSE | Delta | Cold MAE | Few-shot MAE | Seeds lower |
|---|---:|---:|---:|---:|---:|---:|
| ARTVU | 0.6586 | 0.6095 | −0.049 | 0.6876 | 0.6581 | 5/5 |
| GALAP | 1.2516 | 1.1249 | −0.127 | 0.8726 | 0.8168 | 5/5 |
| CHEAL | 1.2150 | 1.0958 | −0.119 | 0.9260 | 0.8729 | 5/5 |
| STEME | 0.8407 | 0.7882 | −0.052 | 0.7163 | 0.6907 | 5/5 |
| ALOMY | 1.2370 | 1.2362 | −0.001 | 0.8721 | 0.8734 | 2/5 |

The five-seed mean is lower after adaptation on every fold. ALOMY seeds 2, 3, and 4 are higher. The shared-grid receipt had mean drops of 0.021, 0.001, 0.076, 0.009, and 0.004, with seed counts 5/5, 3/5, 5/5, 4/5, 3/5.

### LSTM and persistence

Batch size 1 reproduces the published LSTM JSON within `1.6e-7` and the published persistence JSON exactly. The ODE column below is the own-timestamps all-frame mean. LSTM and persistence all-frame columns still count the three context frames as zero error.

| Holdout | ODE all | ODE post | LSTM all | LSTM post | Persistence all | Persistence post |
|---|---:|---:|---:|---:|---:|---:|
| ARTVU | 0.8849 | 0.9358 | 0.3021 | 0.3196 | 0.9816 | 1.0384 |
| GALAP | 0.9993 | 1.1217 | 0.3817 | 0.4294 | 1.4933 | 1.6800 |
| CHEAL | 1.4829 | 1.6365 | 0.1638 | 0.1810 | 0.7647 | 0.8448 |
| STEME | 0.6482 | 0.7022 | 0.2127 | 0.2307 | 1.2441 | 1.3494 |
| ALOMY | 1.2006 | 1.3284 | 1.1831 | 1.3101 | 3.0320 | 3.3573 |

LSTM all-frame and post-context are lower on all five folds. Persistence all-frame is lower on CHEAL and higher on the other four.

### In-distribution test, law-init and expansion

Job `31096022`, exit 0, 5 min 25 s. The population is the test trays of the nine training species, the same call as the base-wave in-distribution column. Track counts match that column: 206, 210, 222, 218, 216. ARTVU law-init seed 2 is included without a `COMPLETE` file. The shared-grid means are `indist_mse_mean` in the published `eval.json` files.

| Holdout | Law-init own | Law-init shared | Expansion own | Expansion shared | Base own | Base shared |
|---|---:|---:|---:|---:|---:|---:|
| ARTVU | 0.5017 | 0.5317 | 1.0893 | 0.5911 | 0.8152 | 0.5448 |
| GALAP | 0.4328 | 0.4667 | 0.9833 | 0.5370 | 0.8165 | 0.5027 |
| CHEAL | 0.4527 | 0.4900 | 1.1733 | 0.5833 | 0.8604 | 0.5495 |
| STEME | 0.4359 | 0.4650 | 0.7816 | 0.5326 | 0.6447 | 0.4902 |
| ALOMY | 0.3856 | 0.4299 | 0.8007 | 0.5524 | 0.5718 | 0.5176 |

Law-init own-timestamps seeds sit within about 0.008 on every fold. Expansion seeds span 1.0067–1.1459, 0.9352–1.0414, 1.1010–1.2391, 0.7498–0.8030, and 0.7860–0.8230. On the base wave and the expansion, the own-timestamps mean is higher than the shared-grid mean on every fold. On law-init it is lower on every fold. Held-out versus this in-distribution mean, both own-timestamps: law-init held-out is higher on all five folds. Expansion held-out is lower on ARTVU (1.0106 against 1.0893), GALAP (0.8681 against 0.9833), and STEME (0.5990 against 0.7816), and higher on CHEAL and ALOMY.

The corrected worst-track canopies are in `research/log/h2_losodiagnostic.md`. Seventeen of the 25 tracks sit below their species' 15th percentile of track-maximum width. The evaluation-integrity subsection is in `research/conclusions/noveltypositioning.md`.

## Not verified

The prefix-60 tail was not rescored. Its tail-to-full ratio stays the shared-grid ratio. The decomposition is three tracks and one checkpoint. No training diagnostic was produced. No file under `checkpoints/` was written. `paper/draft.md` is the H1 draft and was not edited. The H1 conclusion files do not cite this shared-grid score.
