# H2 sparsity stress, ODE and LSTM

**Date.** 2026-10-26. Eval only. No training, no fine-tuning. Secondary analysis, not a gate. Both outcomes are reportable.

## Protocol, fixed before scoring

Held-out tracks are the tracks behind `eval/evaluate_h2.py`: every usable track of the held-out species. Full cadence is not run again. The ODE full-cadence number is the published all-frame size MSE in `checkpoints/h2/loso_*/eval.json`: ARTVU 0.4308, GALAP 0.4955, CHEAL 0.6699, STEME 0.3265, ALOMY 1.1850. The LSTM full-cadence numbers are the published scores in `checkpoints/h2_baselines/loso_*/lstm_score.json`. The LSTM all-frame number counts the three context frames as zero error. The ODE all-frame number does not. There is no published ODE post-context number, and this run does not create one.

Frames are the timestamp-sorted rows that remain after the dataset's finite-value drop. The first three of those frames are always kept.

| Level | Rule |
|---|---|
| stride2 | Keep every index divisible by 2, then put the first three back. |
| stride3 | Keep every index divisible by 3, then put the first three back. |
| random50 | One `numpy` generator seeded 0 per holdout. Tracks run in ascending `track_id`. Each frame after the third is kept when the draw is below 0.5. |

The same kept frames are given to both models. Size error is the z-scored width and height used by `eval/evaluate_h2.py`, with sigma fit on that fold's train split. Post-context error is the error on kept frames after the first three. It is the primary sparse number. All-frame error is reported beside it. For the LSTM, all-frame still counts the three context frames as zero error, matching the published LSTM number. For the ODE, all-frame is the model's error on every kept frame, matching `evaluate_h2.py`.

`LSTMGrowthModel` consumes a time gap. The gap is the difference of timestamps after those timestamps are scaled to the unit interval over the sequence it is given. The sparse run passes the true timestamps of the kept frames. The gap is the true elapsed time divided by the span of the kept frames. It is not replaced by a unit step. The base-wave ARTVU fold uses all five `COMPLETE` seeds. The seed-2 exception belongs to law-init.

The degradation ratio is the sparse value divided by the published full-cadence value of the same column. The ratio defined for both models is the all-frame ratio. The LSTM also has a post-context ratio against its published post-context number. The ODE post-context ratio is not computed. A smaller ratio is the more graceful degradation. On a level, the ODE ratio is smaller on a fold when it is strictly smaller than the LSTM all-frame ratio. The count of such folds is the comparison.

## Results

Job `30816616` on intel, exit 0, 6 min 16 s. Every held-out track is still in the score: 229, 201, 164, 150, 163. Each track was integrated on its own kept timestamps. The published full-cadence ODE number came from the batched scorer. Density is the fraction of frames kept after the first three are put back, so it sits above one half and above one third.

### Every second frame

| Holdout | Density | ODE post mean (min–max) | ODE all mean (min–max) | ODE all ratio | LSTM post | LSTM post ratio | LSTM all | LSTM all ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ARTVU | 0.523 | 0.9756 (0.7767–1.1630) | 0.8742 (0.6958–1.0417) | 2.029 | 0.1761 | 0.551 | 0.1576 | 0.522 |
| GALAP | 0.547 | 1.2083 (0.9678–1.4182) | 0.9669 (0.7764–1.1336) | 1.952 | 0.6164 | 1.435 | 0.4911 | 1.287 |
| CHEAL | 0.540 | 1.7039 (1.3121–2.7022) | 1.4078 (1.0846–2.2314) | 2.102 | 0.1310 | 0.724 | 0.1080 | 0.659 |
| STEME | 0.533 | 0.7159 (0.3890–0.9633) | 0.6126 (0.3331–0.8236) | 1.876 | 0.3228 | 1.399 | 0.2756 | 1.295 |
| ALOMY | 0.541 | 1.3870 (1.2543–1.4663) | 1.1406 (1.0309–1.2064) | 0.962 | 1.7155 | 1.309 | 1.4084 | 1.190 |

ODE all-frame ratio smaller than the LSTM all-frame ratio on 1 of 5 folds.

### Every third frame

| Holdout | Density | ODE post mean (min–max) | ODE all mean (min–max) | ODE all ratio | LSTM post | LSTM post ratio | LSTM all | LSTM all ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ARTVU | 0.376 | 0.9692 (0.7655–1.1560) | 0.8292 (0.6547–0.9886) | 1.925 | 0.1892 | 0.592 | 0.1617 | 0.535 |
| GALAP | 0.420 | 1.1842 (0.9522–1.3821) | 0.8765 (0.7074–1.0213) | 1.769 | 0.6357 | 1.480 | 0.4674 | 1.224 |
| CHEAL | 0.408 | 1.7124 (1.3260–2.6928) | 1.3186 (1.0217–2.0720) | 1.968 | 0.1368 | 0.756 | 0.1051 | 0.641 |
| STEME | 0.394 | 0.7283 (0.3979–0.9748) | 0.5861 (0.3206–0.7835) | 1.795 | 0.3471 | 1.504 | 0.2784 | 1.309 |
| ALOMY | 0.409 | 1.3353 (1.1980–1.4163) | 1.0219 (0.9160–1.0847) | 0.862 | 1.7391 | 1.327 | 1.3275 | 1.122 |

ODE all-frame ratio smaller than the LSTM all-frame ratio on 1 of 5 folds.

### Random 50% drop, seed 0

| Holdout | Density | ODE post mean (min–max) | ODE all mean (min–max) | ODE all ratio | LSTM post | LSTM post ratio | LSTM all | LSTM all ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ARTVU | 0.528 | 0.9661 (0.7655–1.1513) | 0.8667 (0.6865–1.0325) | 2.012 | 0.1870 | 0.585 | 0.1676 | 0.555 |
| GALAP | 0.557 | 1.2326 (0.9952–1.4382) | 0.9910 (0.8021–1.1552) | 2.000 | 0.6113 | 1.424 | 0.4893 | 1.282 |
| CHEAL | 0.551 | 1.7165 (1.3246–2.7111) | 1.4238 (1.0992–2.2476) | 2.125 | 0.1311 | 0.724 | 0.1085 | 0.662 |
| STEME | 0.539 | 0.7442 (0.4010–0.9999) | 0.6380 (0.3440–0.8565) | 1.954 | 0.2850 | 1.235 | 0.2437 | 1.146 |
| ALOMY | 0.551 | 1.4108 (1.2697–1.4926) | 1.1645 (1.0475–1.2326) | 0.983 | 1.6949 | 1.294 | 1.3968 | 1.181 |

ODE all-frame ratio smaller than the LSTM all-frame ratio on 1 of 5 folds.

The pre-declared comparison is the all-frame ratio. At each of the three levels that ratio is smaller for the ODE on 1 of 5 folds. The ODE does not degrade more gracefully than the LSTM on this comparison.

## Not verified

The ODE post-context ratio has no published full-cadence denominator, and full cadence was not rerun. The LSTM all-frame column counts the three context frames as zero error. The ODE all-frame column does not. The published ODE denominator was scored in batches that share the longest track's time grid. This run scores one track at a time on that track's kept timestamps. The LSTM gap is the true gap divided by the span of the kept frames, so a dropped last frame shortens the span. The random draw is one generator seeded 0 inside each holdout, with tracks in `track_id` order. No checkpoint was written.
