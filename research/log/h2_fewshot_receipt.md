# H2 few-shot receipt

Approved 2026-10-25, before `sbatch`. Protocol:
`research/log/h2_fewshot_design.md`.

Each job reads `checkpoints/h2/loso_{holdout}/seed{n}/best.ckpt` and
writes `checkpoints/h2_fewshot/loso_{holdout}/seed{n}/` only. One seed
per job, seeds 0–4, holdouts ARTVU, GALAP, CHEAL, STEME, ALOMY.
Partition `intel`, 4 CPUs, 32G, 2 hours. Horizon fraction is 1.0 for
the 20 epochs and for both scores. Trainable parameters are the
held-out species-embedding row and the held-out species-law row.
Learning rate `5e-4`. No `K` loss. No validation selection. Weights &
Biases only. The score denominator is that species' existing test
trays, cold start and few-shot. It is not the full-species LOSO mean.

Adaptation trays, from the design file: ARTVU 132801 and 132803 (10
tracks), GALAP 109801 and 109802 (35), CHEAL 103801 and 103803 (14),
STEME 117801 and 117802 (24), ALOMY 101801 and 101802 (28).

Law-init held-out scoring is already in D-025 and is not an input to
this arm.

Smoke 30570066 passed (`adapt_tracks=10`, `test_tracks=35`,
`dirty=False`) before the 25 jobs. All 25 exited 0 in 22–40 seconds
on `84fde82`. Frozen species rows did not move. Epoch 19 is in the
logs. Score files are `checkpoints/h2_fewshot/loso_{holdout}/seed{n}/score.json`.

| Holdout | Jobs |
| --- | --- |
| ARTVU 0–4 | 30570232, 30570233, 30570234, 30570235, 30570236 |
| GALAP 0–4 | 30570237, 30570238, 30570239, 30570240, 30570241 |
| CHEAL 0–4 | 30570242, 30570243, 30570244, 30570245, 30570246 |
| STEME 0–4 | 30570247, 30570248, 30570249, 30570250, 30570251 |
| ALOMY 0–4 | 30570252, 30570253, 30570254, 30570255, 30570256 |

Test-tray size error, five-seed means. This denominator is not the
full-species LOSO mean.

| Holdout | Cold-start MSE | Few-shot MSE | Cold-start MAE | Few-shot MAE | Seeds improved |
| --- | ---: | ---: | ---: | ---: | ---: |
| ARTVU | 0.2607 | 0.2400 | 0.4005 | 0.3807 | 5/5 |
| GALAP | 0.6319 | 0.6313 | 0.5293 | 0.5142 | 3/5 |
| CHEAL | 0.7179 | 0.6420 | 0.6878 | 0.6441 | 5/5 |
| STEME | 0.5234 | 0.5140 | 0.5020 | 0.4928 | 4/5 |
| ALOMY | 1.0991 | 1.0952 | 0.7183 | 0.7181 | 3/5 |

## D-026

Job `30847467` rescored the cold start and `epoch20.ckpt` on the same test trays, one track at a time. The table above is the shared-grid score. Track counts are unchanged.

| Holdout | Cold-start MSE | Few-shot MSE | Delta | Seeds lower |
| --- | ---: | ---: | ---: | ---: |
| ARTVU | 0.6586 | 0.6095 | −0.049 | 5/5 |
| GALAP | 1.2516 | 1.1249 | −0.127 | 5/5 |
| CHEAL | 1.2150 | 1.0958 | −0.119 | 5/5 |
| STEME | 0.8407 | 0.7882 | −0.052 | 5/5 |
| ALOMY | 1.2370 | 1.2362 | −0.001 | 2/5 |

The five-seed mean is lower after adaptation on every fold. ALOMY seeds 2, 3, and 4 are higher. MAE is in `research/log/d026_scorer.md`.

No further training wave is authorized by this receipt. Validation
diagnostics (`train_dz_dt_size_std`, acceleration, `val_track_mse_mean`)
were not logged, because the protocol does not run validation.
