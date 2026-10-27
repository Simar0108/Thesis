# H2 prefix-60 tail, base wave

**Date.** 2026-10-25. Eval only. The checkpoints are `checkpoints/h2/loso_*/seed*/best.ckpt`, scored as trained on the full horizon. The window is the last 40% of each held-out track: frames with `t > t0 + 0.6 * (t_last - t0)`, the cut in `eval/evaluate_extrap.py`. Size MSE uses the same train-only z-score as `eval/evaluate_h2.py`. Output is `checkpoints/h2_prefix60/`, not a write into the base checkpoint files.

Job `30573336` on intel, exit 0, 22 s, code `3ff4c53`. Every seed had a `COMPLETE` file. Every held-out track contributed a tail. The full-horizon column is the published five-seed mean from `checkpoints/h2/loso_*/eval.json`.

| Holdout | Full-horizon MSE | Tail MSE | Tail MAE | Tail / full | Tail points |
|---|---:|---:|---:|---:|---:|
| ARTVU | 0.4308 | 0.7141 | 0.7118 | 1.66 | 10552 |
| GALAP | 0.4955 | 0.8587 | 0.7174 | 1.73 | 4770 |
| CHEAL | 0.6699 | 1.0730 | 0.9075 | 1.60 | 4596 |
| STEME | 0.3265 | 0.5983 | 0.5758 | 1.83 | 4704 |
| ALOMY | 1.1850 | 2.3892 | 1.1581 | 2.02 | 4130 |

Both columns are the shared-grid score. D-026 does not substitute the own-timestamps full-horizon mean into this ratio, because the tail was not rescored. The late window is harder than the full track on every fold, by a factor of about 1.6 to 2.0, on that shared grid. CHEAL seed 4 is still the outlier (tail 1.863 against 0.788–0.961). This is not the H1 prefix-60 protocol. Those models were trained on the first 60% and scored on the rest. These checkpoints were trained on the full horizon, and only the score is restricted. The H1 tail number (ode_clean test tail mean 2.27) is a different species and a different training cut, so it is not a denominator for this table. What this table does say is that species conditioning, on a model that already saw the late frames in training, does not bring the held-out tail down to the full-horizon error.
