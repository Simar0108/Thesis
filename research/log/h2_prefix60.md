# H2 prefix-60 tail, base wave

**Date.** 2026-10-25. Eval only. The checkpoints are `checkpoints/h2/loso_*/seed*/best.ckpt`, scored as trained on the full horizon. The window is the last 40% of each held-out track: frames with `t > t0 + 0.6 * (t_last - t0)`, the cut in `eval/evaluate_extrap.py`. Size MSE uses the same train-only z-score as `eval/evaluate_h2.py`. Output is `checkpoints/h2_prefix60/`, not a write into the base checkpoint files.

The job that fills the table is recorded below once it is submitted. The full-horizon column is the published five-seed mean from `checkpoints/h2/loso_*/eval.json`.

| Holdout | Full-horizon MSE | Tail MSE | Tail MAE |
|---|---:|---:|---:|
| ARTVU | 0.4308 | pending | pending |
| GALAP | 0.4955 | pending | pending |
| CHEAL | 0.6699 | pending | pending |
| STEME | 0.3265 | pending | pending |
| ALOMY | 1.1850 | pending | pending |
