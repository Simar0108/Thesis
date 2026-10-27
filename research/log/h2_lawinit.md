# H2 law-init fix-forward

Pre-registered 2026-10-23, after the LOSO eval and the offline-parameter
counterfactual, and before this wave's jobs were submitted.

## Why this run exists

The trained species table left `K` at 0.65–0.84 px/4. Substituting the
24 h pooled offline `(r, K, λ)` and zeroing the residual last layer
lowered validation size MSE on all 25 checkpoints (mean drop 0.132).
The same substitution with the trained residual left on raised that
MSE (mean change about +0.84). The readout can represent the validation
canopies. The residual, fit on top of the near-init curve, is what
blocks the offline parameters.

## What changes

- Initialize the nine training species from the 24 h median-bin pooled
  Gompertz in `checkpoints/h2/h2_gompertz_sensitivity.json`. `r` is per
  hour, `K` is px/4, `λ` is the Zwietering lag `λ_inf − 1/r`.
- The held-out species row stays at zero initialization and stays
  gradient-masked. Its offline fit is not loaded. That fit was computed
  on the held-out tracks.
- Freeze `size_residual` for epochs 0–49. It becomes trainable at epoch
  50. No other freeze changes. The affine decoder freeze stays at 50.
- No `K` loss is added for any species. That includes the
  ceiling-adjacent per-track cases named in D-020 (GALAP, CHEAL, and
  ARTVU height). Pooled `K` used for initialization is the 24 h median
  curve, which is not the 12× ceiling.
- Recipe otherwise matches the finished wave: latent 64, curriculum
  0.3→1.0, EMA 0.999, `val_full_horizon_mse`, dopri5 1e-6, NFE pause
  at 150 for 3 epochs, five LOSO folds, seeds 0–4.
- Checkpoints go to `checkpoints/h2_lawinit/` only.

## Pass bar

Both of these, on the same definitions as `eval/evaluate_h2.py`:

1. Mean, across the five folds, of the Spearman correlation between
   network width `r` (per day) and the 24 h offline width `r`. The nine
   trained species only. Bar: at least 0.5.
2. Five-seed mean held-out size MSE no higher than the finished wave:

| Holdout | Ceiling |
| --- | ---: |
| ARTVU | 0.4308 |
| GALAP | 0.4955 |
| CHEAL | 0.6699 |
| STEME | 0.3265 |
| ALOMY | 1.1850 |

A fold that misses either bar does not get a second retune in this wave.

D-026, after this bar was used: the ceilings above are the shared-grid score. The own-timestamps base-wave means are ARTVU 0.8849, GALAP 0.9993, CHEAL 1.4829, STEME 0.6482, ALOMY 1.2006. The comparison against those means is in `research/log/d026_scorer.md`. This paragraph does not rewrite the bar the wave was launched against.
