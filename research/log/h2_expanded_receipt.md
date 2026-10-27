# H2 species-expansion receipt

**Date.** 2026-10-25. The three-species variant in `research/log/h2_species_expansiondesign.md` was submitted after this receipt's protocol was committed at `999abe0`. Every job logged `dirty=False` on that hash, and every fold took 332 extra train tracks.

| Holdout | Seeds 0–4 |
|---|---|
| ARTVU | 30577460, 30577461, 30577462, 30577463, 30577464 |
| GALAP | 30577465, 30577466, 30577467, 30577468, 30577469 |
| CHEAL | 30577470, 30577471, 30577472, 30577473, 30577474 |
| STEME | 30577475, 30577476, 30577477, 30577478, 30577479 |
| ALOMY | 30577480, 30577481, 30577482, 30577483, 30577484 |

PLAMA, PULDY, and VIOAR are train-only. Usable counts are refused unless they are 116, 109, and 107. Species indices stay 0–9 for the original ten and become 10, 11, 12 for the three added species. The table is a fresh initialization, not a fine-tune of `checkpoints/h2/`. The five LOSO folds, the held-out trays, and the locked recipe are unchanged: 400 epochs, sigmoidal ODE, `normalize_z0` on, no track embedding, no `K` loss, affine freeze 50, checkpoint on `val_full_horizon_mse`. The held-out row stays frozen. The added rows train.

The added mix shifts the GA3 balance. VIOAR is 131 of 174 GA3+ in the audit, and PULDY's plus arm is 13 of 274 tracks.

Checkpoints: `checkpoints/h2_expanded/loso_{holdout}/seed{0..4}/` only. W&B project `latent-ode-h2-expanded`. Intel, heartbeat `logs/h2_expanded_heartbeat.log`. Twenty-five jobs. The score is `eval/evaluate_h2.py` on the same held-out trays. The base wave remains the headline. No new threshold.

## Result

All 25 jobs exited 0. Wall time 2 h 50 min to 3 h 51 min. No `NFE_PAUSE`. Eval job `30614611`. The scorer refits the z-score on the original nine-species train split, which is the denominator of the base-wave table. Training itself fitted sigma on the train split that also contains PLAMA, PULDY, and VIOAR, and the scorer then replaces those stats.

| Holdout | Base MSE | Expanded MSE | Expanded MAE | Expanded coverage | Delta |
|---|---:|---:|---:|---:|---:|
| ARTVU | 0.4308 | 0.3980 | 0.4718 | 0.1776 | −0.033 |
| GALAP | 0.4955 | 0.5054 | 0.4702 | 0.1336 | +0.010 |
| CHEAL | 0.6699 | 0.4304 | 0.4982 | 0.0758 | −0.239 |
| STEME | 0.3265 | 0.3364 | 0.3868 | 0.1931 | +0.010 |
| ALOMY | 1.1850 | 1.4189 | 0.7257 | 0.1542 | +0.234 |

ARTVU seed 4 is 0.653 against 0.241–0.395 for the other four, so the five-seed mean is the number in the table and the fold is not tight. CHEAL's five seeds are 0.349–0.496. ALOMY's five seeds are 1.287–1.551. This table is the shared-grid score.

## D-026

Job `30847467` rescored both sides on each track's own timestamps. Sigma is still the nine-species train split. Delta is expanded minus base.

| Holdout | Base MSE | Expanded MSE | Expanded MAE | Coverage | Delta |
|---|---:|---:|---:|---:|---:|
| ARTVU | 0.8849 | 1.0106 | 0.8081 | 0.0749 | +0.126 |
| GALAP | 0.9993 | 0.8681 | 0.7147 | 0.0648 | −0.131 |
| CHEAL | 1.4829 | 1.3141 | 0.9494 | 0.0296 | −0.169 |
| STEME | 0.6482 | 0.5990 | 0.6165 | 0.0809 | −0.049 |
| ALOMY | 1.2006 | 1.1593 | 0.7838 | 0.0998 | −0.041 |

Expanded MSE is higher on ARTVU and lower on the other four folds. Seed ranges are 0.5744–1.7010, 0.7477–1.0562, 1.0958–1.5014, 0.4280–0.8344, 1.1060–1.2308. The shared-grid sentence that this table does not replace the base wave used the deltas in the section above.

Last-epoch logs, five-seed means. These are the epoch-399 diagnostics, not the selected checkpoint.

| Holdout | dz/dt std | Acceleration | val track MSE | r std /day | K std | λ std hours | NFE |
|---|---:|---:|---:|---:|---:|---:|---:|
| ARTVU | 0.044 | 0.63 | 0.740 | 0.164 | 0.035 | 0.45 | 56.7 |
| GALAP | 0.051 | 0.70 | 0.653 | 0.169 | 0.035 | 0.47 | 62.0 |
| CHEAL | 0.029 | 0.67 | 0.740 | 0.185 | 0.037 | 0.50 | 60.0 |
| STEME | 0.048 | 0.66 | 0.696 | 0.147 | 0.031 | 0.42 | 70.0 |
| ALOMY | 0.062 | 0.72 | 0.636 | 0.219 | 0.039 | 0.56 | 58.3 |

Final-epoch NFE is above the working target of 60 on CHEAL, GALAP, and STEME. Nothing stayed above 150, and nothing was retuned.
