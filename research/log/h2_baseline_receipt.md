# H2 baseline receipt

**Date.** 2026-10-25. Persistence is scored. The five LSTM jobs were submitted after this receipt's protocol was committed at `999abe0`. ARIMA stays unscored.

| Holdout | Job |
|---|---|
| ARTVU | 30577455 |
| GALAP | 30577456 |
| CHEAL | 30577457 |
| STEME | 30577458 |
| ALOMY | 30577459 |

## Persistence

No training. After three context frames, size stays at the last context frame. Sigma is the train-only z-score of that fold. The all-frame column counts those three frames as zero error. The ODE scorer does not, so the all-frame number is the matched comparison and it is helped by the perfect context. The post-context column is the forecast itself. Denominators match the base-wave held-out size counts (ARTVU 25090 size values, 229 tracks).

| Holdout | All-frame MSE | Post-context MSE | Base-wave MSE |
|---|---:|---:|---:|
| ARTVU | 0.9816 | 1.0384 | 0.4308 |
| GALAP | 1.4933 | 1.6800 | 0.4955 |
| CHEAL | 0.7647 | 0.8448 | 0.6699 |
| STEME | 1.2441 | 1.3494 | 0.3265 |
| ALOMY | 3.0320 | 3.3573 | 1.1850 |

Context caveat: all-frame counts the three context frames as zero error; the ODE scorer does not. This is reporting only. It is not a gate. Source: `checkpoints/h2_baselines/persistence.json`.

## LSTM

H1 recipe, seed 0, one job per fold. Hidden 64, 2 layers, 3 context frames, context width 256, Adam `5e-4`, 300 epochs, batch 32, z-scored sigma, plateau schedule in `BaselineLightning`. Selection is `val_track_mse_mean` on the nine species' val trays. Weights: `checkpoints/h2_baselines/loso_{holdout}/lstm_seed0/`. W&B project `latent-ode-h2-baselines`. Intel, heartbeat `logs/h2_baselines_heartbeat.log`. The held-out score is the same size MSE, with the same context caveat.

## LSTM scores

Jobs 30577455–30577459 all exited 0 in 40–45 minutes on `999abe0`. Score job `30609468`. The all-frame column counts the three context frames as zero error. The ODE scorer does not. Post-context is the forecast the LSTM actually makes. Denominators match persistence (ARTVU 25090 size values, 229 tracks).

| Holdout | All-frame MSE | Post-context MSE | Base-wave MSE |
|---|---:|---:|---:|
| ARTVU | 0.3021 | 0.3196 | 0.4308 |
| GALAP | 0.3817 | 0.4294 | 0.4955 |
| CHEAL | 0.1638 | 0.1810 | 0.6699 |
| STEME | 0.2127 | 0.2307 | 0.3265 |
| ALOMY | 1.1831 | 1.3101 | 1.1850 |

Reporting only. Not a gate. ARIMA stays unscored. The LSTM has no `train_dz_dt_size_std` or species `r`/`K` logs; those quantities belong to the ODE.

## D-026

Job `30847467` rescored both baselines at batch size 1. Persistence matches `persistence.json` exactly. LSTM matches `lstm_score.json` within `1.6e-7`. The ODE column below is the own-timestamps all-frame mean. The tables above keep the shared-grid ODE column. LSTM and persistence all-frame columns still count the three context frames as zero error.

| Holdout | Persistence all | LSTM all | ODE all | ODE post |
|---|---:|---:|---:|---:|
| ARTVU | 0.9816 | 0.3021 | 0.8849 | 0.9358 |
| GALAP | 1.4933 | 0.3817 | 0.9993 | 1.1217 |
| CHEAL | 0.7647 | 0.1638 | 1.4829 | 1.6365 |
| STEME | 1.2441 | 0.2127 | 0.6482 | 0.7022 |
| ALOMY | 3.0320 | 1.1831 | 1.2006 | 1.3284 |

LSTM all-frame is lower on all five folds. Persistence all-frame is lower on CHEAL and higher on the other four. Post-context baselines are unchanged from the tables above.
