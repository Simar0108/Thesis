# H2 LOSO baselines

**Date.** 2026-10-25. Read-only check of `eval/`, `logs/`, `checkpoints/`, and the H1 baseline trainer. No job was submitted.

## What exists

The discrete baselines in this repo are the H1 comparison. `scripts/run_baselines.sh` trains an LSTM, GRU, or Transformer on `Thesis/metrics_with_features.parquet` with `--species Maize --max-tracks 100`. The checkpoints are `checkpoints/lstm_valmse_baseline-lstm-100t-maize-s{0,1,2}.ckpt` and the matching GRU files, including the prefix-60 copies. There is no ARIMA implementation and no persistence implementation. Nothing under `checkpoints/h2/`, `checkpoints/h2_lawinit/`, or `checkpoints/h2_fewshot/` is a baseline score, and no log or markdown records an LSTM, ARIMA, or persistence number on an H2 held-out species.

## Scored under the H2 LOSO protocol

Same held-out species, same test trays, same z-scored size MSE as `eval/evaluate_h2.py`.

| Baseline | ARTVU | GALAP | CHEAL | STEME | ALOMY |
|---|---|---|---|---|---|
| Persistence | no | no | no | no | no |
| LSTM | no | no | no | no | no |
| ARIMA | no | no | no | no | no |

## Plan, not submitted

Persistence is a script. For each held-out track, frames after the three context frames keep the size of the last context frame. Sigma is the train-only z-score of that LOSO fold. Two numbers per fold: all frames, where the context frames contribute zero error, and post-context frames only. The ODE scorer uses all frames, so the all-frame number is the matched one, and the context caveat is printed beside it. No training, no checkpoint under `checkpoints/h2/`.

The LSTM is the H1 recipe, not a search. `LSTMGrowthModel` is hidden size 64, 2 layers, 3 context frames, context width 256. Training is Adam at `5e-4`, 300 epochs, batch 32, z-scored sigma, the plateau schedule already in `BaselineLightning`. One seed, seed 0, per fold. Train on the nine species' train trays, select on their val trays, score the held-out species with the H2 size MSE. Weights go to `checkpoints/h2_baselines/loso_{holdout}/lstm_seed0/`. W&B project `latent-ode-h2-baselines`, intel, heartbeat, receipt committed before `sbatch`. Five jobs. The H1 run was 100 tracks; an H2 train split is about 1,000 tracks, so a few hours per job is the planning figure, on the order of 15–40 CPU job-hours for the five. This comparison is reporting only. It is not a gate on the base-wave held-out table.

ARIMA stays unscored. Adding it would be a new method, and this sprint does not add one.

## Correction — 2026-10-29

Persistence and the LSTM were scored after the table above. The scores are in `research/log/h2_baseline_receipt.md`. That receipt's ODE column is the shared-grid score. The own-timestamps comparison is in `research/log/d026_scorer.md` and `figures/d026/`. ARIMA is still unscored. The table is the 2026-10-25 record and is left as written.
