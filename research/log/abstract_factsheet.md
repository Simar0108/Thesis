# Abstract fact sheet

**Date.** 2026-10-28. Read-only. No training, no checkpoint write, no threshold change.

Every number below was recomputed from a score file or a count file. Fold order is ARTVU, GALAP, CHEAL, STEME, ALOMY. Levels are four decimals. A three-decimal delta is `round(raw difference, 3)`, which is the precision printed in `research/log/d026_scorer.md`. The four-decimal raw delta is in the same cell when those two forms differ in the last quoted digit.

**Paths.**

- **Own-timestamps.** One track, its own clock. `figures/d026/`, jobs `30847467` and `31096022`. This is the number an abstract quotes for an H2 forecast.
- **Shared-grid.** `eval/evaluate_h2.py` `_score`, batch 32, `t[lengths.argmax()]`. Published `checkpoints/h2*/loso_*/eval.json`. Named when a claim uses it.
- **H1.** Not an H2 path. `figures/h1_lock/table1_model_split.csv` and `figures/encoder_probes/d023/phaseb.json`.

`research/log/h2_baseline_status.md` still says LSTM and persistence are unscored. The scores exist. That file is not a source for a number in this sheet.

## Table

| Claim | Number | Source | Path | Check |
|---|---|---|---|---|
| Usable tracks, ten species at the ≥120 bar | 1,645 | `logs/h2_data_audit_fullv2.csv`, sum of `n_usable` where `clears_120_usable` is true. Same total in `logs/h2_tray_split.csv`. | Count, not a scorer | Match |
| Trays | 226 unique (train 129, val 47, test 50) | `logs/h2_tray_split.csv`. Species-tray rows are 227 because tray `121807` is in both SORFR and GALAP. | Count, not a scorer | Match. Not a field of the audit CSV. See discrepancies. |
| Species clearing the 120 bar | 10: AGRRE, ALOMY, ARTVU, CHEAL, ECHCG, GALAP, POAAN, SOLNI, SORFR, STEME | `logs/h2_data_audit_fullv2.csv`, `clears_120_usable`. 37 label rows; `Weed` is one of them and is not a species. | Count, not a scorer | Match |
| Base-wave held-out size MSE | 0.8849, 0.9993, 1.4829, 0.6482, 1.2006 | `figures/d026/base_{fold}.json` `heldout.mse_mean` | Own-timestamps | Match |
| Same means, previous denominator | 0.4308, 0.4955, 0.6699, 0.3265, 1.1850 | `checkpoints/h2/loso_{fold}/eval.json` `heldout_mse_mean` | Shared-grid | Match. Not the abstract denominator. |
| LSTM all-frame | 0.3021, 0.3817, 0.1638, 0.2127, 1.1831 | `figures/d026/lstm_{fold}.json`. Published `checkpoints/h2_baselines/loso_{fold}/lstm_score.json` agrees within `1.6e-7`. | Own-timestamps (LSTM normalizes each row by its own endpoints; reproduced at batch size 1) | Match. Lower than the own-timestamps ODE on 5/5 folds. |
| LSTM post-context | 0.3196, 0.4294, 0.1810, 0.2307, 1.3101 | Same LSTM JSON, `post_context_mse` | Own-timestamps | Match. Still lower than ODE post-context on 5/5. |
| ODE post-context, for that comparison | 0.9358, 1.1217, 1.6365, 0.7022, 1.3284 | `figures/d026/base_{fold}.json` `heldout.post_mse_mean` | Own-timestamps | Match |
| Context caveat on the LSTM and persistence all-frame columns | Three context frames contribute zero error. The ODE all-frame column does not. | `checkpoints/h2_baselines/loso_*/lstm_score.json` field `caveat`; same sentence in `checkpoints/h2_baselines/persistence.json` | Definition, both paths | The 5/5 LSTM loss survives the post-context column, so it is not only the zeroed context. ALOMY all-frame gap is 0.018 (1.2006 vs 1.1831). |
| Persistence all-frame | 0.9816, 1.4933, 0.7647, 1.2441, 3.0320 | `figures/d026/persistence_{fold}.json`, equal to `checkpoints/h2_baselines/persistence.json` | Persistence does not read time. Comparison path is the ODE column it is set against. | Match |
| CHEAL persistence flip | Persistence 0.7647 is below the own-timestamps ODE 1.4829, and above the shared-grid ODE 0.6699. The other four folds have persistence above the ODE on both paths. | The two ODE sources above, plus persistence JSON | Flip is own-timestamps only | Match, and path-specific. Do not state the flip against the shared-grid ODE. |
| Counterfactual validation drop | Mean 0.131912, quoted 0.132. All 25 seeds positive (min 0.047, max 0.178). | `checkpoints/h2/counterfactual.json` `mean_pure_size_drop` and the 25 `pure_size_drop` fields | Shared-grid. `eval/h2_counterfactual.py` calls `evaluate_h2._score` on the validation loader (batch 32). Nine training species, not the held-out species. Not rescored at batch size 1. | Value matches. Shared-grid. |
| Law-init held-out deltas (law-init minus base) | −0.230, +0.003, −1.004, +0.236, +1.291. Raw four decimals: −0.2305, +0.0034, −1.0044, +0.2362, +1.2911. Levels 0.6545, 1.0027, 0.4785, 0.8844, 2.4917. | `figures/d026/lawinit_{fold}.json` minus `figures/d026/base_{fold}.json` | Own-timestamps, both sides | Match at three decimals. Lower on ARTVU and CHEAL, higher on GALAP, STEME, and ALOMY. |
| Law-init in-distribution deltas (law-init minus base) | −0.314, −0.384, −0.408, −0.209, −0.186. Four decimals: −0.3135, −0.3838, −0.4076, −0.2088, −0.1862. Levels 0.5017, 0.4328, 0.4527, 0.4359, 0.3856 against base 0.8152, 0.8165, 0.8604, 0.6447, 0.5718. | `figures/d026/lawinit_indist_{fold}.json` and `figures/d026/base_{fold}.json` `indist.mse_mean`. Job `31096022` for law-init and expansion; base is job `30847467`. | Own-timestamps, test trays of the nine training species | Match. Lower on all five folds. This is not the fit-time validation mean. |
| Law-init held-out verdict on the old path | Higher on four folds, lower on CHEAL only. Shared-grid levels 0.8252, 1.2232, 0.5860, 1.1492, 2.9737 against 0.4308, 0.4955, 0.6699, 0.3265, 1.1850. | `checkpoints/h2_lawinit/loso_{fold}/eval.json` `heldout_mse_mean` | Shared-grid, both sides | Match. This is the D-025 count. It is not the own-timestamps count. |
| Expansion deltas (expanded minus base) | +0.126, −0.131, −0.169, −0.049, −0.041. Four decimals: +0.1256, −0.1312, −0.1687, −0.0492, −0.0414. Levels 1.0106, 0.8681, 1.3141, 0.5990, 1.1593. | `figures/d026/expansion_{fold}.json` minus base own-timestamps | Own-timestamps, both sides | Match at three decimals. Lower on 4/5 folds. Higher on ARTVU only. |
| Expansion on the old path | Deltas −0.033, +0.010, −0.239, +0.010, +0.234. Lower on ARTVU and CHEAL only (2/5). | `checkpoints/h2_expanded/loso_{fold}/eval.json` minus base `eval.json` | Shared-grid, both sides | Match. The 4/5 count is own-timestamps only. |
| Few-shot deltas, five-seed means | −0.049, −0.127, −0.119, −0.052, −0.001. Raw: −0.049055, −0.126723, −0.119216, −0.052447, −0.000762. Cold 0.6586, 1.2516, 1.2150, 0.8407, 1.2370. Adapted 0.6095, 1.1249, 1.0958, 0.7882, 1.2362. | `figures/d026/fewshot_{fold}.json` | Own-timestamps, test trays only (35, 31, 19, 23, 25 tracks). Not the full-species LOSO mean. | Match at three decimals. The mean is lower on 5/5 folds. Seeds lower: 5/5, 5/5, 5/5, 5/5, 2/5. ALOMY seeds 2, 3, and 4 are higher. |
| Corrected coverage | 0.0541, 0.1033, 0.0510, 0.1134, 0.0985. Band 0.051–0.113. | `figures/d026/base_{fold}.json` `heldout.coverage.coverage`. CHEAL raw 0.050954 rounds to 0.0510. STEME raw 0.113376 rounds to 0.1134. | Own-timestamps | Match. |
| Previous coverage | 0.0690, 0.1639, 0.0859, 0.2552, 0.1463. Band 0.069–0.255. | `checkpoints/h2/loso_{fold}/eval.json` `heldout_coverage` | Shared-grid | Match. Not the corrected band. |
| D-026 fold movement | Own divided by shared: 2.05, 2.02, 2.21, 1.99, 1.01. | The two base-wave rows above | Ratio of own-timestamps to shared-grid | Match for “about 2× on 4/5”. ALOMY is 1.01×, not 2×. |
| H1 lock, LSTM test band | Seeds 0.1939, 0.2149, 0.2462, quoted [0.194, 0.246]. Three-seed mean 0.2183, quoted 0.218. | `figures/h1_lock/table1_model_split.csv`, `lstm_s0`–`lstm_s2` test. `lstm_clean` test is 0.2183. | H1. ACHMI short-track transfer. Not H2. | Match |
| H1 lock, ODE test | Five-seed mean 0.2454, quoted 0.245. | Same CSV, `ode_clean` / `ode_converged_seedmean` test. `figures/h1_lock/headline.json` agrees. | H1 | Match. ODE mean 0.245 sits inside the LSTM seed band and above the LSTM mean 0.218. |
| H1 Phase B, K=9 in-window test | Mean 0.33355, quoted 0.334. Seeds 0.198, 0.379, 0.424. Gate against [0.194, 0.246] failed. | `figures/encoder_probes/d023/phaseb.json` `test_mse_mean` | H1. Different protocol from the lock. Not H2. | Match |

## Discrepancies

1. **226 trays is not in the audit CSV.** Summing `n_trays` over the ten species that clear the bar gives 242. The 226 figure is the unique `tray_id` count in `logs/h2_tray_split.csv`. `research/conclusions/noveltypositioning.md` and `research/log/d020design.md` name the audit CSV in the same sentence as 1,645 and 226. The track count belongs to that CSV. The tray count belongs to the split file. The number 226 itself is right.

2. **Residual range in the positioning file.** `research/conclusions/noveltypositioning.md` says leaving the trained residual on the offline parameters raised size MSE to about 1.38–1.56. The 25 `offline_plus_residual_size_mse` values in `checkpoints/h2/counterfactual.json` run from 1.361 to 1.600. Do not quote 1.38–1.56. The mean rise is 0.844, which is the “about +0.84” in `research/log/h2_lawinit.md`. This sentence was not one of the requested abstract rows.

3. **Stale baseline status.** `research/log/h2_baseline_status.md` records persistence, LSTM, and ARIMA as unscored. Persistence and LSTM were scored after that file. ARIMA is still unscored. Cite `checkpoints/h2_baselines/` and `figures/d026/`, not the status file.

No requested abstract row has a value that disagrees with its artifact. Three-decimal deltas match `round(raw, 3)`. Subtracting the printed four-decimal levels can differ from the raw delta by 0.0001 (law-init ARTVU: 0.6545 − 0.8849 = −0.2304; raw delta −0.2305). Both round to −0.230 at three decimals.

## Not verified

These are numbers a draft could pick up from the decision log. They were not re-derived from a score file in this pass.

- Fit-time validation means in D-025: law-init 0.432, 0.453, 0.473, 0.410, 0.395 against base 0.530, 0.606, 0.656, 0.555, 0.592. Prose in `research/log/decisions.md` only. The in-distribution deltas in the table above are a different quantity, and those are verified.
- Width-`r` Spearman 0.89–0.95 (and the per-fold 0.917, 0.923, 0.893, 0.900, 0.950). Not a field in `eval.json`. Not recomputed.
- Base-wave trained species `K` “0.65–0.84 px/4”. Not re-read from the base checkpoints.
- Prefix-60 tail-to-full ratios. D-026 left them on the shared grid. Not an abstract row here, and not rescored.
- There is no H2 abstract in the repo. `paper/draft.md` is the H1 draft and does not contain these numbers, so there was nothing to diff.

## Framing

The LSTM loss goes in the abstract, in the same sentence as the comparison it refers to.

On the own-timestamps path, LSTM all-frame and post-context size MSE are lower on all five folds. The all-frame column gives the LSTM three context frames at zero error and does not give the ODE that credit. The post-context column removes that credit, and the LSTM is still lower on all five folds. ALOMY is the thin margin, about 0.018 on both columns. The baseline receipt’s “Base-wave MSE” column is the shared-grid ODE (0.4308, 0.4955, 0.6699, 0.3265, 1.1850). The LSTM is also lower than those five numbers, but that is a different denominator and is not the sentence to print.

The CHEAL persistence result is a separate sentence, and it is own-timestamps only. Persistence beats the ODE on CHEAL under the own-timestamps score and loses on CHEAL under the shared-grid score.
