# D-024 — Growth-law parameter decoding arm

**Status.** Phase A approved 2026-10-14. Parametric core is Gompertz. Endpoints E1 and E2 are approved as written. The file-level plan below is the implementation: `ode/gompertz_head.py`, a default-off branch in `ode/model.py`, train-stat copy and r/K logs in `ode/training_loop.py`, `ode/train_d024.py`, `scripts/run_d024.sh`, `eval/evaluate_d024.py`. Endpoints stay unmeasured until those jobs finish. Kill date 2026-10-25.

**Date.** 2026-10-14. Approval logged in `research/log/decisions.md` (D-024).

**What this does not claim.** Differentiable growth-curve parameter prediction is prior art. HINTS (Riesselman, Cofer, LaRue & Meeussen, arXiv:2507.06336, 2025) maps genotype, environment, and observed height to `(β_lag, β_gr)` and forecasts lettuce and spinach height with `β_gr · softplus(age − β_lag)`. The intended difference, if the arm is approved, is the observation and the backbone: two canopy axes `(σ_w, σ_h)`, a continuous-time Neural ODE latent, and a later multi-species path. The concept of predicting a growth curve’s parameters is not a novelty claim.

## Phase A result — which curve to decode

Fits are offline. No checkpoint was written. Script: `eval/fit_growth_curves_d024.py`. Per-series table: `figures/d024/curve_fits.csv` (gitignored). Summary: `figures/d024/summary.json`.

**Data.** Official H1 length split, 100 ACHMI tracks, 70/15/15 (`select_discrete_tracks`, `min_observations=15`). Size is `σ = bbox/4` in pixels. Time is hours since germination. 200 series (two channels × 100 tracks). Every series returned a fit for every form (`n_ok = 200`, `n_tail_ok = 200`).

**Two fits per series.**

- In-sample: all frames. This is the parameter reference and the naïve R².
- Predictive: parameters fit on the first 60% of that track’s own time span, scored on the last 40%. Bounds and initial guesses for the predictive fit use the prefix only. This matches the lock’s prefix-60 cut (D-012). The selection score is median tail MSE in px², not in-sample R².

**Forms.**

| Name | Equation | Parameters | Explicit upper bound |
|---|---|---|---|
| Verhulst | `K / (1 + exp(−r (t − λ_inf)))` | `r`, `K`, `λ_inf` | yes, `K` |
| Gompertz | `K exp(−exp(−r (t − λ_inf)))` | `r`, `K`, `λ_inf` | yes, `K` |
| Beta-sigmoid | Yin et al. 2003, Ann. Bot. 91:361. `w = 0` for `t ≤ 0`, `w_max` for `t ≥ t_e`, otherwise `w_max (1 + (t_e − t)/(t_e − t_m)) (t/t_e)^(t_e/(t_e−t_m))` | `w_max`, `t_m`, `t_e = t_m + δ` | yes, `w_max` |
| NSG | Liu et al. 2018, Sci. Rep. 8:7030. Integral of the squared Ratkowsky factor on `(t_b, t_e)`; flat at `w(t_e)` after `t_e` | `c²`, `k`, `t_b`, `t_e` | no free `K`; `w(t_e)` is calculated |

Zwietering lag, stored only for Verhulst and Gompertz: logistic `λ_zw = λ_inf − 2/r`, Gompertz `λ_zw = λ_inf − 1/r`. Lag is that time, not a multiplicative gate (Steps 6–8).

Optimizer: bounded `least_squares` (TRF), three starts, `max_nfev=40`. The NSG antiderivative was checked against a trapezoidal integral on one synthetic curve (relative error under `10⁻³`). These fits are not a certified global optimum.

### In-sample fit is not the tail

Thomas, Yen & Vesk (2019, Ecology and Evolution, doi:10.1002/ece3.4693) compared eleven height-growth forms on woody chronosequences. Naïve fit and cross-validated prediction ranked models differently. Their sentence: the best-fitting models were rarely the best predictive models. They also found that sigmoidal forms with an upper bound, and three-parameter forms rather than two-parameter forms, predicted height better.

That split is the result on these 200 series.

| Form | Median in-sample R² | Median tail MSE (px²) | Median tail MAE (px) | Series with the best tail MSE | `K` at the 12× ceiling |
|---|---|---|---|---|---|
| Verhulst | **0.965** | 3577 | 47.1 | 50 / 200 | 0.23 |
| NSG | 0.963 | 4932 | 56.2 | 5 / 200 | 0.005 |
| Gompertz | 0.961 | **1533** | **31.6** | **104 / 200** | 0.475 |
| Beta-sigmoid | 0.956 | 2611 | 41.3 | 41 / 200 | 0.575 |

The in-sample R² winner and the tail-MSE winner are different forms on **150 / 200** series. Verhulst wins in-sample R² on 120 series and the tail on 50. Gompertz wins in-sample R² on 23 series and the tail on 104. NSG is second in-sample and last on the tail.

Liu et al. (2018) reported both NSG and the beta-sigmoidal model at R² > 0.98 on biomass of eight crops, with NSG better by AIC and with a more consistent time of maximum biomass. That comparison does not transfer to ACHMI canopy tails. Here NSG’s calculated maximum sits near the observed maximum (median `K / y_max = 0.98`) and its tail MSE is the worst of the four. Beta’s `t_e` median is 4236 h and `t_m` median is 2375 h, against a median track span of 1020 h: the end of growth is being placed far past the last frame, which is the failure Liu et al. reported for their beta-sigmoidal model on mung bean (`t_e` 311 days against an observed plateau near 80 days).

**Approved parametric core: Gompertz.** It is a three-parameter sigmoid with an explicit upper bound, it has the lowest median tail MSE, it wins the most series on that score, and its parameters are `(r, K, λ)`, which is what endpoint E2 names. Verhulst is the in-sample winner and is not the forecast. NSG is a four-parameter comparator and is not the core: it has no free `K`, and it loses the tail. Beta-sigmoid has an explicit `w_max` but a worse tail than Gompertz, and it has no `r`. It stays a comparator.

### Parameter reference (full-series Gompertz)

`r` here is the Gompertz rate, not the Verhulst rate. Verhulst median `r` is about 0.098 /day (`σ_w`) and 0.097 /day (`σ_h`). Gompertz median `r` is about 0.028 /day on both channels. Those numbers are not interchangeable.

| Channel | `r` /day, median (p10–p90) | `K` (px/4), median (p10–p90) | `λ_zw` (h), median (p10–p90) | Fraction of `K` at the ceiling |
|---|---|---|---|---|
| `σ_w` | 0.0279 (0.018–0.072) | 1327 (262–3259) | 696 (271–1095) | 0.48 |
| `σ_h` | 0.0273 (0.018–0.065) | 1289 (249–3178) | 731 (233–1138) | 0.47 |

Median `K / y_max` for Gompertz is **9.7**. On 55% of series `K` exceeds `6 × y_max`. The observation window is still far from the fitted asymptote. This repeats the Step 7 finding that carrying capacity is not identified inside the window (NLS `K` median 279 px/4 under a different parameterization and a tighter ceiling). E2’s Spearman on `K` is therefore at risk of comparing two extrapolated numbers. The bar is not changed. If Phase B is approved, a `K` Spearman below 0.5 is a failed endpoint, and the ceiling rate above is the pre-stated reason to expect that failure. It is not a reason to drop `K` from the head after seeing the correlation.

### Failure modes of a single sigmoid

Definitions were fixed in the script before the ranks were read.

- **Early overshoot:** the maximum falls in the first 40% of the track span, and the last frame is at least 15% of the within-track range below that maximum. **0 / 100 tracks** on either channel. The definition did not fire. That is not a claim that early growth is slow.
- **End decline:** the last frame is at least 15% of the range below the maximum, with no requirement that the peak be early. **27 / 100 tracks.** Gompertz median tail MSE is 2089 px² on those series and 1411 px² on the rest.
- **Vegetative spurt:** two Savitzky–Golay peaks of `dσ/dt`, each at least 30% of the maximum derivative, separated by at least 20% of the span, with the valley at most half the smaller peak. **38 / 100 tracks** (24 on `σ_w`, 23 on `σ_h`). Gompertz median tail MSE is 883 px² on spurt series and 1771 px² on the others. The second-peak flag is not where the tail error sits.

In-sample R² is high on almost every series (Gompertz fraction with R² < 0.80 is 0.005). A good full-series R² is the naïve number Thomas et al. warn against. The tail MSE, not the R², is the quality of the reference as a forecast.

## Species-prior table

These are published ranges. **None of them is a prior on ACHMI `(σ_w, σ_h)` in pixels.** Phase B does not put them in the loss and does not clamp the head to them. Step 5 pinned bounded heads at the ceiling; a clamp in the wrong unit would repeat that.

| Source | Organism and quantity | What was published | Use here |
|---|---|---|---|
| Riesselman et al. 2025, arXiv:2507.06336, eq. 1 and Appendix Table 1 | Lettuce and spinach tray height | `h = β_gr · softplus(age − β_lag)`. L1 prior centers: `β_lag = 12` (days), `β_gr = −0.5`. Parameters are constrained to be ≥ 0 by a softplus, so the published −0.5 is not a cm/day rate. No carrying capacity; they harvest before the plateau. | Prior art for the idea. Wrong species, wrong curve, no `K`. |
| Liu et al. 2018, Sci. Rep. 8:7030 | Biomass of eight crops | NSG and beta-sigmoidal R² > 0.98. NSG better by AIC. Beta-sigmoidal `t_e` for mung bean was 311 days against a plateau near 80 days. | Comparator only. On this tail task NSG ranks last. |
| Yin, Goudriaan, Lantinga, Vos & Spiertz 2003, Ann. Bot. 91:361 | Wheat grain, maize plant, pea and wheat crops | Three-parameter beta sigmoid `(w_max, t_m, t_e)`. Grain-filling R² > 0.94. Parameters are genotype- and temperature-specific. | The beta-sigmoid in the battery. Not a yarrow pixel prior. |
| Thomas, Yen & Vesk 2019, Ecol. Evol., doi:10.1002/ece3.4693 | Woody plant height, three SE Australian chronosequences | Best-fitting forms were rarely best-predicting. Three-parameter sigmoids with an upper bound predicted height better than two-parameter forms. | The selection rule used above. Not a numeric prior. |
| Bourdôt, Saville & Field 1984, New Phytol. 97:653–663 | *A. millefolium* vegetative rosettes | RGR maintained from full daylight down to about 0.40 relative irradiance; light compensation about 0.037. The abstract does not give RGR in g g⁻¹ d⁻¹. | Shade response of biomass RGR. Not `(r, K, λ)` of a bbox. |
| Bourdôt, Saville & Field 1985, New Phytol. (barley interference; 307-day growth analysis) | *A. millefolium* with and without *Hordeum vulgare* | Total-plant RGR reduced by barley; rhizome RGR rises after barley harvest. Polynomial growth analysis, not a logistic. | Same gap. |
| Zhang, Armitage et al. 1996, HortScience 31:364–365, Table 3 | *A. millefolium* ‘Summer Pastels’, 62 days, 16 h, 20 °C | Height 37.5 ± 6.8, 50.9 ± 4.6, 39.6 ± 5.3 cm at 100, 200, 300 µmol m⁻² s⁻¹. Days to visible bud 34, 26, 21. | A forced-cultivar height at one date. Not a carrying capacity for field canopy `σ`. |

## Architecture proposed for Phase B

The forecast is a closed-form Gompertz plus a learned residual. It is not a pure parameter readout. Step 6’s pure parametric arms (bounded heads, track embeddings, head learning-rate ×10, hinge) had full-horizon validation 1.6–2.2 against the pre-lag reference 0.396. The multiplicative lag gate stays out.

**Unchanged, and not retuned.**

- Default RHS remains `StableSigmoidalODEFunc`. The Gompertz is a decoder-side curve, not a replacement of `dz/dt`.
- `normalize_z0` stays on. `xy_loss_weight` stays 0. `hybrid_loss` color masking is not edited.
- Affine `output_scale` / `output_bias` still start frozen, and the freeze schedule and scale math are not edited.
- No track-embedding table. The lock already trains without one, and D-019 rejected the hypothesis that the embedding was the identity shortcut.
- `h1_final_best` is not opened for writing. SHA256 `2498d033ea02e2df1e312a58179226b649a9d3d5c7143b2d040fc9341ef86222`.
- New weights go to `checkpoints/h1_d024_seed{0,1,2}/` and `checkpoints/h1_d024_seed{0,1,2}_extrap60/`. Not `h1_stab_seed*`.
- Same H1 recipe otherwise: latent 64, MLP encoder, 3 context frames, `phys_loss_weight=0.2`, horizon curriculum 0.3→1.0 over epochs 100–250, 400 epochs, EMA 0.999, checkpoint on `val_full_horizon_mse`, dopri5 `1e-6`. Split is the same 100-track 70/15/15. Three seeds, 0, 1, and 2.
- `ode_nfe` still has to stay under 60 on this ODE. If a seed sustains NFE above 150, stop and report. Do not retune.

**Parameter head.** One vector per track, read from `z0` after `normalize_z0`, not from `z_t`. E2 needs one `(r, K)` per track. A time-varying head would also repeat Steps 3–4, where heads that saw nearly the same `z0` collapsed to a shared constant (`z0` cosine about 0.996 on the lock; 0.964 on stab seed 0). The head emits six numbers, `(r, K, λ)` for `σ_w` and for `σ_h`.

- `r = softplus(·)` in 1/hour. Reported per day as `24 r`.
- `K = softplus(·)` in px/4. No ceiling and no literature clamp.
- `λ` is an unbounded Zwietering lag in hours. It may fall outside the track.

The curve is evaluated in raw px/4 and then z-scored with the train-only transformer before the size loss, so the MSE stays in the lock’s units and the decoded `K` stays in the units of the reference table.

**Residual.** The latent ODE still integrates `z_t`. A small MLP on `(z_t, t_norm)` adds a correction on the two size channels in z-scored space, after the existing decoder and the frozen affine scale. The residual’s last layer is zero-initialized, so the model starts as the Gompertz. The residual is the part Step 6 showed a pure curve does not supply: spurts, end decline, and whatever else the tail still misses (Gompertz median tail MAE is still 32 px/4). Position and the physiology channel stay on the existing decoder. Color-mask handling is untouched because the loss is untouched.

**No parameter prior in the loss.** The table above is documentation. A prior in days, grams, or centimetres would not match px/4.

## Phase B endpoints (unchanged) and reporting addendum

Gates stay MSE-based. They are not edited by the reporting addendum.

| ID | Rule | Pass |
|---|---|---|
| E1 | Prefix-60 train, tail-40 test size MSE, same protocol as D-012. The number that is compared is the **3-seed mean**. | Mean `< 1.869` (lock ODE, `extrap_summary.csv`, seeds 0–4). The LSTM tail mean **1.014** (D-012) is printed beside E1 as a stretch comparison. It is not a gate. |
| E2 | Spearman of decoded Gompertz `r` (per day) and `K` (px/4) against the full-series offline Gompertz fits. Each channel separately. All tracks with a successful fit. Decoded from the **in-window** seeds, not the extrap seeds. | Spearman `> 0.5` on `r` and on `K`, on both channels. |

Test-only Spearman (`n = 15`) is reported and is not the gate.

**Reporting only, both protocols (in-window test and prefix-60 tail).** These do not pass or fail the arm.

- Test MAE per seed, on the same z-scored `(σ_w, σ_h)` predictions as the MSE.
- Seed-ensemble interval coverage: for each held-out observation, the band is the minimum and maximum of the three seed predictions. Coverage is the fraction of observations whose ground truth lies inside that band. With three seeds this is a range, not a confidence interval.

Also reported, and also not gates: in-window test MSE, `z0` off-diagonal cosine, and the LSTM prefix-60 tail mean 1.014 next to the E1 number.

## Pre-registered outcome matrix

Committed 2026-10-14, before any D-024 training. After E1 and E2 are measured, the arm is reported as exactly one cell. No retune follows from the cell.

E2 is also a probe of the D-019 collapse. The head reads `z0` after `normalize_z0`. Lock cosine is about 0.996; stab seed 0 is 0.964 (`research/conclusions/encoder.md`). E2 passing means the residual variance in that collapsed `z0` still carries a decodable per-track signature. E2 failing means it does not.

| | E2 pass — `r` and `K` identifiable | E2 fail — not identifiable |
|---|---|---|
| **E1 pass** — 3-seed mean tail MSE `< 1.869` | Full success. Interpretable per-track dynamics, and better extrapolation than the lock. | Structure without identity. A species-mean sigmoid plus the residual fixes the tail. `z0` carries no decodable per-track signature. |
| **E1 fail** — mean tail MSE `≥ 1.869` | Parameters are real, and the closed form still constrains the forecast. The residual design is insufficient for the tail. | Arm closed. Hybrid decoding does not rescue extrapolation or interpretability. |

## Paper note (NSG does not transfer)

NSG (Liu et al. 2018, in-sample R² > 0.98 on biomass of eight crops) ranks last on ACHMI canopy tails: median tail MSE 4932 px², and the calculated maximum sits on the observed maximum (median `K / y_max` about 0.98). In-sample fitting success does not transfer to partial-window forecasting. This sentence is for the paper. It is not a new arm.

## H2 note (no action; for D-020)

Best-form choice is species-dependent in the growth-curve literature. For cattle weight, Gompertz or von Bertalanffy is preferred for some genotypes and the logistic for others. If H2 finds Gompertz failing on a species’ morphology, the next comparators are flexible-inflection forms (von Bertalanffy, Richards). If the bottleneck is parameter interpretability rather than fit, the standard move is the Tjørve & Tjørve (2017, PLoS ONE 12:e0178691) reparameterization, in which each Gompertz parameter controls one curve characteristic. D-020 is still unwritten. This note does not start H2 and does not change the H1 core.

## Endpoint verdicts

| Endpoint | Verdict |
|---|---|
| E1, prefix-60 tail test MSE `< 1.869` | **Not run.** Phase B not started. |
| E2, Spearman `> 0.5` on `r` and `K` | **Not run.** |
| In-window test MSE | **Not run.** |
| `z0` cosine | **Not remeasured.** Lock reference remains ~0.996; stab seed 0 probe was 0.964 (D-019). |
| Test MAE, seed-band coverage | **Not run.** Reporting fields only; no bar. |

## Not verified

- No training job was launched. No file was written under `checkpoints/`.
- E1, E2, in-window MSE, MAE, and seed-band coverage have no numbers.
- The Spearman the gate asks for has not been computed, because there are no decoded parameters yet.
- `h1_final_best` was not opened. The SHA256 above was not recomputed in this pass.
- The species table was not checked against the publisher PDFs of Bourdôt et al. 1984 and 1985. Numeric claims are limited to what those abstracts state. Zhang et al. 1996 heights are the Table 3 figures in the secondary copy used for this note. HINTS prior means are from the arXiv v1 appendix.
- Beta-sigmoid in the battery is Yin et al. 2003’s three-parameter form, not the four-parameter flexible beta-sigmoidal equation in Liu et al. 2018 (their eq. 4). NSG is the Liu et al. 2018 integral.
- Least-squares used at most 40 function evaluations and three starts. A deeper optimizer could move individual series. The rank that matters (Gompertz lowest median tail MSE, Verhulst highest median R², disagreement on 150/200 series) is large relative to that budget, and it is not a proof that every series is at its global minimum.
- The early-overshoot rule fired on zero tracks. A looser rule would count more tracks. The rule was not loosened after seeing the zero.
- Tray overlap is unchanged: the H1 split is track-disjoint and not tray-disjoint (train∩test = 12 trays, D-021). This arm does not repair that.
- E1, E2, MAE, seed-band coverage, in-window test MSE, and `z0` cosine are unmeasured. Kill date for unmeasured endpoints is 2026-10-25.
- E1, E2, MAE, coverage, in-window test MSE, z0 cosine, per-job hashes, and NFE trajectories stay unmeasured until the launched jobs finish. An endpoint still unmeasured on 2026-10-25 is reported unmeasured.

## Task 3 — implementation (approved with the 2026-10-14 continue)

One existing forward is touched, behind a default-off flag, so every current trainer stays on the locked path. `StableSigmoidalODEFunc`, `hybrid_loss`, the affine freeze, and `normalize_z0` are not edited.

**`ode/gompertz_head.py` (new).**

- `GompertzHead`: Linear `latent_dim → 6` on `z0` after normalization. Per channel, `r = softplus` in 1/hour, `K = softplus` in px/4 with no ceiling, `λ` unbounded hours. `λ` is the Zwietering lag. The curve uses `λ_inf = λ + 1/r`, matching `eval/fit_growth_curves_d024.py`.
- `gompertz_curve(t_hours, K, r, λ_zw)` in raw px/4. `t_hours` is `time_since_germination_hours`, the same clock as the offline fits, not `t_norm`.
- Z-score with the **train-only** `(mean, std)` of `σ_w` and `σ_h`, stored as buffers copied from `GaussianStateTransformer` at setup. Val and test do not refit them.
- `SizeResidualMLP`: input `(z_t, t_norm)`, two outputs, last Linear zero-initialized (weight and bias).

**`ode/model.py` (guarded branch only).** `LatentODE` gains `gompertz_readout: bool = False`. Default `False` leaves `forward` as it is, including line 526 (`pred = raw * output_scale + output_bias`). When the flag is on:

- Head runs on `h0` immediately after the existing `normalize_z0` block. No `set_lag`. No track embedding.
- ODE integration is unchanged.
- After the affine line, size channels (indices 2 and 3) become `zscore(Gompertz) + residual(h_t, t_norm)`. At initialization the residual is 0, so size starts as the pure Gompertz. Channels `x`, `y`, and `Z` stay on the existing decoder output. The Gompertz is not multiplied by `output_scale` (that parameter is initialized at 6 and would rescale a curve that is already in lock units). `output_scale` / `output_bias` themselves, their freeze, and their unfreeze at epoch 50 are not modified.
- `ModelAux` carries the six parameters for E2.

**`ode/training_loop.py`.** No change to `hybrid_loss` or its call. The module copies train `σ` mean/std onto the model once. Logs per-track `r` and `K` variance (the post-training report the ODE rule already requires), plus `train_dz_dt_size_std`. `ode_nfe` is already logged.

**`ode/train_d024.py` (new).** Same `H1_HP` as `ode/train_h1_seed.py`, plus `gompertz_readout=True`. Refuses `h1_final_best` and `h1_stab_seed`. Writes only `checkpoints/h1_d024_seed{0,1,2}/` and `checkpoints/h1_d024_seed{0,1,2}_extrap60/`. Does not pass `--allow-dirty`. Attaches the existing `NFEBudgetCallback` (`ode/callbacks_h1.py`): log from epoch 0, stop when peak `ode_nfe` exceeds 150 for 3 consecutive epochs, write `NFE_PAUSE`, do not retune. `COMPLETE` is written only if the run finishes without that pause.

**`scripts/run_d024.sh` (new).** `set -euo pipefail`. No `--allow-dirty`. One seed per `sbatch`. First wave: in-window seeds 0, 1, 2. Second wave, separate submissions: the same three seeds with `--train-time-frac 0.6`. Not one script that trains both protocols.

**`eval/evaluate_d024.py` (new, after the runs).** E1 from the extrap checkpoints (3-seed mean tail MSE). E2 from the in-window checkpoints against `figures/d024/curve_fits.csv` rows with `family=gompertz`. Reporting: test MAE per seed, 3-seed min/max coverage, in-window test MSE, `z0` cosine, LSTM 1.014 beside E1. Then one cell of the matrix. No threshold is changed after the numbers exist.
