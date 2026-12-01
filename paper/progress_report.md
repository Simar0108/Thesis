# Progress Report

**Trading Accuracy for Structure: Latent Neural ODEs for Plant Growth Forecasting**

Training is finished. This update records the questions, the protocol, and the results going into the manuscript. The remaining milestone is the writeup.

## Introduction

Plant camera series are irregular, and the forecast of interest is one plant’s future canopy size on its own clock. The Moving Fields Weed Dataset stores these series as per-plant box trajectories. A latent neural ODE encodes a short context and integrates a latent state on the observed times.

Two questions:

1. **Accuracy.** Under a tray-disjoint, leave-one-species-out protocol fixed before training, how does the latent ODE compare with discrete sequence models on size error?
2. **Structure.** Do the latent state and a species-level growth-law head recover a rate, a carrying capacity, and a lag, or does a residual carry the size path?

Yarrow is the single-species test (LSTM, GRU, Transformer, frame drop, and a frozen tail). The multi-species test asks whether a shared species law transfers to a held-out weed.

## Prior Work

Genze et al. (*Scientific Data*, 2024) released the dataset: 200,148 boxes, 5,068 plants, with `track_id` joining one plant in one tray and tray barcodes encoding species, GA3 treatment, and replicate. An audit of the public table matches those totals. The paper releases the trajectories. It does not forecast size.

Rubanova, Chen, and Duvenaud (NeurIPS 2019) proposed latent ODEs for irregular series. HINTS (Riesselman et al., arXiv:2507.06336) forecasts lettuce and spinach height with a growth rate and a lag, on a different dataset. Gompertz curves with a Zwietering lag are the mechanistic form used here. Thomas, Yen, and Vesk (2019) separate in-sample fit from forecast skill. This project measures that comparison on this dataset.

## Dataset

**Source.** Moving Fields Weed Dataset (Genze et al., 2024), public `gt.csv`, extracted to per-species Parquet.

**Full table.** 200,148 records, 5,068 unique tracks, 640 trays, 37 labels (sown weeds, volunteer dicots, crops, and a generic `Weed` label that is not a species). Each row is one detection: identity, tray, hours since germination, box center and size, and greenness. Usable tracks pass a `valid_track` flag and have at least 15 frames. Times stay irregular. Nothing is imputed onto a regular grid.

**Model state.** Five channels: tray-normalized \((x, y)\), z-scored size \(\sigma_w = \mathrm{width}/4\) and \(\sigma_h = \mathrm{height}/4\), and physiology \(Z\) (greenness), used only where a color mask is valid. Size is the forecast target.

| Cohort | Sample | Split |
|---|---|---|
| Yarrow (*Achillea millefolium*) | 100 longest of 105 usable tracks | Length split 70 / 15 / 15. Plant-disjoint. 12 trays shared by train and test. |
| Ten species with ≥120 usable tracks | 1,645 tracks, 226 trays | Tray-disjoint: train 129, validation 47, test 50. |

Leave-one-species-out holds out ARTVU, GALAP, CHEAL, STEME, or ALOMY and trains on the other nine of AGRRE, ALOMY, ARTVU, CHEAL, ECHCG, GALAP, POAAN, SOLNI, SORFR, and STEME. Frame gaps on yarrow have median 11.9 h. Greenness is missing on about 60% of usable yarrow frames.

## Intended Tasks and Milestones

| Milestone | Status |
|---|---|
| Audit, extraction, and a frozen tray split | Complete |
| Yarrow ODE versus LSTM, GRU, and Transformer, plus drop and tail tests | Complete |
| Identifiability of per-track rate, capacity, and lag | Complete; negative |
| Five-fold leave-one-species-out forecast versus LSTM and persistence | Complete |
| Rescore on each track’s own timestamps | Complete |
| Law initialization, few-shot adaptation, and residual interventions | Complete; no further training |
| Manuscript | In progress |

The dynamics are \(\mathrm{d}z/\mathrm{d}t = r\,\sigma(K - z)\), integrated on each track’s observed hours after scaling time to \([0, 1]\). Context is the first three frames. The multi-species model adds one Gompertz vector per species (rate, capacity, Zwietering lag) and a size residual.

## Experiments and Results

### Yarrow

Five seeds of a 64-dimensional latent ODE, scored by full-horizon size MSE on short held-out tracks (53–65 frames). Test means: ODE 0.245, LSTM 0.218, GRU 0.370, Transformer 0.306. The ODE beats the GRU (Wilcoxon \(p = 6.1 \times 10^{-5}\)) and trails the LSTM (\(p = 0.048\)). The Transformer gap is not significant. Dropping 20/40/60% of frames leaves the ODE at 0.277 / 0.278 / 0.291 against the LSTM at 0.217 / 0.222 / 0.249. Training on the first 60% of each timeline and scoring the last 40% gives tail MSE 1.869 (ODE) against 1.014 (LSTM). Curves follow the observed rise and miss the same heavy-tailed tracks. The model interpolates the short horizon and loses the frozen tail.

### Latent state

Early frames identify the track (MLP accuracy 0.118 against chance 0.01) and do not predict late size (validation \(R^2\) negative). Latent initial states stay nearly parallel (cosine about 0.96–0.996). Nine frames of context raise identity accuracy to 0.297 and leave late-size \(R^2\) negative. A Gompertz head on that state stays near initialization (tail MSE 2.398; rate correlation about −0.03). The residual fits the size path. Per-track kinetic parameters are not recovered on this window.

### Leave-one-species-out

Five seeds per holdout. The reported score integrates each track on its own timestamps. Held-out size MSE is 0.885, 0.999, 1.483, 0.648, and 1.201 (ARTVU, GALAP, CHEAL, STEME, ALOMY). The LSTM is lower on all five folds, including after removing three context frames that the all-frame LSTM column scores as zero error (LSTM post-context 0.320, 0.429, 0.181, 0.231, 1.310; ODE 0.936, 1.122, 1.637, 0.702, 1.328). Persistence beats the ODE only on CHEAL (0.765 against 1.483). The five-seed band covers 5–11% of held-out observations, so seed spread is not a calibrated interval. An earlier batched score, which evaluated every track on the longest track’s clock, is about half the own-timestamps error on four of five folds. One length-19 track moves from MSE 0.025 on that shared clock to 1.743 on its own.

### Species law

Substituting an offline Gompertz and zeroing the residual lowers validation error on all 25 base checkpoints (mean drop 0.132). Leaving the trained residual in place raises error to 1.36–1.60. The head can represent the offline curves. The residual suppresses them.

Initializing the law from those offline values improves in-distribution error on every fold and moves the held-out forecast both ways (−0.230, +0.003, −1.004, +0.236, +1.291). Few-shot adaptation of the held-out species lowers test-tray error on all five folds, by at most 0.127. Penalizing the residual on CHEAL holds the error guardrail and does not recover offline rates (best width-rate Spearman 0.48). Direct supervision reaches Spearman 0.42 and still leaves a large residual gap. A two-stage schedule that copies the offline law and then freezes it restores cooperation on CHEAL (held-out MSE 1.039 against a base of 1.483). That result is one fold, and it does not launch another wave.

## Conclusion and Discussion

The writeup is the remaining work. On yarrow the ODE beats the GRU, trails the LSTM (0.245 against 0.218), and loses the frozen tail (1.869 against 1.014). On five held-out weeds the LSTM is lower on every fold. The manuscript will quote the own-timestamps score. The earlier shared-grid score understates that error by about two on four folds.

Early frames identify the plant and do not determine late size. A growth-law head stays near initialization, and the residual carries the path. The same split appears at species level: the law can represent an offline Gompertz, the trained residual fights it, and forcing the law to the offline values helps the training species while the held-out forecast moves in both directions. The one schedule that makes the law and residual cooperate copies the law in and freezes it, on a single fold.

The continuous-time model supplies an explicit species law when the schedule keeps that law from being overwritten. On the forecast the protocol measures, the discrete baseline remains ahead.
