# Positioning

**Date.** 2026-10-23. Corrected 2026-10-26 to the own-timestamps score (D-026). The law-init checkpoints were still training when this
file was first written (`research/log/h2_lawinit_receipt.md`). The comparison below is the own-timestamps rescore.

Each claim is a difference from a named prior, with the receipt that
holds the number.

## Method

Unlike a single-system forecast scored against a rolling average, this
project is a tray-disjoint, ten-species, continuous-time forecast with
the endpoints written down before the jobs.

The extraction has 37 labels, of which `Weed` is not a species and 10
clear `valid_track` and at least 15 frames (`logs/h2_data_audit_fullv2.csv`,
1,645 usable tracks, 226 trays). The split puts each tray in one of
train, val, or test (`research/log/d020design.md`). The H1 length
split had shared trays; this one does not, except the stated
shared-train tray `121807`. LOSO holds out ARTVU, GALAP, CHEAL, STEME,
or ALOMY and trains on the other nine. Five seeds, one seed per job.
The reported battery is MSE, MAE, cross-seed min/max coverage, and
per-track size error. Prefix-60 is not in the base-wave launch.

HINTS (Riesselman, Cofer, LaRue, and Meeussen, arXiv:2507.06336)
predicts lettuce and spinach height from genotype, environment, and
observed height, with `h = β_gr · softplus(age − β_lag)` and no
carrying capacity (`research/log/d024_design.md`, species-prior
table). The selection rule used for the offline reference is the
Thomas, Yen, and Vesk (2019) distinction: in-sample R² is not the
forecast. On the ACHMI Gompertz fits, the fraction with R² below 0.80
is 0.005, and the tail MSE is the number that was kept
(`research/log/d024_design.md`).

Base-wave held-out size MSE, five-seed means, own-timestamps path, job
30847467: ARTVU 0.8849, GALAP 0.9993, CHEAL 1.4829, STEME 0.6482, ALOMY 1.2006.
Coverage of the five-seed band is 0.051–0.113
(`research/log/d026_scorer.md`). The shared-grid score from eval job
30323264 was 0.4308, 0.4955, 0.6699, 0.3265, 1.1850, with coverage
0.069–0.255. That score remains in the decision log as the previous number.

## Mechanism

Unlike a claim that a latent ODE has learned a growth law, the
measured failure splits into three places, each closed or counted
before the next arm.

D-019 rejected the encoder-shortcut hypothesis. D-023 then lengthened
context. Late-phenotype validation R² stayed negative at K=3, 6, and
9. K=9 raised early-window track identity (MLP test accuracy 0.297)
and left z0 off-diagonal cosine at 0.958 / 0.951 / 0.937 after
training. Phase B in-window test MSE was 0.334 against the LSTM band
[0.194, 0.246] (`research/conclusions/contextceiling.md`). The frames
contain an identity the probe can read. The reconstruction objective
does not put late size into z0.

D-024 put a Gompertz head on that z0. E1 prefix-60 tail test MSE was
2.398 against a bar of 1.869. E2 Spearman on r and K stayed under 0.5
(width-r means about −0.03). Epoch-399 K stayed near 0.7 px/4 against
an offline median near 1302, and the zero-init residual carried the
size path (`research/conclusions/growth_lawdecoding.md`). The
decision-log name for the chain is objective indifference
(`research/log/decisions.md`, D-024 close).

H2 moved the same head from the track to the species. The trained
species `K` remained 0.65–0.84 px/4. Substituting the 24 h pooled
`(r, K, λ)` and zeroing the residual last layer lowered validation
size MSE on all 25 checkpoints, mean drop 0.132. Leaving the trained
residual on those parameters raised size MSE to about 1.38–1.56
(`checkpoints/h2/counterfactual.json`). The readout can represent the
validation canopies. The residual trained on the near-init law is
what fights the offline curve. `K` recovery stays off the pass/fail
list for the ceiling-adjacent and floor-adjacent species named in
D-020.

Initializing the nine training species from those offline values, and
freezing the residual for 50 epochs, lowered validation MSE on every
fold and left width-`r` Spearman at 0.89–0.95. That rank is the
initialization. On the own-timestamps path, law-init held-out MSE is 0.6545 against a
base of 0.8849 on ARTVU, 1.0027 against 0.9993 on GALAP, 0.4785 against
1.4829 on CHEAL, 0.8844 against 0.6482 on STEME, and 2.4917 against
1.2006 on ALOMY (job 30847467). Law-init is lower on ARTVU and CHEAL,
higher by 0.003 on GALAP, and higher on STEME and ALOMY. The D-025
count, higher on four folds and lower on CHEAL, is the shared-grid
comparison (`research/log/decisions.md`, D-026).

### Evaluation integrity

Provenance is D-026 in `research/log/decisions.md` and
`research/log/d026_scorer.md`. Jobs `30833178`, `30847467`, and
`31096022`.

`LatentODE.forward` builds its normalized clock from the single time
vector it is given. `eval/evaluate_h2.py` passes
`t[lengths.argmax()]` for every track in a batch of 32, and passes the
padded batch tensor as `t_hours`. The context encoder therefore reads
the scored track's first three states against the longest track's
first three times. `odeint` evaluates frame *i* of a shorter track at
the longest track's normalized time *i*. Species Gompertz is painted
in the scored track's own hours. The residual is added on the shared
clock. A track that `lengths.argmax()` selects is integrated on its
own grid. The own-timestamps call is the same forward with batch size
1. That call is the definition. The shared grid was an optimization.

The decomposition was fixed before it was run: ARTVU seed 0, three
tracks chosen from length and batch position. Track 5499 is the
longest track and the first maximum in its batch. The two clocks
match, and the predictions differ by at most `4.3e-6`. Track 5426 has
length 19 in a batch whose maximum is 90. The predictions differ at
frame 0, by 0.119 and 0.128, and the last frame differs by about 2.14.
Own-grid track MSE is 1.743. Shared-grid track MSE is 0.025. Track
5283 has length 45 against a batch maximum of 77. It differs at frame
0, and the absolute gap passes 0.1 at frame 8. Own-grid track MSE is
0.492. Shared-grid track MSE is 0.089.

Own-timestamps held-out size MSE, five-seed means, with the shared-grid
means beside them:

| Holdout | Own-timestamps | Shared-grid | MAE | Coverage | Median track |
|---|---:|---:|---:|---:|---:|
| ARTVU | 0.8849 | 0.4308 | 0.7762 | 0.0541 | 0.8412 |
| GALAP | 0.9993 | 0.4955 | 0.7869 | 0.1033 | 0.8593 |
| CHEAL | 1.4829 | 0.6699 | 1.0141 | 0.0510 | 1.4018 |
| STEME | 0.6482 | 0.3265 | 0.6449 | 0.1134 | 0.5541 |
| ALOMY | 1.2006 | 1.1850 | 0.8273 | 0.0985 | 0.9758 |

Law-init minus the base wave, both own-timestamps: −0.230, +0.003,
−1.004, +0.236, +1.291. Expansion minus the base wave: +0.126, −0.131,
−0.169, −0.049, −0.041. Few-shot test-tray means fall by 0.049, 0.127,
0.119, 0.052, and 0.001. LSTM all-frame, reproduced at batch size 1,
is 0.3021, 0.3817, 0.1638, 0.2127, 1.1831 against the own-timestamps
ODE. Persistence all-frame is lower than that ODE on CHEAL and higher
on the other four folds.

In-distribution test MSE on the nine training species. Law-init and
expansion own-timestamps are job `31096022`. Base own-timestamps are
job `30847467`. The shared-grid column is the published
`indist_mse_mean`.

| Holdout | Base own | Base shared | Law-init own | Law-init shared | Expansion own | Expansion shared |
|---|---:|---:|---:|---:|---:|---:|
| ARTVU | 0.8152 | 0.5448 | 0.5017 | 0.5317 | 1.0893 | 0.5911 |
| GALAP | 0.8165 | 0.5027 | 0.4328 | 0.4667 | 0.9833 | 0.5370 |
| CHEAL | 0.8604 | 0.5495 | 0.4527 | 0.4900 | 1.1733 | 0.5833 |
| STEME | 0.6447 | 0.4902 | 0.4359 | 0.4650 | 0.7816 | 0.5326 |
| ALOMY | 0.5718 | 0.5176 | 0.3856 | 0.4299 | 0.8007 | 0.5524 |

The own-timestamps in-distribution mean is higher than the shared-grid
mean on every base-wave fold and every expansion fold, and lower on
every law-init fold.

The corrected worst-track list is mostly the small end of the canopy
distribution: 17 of 25 tracks sit below their species' 15th percentile
of track-maximum width. The three tracks above the 90th percentile are
ALOMY 8856, 8512, and 6431. The shared-grid heavy-tail paragraph
describes the earlier ranking
(`research/log/h2_losodiagnostic.md`).

Both denominators stay in the record. A claim quotes the
own-timestamps number. The shared-grid number is kept beside it and
named as the batched clock. A comparison is quoted only when both
sides used the same path. A ratio is not formed from one path in the
numerator and the other in the denominator: the prefix-60 tail-to-full
ratio stays on the shared grid, and the sparsity pre-declared ratio
stays on the published denominator, with the matched-path ratio written
beside it.

## Application

Unlike a pooled multi-species score, the cold-start result is five
separate held-out species, with the median track beside the mean.

The base wave never trains on the held-out species. The held-out law
row stays at initialization. Per fold, the mean track MSE is above
the median: ARTVU 0.8849 vs 0.8412, GALAP 0.9993 vs 0.8593, CHEAL
1.4829 vs 1.4018, STEME 0.6482 vs 0.5541, ALOMY 1.2006 vs 0.9758. The
five-seed band covers 5–11% of held-out size observations. ALOMY seeds
run from 1.0916 to 1.2699. Of the 25 worst tracks on this path, 17 sit
below their species' 15th percentile of track-maximum width, and the
three above the 90th percentile are ALOMY
(`research/log/h2_losodiagnostic.md`, D-026).

That is the cold-start number this project stands on for the base-wave
checkpoints. The law-init and expansion side-by-sides are the D-026
entry. This file does not appoint a later arm as the held-out
configuration.
