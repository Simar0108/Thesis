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
comparison.

## Application

Unlike a pooled multi-species score, the cold-start result is five
separate held-out species, with the median track beside the mean.

The base wave never trains on the held-out species. The held-out law
row stays at initialization. Per fold, the mean track MSE is above
the median: ARTVU 0.8849 vs 0.8412, GALAP 0.9993 vs 0.8593, CHEAL
1.4829 vs 1.4018, STEME 0.6482 vs 0.5541, ALOMY 1.2006 vs 0.9758. The
five-seed band covers 5–11% of held-out size observations. ALOMY seeds
run from 1.0916 to 1.2699. The shared-grid diagnostic's worst-track
list and its canopy notes stay with that score
(`research/log/h2_losodiagnostic.md`).

That is the cold-start number this project stands on for the base-wave
checkpoints. The law-init and expansion side-by-sides are the D-026
entry. This file does not appoint a later arm as the held-out
configuration.
