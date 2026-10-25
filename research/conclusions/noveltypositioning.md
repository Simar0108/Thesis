# Positioning

**Date.** 2026-10-23. Documentation only. The law-init comparison is
not in these claims. Its checkpoints were still training when this
file was written (`research/log/h2_lawinit_receipt.md`).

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

Base-wave held-out size MSE, five-seed means, eval job 30323264:
ARTVU 0.4308, GALAP 0.4955, CHEAL 0.6699, STEME 0.3265, ALOMY 1.1850.
Coverage of the five-seed band is 0.069–0.255
(`research/log/h2_losodiagnostic.md`).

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
initialization. Held-out size MSE then rose on four of the five LOSO
species (ARTVU 0.825 vs 0.431, GALAP 1.223 vs 0.496, STEME 1.149 vs
0.327, ALOMY 2.974 vs 1.185). CHEAL fell, 0.586 vs 0.670. Eval job
30569686, ceilings unchanged (`research/log/decisions.md`, D-025
outcome). Matching the training species' curves did not improve
cold-start transfer. The base wave remains the held-out configuration.

## Application

Unlike a pooled multi-species score, the cold-start result is five
separate held-out species, with the median track beside the mean.

The base wave never trains on the held-out species. The held-out law
row stays at initialization. Per fold, the mean track MSE is above
the median: ARTVU 0.431 vs 0.251, GALAP 0.496 vs 0.276, CHEAL 0.670
vs 0.528, STEME 0.327 vs 0.156, ALOMY 1.185 vs 0.584. The five-seed
band covers 7–26% of held-out size observations. ALOMY is above 1.12
on every seed, and its worst tracks are the large canopies (maximum
width 305–546 px/4), not the eight GA3+ tracks and not a fold that
lacked a grass in training
(`research/log/h2_losodiagnostic.md`).

That is the cold-start number this project stands on. The law-init
wave's held-out table is worse on four folds, so it is not the
headline configuration.
