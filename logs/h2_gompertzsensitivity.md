# Pooled-K sensitivity (pre-D-020)

**Date.** 2026-10-21. No training. The design decision is unchanged:
species-level `K` is partially identified. This note only asks whether
the bound-adjacent pooled values move.

**Fits.** Ten species with ≥120 usable tracks. Both size channels,
`σ = bbox/4`. Same Gompertz bounds as D-024 Phase A: `K` from
`0.8 y_max` to `12 y_max`. A value marked floor is on that lower
bound. None of these pooled fits hit the 12× ceiling.

Three median curves, bins of 12 h, 24 h, and 48 h. The 24 h column
repeats `logs/h2_gompertz_species.csv`. The stacked column is one
least-squares Gompertz on every usable frame of that species and
channel, not a random-effects model. `y_max` in the stacked ratio is
the largest frame in the stack, so the ratio is not on the same
denominator as the median curve.

| Species | Channel | 12 h | 24 h | 48 h | Stacked |
|---|---|---:|---:|---:|---:|
| AGRRE | width | 0.857 | 0.905 | 0.944 | 0.800 floor |
| AGRRE | height | 1.049 | 1.086 | 1.178 | 0.800 floor |
| ALOMY | width | 0.800 floor | 0.800 floor | 0.800 floor | 0.800 floor |
| ALOMY | height | 0.800 floor | 0.800 floor | 0.800 floor | 0.800 floor |
| ARTVU | width | 0.904 | 1.089 | 1.089 | 0.800 floor |
| ARTVU | height | 1.057 | 1.081 | 1.119 | 0.800 floor |
| CHEAL | width | 0.826 | 0.853 | 0.919 | 0.931 |
| CHEAL | height | 0.800 floor | 0.800 floor | 0.800 floor | 0.933 |
| ECHCG | width | 1.102 | 1.108 | 1.080 | 0.800 floor |
| ECHCG | height | 0.800 floor | 0.800 floor | 0.800 floor | 0.800 floor |
| GALAP | width | 0.800 floor | 0.800 floor | 0.800 floor | 0.800 floor |
| GALAP | height | 0.800 floor | 0.800 floor | 0.800 floor | 0.800 floor |
| POAAN | width | 0.800 floor | 0.800 floor | 0.800 floor | 0.800 floor |
| POAAN | height | 0.800 floor | 0.800 floor | 0.800 floor | 0.800 floor |
| SOLNI | width | 0.800 floor | 0.800 floor | 0.924 | 0.800 floor |
| SOLNI | height | 0.800 floor | 0.800 floor | 0.800 floor | 0.800 floor |
| SORFR | width | 1.015 | 1.058 | 1.183 | 0.800 floor |
| SORFR | height | 0.800 floor | 0.800 floor | 0.800 floor | 0.800 floor |
| STEME | width | 0.800 floor | 0.800 floor | 0.800 floor | 0.800 floor |
| STEME | height | 0.800 floor | 0.800 floor | 0.800 floor | 0.800 floor |

**What moves.** Bin width leaves the floor in one place: SOLNI width,
0.800 at 12 h and 24 h, 0.924 at 48 h. The stacked fit leaves the
floor in one place: CHEAL height, 0.933. ALOMY, GALAP, POAAN, STEME,
ECHCG height, SOLNI height, and SORFR height stay on the floor under
every alternative tried here.

**What the stacked column also does.** Several curves that are
interior on the median bins land on the floor when every frame is
pooled (AGRRE, ARTVU, ECHCG width, SORFR width). That denominator is
the largest plant, not the median curve. It is not evidence that an
interior `K` appeared.

Per-track 12× ceiling rates are unchanged from
`logs/h2_gompertz_species.csv` (GALAP 0.62–0.64, CHEAL 0.59–0.63,
ARTVU height 0.52). This file does not retune the D-020 rule: `r` and
`λ` carry the species-level interpretation, and `K` recovery is not
the LOSO pass/fail for a bound-adjacent or ceiling-adjacent species.
