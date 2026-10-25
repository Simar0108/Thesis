# H2 GA3 strata

**Date.** 2026-10-25. No training. Usable tracks are `valid_track` and at least 15 frames, the same cut as D-020. Size is bbox/4. The GA3 label is digit 4 of `tray_id`, `8` = minus and `9` = plus. That map is inferred, as logged in `research/log/d020design.md`. It is not checked against the Genze et al. 2024 barcode table.

A species is underpowered when either stratum has fewer than 10 usable tracks. Those species are counted below and not fit. ALOMY-plus (8 tracks) and ECHCG-plus (13 tracks) are train-only in the D-020 split: ECHCG-plus clears the count bar, and it still never appears in a validation or test tray.

The curve is the 24 h median-bin Gompertz used for the species identifiability check, with `K` bounded from `0.8 y_max` to `12 y_max` of that median curve. `λ` here is the inflection time in hours, the same quantity the offline JSON calls `lambda_h`. A fit on the floor or the ceiling does not identify `r` or `λ`.

## Counts and canopy

Median width and height are the median, across tracks, of that track's median frame. Peak is the median of the track maxima. Units are px/4.

| Species | GA3− | GA3+ | Flag | Median width − / + | Peak width − / + | Median height − / + | Peak height − / + |
|---|---:|---:|---|---:|---:|---:|---:|
| AGRRE | 124 | 0 | underpowered | 35.1 / — | 201.3 / — | 43.5 / — | 191.6 / — |
| ALOMY | 155 | 8 | underpowered, plus is train-only | 25.0 / 45.9 | 157.0 / 211.3 | 31.3 / 33.1 | 156.3 / 203.6 |
| ARTVU | 229 | 0 | underpowered | 33.5 / — | 114.3 / — | 35.0 / — | 114.5 / — |
| CHEAL | 126 | 38 | fit | 36.7 / 34.0 | 115.6 / 112.0 | 36.4 / 32.3 | 113.5 / 116.4 |
| ECHCG | 126 | 13 | fit, plus is train-only | 61.8 / 33.3 | 139.9 / 146.0 | 55.3 / 35.0 | 137.1 / 145.3 |
| GALAP | 153 | 48 | fit | 40.8 / 36.8 | 130.8 / 145.8 | 41.8 / 39.5 | 137.5 / 148.0 |
| POAAN | 169 | 0 | underpowered | 20.6 / — | 87.8 / — | 21.5 / — | 81.8 / — |
| SOLNI | 152 | 17 | fit | 36.4 / 65.1 | 120.1 / 150.5 | 33.8 / 56.0 | 122.5 / 145.0 |
| SORFR | 137 | 0 | underpowered | 70.5 / — | 154.8 / — | 65.6 / — | 154.3 / — |
| STEME | 111 | 39 | fit | 40.9 / 43.6 | 124.3 / 136.0 | 38.8 / 40.8 | 130.0 / 131.8 |

AGRRE, ARTVU, POAAN, and SORFR have no GA3+ tray in the usable set. ALOMY-plus has 8 tracks, under the bar, so its larger median and peak width are not a treatment estimate.

## Pooled fits, both strata at or above 10 tracks

| Species | Channel | r/day − | r/day + | K/ymax − | K/ymax + | λ hours − | λ hours + | Bound |
|---|---|---:|---:|---:|---:|---:|---:|---|
| CHEAL | width | 0.128 | 0.087 | 0.816 | 1.182 | 276 | 335 | neither |
| CHEAL | height | 0.127 | 0.095 | 0.800 | 1.086 | 261 | 312 | minus on the floor |
| ECHCG | width | ~0 | 0.170 | 1.009 | 0.827 | −3120 | 199 | minus rate collapsed |
| ECHCG | height | 0.003 | 0.066 | 0.800 | 0.800 | −419 | 388 | both on the floor |
| GALAP | width | 0.010 | 0.038 | 12.0 | 3.29 | 3673 | 952 | minus on the ceiling |
| GALAP | height | 0.052 | 0.139 | 0.800 | 1.006 | 285 | 289 | minus on the floor |
| SOLNI | width | 0.064 | 0.188 | 0.800 | 0.964 | 467 | 76 | minus on the floor |
| SOLNI | height | 0.089 | 0.200 | 0.800 | 0.875 | 377 | 64 | minus on the floor |
| STEME | width | 0.193 | 0.040 | 0.800 | 2.56 | 229 | 844 | minus on the floor |
| STEME | height | 0.039 | 0.067 | 0.800 | 1.45 | 208 | 473 | minus on the floor |

CHEAL width is the only channel where both strata sit off the bound. GA3+ is slower there (`r` 0.087/day against 0.128) and its inflection is later (335 h against 276 h). The canopy medians barely move (36.7 against 34.0 px/4), so that parameter shift is not a large change in observed size.

SOLNI is the canopy shift. GA3+ median width is 65.1 against 36.4, and peak width is 150.5 against 120.1, on 17 plus tracks. Both minus fits sit on the floor, so the `r` gap (0.19 against 0.06) is not an identified treatment effect.

ECHCG-plus is 13 tracks and train-only. Its mid-series width is smaller than GA3− (33.3 against 61.8) while the peaks are close. The minus width fit has the same collapsed rate and huge negative inflection already logged for pooled ECHCG.

GALAP and STEME peaks are a little higher on GA3+. Their minus fits are on a bound, and GALAP-minus width is on the 12× ceiling, so those `r` and `λ` values are not a treatment contrast.

Numbers are in `checkpoints/h2_ga3/effects.json`.
