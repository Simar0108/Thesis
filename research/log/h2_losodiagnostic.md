# H2 base-wave diagnostics

**Date.** 2026-10-23. Exploratory. No training. No threshold change.
Source of the errors: `checkpoints/h2/loso_*/eval.json`, eval job
30323264. Source of the canopy counts: `data/h2_extract/{EPPO}.parquet`,
`valid_track` and at least 15 frames, size as bbox/4. GA3 is digit 4
of `tray_id` (`8` minus, `9` plus), the inference already stated in
`research/log/d020design.md`. Family names are
`logs/h2_data_audit_fullv2.csv`.

The law-init checkpoints are not in these tables.

The tables and the track lists in this file are the shared-grid score, eval job 30323264. The own-timestamps score is the D-026 section at the end. Sentences about every seed, about the in-distribution band, and about which tracks are worst refer to the shared-grid ranking.

## Coverage is not an uncertainty estimate

Five-seed min/max coverage of held-out size observations:

| Holdout | Coverage | Points | Held-out size MSE | In-distribution test MSE |
| --- | ---: | ---: | ---: | ---: |
| ARTVU | 0.0690 | 25090 | 0.4308 | 0.5448 |
| GALAP | 0.1639 | 10850 | 0.4955 | 0.5027 |
| CHEAL | 0.0859 | 10382 | 0.6699 | 0.5495 |
| STEME | 0.2552 | 11528 | 0.3265 | 0.4902 |
| ALOMY | 0.1463 | 10092 | 1.1850 | 0.5176 |

D-023's analogous band, a different protocol, covered 0.288 of the
prefix-60 tail (508 / 1766 frame-channel pairs, three ACHMI seeds;
`research/conclusions/contextceiling.md`). Both numbers are well under
half the observations.

Within a fold, the five in-distribution test MSEs agree to about
0.01: ARTVU 0.5405–0.5476, GALAP 0.4997–0.5053, CHEAL 0.5466–0.5501,
STEME 0.4885–0.4948, ALOMY 0.5152–0.5195. Held-out seeds do not. CHEAL
seed 4 is 1.1739 against 0.4910–0.6041 for the other CHEAL seeds.
Agreement across seeds is a statement about the fitted models. It is
not a prediction interval. A cross-seed ensemble in this model class
is not an uncertainty estimate.

## STEME

STEME is the only LOSO fold whose held-out size MSE is below its
in-distribution test on every seed (held-out 0.2936–0.3674, test
0.4885–0.4948). The in-distribution number is the test trays of the
other nine species, and those five-seed means sit between 0.490 and
0.550 in every fold. STEME is also the lowest held-out mean of the
five species. The note stops there. Matching the held-out set to a
single-species slice of the in-distribution test was not part of the
eval file, and this paragraph does not invent that slice.

## Heavy tail

Every fold's mean track MSE sits above its median. Mean-across-seeds
track MSE, worst five, from `heldout_per_track`:

| Holdout | Median track | Worst five (track, MSE) |
| --- | ---: | --- |
| ARTVU | 0.251 | 5499 2.266, 5501 1.845, 5540 1.815, 5271 1.457, 7895 1.427 |
| GALAP | 0.276 | 7998 2.701, 5827 2.695, 7962 2.343, 7972 2.098, 7969 2.055 |
| CHEAL | 0.528 | 5677 2.506, 8463 2.154, 8491 2.070, 5611 1.801, 5576 1.620 |
| STEME | 0.156 | 5133 1.837, 5074 1.736, 5052 1.519, 5077 1.401, 5022 1.143 |
| ALOMY | 0.584 | 8856 8.097, 6431 6.406, 6436 5.009, 6374 4.717, 8512 4.141 |

All 25 of these track scores are the mean of five seeds, so a single
seed does not create the list. They do not share a GA3 stratum or a
frame count. They share an extreme canopy relative to their own
species. Four folds contain a track whose maximum width is at the top
of that species (ARTVU 5540, 329 px/4; GALAP 5827, 348; STEME 5052,
325; ALOMY, all five). Other members of the list are at the small end
(GALAP 7998, 7962, 7972, and 7969 are 26–45 px/4 maximum width, below
the 15th percentile of GALAP maxima). ALOMY's five are all the large
side.

## ALOMY

ALOMY held-out size MSE is above 1.12 on every seed (1.1166, 1.1265,
1.1584, 1.1666, 1.3572). The in-distribution test of that same fold,
the other nine species, is 0.5176. The failure shows up when ALOMY is
the target.

Usable-track summary, same filter as training:

| Species | Family | Tracks | Trays | Median frames | Median of track-median width | Median of track-max width | p90 of track-max width | GA3+ tracks |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AGRRE | Poaceae | 124 | 12 | 26 | 35.1 | 201.3 | 381.7 | 0 |
| ALOMY | Poaceae | 163 | 11 | 29 | 25.9 | 158.8 | 304.6 | 8 |
| ARTVU | Asteraceae | 229 | 34 | 59 | 33.5 | 114.3 | 177.8 | 0 |
| CHEAL | Amaranthaceae | 164 | 24 | 33 | 36.3 | 114.8 | 159.9 | 38 |
| ECHCG | Poaceae | 139 | 25 | 24 | 59.0 | 140.5 | 230.1 | 13 |
| GALAP | Rubiaceae | 201 | 32 | 26 | 40.1 | 131.8 | 238.3 | 48 |
| POAAN | Poaceae | 169 | 11 | 32 | 20.6 | 87.8 | 192.7 | 0 |
| SOLNI | Solanaceae | 169 | 27 | 33 | 36.9 | 124.3 | 220.1 | 17 |
| SORFR | Poaceae | 137 | 27 | 70 | 70.5 | 154.8 | 234.8 | 0 |
| STEME | Caryophyllaceae | 150 | 24 | 37 | 41.2 | 128.9 | 219.6 | 39 |

Width is px/4. ALOMY's median frame (25.9) is small next to SORFR
(70.5) and ECHCG (59.0) and close to POAAN (20.6). Its median length,
29 frames, sits with GALAP, AGRRE, and POAAN, not at the short end
(ECHCG is 24). Its aspect, median of track-median width over height,
is 0.92. The other nine sit between 0.92 and 1.13. Aspect does not
separate it.

The worst five ALOMY tracks are GA3−, trays 101810, 101802 (two
tracks), 101804, and 101805. Maximum widths are 546, 306, 305, 324,
and 366 px/4. The species p90 of track-maximum width is 305, so these
five are the right tail. None of them is one of the 8 GA3+ tracks.
Those 8 are the train-only stratum in D-020 when ALOMY is a training
species. In this fold they are held out with everything else, and they
are not the tracks that move the mean.

Holding ALOMY out does not remove Poaceae from training. AGRRE
(*Elymus repens*), ECHCG (*Echinochloa crus-galli*), POAAN (*Poa
annua*), and SORFR (*Sorghum bicolor*) stay in the other nine. Eleven
trays is few, and POAAN and AGRRE have 11 and 12. The distinctive
measured fact is the size of the worst canopies under a z-scored loss,
not a missing grass, a short series, or the GA3+ stratum.

This is a description of the fold. It is not a cause that was tested.

## D-026 — own-timestamps score

Job `30847467`. Same tracks and the same size counts. The shared-grid means were 0.4308, 0.4955, 0.6699, 0.3265, 1.1850.

| Holdout | Coverage | Points | Held-out size MSE | In-distribution test MSE | Median track |
| --- | ---: | ---: | ---: | ---: | ---: |
| ARTVU | 0.0541 | 25090 | 0.8849 | 0.8152 | 0.8412 |
| GALAP | 0.1033 | 10850 | 0.9993 | 0.8165 | 0.8593 |
| CHEAL | 0.0510 | 10382 | 1.4829 | 0.8604 | 1.4018 |
| STEME | 0.1134 | 11528 | 0.6482 | 0.6447 | 0.5541 |
| ALOMY | 0.0985 | 10092 | 1.2006 | 0.5718 | 0.9758 |

Held-out seeds: ARTVU 0.7117–1.0532, GALAP 0.7981–1.1775, CHEAL 1.1421–2.3555 (seed 4 is 2.3555), STEME 0.3552–0.8698, ALOMY 1.0916–1.2699. In-distribution seeds: ARTVU 0.7013–0.8775, GALAP 0.7799–0.8657, CHEAL 0.8275–0.8844, STEME 0.6221–0.6686, ALOMY 0.5529–0.5870. STEME held-out seeds 0 and 1 (0.4942, 0.3552) sit below that in-distribution band. Seeds 2, 3, and 4 sit above it. Mean track MSE is above the median on every fold. The worst five, mean across seeds, are in the next section. The heavy-tail paragraph above describes the shared-grid list.

## Corrected canopy, own-timestamps ranking

Same filter as the species table: `valid_track` and at least 15 finite-width frames. Width is bbox/4. The 15th percentile of track-maximum width is ARTVU 33.8, GALAP 55.8, CHEAL 61.7, STEME 87.3, ALOMY 49.2 px/4. Percentile is the share of that species' usable tracks whose maximum is at or below the named track. GA3 is digit 4 of `tray_id`, the same inferred map as the section above (`8` minus, `9` plus). Provenance is D-026.

| Holdout | Track | MSE | Frames | Tray | GA3 digit | Max width | Percentile |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ARTVU | 7691 | 2.782 | 58 | 132812 | 8 | 20.5 | 3.9 |
| ARTVU | 5397 | 2.519 | 37 | 132811 | 8 | 21.5 | 4.4 |
| ARTVU | 5501 | 2.504 | 81 | 132806 | 8 | 30.0 | 14.0 |
| ARTVU | 5396 | 2.313 | 37 | 132811 | 8 | 39.5 | 20.5 |
| ARTVU | 5499 | 2.266 | 97 | 132806 | 8 | 93.0 | 39.3 |
| GALAP | 7049 | 3.095 | 23 | 121807 | 8 | 16.5 | 2.0 |
| GALAP | 7816 | 3.009 | 15 | 109808 | 8 | 33.2 | 7.5 |
| GALAP | 7849 | 2.838 | 15 | 109817 | 8 | 41.2 | 10.9 |
| GALAP | 7842 | 2.699 | 15 | 109815 | 8 | 45.8 | 13.4 |
| GALAP | 7955 | 2.641 | 20 | 136902 | 9 | 27.2 | 5.5 |
| CHEAL | 7937 | 3.437 | 25 | 103819 | 8 | 24.2 | 1.8 |
| CHEAL | 5547 | 3.353 | 22 | 103904 | 9 | 67.2 | 16.5 |
| CHEAL | 5562 | 3.335 | 27 | 103902 | 9 | 82.2 | 22.0 |
| CHEAL | 7935 | 3.207 | 17 | 103819 | 8 | 24.0 | 1.2 |
| CHEAL | 6942 | 3.187 | 18 | 103814 | 8 | 31.8 | 5.5 |
| STEME | 5101 | 2.014 | 23 | 117803 | 8 | 67.2 | 8.0 |
| STEME | 8181 | 1.853 | 32 | 135901 | 9 | 48.5 | 4.7 |
| STEME | 5133 | 1.837 | 88 | 117801 | 8 | 99.8 | 22.7 |
| STEME | 5099 | 1.812 | 33 | 117803 | 8 | 70.2 | 8.7 |
| STEME | 8203 | 1.798 | 27 | 117808 | 8 | 24.8 | 0.7 |
| ALOMY | 8856 | 6.316 | 55 | 101810 | 8 | 545.8 | 100 |
| ALOMY | 6431 | 4.096 | 41 | 101802 | 8 | 306.0 | 90.8 |
| ALOMY | 8512 | 3.638 | 53 | 101805 | 8 | 366.5 | 97.5 |
| ALOMY | 3991 | 3.296 | 33 | 101801 | 8 | 49.0 | 14.7 |
| ALOMY | 6338 | 2.465 | 32 | 101804 | 8 | 40.8 | 12.3 |

Seventeen of these 25 tracks sit below their species' 15th percentile of track-maximum width. Three sit above the 90th percentile, and all three are ALOMY: 8856 is the species maximum (545.8 px/4), 8512 is rank 5, and 6431 is rank 16. The species maxima of the other four folds are not in this list. ARTVU 5540 is 328.8 px/4 and was on the shared-grid list. STEME 5052 is 325.2 px/4 and was the shared-grid species maximum. Frame counts run from the 15-frame floor (GALAP 7816, 7849, 7842) to 97 (ARTVU 5499). Four tracks have GA3 digit 9 (GALAP 7955, CHEAL 5547, CHEAL 5562, STEME 8181). The other 21 have digit 8.

The shared-grid note that the worst tracks share an extreme large canopy describes that ranking. On this ranking the common end is the small canopy, and ALOMY is the fold that still places large canopies in the worst five. Those five ALOMY trays are all digit 8. Two of them, 3991 and 6338, are below the species 15th percentile, so the worst five are not all the right tail. The species table above, and the statement that holding ALOMY out leaves four other grasses in training, do not depend on which tracks rank worst.
