# Plateau coverage

Read-only. No model run and no new fit. The question is how much of the
fitted 24 h Gompertz each observed track actually reaches. That is the
number Section 6 should use when it talks about K.

## Method

The ten species are the ones with at least 120 usable tracks in
`logs/h2_data_audit_fullv2.csv` (`clears_120_usable`). They are the H2
set: AGRRE, ALOMY, ARTVU, CHEAL, ECHCG, GALAP, POAAN, SOLNI, SORFR, STEME.
A track is usable when `valid_track` is true and the track has at least
15 frames. The usable count below matches `n_usable` in that CSV for
every species.

Per-track maxima come from `data/h2_extract/<species>.parquet`. The audit
CSV is the species count, not the frame table. Observed size is the
bounding box divided by 4, the same σ the fits use. Width is the `width`
column. Height is `height`, reported beside width.

The fit is `checkpoints/h2/h2_gompertz_sensitivity.json`, method
`median_bin_24h`, records with `ok` true. One K and one inflection per
species and channel. Nothing was refit. K and the track maximum are both
in px/4. The ratio is the track's maximum observed σ divided by that
species' fitted K.

`lambda_h` is the inflection time of `eval/fit_growth_curves_d024.py`'s
Gompertz, in hours since germination. A track passes it when its last
`time_since_germination_hours` is strictly greater than `lambda_h`.

`on_floor` means that fit's K sat on the lower bound, 0.8 times the
maximum of the 24 h median curve. A floor K is a bound of the fitter,
not a plateau the median curve was seen to approach. No fit in this
table is on the ceiling.

The pooled row stacks the 1,645 tracks. It is not the mean of the ten
species medians.

## Width (`sigma_w`)

| Species | Tracks | K (px/4) | Floor | Median max/K | ≥50% | ≥80% | ≥95% | Past inflection |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| AGRRE | 124 | 320.5 | no | 0.628 | 82 (66%) | 43 (35%) | 29 (23%) | 76 (61%) |
| ALOMY | 163 | 278.6 | yes | 0.570 | 91 (56%) | 46 (28%) | 30 (18%) | 73 (45%) |
| ARTVU | 229 | 140.3 | no | 0.814 | 161 (70%) | 118 (52%) | 89 (39%) | 184 (80%) |
| CHEAL | 164 | 121.8 | no | 0.942 | 140 (85%) | 106 (65%) | 81 (49%) | 154 (94%) |
| ECHCG | 139 | 161.8 | no | 0.868 | 114 (82%) | 80 (58%) | 64 (46%) | 139 (100%) |
| GALAP | 201 | 212.4 | yes | 0.620 | 140 (70%) | 54 (27%) | 32 (16%) | 121 (60%) |
| POAAN | 169 | 106.5 | yes | 0.824 | 115 (68%) | 87 (51%) | 73 (43%) | 137 (81%) |
| SOLNI | 169 | 250.6 | yes | 0.496 | 84 (50%) | 31 (18%) | 10 (6%) | 115 (68%) |
| SORFR | 137 | 237.9 | no | 0.650 | 107 (78%) | 38 (28%) | 17 (12%) | 94 (69%) |
| STEME | 150 | 120.3 | yes | 1.071 | 141 (94%) | 121 (81%) | 98 (65%) | 149 (99%) |
| Pooled | 1645 |  |  | 0.732 | 1175 (71%) | 724 (44%) | 523 (32%) | 1242 (76%) |

## Height (`sigma_h`)

| Species | Tracks | K (px/4) | Floor | Median max/K | ≥50% | ≥80% | ≥95% | Past inflection |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| AGRRE | 124 | 352.4 | no | 0.544 | 67 (54%) | 27 (22%) | 12 (10%) | 66 (53%) |
| ALOMY | 163 | 181.6 | yes | 0.891 | 120 (74%) | 91 (56%) | 78 (48%) | 136 (83%) |
| ARTVU | 229 | 129.1 | no | 0.887 | 163 (71%) | 132 (58%) | 104 (45%) | 186 (81%) |
| CHEAL | 164 | 113.7 | yes | 1.004 | 144 (88%) | 118 (72%) | 95 (58%) | 156 (95%) |
| ECHCG | 139 | 165.4 | yes | 0.830 | 111 (80%) | 73 (53%) | 53 (38%) | 139 (100%) |
| GALAP | 201 | 160.0 | yes | 0.867 | 160 (80%) | 110 (55%) | 73 (36%) | 190 (95%) |
| POAAN | 169 | 113.9 | yes | 0.718 | 115 (68%) | 79 (47%) | 65 (38%) | 119 (70%) |
| SOLNI | 169 | 191.0 | yes | 0.668 | 113 (67%) | 66 (39%) | 42 (25%) | 130 (77%) |
| SORFR | 137 | 134.0 | yes | 1.151 | 130 (95%) | 110 (80%) | 95 (69%) | 137 (100%) |
| STEME | 150 | 108.4 | yes | 1.202 | 143 (95%) | 134 (89%) | 118 (79%) | 150 (100%) |
| Pooled | 1645 |  |  | 0.890 | 1266 (77%) | 940 (57%) | 735 (45%) | 1409 (86%) |

## What this says about K

On width, the median usable track reaches 73% of its species' fitted K.
44% reach 80% of K, and 32% reach 95%. Six of the ten width fits are on
the 0.8 floor, so those K values are the fitter's lower bound. STEME is
the width species whose median track exceeds that bound (median ratio
1.07, and the fit is on the floor). SOLNI is the other end: median ratio
0.50, and only 10 of 169 tracks reach 95% of K.

Height sits closer to its fitted K (pooled median 0.89; 45% of tracks
reach 95%). Eight of the ten height fits are on the floor. Where the
median ratio is above 1, the tracks are passing a floor K, not arriving
at a plateau the curve was free to choose.

The time column is not a substitute for the size column. A track can
outlast the inflection and still be far below K. AGRRE width is the
clean illustration: 61% of tracks outlast the inflection at 281 h, and
the median track is still at 63% of K.

## NOT-verified

- No Gompertz was refit, and no checkpoint was loaded.
- Foreign frames were left in. The audit records some for GALAP, CHEAL,
  SOLNI, and STEME. This note uses the parquet `valid_track` flag as it
  stands.
- The GA3 barcode digit was not re-checked. Tracks were not split by
  treatment.
- A one-frame spike counts as the track maximum. No spike filter was
  applied.
- ECHCG's width inflection is −3119.7 h (`r_per_day` 2.4e-5) and its
  height inflection is −151.9 h. All 139 ECHCG tracks finish after those
  times. That 100% is the comparison the rule asks for. It is not
  evidence that the tracks passed a growth inflection. Those 139 tracks
  are inside the pooled "past inflection" counts (1242 width, 1409
  height).
- "Past inflection" is the last timestamp against `lambda_h`. It does
  not ask whether the maximum size itself falls after the inflection.
- `on_ceiling` was false for all twenty fits. That was read off the
  existing records, not re-tested.
