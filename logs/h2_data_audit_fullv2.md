# H2 extracted re-audit v2 (2026-10-21)

**Host.** Checked from skylark over SSH to `bluejay`. Parquets stay on
bluejay node-local scratch `/scratch/ssing226/mfwd/extract/`. No
training. **D-020 is not written.**

**Queue.** Pid 2199797 is not running. `queue.log` ends
`2026-10-08T16:58:38-07:00 QUEUE DONE` and contains no `FAIL` line.
All 37 species directories have a `COMPLETE` sentinel and a parquet.
`run_queue.sh` was not resumed. ACHMI (13:41) and VICVI (13:57) were
already complete before that queue's species list; the queue itself
ran the other 35 and finished on Weed.

Script re-run: `/scratch/ssing226/mfwd/extract/build_audit_v2.py`
(the on-disk name; it is not `build_auditv2.py`). It writes
`/scratch/ssing226/mfwd/extract/h2_data_audit_fullv2.csv`. The repo
copy is `logs/h2_data_audit_fullv2.csv`. Usable = `valid_track` and
at least 15 frames, after extraction. Counts match the 2026-10-14
table.

GA3 digit 4 is still **inferred** (`8` = minus, `9` = plus). Genze
et al. 2024 (Sci. Data, doi:10.1038/s41597-024-02945-6) says the
barcode encodes species, GA3 treatment, and replicate. It does not
publish which digit is which. Every tray in these parquets has digit
4 equal to 8 or 9 (`n_ga3_unknown_tracks = 0`). That is not a
verification of the map.

## Species × COMPLETE

All 37 are `COMPLETE` on 2026-10-08. Times are local.

| EPPO | COMPLETE | In queue list |
|---|---|---|
| ACHMI | 13:41:39 | no (already done) |
| VICVI | 13:57:16 | no (already done) |
| AGRRE | 14:10:24 | yes |
| ALOMY | 14:14:51 | yes |
| CHEAL | 14:25:17 | yes |
| CIRAR | 14:34:11 | yes |
| ARTVU | 14:34:18 | yes |
| ECHCG | 14:43:35 | yes |
| CONAR | 14:50:10 | yes |
| GASPA | 14:53:38 | yes |
| GERMO | 14:54:10 | yes |
| GALAP | 14:55:06 | yes |
| MATCH | 15:04:42 | yes |
| LAMAL | 15:14:10 | yes |
| POAAN | 15:25:18 | yes |
| POLAM | 15:28:42 | yes |
| POLAV | 15:29:03 | yes |
| POLCO | 15:30:02 | yes |
| PLAMA | 15:43:35 | yes |
| POROL | 15:46:42 | yes |
| PULDY | 15:58:10 | yes |
| SOLNI | 15:58:48 | yes |
| SORHA | 16:02:11 | yes |
| SORKM | 16:05:32 | yes |
| SORKS | 16:10:07 | yes |
| SORRS | 16:14:31 | yes |
| SORFR | 16:18:53 | yes |
| SORSA | 16:24:23 | yes |
| SSYOF | 16:28:23 | yes |
| STEME | 16:35:14 | yes |
| THLAR | 16:40:24 | yes |
| VIOAR | 16:50:42 | yes |
| VEROF | 16:56:31 | yes |
| ZEAKJ | 16:57:04 | yes |
| ZEALP | 16:57:24 | yes |
| AETCY | 16:57:42 | yes |
| Weed | 16:58:38 | yes |

## Usable tracks

| EPPO | n≥15 | usable | frames median (all / usable) | trays | GA3− / GA3+ | Clears ≥120 |
|---|---:|---:|---|---:|---|---|
| ARTVU | 281 | 229 | 37 / 59 | 34 | 377 / 0 | yes |
| GALAP | 211 | 201 | 24 / 26 | 38 | 207 / 58 | yes |
| POAAN | 186 | 169 | 22 / 32 | 11 | 277 / 0 | yes |
| SOLNI | 190 | 169 | 24 / 33 | 28 | 263 / 27 | yes |
| CHEAL | 172 | 164 | 28 / 33 | 26 | 191 / 38 | yes |
| ALOMY | 186 | 163 | 11 / 29 | 11 | 493 / 40 | yes |
| STEME | 159 | 150 | 34 / 37 | 30 | 165 / 40 | yes |
| ECHCG | 145 | 139 | 16 / 24 | 25 | 266 / 18 | yes |
| SORFR | 137 | 137 | 69 / 70 | 27 | 139 / 0 | yes |
| AGRRE | 132 | 124 | 21 / 26 | 12 | 177 / 0 | yes |
| PLAMA | 138 | 116 | 115 / 146 | 45 | 151 / 0 | no |
| PULDY | 130 | 109 | 13 / 58 | 22 | 261 / 13 | no |
| VIOAR | 117 | 107 | 23 / 39 | 18 | 43 / 131 | no |
| ACHMI | 122 | 105 | 61 / 70 | 25 | 153 / 0 | no |
| VEROF | 119 | 82 | 68 / 112 | 22 | 14 / 124 | no |

The other labels stay under 120: LAMAL 96, THLAR 94, MATCH 77, ZEAKJ
75, POROL 72, SORSA 59, CONAR 47, ZEALP 43, Weed 37, SSYOF 26, SORRS
26, CIRAR 23, SORHA 21, SORKS 21, POLAM 21, GASPA 19, SORKM 17, POLCO
13, GERMO 4, AETCY 4, POLAV 2, VICVI 1. Full columns are in the CSV.
`Weed` is not a species.

Draft LOSO five all clear: ARTVU 229, GALAP 201, CHEAL 164, STEME 150,
ALOMY 163. No replacement is proposed by these counts.

## track_id uniqueness

5,068 distinct `track_id` values across the 37 parquets. Cross-species
collisions: 0. Within-file duplicate `(track_id, bbox_id)`: 0.

## Foreign images

A frame is foreign when the image filename's leading EPPO code differs
from the row's `label_id`. Per-tray rows (235) are
`logs/h2_foreign_trays.csv`.

| Label | Foreign trays | Foreign frames | Foreign tracks |
|---|---:|---:|---:|
| Weed | 139 | 6909 | 305 |
| POLAM | 34 | 2237 | 55 |
| GALAP | 15 | 684 | 41 |
| SOLNI | 6 | 445 | 18 |
| STEME | 8 | 306 | 16 |
| MATCH | 6 | 267 | 9 |
| VIOAR | 1 | 179 | 1 |
| GASPA | 5 | 173 | 5 |
| GERMO | 4 | 139 | 4 |
| AETCY | 2 | 110 | 4 |
| others with any foreign frames | 12 trays | 358 frames | see CSV |

Labels with zero foreign frames include VEROF, ACHMI, the ten
≥120 species except GALAP, CHEAL, SOLNI, and STEME, and the crop
tables.

**VICVI and VEROF.** The length-only audit flagged VICVI with one
foreign-tray record. The extracted VICVI table is that one track:
tray `119901`, 32/32 frames, image code `VEROF`, inferred digit-4
plus. VEROF's own parquet has 0 foreign frames (12,603/12,603 named
`VEROF`). VEROF filenames also sit inside other labels:

| Label that holds the frame | Trays | Frames named VEROF |
|---|---:|---:|
| POLAM | 2 | 244 |
| Weed | 2 | 251 |
| VICVI | 1 | 32 |

The POLAM job log line `VEROF_119902_...jpeg -> EXISTS` is this
pattern: a POLAM-labeled row whose file is named VEROF. It is not a
hole in the VEROF extract.

## Species-pooled Gompertz

Fit only for the ten labels with ≥120 usable tracks. Per track, both
size channels (`σ = bbox/4`), same Gompertz bounds as D-024 Phase A
(`K` from `0.8 y_max` to `12 y_max`). Ceiling pin means `K` on that
12× bound. The pooled curve is the median `σ` in 24-hour bins, one
fit per species and channel. Detail:
`logs/h2_gompertz_species.csv`.

| Species | Channel | Tracks | Median K/y_max | 12× pin fraction | Pooled median-curve K/y_max |
|---|---|---:|---:|---:|---:|
| AGRRE | width | 124 | 1.12 | 0.33 | 0.91 |
| AGRRE | height | 124 | 1.07 | 0.29 | 1.09 |
| ALOMY | width | 163 | 2.12 | 0.42 | 0.80 floor |
| ALOMY | height | 163 | 2.83 | 0.41 | 0.80 floor |
| ARTVU | width | 229 | 5.99 | 0.41 | 1.09 |
| ARTVU | height | 229 | 12.0 | 0.52 | 1.08 |
| CHEAL | width | 164 | 12.0 | 0.59 | 0.85 |
| CHEAL | height | 164 | 12.0 | 0.63 | 0.80 floor |
| ECHCG | width | 139 | 1.57 | 0.24 | 1.11 |
| ECHCG | height | 139 | 3.06 | 0.35 | 0.80 floor |
| GALAP | width | 201 | 12.0 | 0.64 | 0.80 floor |
| GALAP | height | 201 | 12.0 | 0.62 | 0.80 floor |
| POAAN | width | 169 | 3.96 | 0.43 | 0.80 floor |
| POAAN | height | 169 | 7.94 | 0.47 | 0.80 floor |
| SOLNI | width | 169 | 2.70 | 0.35 | 0.80 floor |
| SOLNI | height | 169 | 3.41 | 0.36 | 0.80 floor |
| SORFR | width | 137 | 1.06 | 0.23 | 1.06 |
| SORFR | height | 137 | 1.41 | 0.34 | 0.80 floor |
| STEME | width | 150 | 11.8 | 0.50 | 0.80 floor |
| STEME | height | 150 | 7.31 | 0.46 | 0.80 floor |

Track-level `K` is still often on the 12× ceiling (GALAP about 0.62–0.64,
CHEAL about 0.59–0.63, ARTVU height 0.52). The species median curve
is not on that ceiling. `0.80 floor` means the fit sits on the lower
bound `K >= 0.8 y_max`, so that pooled `K` is not an interior
estimate. No design change is made from this table.

## Heartbeat

`/scratch/ssing226/mfwd/extract/run_queue.sh` now appends a line every
5 minutes to `logs/h2_queue_heartbeat.log` (shared home, gitignored):
`timestamp state=running last_complete=<species>`. On `QUEUE DONE` it
appends `state=done`. A queue that dies leaves the file stuck on
`state=running`. Current line, written because this queue already
finished: `state=done last_complete=Weed`.

STOP. No D-020 file. No H2 training.
