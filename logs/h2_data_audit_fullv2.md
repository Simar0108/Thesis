# H2 extracted re-audit v2 (Step 16c Task 3)

**Date.** 2026-10-14. **Host.** `bluejay`. Extraction queue finished
2026-10-08T16:58:38 (`QUEUE DONE`). 37/37 `COMPLETE` + parquet.
No training. **D-020 unwritten** — four decisions below need approval.

**Source.** `/scratch/ssing226/mfwd/extract/<EPPO>/metrics_with_features.parquet`
via verified `data/explore_achmi_growth.py` (`APPLY_LOCK_PARITY=False`).
Every file asserts `label_id == species`. `track_id` globally unique
(not namespaced). ACHMI regression: 122 ≥15 / **105** usable / **8,219**
valid frames.

**CSV.** `logs/h2_data_audit_fullv2.csv`.

Usable = `valid_track` + `≥15` frames, applied **after** extraction.

## Clears ≥120 usable (main-battery candidates)

| EPPO | Family | Origin | n≥15 | usable | GA3− / GA3+ tracks |
|---|---|---|---:|---:|---|
| ARTVU | Asteraceae | weed_sown | 281 | **229** | 377 / 0 |
| GALAP | Rubiaceae | weed_sown | 211 | **201** | 207 / 58 |
| POAAN | Poaceae | weed_sown | 186 | **169** | 277 / 0 |
| SOLNI | Solanaceae | weed_sown | 190 | **169** | 263 / 27 |
| CHEAL | Amaranthaceae | weed_sown | 172 | **164** | 191 / 38 |
| ALOMY | Poaceae | weed_sown | 186 | **163** | 493 / 40 |
| STEME | Caryophyllaceae | weed_sown | 159 | **150** | 165 / 40 |
| ECHCG | Poaceae | weed_sown | 145 | **139** | 266 / 18 |
| SORFR | Poaceae | crop_sorghum | 137 | **137** | 139 / 0 |
| AGRRE | Poaceae | weed_sown | 132 | **124** | 177 / 0 |

## Falls below 120 (length-only had overstated several)

| EPPO | n≥15 (upper bound) | usable | Note |
|---|---:|---:|---|
| PLAMA | 138 | **116** | predicted risk; failed |
| PULDY | 130 | **109** | predicted risk; failed |
| VIOAR | 117 | **107** | near on length; still below |
| ACHMI | 122 | **105** | H1 species; bar fail |
| VEROF | 119 | **82** | large `valid_track` cut |
| ZEAKJ | 75 | **75** | maize; fail |
| ZEALP | 43 | **43** | maize; fail |
| Weed | 161 | **37** | not a species |

## Draft LOSO five — all clear the bar

| EPPO | Family | Role | usable |
|---|---|---|---:|
| ARTVU | Asteraceae | eudicot | 229 |
| GALAP | Rubiaceae | eudicot | 201 |
| CHEAL | Amaranthaceae | eudicot | 164 |
| STEME | Caryophyllaceae | eudicot | 150 |
| ALOMY | Poaceae | grass / monocot | 163 |

No replacement proposed.

## GA3

Tray-id digit 4 still **inferred** (`8` = minus, `9` = plus). Official
MFWD paper (Genze 2024) says the barcode encodes species, GA3 +/−, and
replicate, and does **not** publish the digit map. Several inclusion
species are GA3− only (ARTVU, POAAN, AGRRE, SORFR). GALAP / CHEAL /
ALOMY / STEME / ECHCG / SOLNI are mixed. Stratify; do not pool.

## Four D-020 decisions (approval needed; not written)

1. **Inclusion.** Keep ≥120 usable post-extraction? Battery would be
   the 10 rows in the first table (or 9 if SORFR/crop is excluded).
   ACHMI/PLAMA/PULDY stay out under this bar.
2. **LOSO five.** Draft stands (all five ≥150).
3. **GA3.** Stratify; digit-4 logged as inferred.
4. **Split.** Tray-disjoint (H1 leaked 12 trays).

STOP. No D-020 file. No H2 training.
