#!/usr/bin/env python3
"""Full terminology, citation, and numeric-claim sweep of paper/manuscript.md.

Writes analysis/manuscript_sweep.csv and prints a summary to stdout.
Does not modify paper/manuscript.md or paper/references.bib.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
MANUSCRIPT = REPO / "paper" / "manuscript.md"
BIB_PATH = REPO / "paper" / "references.bib"
OUT_CSV = REPO / "analysis" / "manuscript_sweep.csv"

FOLDS = ["ARTVU", "GALAP", "CHEAL", "STEME", "ALOMY"]


def parse_bib(path: Path) -> dict[str, int]:
    entries: dict[str, int] = {}
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        m = re.match(r"^\s*@\w+\s*\{\s*([^,\s]+)\s*,", line)
        if m:
            entries[m.group(1)] = idx
    return entries


def section_map(lines: list[str]) -> list[str]:
    cur = "Title"
    out: list[str] = []
    for line in lines:
        m = re.match(r"^(#+)\s+(.*)$", line)
        if m:
            cur = m.group(2).strip()
        out.append(cur)
    return out


def find_line(lines: list[str], pattern: str) -> int:
    rx = re.compile(pattern)
    for i, l in enumerate(lines, 1):
        if rx.search(l):
            return i
    return 0


def main() -> None:
    if not MANUSCRIPT.exists():
        print("GATE FAILED: paper/manuscript.md does not exist.")
        sys.exit(1)

    text = MANUSCRIPT.read_text(encoding="utf-8")
    lines = text.splitlines()
    secs = section_map(lines)

    # 0. GATE
    gate_checks = {
        "Trading Accuracy for Structure": "Trading Accuracy for Structure" in text,
        "1,645": "1,645" in text,
        "zwietering1990": "zwietering1990" in text,
    }
    if not all(gate_checks.values()):
        print(f"GATE FAILED: {gate_checks}")
        sys.exit(1)
    print(f"GATE PASSED: {gate_checks}")

    rows: list[dict[str, str]] = []

    def add(section: str, line: int | str, item: str, issue_type: str, detail: str) -> None:
        rows.append(
            {
                "section": section,
                "line": str(line),
                "item": item,
                "issue_type": issue_type,
                "detail": detail,
            }
        )

    # 1. TERMINOLOGY: logistic / Verhulst
    for idx, line in enumerate(lines, 1):
        if re.search(r"\b(logistic|Verhulst)\b", line, re.I):
            # Classify OK vs BUG:
            # - "logistic sigmoid" is the activation function sigma(.) -> OK
            # - "such as the Verhulst logistic model [yu2026, growthlibrary2023]" -> cited literature context -> OK
            # - RQ2 ("constraining the model with logistic dynamics"), Contribution 3
            #   ("substituting offline-fitted logistic curves directly into the decoder"),
            #   Agenda ("the logistic parameterization") -> BUG (model's own law is Gompertz)
            if "logistic sigmoid" in line.lower() or "such as the verhulst logistic model" in line.lower():
                add(secs[idx - 1], idx, "logistic/Verhulst", "OK", f"Literature/sigmoid context: {line.strip()[:160]}")
            else:
                add(
                    secs[idx - 1],
                    idx,
                    "logistic/Verhulst",
                    "BUG",
                    f"Refers to model's own growth law (should be Gompertz): {line.strip()[:160]}",
                )

    # 2. CITATIONS
    bib = parse_bib(BIB_PATH)
    cite_re = re.compile(r"\\cite[a-z]*\{([^}]+)\}")
    bracket_re = re.compile(r"\[([a-z]+[0-9]{4}[a-z]?(?:\s*,\s*[a-z]+[0-9]{4}[a-z]?)*)\]")
    cited_keys: set[str] = set()
    for idx, line in enumerate(lines, 1):
        keys_on_line: list[str] = []
        for m in cite_re.finditer(line):
            keys_on_line.extend(k.strip() for k in m.group(1).split(",") if k.strip())
        for m in bracket_re.finditer(line):
            keys_on_line.extend(k.strip() for k in m.group(1).split(",") if k.strip())
        for k in keys_on_line:
            cited_keys.add(k)
            if k == "kurimayya2025":
                add(
                    secs[idx - 1],
                    idx,
                    k,
                    "TYPO_KEY",
                    "Spelling 'kurimayya2025' used in manuscript (compare 'kurumayya2025'); also missing from paper/references.bib.",
                )
            if k not in bib:
                add(secs[idx - 1], idx, k, "MISSING_BIB", f"Key '{k}' not found in paper/references.bib.")
            else:
                add(secs[idx - 1], idx, k, "OK", f"Key '{k}' present in paper/references.bib (line {bib[k]}).")

    # Orphans in paper/references.bib
    for k, b_line in bib.items():
        if k not in cited_keys:
            add("references.bib", b_line, k, "ORPHANED", f"Entry '{k}' in paper/references.bib is never cited in paper/manuscript.md.")

    # Placeholders & inline author notes
    placeholder_pats = [
        (r"\[CITE:[^\]]*\]", "Citation placeholder"),
        (r"\[insert [^\]]*\]", "Insert placeholder"),
        (r"←\s*FIX", "Inline FIX note"),
        (r"\(PROOF\?\)", "Inline PROOF? note"),
    ]
    for idx, line in enumerate(lines, 1):
        for pat, label in placeholder_pats:
            m = re.search(pat, line)
            if m:
                add(secs[idx - 1], idx, m.group(0), "PLACEHOLDER", f"{label}: {line.strip()[:160]}")

    # 3. CLAIMS AUDIT AGAINST SOURCE FILES
    audit_df = pd.read_csv(REPO / "logs/h2_data_audit_fullv2.csv")
    cos_df = pd.read_csv(REPO / "analysis/h2_encoder_cosine.csv")
    sub_df = pd.read_csv(REPO / "analysis/h2_offline_sub_native.csv")
    trays_df = pd.read_csv(REPO / "logs/h2_tray_split.csv")
    by_sp_df = pd.read_csv(REPO / "logs/h2_tray_split_by_species.csv")

    # 3a. Total tracks 1,645 & 226 trays & 129/47/50 trays & 1,151/253/241 tracks
    total_usable = int(audit_df.loc[audit_df["clears_120_usable"], "n_usable"].sum())
    l_1645 = find_line(lines, r"1,645")
    add(secs[l_1645 - 1], l_1645, "total_usable_tracks=1,645", "OK" if total_usable == 1645 else "MISMATCH", f"recomputed={total_usable}")

    split_trays = trays_df["split"].value_counts().to_dict()
    g_sp = by_sp_df.groupby(["species", "split"])["n_usable"].sum().unstack(fill_value=0)
    l_split = find_line(lines, r"129 training trays")
    ok_split = (
        split_trays.get("train") == 129
        and split_trays.get("val") == 47
        and split_trays.get("test") == 50
        and int(g_sp["train"].sum()) == 1151
        and int(g_sp["val"].sum()) == 253
        and int(g_sp["test"].sum()) == 241
    )
    add(
        secs[l_split - 1],
        l_split,
        "global_split=129/47/50 trays; 1151/253/241 tracks",
        "OK" if ok_split else "MISMATCH",
        f"recomputed trays={split_trays}, tracks={g_sp.sum().to_dict()}",
    )

    # 3b. Table 1 EPPO codes & counts
    for idx, line in enumerate(lines, 1):
        if "| POANN |" in line:
            add(secs[idx - 1], idx, "Table 1 EPPO POANN", "MISMATCH", "Audit CSV uses 'POAAN', not 'POANN'.")
        if "| ECHCH |" in line:
            add(secs[idx - 1], idx, "Table 1 EPPO ECHCH", "MISMATCH", "Audit CSV uses 'ECHCG', not 'ECHCH'.")

    # 3c. Substitution claims (mean 0.2298 / 0.230, range 0.094-0.355, fold drops)
    mean_drop = float((-sub_df["delta"]).mean())
    min_drop = float((-sub_df["delta"]).min())
    max_drop = float((-sub_df["delta"]).max())
    l_sub_intro = find_line(lines, r"0\.2298")
    add(
        secs[l_sub_intro - 1],
        l_sub_intro,
        "substitution_mean_drop=0.2298",
        "OK" if abs(round(mean_drop, 4) - 0.2298) < 1e-6 else "MISMATCH",
        f"recomputed={mean_drop:.6f} from analysis/h2_offline_sub_native.csv",
    )
    l_sub_521 = find_line(lines, r"0\.094-0\.355")
    ok_range = abs(round(min_drop, 3) - 0.094) < 1e-6 and abs(round(max_drop, 3) - 0.355) < 1e-6
    add(
        secs[l_sub_521 - 1],
        l_sub_521,
        "substitution_range=0.094-0.355",
        "OK" if ok_range else "MISMATCH",
        f"recomputed={min_drop:.4f}-{max_drop:.4f} from analysis/h2_offline_sub_native.csv",
    )

    # 3d. Cosine claims (Table 6 seed-means vs Intro per-seed ranges)
    post_cross = cos_df[(cos_df.stage == "post_embed") & (cos_df.track_set == "val9") & (cos_df.pair_type == "cross_species")]
    pc_fold_means = post_cross.groupby("fold")["mean_cosine"].mean()
    pc_seed_min, pc_seed_max = float(post_cross["mean_cosine"].min()), float(post_cross["mean_cosine"].max())
    l_cos_intro = find_line(lines, r"0\.46-0\.52")
    add(
        secs[l_cos_intro - 1],
        l_cos_intro,
        "post_embed_cross_species=0.46-0.52",
        "OK"
        if abs(pc_fold_means.min() - 0.465) < 5e-3 and abs(pc_fold_means.max() - 0.521) < 5e-3
        else "MISMATCH",
        f"Matches fold seed-means ({pc_fold_means.min():.3f}-{pc_fold_means.max():.3f}); per-seed range is {pc_seed_min:.3f}-{pc_seed_max:.3f}.",
    )

    # 3e. Section 5.3.1 held-out law-init delta for STEME (+1.291 is ALOMY!)
    l_law_held = find_line(lines, r"degraded on \*Stellaria media\* \(\+1\.291\)")
    if l_law_held:
        base_steme = json.loads((REPO / "figures/d026/base_STEME.json").read_text())["heldout"]["mse_mean"]
        law_steme = json.loads((REPO / "figures/d026/lawinit_STEME.json").read_text())["heldout"]["mse_mean"]
        base_alomy = json.loads((REPO / "figures/d026/base_ALOMY.json").read_text())["heldout"]["mse_mean"]
        law_alomy = json.loads((REPO / "figures/d026/lawinit_ALOMY.json").read_text())["heldout"]["mse_mean"]
        add(
            secs[l_law_held - 1],
            l_law_held,
            "law_init_heldout_STEME=+1.291",
            "MISMATCH",
            f"Text assigns +1.291 to STEME and omits ALOMY. Recomputed: STEME={law_steme - base_steme:+.3f}, ALOMY={law_alomy - base_alomy:+.3f}.",
        )

    # 3f. Section 4.4 vs Section 6.4 internal contradiction on ALOMY longest-sequence explanation
    l_44 = find_line(lines, r"consistent with its trajectories frequently serving as the longest sequences")
    l_64 = find_line(lines, r"not caused by ALOMY tracks setting the batch clock")
    if l_44 and l_64:
        add(
            secs[l_44 - 1],
            l_44,
            "ALOMY_longest_sequence_claim",
            "MISMATCH",
            f"Contradicts Section 6.4 (line {l_64}), which states loader diagnostics show ALOMY sequences are comparatively short and rarely longest.",
        )

    # 3g. Section 2.3 emergence rule "exceeded 500 px^2" (>) vs code >= 500
    l_emerg = find_line(lines, r"exceeded 500")
    if l_emerg:
        add(
            secs[l_emerg - 1],
            l_emerg,
            "emergence_threshold_comparison",
            "MISMATCH",
            "Text says 'exceeded 500 px^2' (>), whereas data/explore_achmi_growth.py uses '>=' (area_smooth >= 500.0).",
        )

    # 3h. Unverifiable external/repo-absent claims
    unverifiable_specs = [
        (r"15 to 20 percent", "springerxai2026_15_to_20_percent", "External literature claim [springerxai2026]; paper not in repo."),
        (r"94,321 top-down images", "mfwd_94321_images", "Dataset release metadata from [genze2024]; raw image count not in repo CSVs."),
        (r"40 x 30 x 22 cm", "microplot_dimensions", "Facility hardware spec from [genze2024]; not stored in repo."),
        (r"June and December 2021", "imaging_dates_2021", "Collection date range from [genze2024]; not verified against raw image metadata in repo."),
        (r"~484,000 trainable parameters", "node_param_count_484k", "Parameter count not logged in eval.json or d020design.md; requires instantiating model."),
    ]
    for pat, item, note in unverifiable_specs:
        ln = find_line(lines, pat)
        if ln:
            add(secs[ln - 1], ln, item, "UNVERIFIABLE", note)

    # Write CSV
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["section", "line", "item", "issue_type", "detail"])
        w.writeheader()
        w.writerows(rows)

    counts = Counter(r["issue_type"] for r in rows)
    print("\nCounts by issue_type:")
    for k in sorted(counts):
        print(f"  {k}: {counts[k]}")

    flagged_types = {"BUG", "MISMATCH", "MISSING_BIB", "TYPO_KEY", "UNVERIFIABLE"}
    flagged = [r for r in rows if r["issue_type"] in flagged_types]
    print(f"\nFlagged rows ({len(flagged)}) [BUG, MISMATCH, MISSING_BIB, TYPO_KEY, UNVERIFIABLE]:")
    for i, r in enumerate(flagged, 1):
        print(f"{i}. [{r['issue_type']}] ({r['section']}, line {r['line']}) {r['item']} — {r['detail']}")
    print(f"\nWrote {OUT_CSV.relative_to(REPO)}")


if __name__ == "__main__":
    main()
