#!/usr/bin/env python3
"""Citation audit v2 for the repository manuscript.

Does not modify any file under paper/.
Writes analysis/citation_audit_v2_report.csv and prints a summary to stdout.
"""

from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
PAPER_DIR = REPO / "paper"
BIB_PATH = PAPER_DIR / "references.bib"
OUT_CSV = REPO / "analysis" / "citation_audit_v2_report.csv"

EXPECTED_NEW_KEYS = [
    "chen2018",
    "chen2026",
    "yu2026",
    "growthlibrary2023",
    "ryo2022",
    "mostafa2023",
    "springerxai2026",
    "zwietering1990",
    "kurumayya2025",
    "vandijk2021",
]

# Web-verified metadata for specific checks and orphan bib entries (2026-12-01).
VERIFIED_WEB = {
    "riesselman2025": {
        "verdict": "REAL",
        "detail": (
            "REAL: Adam J. Riesselman, Evan M. Cofer, Therese LaRue, Wim Meeussen (2025), "
            "'Self-supervised learning predicts plant growth trajectories from multi-modal "
            "industrial greenhouse data', arXiv:2507.06336 [q-bio.QM, cs.LG, cs.RO]. "
            "Introduces HINTS on hydroponic lettuce & spinach, predicting lag, growth rate, "
            "and harvest mass/height (no carrying capacity)."
        ),
    },
    "chen2026": {
        "verdict": "REAL",
        "detail": (
            "REAL: J. Chen, X. Luo, J. Zheng, W. Che, Y. Ning, X. Qin, M. Yang (2026), "
            "'A residual forecasting framework for plant dynamic growth based on cross-modal "
            "spatial alignment', Journal of King Saud University - Computer and Information "
            "Sciences 38(7), doi:10.1007/s44443-026-01006-9. Abstract explicitly supports "
            "'traditional static image analysis fails to capture the nonlinear dynamics of plant growth'."
        ),
    },
    "zwietering1990": {
        "detail": (
            "Correct full entry: M. H. Zwietering, I. Jongenburger, F. M. Rombouts, "
            "K. van 't Riet (1990), 'Modeling of the Bacterial Growth Curve', "
            "Appl. Environ. Microbiol. 56(6): 1875-1881, doi:10.1128/aem.56.6.1875-1881.1990. "
            "Current bib only has author={Zwietering}, year={1990}."
        ),
    },
    "yin2003": {
        "detail": (
            "Yin, X., Goudriaan, J., Lantinga, E. A., Vos, J., & Spiertz, H. J. (2003), "
            "'A Flexible Sigmoid Function of Determinate Growth', Annals of Botany 91(3):361-371, "
            "doi:10.1093/aob/mcg029. SUITABLE for Intro / Section 3.4 plant growth-function claims "
            "(compares beta, logistic, Richards, Gompertz, Weibull for plant/crop growth)."
        ),
    },
    "tjorve2017": {
        "detail": (
            "Tjørve, K. M. C. & Tjørve, E. (2017), 'The use of Gompertz models in growth analyses, "
            "and new Gompertz-model approach: An addition to the Unified-Richards family', "
            "PLoS ONE 12(6):e0178691, doi:10.1371/journal.pone.0178691. SUITABLE for Intro / "
            "Section 3.4 growth-law claims (reviews Gompertz parameterizations for organismal/plant growth)."
        ),
    },
    "thomas2019": {
        "detail": (
            "Thomas, F. M., Yen, J. D. L., & Vesk, P. A. (2019), 'Using functional traits to predict "
            "species growth trajectories, and cross-validation to evaluate these models for ecological "
            "prediction', Ecology and Evolution 9(4):1554-1566, doi:10.1002/ece3.4693."
        ),
    },
    "liu2018": {
        "detail": (
            "Liu, J.-H., Yan, Y., Ali, A., Yu, M.-F., Xu, Q.-J., Shi, P.-J., & Chen, L. (2018), "
            "'Simulation of crop growth, time to maturity and yield by an improved sigmoidal model', "
            "Scientific Reports 8(1):7030, doi:10.1038/s41598-018-24705-4."
        ),
    },
    "bourdot1984": {
        "detail": (
            "Bourdôt, G. W., Saville, D. J., & Field, R. J. (1984), 'The response of Achillea "
            "millefolium L. (yarrow) to shading', New Phytologist 97(4):653-663, "
            "doi:10.1111/j.1469-8137.1984.tb03629.x."
        ),
    },
    "bourdot1985": {
        "detail": (
            "Bourdôt, G. W., Field, R. J., & White, J. G. H. (1985), 'Growth analysis of Achillea "
            "millefolium L. (yarrow) in the presence and absence of a competitor - Hordeum vulgare L. "
            "(barley)', New Phytologist 101(3):507-519, doi:10.1111/j.1469-8137.1985.tb02856.x. "
            "NOTE: bib lists Saville as coauthor, which is WRONG (coauthor is White, not Saville)."
        ),
    },
    "zhang1996": {
        "detail": (
            "Zhang, D., Armitage, A. M., Affolter, J. M., & Dirr, M. A. (1996), 'Environmental "
            "Control of Flowering and Growth of Achillea millefolium L. \"Summer Pastels\"', "
            "HortScience 31(3):364-365, doi:10.21273/HORTSCI.31.3.364."
        ),
    },
}


def identify_manuscript_files() -> tuple[list[dict[str, Any]], Path]:
    candidates: list[Path] = []
    for ext in ("*.md", "*.tex"):
        candidates.extend(sorted(REPO.glob(ext)))
        candidates.extend(sorted(PAPER_DIR.glob(ext)))
    seen: set[Path] = set()
    rows: list[dict[str, Any]] = []
    for p in candidates:
        if p in seen:
            continue
        seen.add(p)
        text = p.read_text(encoding="utf-8", errors="replace")
        has_title = "Trading Accuracy for Structure" in text
        has_1645 = "1,645" in text
        has_h1_draft = "Earlier H1 lock draft" in text
        found_new_keys = [k for k in EXPECTED_NEW_KEYS if k in text]
        rows.append(
            {
                "path": str(p.relative_to(REPO)),
                "has_title": has_title,
                "has_1645": has_1645,
                "has_h1_draft": has_h1_draft,
                "new_keys_found": found_new_keys,
            }
        )
    # Current manuscript on disk is paper/draft.md (only manuscript file with title + 1,645).
    return rows, PAPER_DIR / "draft.md"


def parse_bib(path: Path) -> dict[str, dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    entries: dict[str, dict[str, Any]] = {}
    lines = text.splitlines()
    cur_key: str | None = None
    cur_type: str | None = None
    cur_line = 0
    cur_fields: dict[str, str] = {}
    for idx, line in enumerate(lines, start=1):
        m = re.match(r"^\s*@(\w+)\s*\{\s*([^,\s]+)\s*,", line)
        if m:
            if cur_key is not None:
                entries[cur_key] = {"type": cur_type, "line": cur_line, "fields": cur_fields}
            cur_type, cur_key, cur_line, cur_fields = m.group(1).lower(), m.group(2), idx, {}
            continue
        if cur_key is not None:
            if re.match(r"^\s*\}\s*$", line):
                entries[cur_key] = {"type": cur_type, "line": cur_line, "fields": cur_fields}
                cur_key = None
                continue
            fm = re.match(r"^\s*(\w+)\s*=\s*\{(.*)\}\s*,?\s*$", line)
            if fm:
                cur_fields[fm.group(1).lower()] = fm.group(2).strip()
    if cur_key is not None:
        entries[cur_key] = {"type": cur_type, "line": cur_line, "fields": cur_fields}
    return entries


def extract_citations(lines: list[str]) -> list[tuple[str, int, str]]:
    """Extract (key, line_no, line_text) from \\cite{...} and [key] / [key1, key2]."""
    hits: list[tuple[str, int, str]] = []
    cite_re = re.compile(r"\\cite[a-z]*\{([^}]+)\}")
    bracket_re = re.compile(r"\[([a-z]+[0-9]{4}[a-z]?(?:\s*,\s*[a-z]+[0-9]{4}[a-z]?)*)\]")
    for idx, line in enumerate(lines, start=1):
        for m in cite_re.finditer(line):
            for k in m.group(1).split(","):
                k = k.strip()
                if k:
                    hits.append((k, idx, line.strip()))
        for m in bracket_re.finditer(line):
            for k in m.group(1).split(","):
                k = k.strip()
                if k:
                    hits.append((k, idx, line.strip()))
    return hits


def check_bib_completeness(key: str, entry: dict[str, Any]) -> list[str]:
    fields = entry["fields"]
    missing = []
    if "author" not in fields or "others" in fields.get("author", ""):
        missing.append("author(complete)")
    if "title" not in fields:
        missing.append("title")
    if "year" not in fields:
        missing.append("year")
    if not any(k in fields for k in ("journal", "booktitle", "archiveprefix")):
        missing.append("venue")
    if not any(k in fields for k in ("doi", "url", "eprint")):
        missing.append("doi/url/eprint")
    return missing


def main() -> None:
    file_rows, target = identify_manuscript_files()
    bib = parse_bib(BIB_PATH)
    lines = target.read_text(encoding="utf-8").splitlines()
    rel_target = str(target.relative_to(REPO))
    rel_bib = str(BIB_PATH.relative_to(REPO))

    report: list[dict[str, Any]] = []

    def add(item: str, file: str, line: int | str, issue_type: str, detail: str) -> None:
        report.append(
            {
                "item": item,
                "file": file,
                "line": str(line),
                "issue_type": issue_type,
                "detail": detail,
            }
        )

    # 1. Extract all citation keys from target manuscript
    cite_hits = extract_citations(lines)
    cited_keys = sorted({k for k, _, _ in cite_hits})

    for key, line_no, line_text in cite_hits:
        if key not in bib:
            add(key, rel_target, line_no, "MISSING_BIB", f"Cited key not in {rel_bib}: {line_text[:140]}")
        else:
            missing = check_bib_completeness(key, bib[key])
            if missing:
                add(
                    key,
                    rel_bib,
                    bib[key]["line"],
                    "INCOMPLETE_BIB",
                    f"Missing bib fields: {', '.join(missing)}",
                )

    # 2. Specific checks (3a-3f)
    # 3a. zwietering1990
    if "zwietering1990" in bib:
        add(
            "zwietering1990",
            rel_bib,
            bib["zwietering1990"]["line"],
            "INCOMPLETE_BIB",
            VERIFIED_WEB["zwietering1990"]["detail"],
        )

    # 3b. kurumayya2025 vs kurimayya2025
    text_target = "\n".join(lines)
    bib_text = BIB_PATH.read_text(encoding="utf-8")
    kuru_hits = [i for i, l in enumerate(lines, 1) if "kurumayya2025" in l]
    kuri_hits = [i for i, l in enumerate(lines, 1) if "kurimayya2025" in l]
    if kuru_hits or kuri_hits or "kurumayya2025" in bib_text or "kurimayya2025" in bib_text:
        add(
            "kurumayya2025/kurimayya2025",
            rel_target,
            ",".join(map(str, kuru_hits + kuri_hits)) or "-",
            "TYPO_KEY",
            f"kurumayya2025 lines={kuru_hits}, kurimayya2025 lines={kuri_hits}",
        )

    # 3c. yu2026
    for i, l in enumerate(lines, 1):
        if "yu2026" in l:
            if re.search(r"canopy|area", l, re.I):
                add(
                    "yu2026",
                    rel_target,
                    i,
                    "MISMATCH",
                    "yu2026 fits logistic curves to sorghum HEIGHT, not canopy area.",
                )

    # 3d. chen2026 (web-verified; absent from paper/draft.md and paper/references.bib)
    if "chen2026" not in bib:
        add(
            "chen2026",
            rel_bib,
            "-",
            "MISSING_BIB",
            "Not in paper/draft.md or paper/references.bib. " + VERIFIED_WEB["chen2026"]["detail"],
        )

    # 3e. [CITE: ...] or pending citation placeholders
    for i, l in enumerate(lines, 1):
        if re.search(r"\[CITE:|\[PENDING APPROVAL\]", l):
            add("placeholder", rel_target, i, "PLACEHOLDER", l.strip()[:200])

    # 3f. riesselman2025 across repo paper/ files
    for p in sorted(PAPER_DIR.glob("*.md")):
        for i, l in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if "riesselman2025" in l:
                add(
                    "riesselman2025",
                    str(p.relative_to(REPO)),
                    i,
                    "TERMINOLOGY_OK",
                    f"VERDICT=REAL. {VERIFIED_WEB['riesselman2025']['detail']}",
                )

    # 4. Orphans in paper/references.bib
    for key, entry in bib.items():
        if key not in cited_keys:
            extra = VERIFIED_WEB.get(key, {}).get("detail", "Not cited in target manuscript.")
            add(key, rel_bib, entry["line"], "ORPHANED", extra)
            if key == "bourdot1985":
                add(
                    "bourdot1985",
                    rel_bib,
                    entry["line"],
                    "MISMATCH",
                    "Bib author lists Saville instead of White (real authors: Bourdôt, Field, White 1985).",
                )

    # 5. Terminology scan: logistic / Verhulst
    for i, l in enumerate(lines, 1):
        if re.search(r"\b(logistic|Verhulst)\b", l, re.I):
            # Classify BUG if referring to model's own growth law, else OK
            is_bug = bool(re.search(r"\b(our|model|decoder|head|ODE|Gompertz)\b", l, re.I))
            add(
                "terminology",
                rel_target,
                i,
                "TERMINOLOGY_BUG" if is_bug else "TERMINOLOGY_OK",
                l.strip()[:200],
            )

    # Write CSV
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["item", "file", "line", "issue_type", "detail"])
        w.writeheader()
        w.writerows(report)

    # Stdout summary
    print("=== FILE IDENTIFICATION ===")
    for r in file_rows:
        print(
            f"  {r['path']}: title={r['has_title']}, 1,645={r['has_1645']}, "
            f"h1_lock_draft={r['has_h1_draft']}, new_keys={r['new_keys_found']}"
        )
    print(f"Audited manuscript path: {rel_target}")
    print(f"Total unique citation keys extracted from {rel_target}: {len(cited_keys)} -> {cited_keys}")

    counts = Counter(r["issue_type"] for r in report)
    print("Counts by issue_type:")
    for k in sorted(counts):
        print(f"  {k}: {counts[k]}")

    non_ok = [r for r in report if r["issue_type"] != "TERMINOLOGY_OK"]
    print(f"\nNon-OK rows ({len(non_ok)}):")
    for idx, r in enumerate(non_ok, start=1):
        print(f"{idx}. [{r['issue_type']}] {r['item']} ({r['file']}:{r['line']}) — {r['detail']}")
    print(f"\nWrote {OUT_CSV.relative_to(REPO)}")


if __name__ == "__main__":
    main()
