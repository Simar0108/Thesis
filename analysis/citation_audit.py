#!/usr/bin/env python3
"""Audit manuscript citations against paper/references.bib and source claims.

Extracts citation keys from paper/draft.md, checks bib presence/completeness,
flags unsupported or mismatched claims (high-risk keys checked explicitly),
orphaned bib entries, and citation stacking (>3 keys in one sentence).

Does not modify paper/. Writes analysis/citation_audit_report.csv and prints
a summary to stdout.
"""

from __future__ import annotations

import csv
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DRAFT = REPO / "paper" / "draft.md"
BIB = REPO / "paper" / "references.bib"
OUT_CSV = REPO / "analysis" / "citation_audit_report.csv"

CSV_COLUMNS = [
    "citation_key",
    "bib_exists",
    "bib_complete",
    "claim_supported",
    "claim_text",
    "source_summary",
    "issue",
    "note",
]

ISSUE_ORDER = [
    "TYPO_KEY",
    "MISSING_BIB",
    "MISMATCH",
    "UNSUPPORTED_CLAIM",
    "INCOMPLETE_BIB",
    "ORPHANED",
    "NONE",
]

# Venue / identifier fields accepted as "venue" and "DOI or URL" (lowercase keys).
VENUE_FIELDS = ("journal", "booktitle", "series", "publisher", "howpublished", "archiveprefix")
ID_FIELDS = ("doi", "url", "eprint")
REQUIRED_CORE = ("author", "title", "year")

# Claim-verification notes from abstract / publisher checks (2026-05-01 audit).
# Keys absent from the current draft are still audited under HIGH_RISK_KEYS.
CLAIM_DB: dict[str, dict[str, str]] = {
    "genze2024": {
        "supported": "yes",
        "source_summary": (
            "Genze et al., Sci. Data 11:109 (2024), doi:10.1038/s41597-024-02945-6. "
            "MFWD: 200,148 bbox records / >5,000 plant time series; gt supports "
            "detection, tracking, and instance segmentation."
        ),
        "note": (
            "Manuscript claim that track_id joins per-plant box trajectories is "
            "consistent with MFWD labeling/tracking design. Bib missing title "
            "(and given names)."
        ),
    },
    "riesselman2025": {
        "supported": "yes",
        "source_summary": (
            "Riesselman et al., arXiv:2507.06336 (HINTS). Forecasts lettuce and "
            "spinach height (and harvest mass) from genotype, environment, and "
            "observed height via lag β_lag and growth rate β_gr; softplus curve "
            "has no carrying capacity (harvest before plateau)."
        ),
        "note": "Claim matches abstract/methods. Bib missing title (arXiv eprint present).",
    },
    "rubanova2019": {
        "supported": "yes",
        "source_summary": (
            "Rubanova, Chen, Duvenaud, NeurIPS 2019 paper 8773: Latent ODEs for "
            "Irregularly-Sampled Time Series — encode series to latent z0 and "
            "integrate on observed times."
        ),
        "note": "Claim matches title/abstract. Bib has title+venue but no DOI/URL.",
    },
    "chen2026": {
        "supported": "yes",
        "source_summary": (
            "Chen, Luo, Zheng, Che, Ning, Qin et al., J. King Saud Univ. Comput. "
            "Inf. Sci. (2026), doi:10.1007/s44443-026-01006-9. ST-CrossGro-Former. "
            "States static single-time-point image phenotyping fails to capture "
            "nonlinear growth dynamics / growth-rate variation patterns."
        ),
        "note": (
            "HIGH-RISK: paper exists and DOES support 'static measurements cannot "
            "capture growth-rate dynamics'. Not currently cited in draft.md and "
            "absent from references.bib."
        ),
    },
    "yu2026": {
        "supported": "no",
        "source_summary": (
            "Alladassi, Mu, Wei, Miguez, Price, Li, Yu (2026), J. Exp. Bot. "
            "77(10):2925–2936, doi:10.1093/jxb/erag062. Models sorghum plant-HEIGHT "
            "growth trajectories with a logistic function from UAV RGB; QTL "
            "analysis on height/growth-rate parameters — not canopy area."
        ),
        "note": (
            "HIGH-RISK MISMATCH: if used to support Verhulst/logistic canopy-AREA "
            "modeling, the paper actually fits logistic curves to height. Not "
            "currently cited in draft.md; absent from references.bib."
        ),
    },
    "zwietering1990": {
        "supported": "n/a",
        "source_summary": (
            "Zwietering, Jongenburger, Rombouts, van 't Riet (1990). Modeling of "
            "the Bacterial Growth Curve. Appl. Environ. Microbiol. 56(6):1875–1881. "
            "doi:10.1128/aem.56.6.1875-1881.1990. Reparameterizes logistic/Gompertz/"
            "Richards with lag λ, μm, asymptote A."
        ),
        "note": (
            "HIGH-RISK bib fields incomplete in references.bib (surname+year only). "
            "Full citation verified above. Not cited in current draft → also orphaned."
        ),
    },
    "Rackauckas2020": {
        "supported": "no",
        "source_summary": (
            "Rackauckas, Ma, Martensen, Warner, Zubov, Supekar, Skinner, Ramadhan, "
            "Edelman (2020). Universal Differential Equations for Scientific Machine "
            "Learning. arXiv:2001.04385. UDEs embed a universal approximator inside "
            "a mechanistic DE (u'=f(u,t,Uθ)); neural piece fills missing dynamics."
        ),
        "note": (
            "HIGH-RISK: real citation found. Claim that neural residuals dominate "
            "mechanistic components is NOT supported — UDEs are mechanistic-first "
            "with optional UA residual/correction; domination is not a stated "
            "result. Placeholder '[CITE: hybrid UDE/gray-box … Rackauckas et al. "
            "2020]' is not present in the current draft.md."
        ),
    },
    "kurumayya2025": {
        "supported": "n/a",
        "source_summary": (
            "Venkatesha Kurumayya (2025). Cutting-edge computational approaches to "
            "plant phenotyping. Plant Molecular Biology. "
            "doi:10.1007/s11103-025-01582-w. ORCID 0000-0001-8729-212X confirms "
            "spelling Kurumayya."
        ),
        "note": (
            "Correct spelling is kurumayya2025. Neither spelling appears in the "
            "current draft.md or references.bib."
        ),
    },
    "kurimayya2025": {
        "supported": "n/a",
        "source_summary": (
            "No author 'Kurimayya' found; correct form is Kurumayya "
            "(doi:10.1007/s11103-025-01582-w)."
        ),
        "note": "TYPO_KEY relative to kurumayya2025. Not present in current draft/bib.",
    },
}

HIGH_RISK_KEYS = [
    "chen2026",
    "yu2026",
    "zwietering1990",
    "Rackauckas2020",
    "kurumayya2025",
    "kurimayya2025",
]


@dataclass
class BibEntry:
    key: str
    entry_type: str
    fields: dict[str, str] = field(default_factory=dict)

    def has(self, name: str) -> bool:
        return bool(self.fields.get(name, "").strip())

    def venue_ok(self) -> bool:
        return any(self.has(f) for f in VENUE_FIELDS)

    def id_ok(self) -> bool:
        return any(self.has(f) for f in ID_FIELDS)

    def complete(self) -> bool:
        return all(self.has(f) for f in REQUIRED_CORE) and self.venue_ok() and self.id_ok()

    def missing_fields(self) -> list[str]:
        missing = [f for f in REQUIRED_CORE if not self.has(f)]
        if not self.venue_ok():
            missing.append("venue(journal|booktitle|archiveprefix|...)")
        if not self.id_ok():
            missing.append("doi|url|eprint")
        return missing


@dataclass
class CiteHit:
    key: str
    kind: str  # cite | bracket | cite_placeholder | html_comment
    sentence: str
    line_no: int


def parse_bib(text: str) -> dict[str, BibEntry]:
    """Minimal BibTeX entry parser (no external dependency)."""
    entries: dict[str, BibEntry] = {}
    # Strip line comments that are full-line % … but keep % inside fields via
    # entry-oriented scan.
    pattern = re.compile(
        r"@(?P<type>\w+)\s*\{\s*(?P<key>[^,}\s]+)\s*,(?P<body>.*?)\n\}",
        re.DOTALL | re.IGNORECASE,
    )
    for m in pattern.finditer(text):
        key = m.group("key").strip()
        body = m.group("body")
        fields: dict[str, str] = {}
        for fm in re.finditer(
            r"(\w+)\s*=\s*\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}",
            body,
        ):
            fields[fm.group(1).lower()] = fm.group(2).strip()
        for fm in re.finditer(r"(\w+)\s*=\s*\"([^\"]*)\"", body):
            fields.setdefault(fm.group(1).lower(), fm.group(2).strip())
        entries[key] = BibEntry(key=key, entry_type=m.group("type").lower(), fields=fields)
    return entries


def split_sentences(text: str) -> list[tuple[int, str]]:
    """Return (1-based line of start, sentence) pairs, approximate."""
    # Work line-wise then split on sentence enders to keep line numbers useful.
    out: list[tuple[int, str]] = []
    for i, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        parts = re.split(r"(?<=[.!?])\s+", stripped)
        for p in parts:
            p = p.strip()
            if p:
                out.append((i, p))
    return out


def extract_citations(draft: str) -> list[CiteHit]:
    hits: list[CiteHit] = []
    # LaTeX \cite{a,b}
    for m in re.finditer(r"\\cite\{([^}]+)\}", draft):
        keys = [k.strip() for k in m.group(1).split(",") if k.strip()]
        start = m.start()
        line_no = draft.count("\n", 0, start) + 1
        sentence = _sentence_at(draft, start)
        for k in keys:
            hits.append(CiteHit(k, "cite", sentence, line_no))
    # Markdown/bracket [key] but not [PENDING…] / [CITE:…] / links / footnotes
    for m in re.finditer(r"\[([A-Za-z][A-Za-z0-9_:-]*)\]", draft):
        key = m.group(1)
        if key.upper().startswith("CITE") or key.upper().startswith("PENDING"):
            continue
        # Skip common non-citation brackets (EPPO codes are uppercase short)
        if re.fullmatch(r"[A-Z]{3,6}", key):
            continue
        start = m.start()
        line_no = draft.count("\n", 0, start) + 1
        hits.append(CiteHit(key, "bracket", _sentence_at(draft, start), line_no))
    # Placeholders [CITE: …]
    for m in re.finditer(r"\[CITE:\s*([^\]]+)\]", draft, flags=re.IGNORECASE):
        raw = m.group(1).strip()
        start = m.start()
        line_no = draft.count("\n", 0, start) + 1
        sentence = _sentence_at(draft, start)
        # Prefer an explicit author-year token if present
        key = "Rackauckas2020" if re.search(r"Rackauckas", raw, re.I) else f"CITE:{raw[:40]}"
        hits.append(CiteHit(key, "cite_placeholder", sentence, line_no))
    return hits


def _sentence_at(text: str, pos: int) -> str:
    """Return the sentence containing pos (paragraph-aware, untruncated)."""
    para_start = text.rfind("\n\n", 0, pos)
    para_start = 0 if para_start < 0 else para_start + 2
    para_end = text.find("\n\n", pos)
    if para_end < 0:
        para_end = len(text)
    para = text[para_start:para_end]
    # Relative offset inside the paragraph
    rel = pos - para_start
    # Sentence start: after previous .!? followed by space, else paragraph start
    starts = [0]
    for m in re.finditer(r"[.!?]\s+", para):
        starts.append(m.end())
    sent_start = max(s for s in starts if s <= rel)
    ends = [m.end() for m in re.finditer(r"[.!?](?=\s|$)", para)]
    after = [e for e in ends if e > rel]
    sent_end = after[0] if after else len(para)
    sent = para[sent_start:sent_end].strip()
    return re.sub(r"\s+", " ", sent)


def find_stacking(draft: str) -> list[dict[str, str]]:
    """Flag sentences with more than 3 citation keys."""
    rows: list[dict[str, str]] = []
    # Build a version where \cite{a,b} becomes [a][b] for counting
    norm = re.sub(
        r"\\cite\{([^}]+)\}",
        lambda m: "".join(f"[{k.strip()}]" for k in m.group(1).split(",") if k.strip()),
        draft,
    )
    for line_no, sent in split_sentences(norm):
        keys = re.findall(r"\[([A-Za-z][A-Za-z0-9_:-]*)\]", sent)
        # Drop EPPO-like and non-cite brackets
        keys = [k for k in keys if not re.fullmatch(r"[A-Z]{3,6}", k)]
        keys += re.findall(r"\\cite\{([^}]+)\}", sent)  # already normalized away
        if len(keys) > 3:
            rows.append(
                {
                    "citation_key": ",".join(keys),
                    "bib_exists": "",
                    "bib_complete": "",
                    "claim_supported": "",
                    "claim_text": sent,
                    "source_summary": "",
                    "issue": "MISMATCH",
                    "note": (
                        f"CITATION_STACKING: {len(keys)} keys in one sentence "
                        f"(line ~{line_no}); potential over-citation."
                    ),
                }
            )
    return rows


def claim_fields(key: str, claim_text: str) -> tuple[str, str, str]:
    info = CLAIM_DB.get(key)
    if info is None:
        return "", "", ""
    return info["supported"], info["source_summary"], info.get("note", "")


def primary_issue(candidates: list[str]) -> str:
    for iss in ISSUE_ORDER:
        if iss in candidates:
            return iss
    return "NONE"


def audit() -> list[dict[str, str]]:
    draft = DRAFT.read_text(encoding="utf-8")
    bib_text = BIB.read_text(encoding="utf-8")
    bib = parse_bib(bib_text)

    hits = extract_citations(draft)
    cited_keys = []
    seen = set()
    for h in hits:
        if h.key not in seen:
            seen.add(h.key)
            cited_keys.append(h.key)

    # Aggregate claim text per key (first sentence wins; append if distinct).
    claims: dict[str, str] = {}
    for h in hits:
        if h.key not in claims:
            claims[h.key] = h.sentence
        elif h.sentence not in claims[h.key]:
            claims[h.key] = claims[h.key] + " || " + h.sentence

    rows: list[dict[str, str]] = []
    emitted: set[str] = set()

    def emit(row: dict[str, str]) -> None:
        rows.append(row)
        emitted.add(row["citation_key"])

    # 1) Keys cited in the manuscript
    for key in cited_keys:
        entry = bib.get(key)
        bib_exists = entry is not None
        bib_complete = bool(entry and entry.complete())
        supported, source_summary, db_note = claim_fields(key, claims.get(key, ""))
        issues: list[str] = []

        if key == "kurimayya2025":
            issues.append("TYPO_KEY")
        if not bib_exists and not key.startswith("CITE:"):
            issues.append("MISSING_BIB")
        if bib_exists and not bib_complete:
            issues.append("INCOMPLETE_BIB")
        if supported == "no":
            # Distinguish area/height style mismatch vs general unsupported
            if key == "yu2026":
                issues.append("MISMATCH")
            else:
                issues.append("UNSUPPORTED_CLAIM")

        issue = primary_issue(issues) if issues else "NONE"
        note_parts = []
        if entry and not bib_complete:
            note_parts.append("Missing bib fields: " + ", ".join(entry.missing_fields()) + ".")
        if db_note:
            note_parts.append(db_note)
        if key.startswith("CITE:"):
            issue = "MISSING_BIB"
            note_parts.append("Unresolved [CITE:] placeholder in manuscript.")

        emit(
            {
                "citation_key": key,
                "bib_exists": "yes" if bib_exists else "no",
                "bib_complete": "yes" if bib_complete else "no",
                "claim_supported": supported if supported else "n/a",
                "claim_text": claims.get(key, ""),
                "source_summary": source_summary,
                "issue": issue,
                "note": " ".join(note_parts).strip() or "OK",
            }
        )

    # 2) High-risk keys not already emitted
    for key in HIGH_RISK_KEYS:
        if key in emitted:
            # Enrich note if needed
            continue
        entry = bib.get(key)
        bib_exists = entry is not None
        bib_complete = bool(entry and entry.complete())
        supported, source_summary, db_note = claim_fields(key, "")
        issues: list[str] = []

        # Presence in manuscript
        in_ms = key in cited_keys or (
            key == "Rackauckas2020"
            and any(h.kind == "cite_placeholder" for h in hits)
        )
        if key == "kurimayya2025":
            issues.append("TYPO_KEY")
        if not bib_exists:
            issues.append("MISSING_BIB")
        if bib_exists and not bib_complete:
            issues.append("INCOMPLETE_BIB")
        if bib_exists and key not in cited_keys:
            issues.append("ORPHANED")
        if supported == "no":
            if key == "yu2026":
                issues.append("MISMATCH")
            else:
                issues.append("UNSUPPORTED_CLAIM")

        # High-risk overrides: surface the checklist finding as the primary issue.
        if key == "kurimayya2025":
            issue = "TYPO_KEY"
        elif key == "yu2026":
            issue = "MISMATCH"
        elif key == "Rackauckas2020":
            issue = "UNSUPPORTED_CLAIM"
        elif key == "zwietering1990" and bib_exists and not bib_complete:
            issue = "INCOMPLETE_BIB"
        else:
            issue = primary_issue(issues) if issues else "NONE"

        note_parts = []
        if not in_ms:
            note_parts.append("Not cited in current paper/draft.md.")
        if entry and not bib_complete:
            note_parts.append("Missing bib fields: " + ", ".join(entry.missing_fields()) + ".")
        if db_note:
            note_parts.append(db_note)

        emit(
            {
                "citation_key": key,
                "bib_exists": "yes" if bib_exists else "no",
                "bib_complete": "yes" if bib_complete else "no",
                "claim_supported": supported or "n/a",
                "claim_text": (
                    "(not cited in current draft; high-risk checklist)"
                    if not in_ms
                    else claims.get(key, "")
                ),
                "source_summary": source_summary,
                "issue": issue,
                "note": " ".join(note_parts).strip(),
            }
        )

    # 3) Orphaned bib entries (never cited)
    for key, entry in sorted(bib.items()):
        if key in emitted:
            continue
        if key in cited_keys:
            continue
        missing = entry.missing_fields()
        issue = "ORPHANED"
        note = "Bib entry never cited in paper/draft.md."
        if missing:
            note += " Also incomplete: " + ", ".join(missing) + "."
        _, source_summary, db_note = claim_fields(key, "")
        emit(
            {
                "citation_key": key,
                "bib_exists": "yes",
                "bib_complete": "yes" if entry.complete() else "no",
                "claim_supported": "n/a",
                "claim_text": "",
                "source_summary": source_summary,
                "issue": issue,
                "note": (note + ((" " + db_note) if db_note else "")).strip(),
            }
        )

    # 4) Citation stacking
    rows.extend(find_stacking(draft))

    # Stable-ish order: manuscript cites, high-risk, orphans, stacking
    return rows


def print_summary(rows: list[dict[str, str]], n_ms_cites: int) -> None:
    # Count unique citation keys extracted from the manuscript only
    ms_keys = {r["citation_key"] for r in rows if r["claim_text"] and not r["claim_text"].startswith("(not cited")}
    # Prefer recount from draft
    draft = DRAFT.read_text(encoding="utf-8")
    hits = extract_citations(draft)
    uniq = list(dict.fromkeys(h.key for h in hits))

    issues = Counter(r["issue"] for r in rows)
    print(f"total citations (unique keys in manuscript): {len(uniq)}")
    print(f"total citation occurrences in manuscript: {len(hits)}")
    print(f"total audit rows: {len(rows)}")
    print("counts by issue type:")
    for iss in ISSUE_ORDER:
        print(f"  {iss}: {issues.get(iss, 0)}")
    extra = sorted(set(issues) - set(ISSUE_ORDER))
    for iss in extra:
        print(f"  {iss}: {issues[iss]}")

    problem_rows = [r for r in rows if r["issue"] != "NONE"]
    print(f"\nissues found ({len(problem_rows)}):")
    if not problem_rows:
        print("  (none)")
        return
    for i, r in enumerate(problem_rows, start=1):
        snippet = r["claim_text"][:120].replace("\n", " ")
        print(f"  {i}. [{r['issue']}] {r['citation_key']}: {r['note'][:200]}")
        if snippet:
            print(f"      claim: {snippet}{'…' if len(r['claim_text']) > 120 else ''}")


def main() -> int:
    if not DRAFT.is_file():
        print(f"error: missing {DRAFT}", file=sys.stderr)
        return 1
    if not BIB.is_file():
        print(f"error: missing {BIB}", file=sys.stderr)
        return 1

    rows = audit()
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in CSV_COLUMNS})

    draft = DRAFT.read_text(encoding="utf-8")
    n_ms = len(list(dict.fromkeys(h.key for h in extract_citations(draft))))
    print_summary(rows, n_ms)
    print(f"\nwrote {OUT_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
