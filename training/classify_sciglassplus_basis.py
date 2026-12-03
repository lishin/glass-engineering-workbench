"""Decide the composition basis (mol% / wt%) of each SciGlass+ paper from its own text.

Input : SciGlass_Plus_metadata_with_sections.xlsx (same Figshare record, CC BY 4.0,
        https://doi.org/10.6084/m9.figshare.30138427.v3) via --meta,
        data/supplement/sciglassplus_clean.csv (read only).
Output: data/supplement/sciglassplus_basis_by_doi.csv   one row per DOI (separate table)
        data/supplement/SCIGLASSPLUS_BASIS_REPORT.md

Conservative rule, nothing is guessed:
  basis = "mol%"  only if the paper text mentions mol-percent forms and never weight-percent forms;
  basis = "wt%"   only if it mentions weight-percent forms and never mol-percent forms;
  basis = "ambiguous" if both appear; "unknown" if neither appears.
Text searched: processing_details + Abstract (+ Article Title).
The clean CSV is NOT modified; join on `doi` when a basis is needed.

Run: uv run --no-project --with numpy --with pandas --with openpyxl python training/classify_sciglassplus_basis.py --meta <path>
"""
import argparse
import re
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "data" / "supplement"
MOL = re.compile(r"\bmol(?:e|ar)?\s*\.?\s*(?:%|percent|per\s*cent|pct)|\bmol\s*\.?\s*%|\bmole\s+fraction|\bat\.?\s*%", re.I)
WT = re.compile(r"\bwt\s*\.?\s*(?:%|percent|per\s*cent)|\bweight\s*(?:%|percent|per\s*cent)|\bmass\s*(?:%|percent|fraction)", re.I)


WINDOW = 120
OXIDE = re.compile(r"\b(?:[A-Z][a-z]?\d*){1,2}O\d*\b")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True)
    a = ap.parse_args()
    m = pd.read_excel(a.meta, engine="openpyxl")
    txt = (
        m["processing_details"].fillna("").astype(str)
        + " "
        + m["Abstract"].fillna("").astype(str)
        + " "
        + m["Article Title"].fillna("").astype(str)
    )
    res = pd.DataFrame({"doi": m["DOI"].astype(str)})
    res["mol_mentions"] = txt.map(lambda t: len(MOL.findall(t)))
    res["wt_mentions"] = txt.map(lambda t: len(WT.findall(t)))

    def decide(r):
        if r.mol_mentions and not r.wt_mentions:
            return "mol%"
        if r.wt_mentions and not r.mol_mentions:
            return "wt%"
        if r.mol_mentions and r.wt_mentions:
            return "ambiguous"
        return "unknown"

    res["basis"] = res.apply(decide, axis=1)

    # Strict rule: a mention only counts when >= 2 distinct oxide formulas stand within +-WINDOW chars,
    # i.e. it describes a glass composition, not a single dopant or an additive.
    def qualified(t, rx):
        n = 0
        for mt in rx.finditer(t):
            w = t[max(0, mt.start() - WINDOW) : mt.end() + WINDOW]
            if len({o for o in OXIDE.findall(w)}) >= 2:
                n += 1
        return n

    res["mol_q"] = txt.map(lambda t: qualified(t, MOL)).values
    res["wt_q"] = txt.map(lambda t: qualified(t, WT)).values

    def decide_strict(r):
        if r.mol_q and not r.wt_q:
            return "mol%"
        if r.wt_q and not r.mol_q:
            return "wt%"
        if r.mol_q and r.wt_q:
            return "ambiguous"
        return "unknown"

    res["basis_strict"] = res.apply(decide_strict, axis=1)
    res = res.drop_duplicates("doi")
    OUT.mkdir(parents=True, exist_ok=True)
    # Column is a HINT only: a mention such as "Er3+ (1.0 mol%)" (dopant) or "5 wt% curing agent"
    # does not state the basis of the host glass composition (spot check, 2026-11-20).
    res.rename(columns={"basis": "basis_hint", "basis_strict": "basis_hint_strict"}).to_csv(OUT / "sciglassplus_basis_by_doi.csv", index=False)

    clean = pd.read_csv(OUT / "sciglassplus_clean.csv", usecols=["record_id", "doi", "duplicate_of"], low_memory=False)
    clean = clean[clean["duplicate_of"].isna()].merge(res[["doi", "basis", "basis_strict"]], on="doi", how="left")
    clean["basis"] = clean["basis"].fillna("unknown")
    clean["basis_strict"] = clean["basis_strict"].fillna("unknown")
    lines = [
        "# SciGlass+ basis classification report",
        "",
        "Rule: single-form mention in the paper's own text only; both or neither -> not used.",
        "",
        "## Papers (DOI level, all 4279)",
    ]
    lines += [f"- {k}: {v}" for k, v in res["basis"].value_counts().items()]
    lines += ["", "## Papers, STRICT rule (mention within 120 chars of >= 2 distinct oxides)"]
    lines += [f"- {k}: {v}" for k, v in res["basis_strict"].value_counts().items()]
    lines += ["", "## Accepted non-duplicate rows of sciglassplus_clean.csv (loose rule)"]
    lines += [f"- {k}: {v}" for k, v in clean["basis"].value_counts().items()]
    lines += ["", "## Accepted non-duplicate rows (STRICT rule)"]
    lines += [f"- {k}: {v}" for k, v in clean["basis_strict"].value_counts().items()]
    lines += [
        "",
        "## Confidence (human spot check of the STRICT rule, 8 papers each, 2026-11-20)",
        "- STRICT mol%: 8/8 papers wrote the glass formula itself, e.g. '(70-x)B2O3-10ZnO-...-xBi2O3, x = 0-20 mol%'. MEDIUM confidence.",
        "- STRICT wt%: only about 4/8 were glass compositions; the rest were geopolymer activator doses, ceramic composites,",
        "  sintering additives, or a host given as mole ratio with only the dopant in wt%. LOW confidence: needs a human check.",
        "- loose rule (first table): LOW confidence (dopant/additive mentions count).",
        "",
        "WARNING: these are hints from text matching, NOT confirmed bases. Do not train on a row until its basis is",
        "confirmed (a table or sentence stating the host composition unit, or a human check).",
    ]
    (OUT / "SCIGLASSPLUS_BASIS_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
