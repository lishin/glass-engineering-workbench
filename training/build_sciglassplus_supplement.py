"""Build the SciGlass+ supplement (補強) dataset.

Input : SciGlass_Plus_properties.xlsx (Zhao & Xu 2025, CC BY 4.0,
        https://doi.org/10.6084/m9.figshare.30138427.v3), passed with --xlsx.
Output: data/supplement/sciglassplus_clean.csv      accepted rows
        data/supplement/sciglassplus_excluded.csv   rejected rows + reason
        data/supplement/SCIGLASSPLUS_REPORT.md      counts per rule

Rules (nothing is invented or corrected):
  * oxide-only glasses: rows with any element column (H..U) filled are dropped
    (metallic / chalcogenide glasses);
  * composition sum must be 98..102 (percent); other rows are excluded;
  * the dataset has NO mol%/wt% column, so basis is written as "unverified" and
    in_model_training is false until the basis of a row/paper is confirmed;
  * property conversions: Tg / Tstrain / Tliquidus K -> C, CTEbelowTg 1/K -> 1e-7/C;
    values outside the GEW plausibility ranges (AGENTS.md rule 8) are dropped
    per property, not the whole row;
  * exact duplicates (same DOI + composition + properties) are flagged duplicate_of.
It never touches data/glasses.csv, data/patents.json or the trained models.

Run:  uv run --no-project --with numpy --with pandas --with openpyxl python training/build_sciglassplus_supplement.py --xlsx <path>
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "data" / "supplement"
SUM_LO, SUM_HI = 98.0, 102.0

# canonical key -> (source column, converter, (lo, hi) in canonical unit)
PROPS = {
    "youngs_modulus_GPa": ("YoungModulus", lambda s: s, (10, 200)),
    "strain_point_C": ("Tstrain", lambda s: s - 273.15, (200, 1000)),
    "tg_C": ("Tg", lambda s: s - 273.15, (100, 1000)),
    "cte_10e7_per_C": ("CTEbelowTg", lambda s: s * 1e7, (0, 200)),
    "density_g_cm3": ("Density293K", lambda s: s, (1, 8)),
    "liquidus_temp_C": ("Tliquidus", lambda s: s - 273.15, (400, 2000)),
}


def region(cols):
    """element columns, compound (oxide/fluoride) columns."""
    i0 = cols.index("H")
    iu = cols.index("U")
    elements = cols[i0 : iu + 1]
    comps = []
    for c in cols[iu + 1 :]:
        if re.search(r"[a-z]{4,}", str(c)):  # first property column ends the compound block
            break
        comps.append(c)
    return elements, comps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", required=True)
    a = ap.parse_args()
    df = pd.read_excel(a.xlsx, engine="openpyxl")
    cols = list(df.columns)
    elements, comps = region(cols)
    n0 = len(df)
    num = lambda c: pd.to_numeric(df[c], errors="coerce")
    E = pd.concat([num(c) for c in elements], axis=1)
    C = pd.concat([num(c) for c in comps], axis=1).fillna(0.0)
    C.columns = comps
    tot = C.sum(axis=1)

    reason = pd.Series("", index=df.index)
    reason[(E.fillna(0) != 0).any(axis=1)] = "element_columns_filled (non-oxide glass)"
    reason[(reason == "") & (tot <= 0)] = "no_composition"
    reason[(reason == "") & ((tot < SUM_LO) | (tot > SUM_HI))] = "sum_outside_98_102"

    P = pd.DataFrame(index=df.index)
    drop_prop = {}
    for key, (src, conv, (lo, hi)) in PROPS.items():
        s = conv(num(src)) if src in df else pd.Series(np.nan, index=df.index)
        bad = s.notna() & ((s < lo) | (s > hi))
        drop_prop[key] = int(bad.sum())
        P[key] = s.where(~bad)
    has_prop = P.notna().any(axis=1)
    reason[(reason == "") & ~has_prop] = "no_plausible_target_property"

    out = pd.DataFrame(
        {
            "record_id": df.iloc[:, 0].astype(str),
            "doi": df["Doi"],
            "year": df["Year"],
            "basis": "unverified",
            "sum_pct": tot.round(3),
        }
    )
    keep_comps = [c for c in comps if (C[c] != 0).any()]
    out = pd.concat([out, C[keep_comps].where(C[keep_comps] != 0), P.round(4)], axis=1)
    out["in_model_training"] = False
    out["source_group"] = "SGP:" + out["doi"].astype(str)

    ok = reason == ""
    clean = out[ok].copy()
    key_cols = ["doi"] + keep_comps + list(PROPS)
    clean = clean.copy()
    keyed = clean[key_cols].copy()
    for c in keyed.columns:
        keyed[c] = keyed[c].round(3) if c != "doi" else keyed[c]
    keyed = keyed.fillna(-1).astype(str)
    sig = pd.util.hash_pandas_object(keyed, index=False).values
    first = pd.Series(clean["record_id"].values).groupby(sig).transform("first").values
    clean["duplicate_of"] = np.where(first != clean["record_id"].values, first, "")
    excl = out[~ok].copy()
    excl.insert(1, "reason", reason[~ok])

    OUT.mkdir(parents=True, exist_ok=True)
    clean.to_csv(OUT / "sciglassplus_clean.csv", index=False)
    excl[["record_id", "reason", "doi", "year", "sum_pct"]].to_csv(OUT / "sciglassplus_excluded.csv", index=False)

    lines = [
        "# SciGlass+ supplement report",
        "",
        "Source: Zhao & Xu (2025), SciGlass Plus Database v3, CC BY 4.0, https://doi.org/10.6084/m9.figshare.30138427.v3",
        "",
        f"- rows read: {n0}",
        f"- accepted: {len(clean)} (duplicates flagged: {int((clean['duplicate_of'] != '').sum())})",
        f"- distinct DOIs in accepted: {clean['doi'].nunique()}",
        "- basis: UNVERIFIED (no mol%/wt% column in source) -> in_model_training=false for all rows",
        "",
        "## Excluded by reason",
    ]
    lines += [f"- {k}: {v}" for k, v in excl["reason"].value_counts().items()]
    lines += ["", "## Accepted rows with each property (after range check, before dedup)"]
    lines += [f"- {k}: {int(clean[k].notna().sum())} (values dropped as implausible, all rows: {drop_prop[k]})" for k in PROPS]
    lines += ["", "Assumptions to confirm: Tg/Tstrain/Tliquidus are Kelvin; CTEbelowTg is 1/K; composition is percent."]
    (OUT / "SCIGLASSPLUS_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
