#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build the two canonical data files of the workbench from the legacy extracts.

    data/glasses.csv        one row per glass (patent example or reference), as reported
    data/patents.json       one record per patent claim set (schema 3.0.0)
    data/excluded_records.csv  rows rejected by the original extraction (kept for audit)

Inputs (all in data/legacy/ after the 2026-11 unification):
    glass_master_database_v2.json   2,173 embodiments with stable ids + 262 quarantined rows
    glass_xgboost_dataset.csv       the same 2,173 rows (row-aligned) as flat columns
    fto_patents_v2.json             44 claim sets
and data/public_patent_glass_examples.csv (the 300-row demo fixture, linked by id).

Rules
  * Values are copied, never invented, rounded or "fixed". Problems are FLAGGED
    (sum_flag, duplicate_of, origin) so downstream code can decide.
  * Company names are replaced by code letters (C, N, A, AS, S, H, ...). Assignees
    without a code letter get a stable anonymous code OTH-xxxxxx.
  * Property keys follow the canonical registry (src/domain/vocab.rs).

Usage (numpy + pandas only):
    uv run --no-project --with numpy --with pandas python training/build_canonical_data.py
"""

import argparse
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

# Canonical oxide order (must match src/domain/composition.rs OXIDES for the first 22).
OXIDES = [
    "SiO2", "Al2O3", "B2O3", "MgO", "CaO", "SrO", "BaO", "ZnO", "Li2O", "Na2O", "K2O",
    "P2O5", "TiO2", "ZrO2", "SnO2", "Fe2O3", "Sb2O3", "As2O3", "La2O3", "Y2O3", "CeO2", "GeO2",
    "Cr2O3", "MnO", "Cl2",
]
MOLAR_MASS = {
    "SiO2": 60.0843, "Al2O3": 101.9613, "B2O3": 69.6202, "MgO": 40.3044, "CaO": 56.0774,
    "SrO": 103.619, "BaO": 153.326, "ZnO": 81.38, "Li2O": 29.8814, "Na2O": 61.9789, "K2O": 94.196,
    "P2O5": 141.9445, "TiO2": 79.866, "ZrO2": 123.222, "SnO2": 150.71, "Fe2O3": 159.688,
    "Sb2O3": 291.518, "As2O3": 197.841, "La2O3": 325.809, "Y2O3": 225.81, "CeO2": 172.115,
    "GeO2": 104.63, "Cr2O3": 151.99, "MnO": 70.937, "Cl2": 70.906,
}
# Fixture column -> canonical property key.
FIXTURE_PROPS = {
    "density_g_cm3": "density_g_cm3", "youngs_modulus_gpa": "youngs_modulus_GPa",
    "strain_point_c": "strain_point_C", "tg_c": "tg_C", "cte_1e7_per_k": "cte_10e7_per_C",
    "liquidus_temp_c": "liquidus_temp_C",
}


def convert(values: dict, basis: str) -> tuple:
    """Return (mol%, wt%) dicts from reported values; both renormalised to 100 over reported oxides."""
    if basis == "mol%":
        mol = values
        mass = {o: v * MOLAR_MASS[o] for o, v in mol.items()}
        t = sum(mass.values())
        wt = {o: v / t * 100.0 for o, v in mass.items()}
        s = sum(mol.values())
        mol = {o: v / s * 100.0 for o, v in mol.items()}
    else:
        wt = values
        moles = {o: v / MOLAR_MASS[o] for o, v in wt.items()}
        t = sum(moles.values())
        mol = {o: v / t * 100.0 for o, v in moles.items()}
        s = sum(wt.values())
        wt = {o: v / s * 100.0 for o, v in wt.items()}
    return mol, wt
# Canonical property keys (src/domain/vocab.rs PROPERTIES).
PROPERTIES = [
    "density_g_cm3", "cte_10e7_per_C", "strain_point_C", "anneal_point_C", "softening_point_C",
    "tg_C", "liquidus_temp_C", "melting_temp_T200P_C", "forming_temp_T4_C", "liquidus_viscosity_kP",
    "liquidus_viscosity_log10_P", "youngs_modulus_GPa", "specific_modulus_GPa_cm3_g",
    "poisson_ratio", "refractive_index_nd",
]

# Same replacement table as anonymize_text() in src/domain/composition.rs (+ subsidiaries).
TEXT_REPLACEMENTS = [
    ("Corning Incorporated", "C"), ("Corning Inc.", "C"), ("Corning Inc", "C"), ("CORSAM TECHNOLOGIES LLC", "C"),
    ("Corning", "C"), ("CORNING", "C"), ("EAGLE XG", "EXG"), ("Eagle XG", "EXG"), ("Lotus NXT", "LNXT"),
    ("Gorilla Glass", "GG"), ("Nippon Electric Glass America Inc", "N"), ("Nippon Electric Glass Co., Ltd.", "N"),
    ("Nippon Electric Glass Co Ltd", "N"), ("Nippon Electric Glass", "N"), ("NEG", "N"),
    ("Asahi Glass Co., Ltd.", "A"), ("Asahi Glass", "A"), ("AGC Inc.", "A"), ("AGC Inc", "A"), ("AGC", "A"),
    ("AvanStrate Inc.", "AS"), ("Avanstrate Inc", "AS"), ("AvanStrate", "AS"), ("NH Techno Glass", "AS"),
    ("Schott AG", "S"), ("Schott", "S"), ("SCHOTT", "S"), ("HKC", "H"), ("LG Chem", "L"), ("LG Display", "L"),
    ("CNBM", "CN-B"), ("IRICO", "CN-R"), ("Caihong", "CN-R"), ("BJUT", "CN-U"),
]


def anonymize_text(s):
    if not isinstance(s, str):
        return s
    for a, b in TEXT_REPLACEMENTS:
        s = s.replace(a, b)
    return s


def brand_code(assignee: str) -> str:
    u = (assignee or "").upper()
    if "CORNING" in u or "CORSAM" in u:
        return "C"
    if "NIPPON ELECTRIC" in u or u.startswith("NEG"):
        return "N"
    if "ASAHI" in u or u.startswith("AGC"):
        return "A"
    if "AVANSTRATE" in u or "NH TECHNO" in u:
        return "AS"
    if "SCHOTT" in u:
        return "S"
    if "HKC" in u:
        return "H"
    if not u.strip():
        return ""
    return "OTH-" + hashlib.sha1(u.strip().encode()).hexdigest()[:6]


# Neutral glass names: <family code>-<4-digit counter in file order>. Names never contain a company,
# brand, product or production-line word; the source patent stays in the `patent_id` column.
FAMILY_CODES = {
    "tft_lcd_substrate_alkali_free": "AF",       # alkali-free TFT-LCD substrate
    "ltps_oled_substrate_alkali_free": "LP",     # alkali-free LTPS / OLED substrate
    "tft_display_low_alkali": "LA",              # low-alkali display glass
    "cover_glass_chemically_strengthened_alkali": "CG",  # chemically strengthened cover glass
    "optical_or_specialty_non_display": "OS",    # optical / specialty
    "photovoltaic_or_soda_lime_alkali": "SL",    # photovoltaic / soda-lime
}


def display_names(g):
    counters, out = {}, []
    for origin, fam in zip(g["origin"], g["glass_family"]):
        code = "RF" if origin == "internal_reference" else FAMILY_CODES.get(str(fam), "XX")
        counters[code] = counters.get(code, 0) + 1
        out.append(f"{code}-{counters[code]:04d}")
    return out


def build_glasses(master, xg, fixture):
    emb = master["embodiments_xgboost"]
    if len(emb) != len(xg):
        sys.exit(f"master ({len(emb)}) and xgboost csv ({len(xg)}) row counts differ")
    rows = []
    for e, (_, r) in zip(emb, xg.iterrows()):
        if e["sample_id"] != r["sample_id"] or e["publication_number"] != r["publication_number"]:
            sys.exit(f"row misalignment at {e['id']}")
        pub = str(e["publication_number"])
        internal = "reference" in pub.lower() or not str(e.get("assignee") or "").strip()
        code = "H" if "HKC" in pub.upper() else brand_code(e.get("assignee", ""))
        row = {
            "glass_id": e["id"],
            "patent_id": "" if internal else pub,
            # CV group label used by training (patent id; internal references keep their own label).
            # Internal reference rows carry neutral labels: no company or production-line wording.
            "source_group": "internal_reference_01" if internal else anonymize_text(pub),
            "sample_label": "REF-01" if internal else anonymize_text(str(e["sample_id"])),
            "brand_code": code,
            "origin": "internal_reference" if internal else "patent_example",
            "glass_family": e.get("glass_category_clean") or "",
            "quality_tier": e.get("quality_tier") or "",
            "basis_reported": e.get("original_basis") or "",
            "sum_reported": e.get("original_sum"),
            "imputation_note": anonymize_text(e.get("imputation_note") or ""),
        }
        for o in OXIDES:
            row[f"{o}_mol"] = r.get(f"{o}_mol", np.nan)
        for o in OXIDES:
            row[f"{o}_wt"] = r.get(f"{o}_wt", np.nan)
        for p in PROPERTIES:
            row[p] = r.get(p, np.nan)
        row["source_url"] = r.get("source_url", "")
        rows.append(row)
    g = pd.DataFrame(rows)

    mol = g[[f"{o}_mol" for o in OXIDES]].fillna(0.0)
    s = mol.sum(axis=1)
    g.insert(11, "sum_flag", np.where((s < 98.0) | (s > 102.0), "sum_out_of_range", "ok"))
    g.insert(12, "duplicate_of", "")

    # Link the demo fixture: first by id, then by patent + composition (|diff| <= 0.2 per oxide).
    fixture_id = [""] * len(g)
    idx = {gid: i for i, gid in enumerate(g["glass_id"])}
    unlinked = []
    fox = [o for o in OXIDES if o in fixture.columns]
    for _, fr in fixture.iterrows():
        i = idx.get(fr["source_record_id"])
        if i is None:
            suf = "_mol" if fr["basis"] == "mol%" else "_wt"
            cand = g.index[g["patent_id"] == fr["patent_number"]]
            v = fr[fox].fillna(0).astype(float).values
            best, err = None, 9e9
            for c in cand:
                if fixture_id[c]:
                    continue
                d = np.abs(g.loc[c, [o + suf for o in fox]].fillna(0).astype(float).values - v).max()
                if d < err:
                    best, err = c, d
            i = best if err <= 0.2 else None
        if i is None:
            unlinked.append(fr)
        else:  # two fixture rows can point at one glass: keep both ids
            fixture_id[i] = f"{fixture_id[i]};{fr['id']}" if fixture_id[i] else fr["id"]
    g.insert(13, "fixture_id", fixture_id)
    g.insert(14, "in_model_training", True)

    # Fixture rows that are not in the master file are real source-reported examples: add them,
    # but outside the built-in model's training set until the model is retrained on purpose.
    extra = []
    for fr in unlinked:
        vals = {o: float(fr[o]) for o in fox if pd.notna(fr[o]) and float(fr[o]) > 0}
        mol, wt = convert(vals, fr["basis"])
        row = {
            "glass_id": fr["source_record_id"], "patent_id": fr["patent_number"],
            "source_group": fr["patent_number"],
            "sample_label": fr["sample_id"], "brand_code": brand_code(fr["assignee"]),
            "origin": "patent_example", "glass_family": "tft_lcd_substrate_alkali_free",
            "quality_tier": "fixture_only", "basis_reported": fr["basis"],
            "sum_reported": fr["composition_sum"], "imputation_note": "",
            "sum_flag": "ok" if 98.0 <= fr["composition_sum"] <= 102.0 else "sum_out_of_range",
            "duplicate_of": "", "fixture_id": fr["id"], "in_model_training": False,
            "source_url": fr["source_url"],
        }
        for o in OXIDES:
            row[f"{o}_mol"] = mol.get(o, np.nan)
            row[f"{o}_wt"] = wt.get(o, np.nan)
        for c, p in FIXTURE_PROPS.items():
            row[p] = fr[c]
        extra.append(row)
    if extra:
        g = pd.concat([g, pd.DataFrame(extra).reindex(columns=g.columns)], ignore_index=True)

    # Exact duplicate compositions (mol%, 3 decimals) point at the first glass with that composition.
    mol = g[[f"{o}_mol" for o in OXIDES]].fillna(0.0)
    key = mol.round(3).astype(str).agg("|".join, axis=1)
    first, dup = {}, []
    for gid, k in zip(g["glass_id"], key):
        dup.append(first.get(k, ""))
        first.setdefault(k, gid)
    g["duplicate_of"] = dup
    g.insert(1, "display_name", display_names(g))
    return g, [fr["id"] for fr in unlinked]


def build_patents(fto):
    out = []
    for p in fto["patents"]:
        q = dict(p)
        q["manufacturer_group"] = brand_code(p.get("manufacturer_group", "")) or p.get("manufacturer_group", "")
        q["assignee"] = brand_code(p.get("assignee", "")) or q["manufacturer_group"]
        for k in ("family_group", "title", "itc_337_status", "application_domain", "status"):
            q[k] = anonymize_text(p.get(k, ""))
        q["claim_granularity"] = "combined_claim_set"
        out.append(q)
    return {
        "version": "3.0.0",
        "schema": "gew-patents-3",
        "generated_by": "training/build_canonical_data.py",
        "source": "data/legacy/fto_patents_v2.json",
        "notes": "One combined claim set per patent (not split per claim). Company names are code letters.",
        "patents_count": len(out),
        "patents": out,
    }


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--legacy", default="data/legacy")
    ap.add_argument("--fixture", default="data/public_patent_glass_examples.csv")
    ap.add_argument("--out", default="data")
    a = ap.parse_args()

    master = json.load(open(os.path.join(a.legacy, "glass_master_database_v2.json"), encoding="utf-8"))
    xg = pd.read_csv(os.path.join(a.legacy, "glass_xgboost_dataset.csv"))
    fto = json.load(open(os.path.join(a.legacy, "fto_patents_v2.json"), encoding="utf-8"))
    fixture = pd.read_csv(a.fixture)

    g, unlinked = build_glasses(master, xg, fixture)
    g.to_csv(os.path.join(a.out, "glasses.csv"), index=False, encoding="utf-8", float_format="%.6g")

    pat = build_patents(fto)
    with open(os.path.join(a.out, "patents.json"), "w", encoding="utf-8") as f:
        json.dump(pat, f, ensure_ascii=False, indent=1)

    ex = pd.DataFrame(
        [{
            "glass_id": q["id"],
            "patent_id": q.get("publication_number", ""),
            "sample_label": anonymize_text(str(q.get("sample_id", ""))),
            "reason": anonymize_text(q.get("reason", "")),
        } for q in master["quarantined_records"]]
    )
    ex.to_csv(os.path.join(a.out, "excluded_records.csv"), index=False, encoding="utf-8")

    others = sorted({c for c in g["brand_code"] if c.startswith("OTH-")})
    print(f"glasses.csv: {len(g)} rows, {g['patent_id'].replace('', np.nan).nunique()} patents, "
          f"origin={g['origin'].value_counts().to_dict()}")
    print(f"  sum_out_of_range={int((g['sum_flag'] != 'ok').sum())} duplicates={int((g['duplicate_of'] != '').sum())} "
          f"fixture rows linked={sum(len(x.split(';')) for x in g['fixture_id'] if x)}/{len(fixture)} "
          f"(added from fixture only, not in model training: {len(unlinked)})")
    print(f"  brand codes: {g['brand_code'].value_counts().to_dict()} (anonymous OTH codes: {len(others)})")
    claim_pids = {p['patent_id'] for p in pat['patents']}
    ex_pids = set(g['patent_id']) - {''}
    print(f"patents.json: {pat['patents_count']} claim sets; with examples {len(claim_pids & ex_pids)}, "
          f"example-only patents {len(ex_pids - claim_pids)}")
    print(f"excluded_records.csv: {len(ex)} rows")


if __name__ == "__main__":
    main()
