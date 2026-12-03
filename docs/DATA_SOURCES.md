# Data Sources & Fixture Documentation

## 0. Canonical data files (unified 2026-11)

The workbench has **one glass source and one patent-scope source**. Everything else is derived from them or kept only for audit.

| File | Role | Built by |
| :--- | :--- | :--- |
| [`data/glasses.csv`](../data/glasses.csv) | **Canonical glass data**: 2,202 source-reported patent examples (2,173 from the master extract, used by the built-in models; 29 that existed only in the demo fixture, `in_model_training=false`). Code letters only (`brand_code`), `patent_id` link, `source_group` (CV group), flags `sum_flag`, `duplicate_of`, `quality_tier`, `fixture_id`. Both `<oxide>_mol` and `<oxide>_wt` columns; `basis_reported` says which one was printed in the patent. 25 components incl. GeO2, Cr2O3, MnO, Cl2. Canonical property keys (`src/domain/vocab.rs`). | `training/build_canonical_data.py` |
| [`data/patents.json`](../data/patents.json) | **Canonical patent scope**: 44 combined claim sets (schema 3.0.0), code letters only. | `training/build_canonical_data.py` |
| [`data/excluded_records.csv`](../data/excluded_records.csv) | 262 rows the original extraction quarantined, with the reason (audit only; no composition data). | `training/build_canonical_data.py` |
| [`data/public_patent_glass_examples.csv`](../data/public_patent_glass_examples.csv) | 300-row demo subset described below. Every row is linked from `glasses.fixture_id`. Kept unchanged because `data/validate_fixture.ps1` and the manifest describe it. | (curated, see §5) |
| `data/legacy/` | Pre-unification files: `glass_master_database_v2.json`, `glass_xgboost_dataset.csv`, `fto_patents_v2.json`, `glass_fto_claims_database.csv`. Read only by the build script; the app never reads them. `glass_fto_claims_database.csv` was missing 30 bounds present in the JSON and carried an in-house formulation verdict column; it is superseded. | — |

At start-up the app writes `glasses.csv` and `patents.json` into the DuckDB tables `glasses` / `glass_components` / `property_values` and `patents` / `claims` / `claim_*` (re-seeded whenever their content hash changes; built-in rows are read-only). See `AGENTS.md` §5.1 for the schema.

Known data facts recorded by the build: 42 rows have a mol% sum outside 98–102 (`sum_flag`), 241 rows are exact duplicates of an earlier composition (`duplicate_of`), 81 rows were restored by difference (`quality_tier` contains "Restored"), one row is an in-house reference, not a patent example (`origin='internal_reference'`). Training excludes the restored and out-of-range rows. 26 of the 44 claim sets have example glasses; 31 example patents have no claim set.

## 1. Overview & Purpose

This document specifies the data sources, provenance classification, curation methodology, and schema definitions for the **Glass Engineering Workbench** desktop application.

A curated demo fixture, [**`data/public_patent_glass_examples.csv`**](../data/public_patent_glass_examples.csv), alongside its machine-readable metadata manifest [**`data/manifest.json`**](../data/manifest.json), provides glass engineers with source-reported boroaluminosilicate display and substrate compositions, reported physical properties, and data quality indicators for modeling, batch recipe calculations, and database querying. It is a subset of the canonical `data/glasses.csv` (§0).

> [!IMPORTANT]
> **Source-Reported Patent Examples & Screened Local Extracts — No Independent Verification, Certified Measurements, Physical Validation, or Legal Claims**
> This dataset contains solely numerical glass compositions and laboratory values **as reported by patent applicants in published patent specification example tables**. 
> - **No Independent Verification or Physical Validation**: The values have not been independently reproduced, physically validated, or measured under certified laboratory standards (such as ISO/ASTM accreditation) by the workbench authors.
> - **No Legal or FTO Claims**: This technical extract does **not** constitute legal patent interpretation, claim scope analysis, legal patent status determination, or freedom-to-operate (FTO) clearance. Users must consult qualified patent attorneys for legal counsel.
> - **No Confirmed Redistribution Rights**: This dataset represents a screened local research extract for technical demonstration and modeling purposes; no confirmed legal or public redistribution rights are claimed.

---

## 2. Audit Findings & Revision History (v1.1.0)

### Independent Audit Finding
An independent audit of the initial 36-column fixture identified that **47 out of 300 rows** exhibited a discrepancy greater than $0.1\%$ between the sum of included oxide columns and the reported `composition_sum`, reaching a maximum gap of **$3.61\%$**. 

The root cause was the truncation of six source components disclosed in the underlying patent tables:
- **$\text{La}_2\text{O}_3$** (Lanthanum oxide) and **$\text{Y}_2\text{O}_3$** (Yttrium oxide): Omitted from Corning patent disclosures (notably US8187715B2, where $\text{La}_2\text{O}_3 + \text{Y}_2\text{O}_3$ comprised up to $3.61\ \text{mol}\%$).
- **$\text{Cl}_2$** (Chlorine / chloride modifier): Omitted from Nippon Electric Glass disclosures (US6933253B2, up to $0.5\ \text{mol}\%$).
- **$\text{CeO}_2$** (Cerium dioxide): Omitted from Schott AG (US12017952B2) and Corning (US7524784B2) disclosures (up to $0.2\ \text{mol}\%$).
- **$\text{MnO}$** (Manganese oxide): Omitted from Corning disclosures (US10297787B2, $0.111\ \text{mol}\%$).
- **$\text{Cr}_2\text{O}_3$** (Chromium(III) oxide): Disclosed at trace fining levels ($0.0001\text{--}0.0002\ \text{mol}\%$) across 36 Nippon Electric Glass disclosures (US10351466B2).

### Corrective Resolution
Rather than excluding nonconserving rows and reducing dataset coverage, the schema was revised to **include all 24 source components**:
1. **Added 6 Source Component Columns**: `La2O3`, `Cr2O3`, `Cl2`, `CeO2`, `Y2O3`, and `MnO`.
2. **Exact Provenance Tracking**: Added `source_record_id` mapping each row directly to its corresponding unique identifier (`gp_...` or `glass_...`) in `glass_composition_database_unified.json`.
3. **Recomputed Displayed Oxide Total**: Recomputed `composition_sum` as the exact sum of all 24 included source components.
4. **Zero Conservation Discrepancy**: Maximum gap between included oxide columns and `composition_sum` dropped from $3.61\%$ to $\le 0.0000001\%$ across all 300 rows.
5. **Zero Omitted Rows**: All 300 candidate rows satisfy strict component conservation without discarding any patent example records.

---

## 3. Source Inspection & Provenance Classification

All candidate records were inspected from local data repositories. These raw extracts live outside this repository (on the curator's machine) and are not needed to build or run the workbench; the repository copies that matter are in `data/legacy/`:

```
┌────────────────────────────────────────────────────────────────────────┐
│                        DATA PROVENANCE TIERS                           │
├──────────────────────────┬──────────────────────┬──────────────────────┤
│ 1. Patent Disclosures    │ 2. Measured Lab Data │ 3. Synthetic Data    │
│    (`patent_disclosure`) │    (`measured_lab`)  │    (`synthetic`)     │
├──────────────────────────┼──────────────────────┼──────────────────────┤
│ Source-reported point    │ Unclaimed. Dataset   │ Unclaimed. Dataset   │
│ examples disclosed in    │ contains NO certified│ contains NO          │
│ published patent         │ laboratory           │ synthetically        │
│ specification tables     │ measurements on      │ generated            │
│ (Corning, NEG, AGC,      │ physical specimens   │ composition records. │
│ Schott, AvanStrate).     │ under ASTM/ISO.      │                      │
└──────────────────────────┴──────────────────────┴──────────────────────┘
```

### Inspected Raw Data Assets

1. **`glass_composition_database_unified.json`** (curator's local extract)
   - **Records**: 2,893 total records.
   - **Content**: Point compositions extracted from Google Patents implementation tables and verified technical literature.
   - **Quality**: Each record contains separate oxide dictionaries (`composition_mol_percent`, `composition_wt_percent`), explicit basis tagging (`data_quality.composition_basis`), sum checks, and associated property dictionaries.

2. **`alkali_free_glass_patents.json`** (curator's local extract)
   - **Records**: 29 patent entries.
   - **Content**: Bibliographic data, broad claim ranges (e.g. `SiO2: 68-75%`), patent status notes, and an internal reference formulation (`hkc_line2_reference`).
   - **Action**: Claim ranges and internal reference sections were excluded from the fixture.

3. **`combined_examples_numeric.csv`** (curator's local extract)
   - **Records**: 384 data rows.
   - **Content**: Combined numeric extract containing 49 complete oxide examples and 335 property-only rows. Contained 1 internal reference formulation row (`HKC_Line2_wt`) which was identified and omitted.

4. **`google_patents_implementation_examples.json`** (curator's local extract)
   - **Records**: 2,491 implementation examples from published USPTO/WIPO/CNIPA documents across display and optical glass categories.

---

## 4. Proprietary Formulation Exclusion Policy

In strict accordance with confidentiality and data screening guidelines:
- **Exclusion Rule**: Any record identified as an internal production formula, proprietary trial record, or company-confidential reference composition was completely omitted.
- **Specific Exclusions**: The `HKC_Line2_wt` record, `hkc_line2_reference`, and all internal engineering notes referencing HKC production lines or unverified internal batches were strictly excluded from the redistributable fixture.
- **Standard of Prudence**: Wherever provenance or public disclosure status was uncertain, candidate records were omitted.

---

## 5. Extraction & Curation Rules

The curated demo fixture (`data/public_patent_glass_examples.csv`) was generated following deterministic rules:

1. **Point Examples Only**: Only exact numerical implementation/example compositions disclosed in specification tables (e.g., "Example 1", "Sample 12", "Glass A") were ingested. Broad claim boundaries (e.g., "60-70 mol%") were rejected.
2. **Complete Component Conservation**: All 24 oxide and modifier components reported in the patent tables are retained. No disclosed oxide is omitted or truncated.
3. **Physical Sum Integrity**: The total sum of reported oxide components satisfies $98.0\% \le \sum \text{Oxides} \le 102.0\%$, recomputed directly from the 24 component columns.
4. **Preservation of Source-Reported Properties**: Every included record is required to possess at least one source-reported physical property. Reported values are preserved directly without inventing or fabricating missing fields.
5. **Physical Bounds Sanity Checks**:
   - **Density**: $2.10 \le \rho \le 3.50\ \text{g/cm}^3$ (values $> 1000$ standardized from $\text{kg/m}^3$ to $\text{g/cm}^3$).
   - **Young's Modulus**: $50.0 \le E \le 150.0\ \text{GPa}$ (values reported in $\text{Mpsi}$ converted via $1\ \text{Mpsi} = 6.89476\ \text{GPa}$).
   - **Strain Point**: $500 \le T_{\text{strain}} \le 900^\circ\text{C}$.
   - **Glass Transition Temperature ($T_g$)**: $500 \le T_g \le 950^\circ\text{C}$.
   - **Coefficient of Thermal Expansion ($\text{CTE}$)**: $20.0 \le \alpha \le 120.0 \times 10^{-7}/\text{K}$ (normalized to canonical $10^{-7}/^\circ\text{C}$).
   - **Liquidus Temperature**: $800 \le T_{\text{liq}} \le 1500^\circ\text{C}$ (spurious viscosity values filtered).
6. **Assignee Diversity**: Includes eligible source-reported records from Nippon Electric Glass, AGC Inc., Schott AG, and AvanStrate Inc., balanced with disclosures from Corning Incorporated.
7. **Exact Provenance Traceability**: Each row carries its exact `source_record_id` linking to the source record in `glass_composition_database_unified.json`.

---

## 6. Schema & Field Dictionary

The fixture CSV file `data/public_patent_glass_examples.csv` contains 43 columns:

| Column | Data Type | Physical Unit | Description |
| :--- | :--- | :--- | :--- |
| `id` | `VARCHAR` | — | Unique record key, formatted as `PAT-<PatentNumber>-<Index>` |
| `sample_id` | `VARCHAR` | — | Disclosed sample identifier in the source patent table (e.g. `Ex 1`) |
| `source_record_id` | `VARCHAR` | — | Exact record identifier in `glass_composition_database_unified.json` (e.g. `gp_...`, `glass_...`) |
| `patent_number` | `VARCHAR` | — | Published patent publication identifier (e.g. `US7851394B2`) |
| `assignee` | `VARCHAR` | — | Standardized assignee organization (e.g. `Corning Incorporated`) |
| `title` | `VARCHAR` | — | Title of published patent specification |
| `glass_family` | `VARCHAR` | — | Glass family classification (`alkali-free boroaluminosilicate display glass`) |
| `provenance` | `VARCHAR` | — | Provenance tier: `patent_disclosure` |
| `basis` | `VARCHAR` | — | Concentration basis: `mol%` or `wt%` |
| `SiO2` | `DOUBLE` | As in `basis` | Silicon dioxide |
| `Al2O3` | `DOUBLE` | As in `basis` | Aluminium oxide |
| `B2O3` | `DOUBLE` | As in `basis` | Boron trioxide |
| `MgO` | `DOUBLE` | As in `basis` | Magnesium oxide |
| `CaO` | `DOUBLE` | As in `basis` | Calcium oxide |
| `SrO` | `DOUBLE` | As in `basis` | Strontium oxide |
| `BaO` | `DOUBLE` | As in `basis` | Barium oxide |
| `ZnO` | `DOUBLE` | As in `basis` | Zinc oxide |
| `ZrO2` | `DOUBLE` | As in `basis` | Zirconium dioxide |
| `SnO2` | `DOUBLE` | As in `basis` | Tin(IV) oxide (fining agent / modifier) |
| `TiO2` | `DOUBLE` | As in `basis` | Titanium dioxide |
| `P2O5` | `DOUBLE` | As in `basis` | Phosphorus pentoxide |
| `Fe2O3` | `DOUBLE` | As in `basis` | Iron(III) oxide |
| `Na2O` | `DOUBLE` | As in `basis` | Sodium oxide (alkali trace/modifier) |
| `K2O` | `DOUBLE` | As in `basis` | Potassium oxide |
| `Li2O` | `DOUBLE` | As in `basis` | Lithium oxide |
| `As2O3` | `DOUBLE` | As in `basis` | Arsenic trioxide (historical fining agent) |
| `Sb2O3` | `DOUBLE` | As in `basis` | Antimony trioxide (historical fining agent) |
| `La2O3` | `DOUBLE` | As in `basis` | Lanthanum oxide (added in v1.1.0 to conserve source composition) |
| `Cr2O3` | `DOUBLE` | As in `basis` | Chromium(III) oxide (added in v1.1.0 to conserve trace fining agent) |
| `Cl2` | `DOUBLE` | As in `basis` | Chlorine / chloride modifier (added in v1.1.0 to conserve halogen fining) |
| `CeO2` | `DOUBLE` | As in `basis` | Cerium(IV) oxide (added in v1.1.0 to conserve redox/solarization modifier) |
| `Y2O3` | `DOUBLE` | As in `basis` | Yttrium oxide (added in v1.1.0 to conserve high-modulus component) |
| `MnO` | `DOUBLE` | As in `basis` | Manganese(II) oxide (added in v1.1.0 to conserve redox modifier) |
| `composition_sum` | `DOUBLE` | % | Recomputed exact total percentage across all 24 included source components |
| `density_g_cm3` | `DOUBLE` | $\text{g/cm}^3$ | Source-reported annealed glass density at room temperature |
| `youngs_modulus_gpa` | `DOUBLE` | $\text{GPa}$ | Source-reported Young's elastic modulus |
| `strain_point_c` | `DOUBLE` | $^\circ\text{C}$ | Source-reported strain point |
| `tg_c` | `DOUBLE` | $^\circ\text{C}$ | Source-reported glass transition temperature |
| `cte_1e7_per_k` | `DOUBLE` | $10^{-7}/^\circ\text{C}$ | Source-reported thermal expansion coefficient ($50\text{--}350^\circ\text{C}$) |
| `liquidus_temp_c` | `DOUBLE` | $^\circ\text{C}$ | Source-reported liquidus devitrification onset temperature |
| `quality_flag` | `VARCHAR` | — | Quality assurance label: `source_reported_patent_example` |
| `source_url` | `VARCHAR` | — | Google Patents public reference link |
| `notes` | `VARCHAR` | — | Extraction notes and disclaimer against legal, lab, or FTO claims |

---

## 7. Coverage & Missing Values Analysis

### Row & Assignee Distribution (300 Total Rows Conserved, 0 Omitted)

| Assignee | Disclosed Patents Sampled | Rows | Percentage |
| :--- | :--- | :--- | :--- |
| **Corning Incorporated** | US7851394B2, US8598055B2, US8642491B2, US8753993B2, US9156725B2, US10364177B2, US10065880B2, US8187715B2, US7524784B2, US10297787B2, US5116787A | 172 | 57.3% |
| **Nippon Electric Glass Co., Ltd.** | US10351466B2, US6933253B2, US6881692B2, US9023744B2 | 79 | 26.3% |
| **AGC Inc.** | US8431503B2, US6537937B1 | 21 | 7.0% |
| **Schott AG** | US12017952B2, US7470642B2 | 17 | 5.7% |
| **AvanStrate Inc.** | US8575050B2 | 11 | 3.7% |
| **Total** | **19 Patents** | **300** | **100.0%** |

### Concentration Basis Breakdown

- **`mol%`**: 266 records (88.7%) — Dominant reporting convention in display glass patents.
- **`wt%`**: 34 records (11.3%) — Customary in selected historical and Japanese patent filings.

### Physical Property Completeness

Patent disclosures report only properties relevant to claimed inventions. Missing cells denote undisclosed attributes, never zero:

| Property Field | Non-Null Rows | Coverage |
| :--- | :--- | :--- |
| `density_g_cm3` | 201 | 67.0% |
| `cte_1e7_per_k` | 165 | 55.0% |
| `strain_point_c` | 97 | 32.3% |
| `youngs_modulus_gpa` | 48 | 16.0% |
| `liquidus_temp_c` | 16 | 5.3% |
| `tg_c` | 10 | 3.3% |

> [!NOTE]
> **Missing Values Convention**
> Empty cells in the CSV denote undisclosed/unmeasured properties in the primary patent table. They must **never** be interpreted as zero. When queried via DuckDB or Rust deserializers, these fields map cleanly to `NULL` / `Option<f64>::None`.

---

## 8. Data Caveats

1. **Non-Standardized Thermal Histories**: Liquidus and strain point values were determined under laboratory conditions that vary across companies and filing dates (spanning 1992 through 2024).
2. **Minor Components and Fining Agents**: Minor oxides ($\text{La}_2\text{O}_3, \text{Cr}_2\text{O}_3, \text{CeO}_2, \text{Y}_2\text{O}_3, \text{MnO}$) and halides ($\text{Cl}_2$) are preserved exactly as disclosed in source tables.
3. **Basis Conversion**: When converting between $\text{wt}\%$ and $\text{mol}\%$, users should apply standard molecular weights as implemented in [`src/domain/composition.rs`](../src/domain/composition.rs).

---

## 9. Verification & Validation Test Suite

An automated test suite is provided at [**`data/validate_fixture.ps1`**](../data/validate_fixture.ps1). It verifies:
- File existence and integrity of CSV (301 lines) and JSON manifest.
- Complete absence of proprietary HKC or internal production records.
- Exact schema adherence (all 43 columns present).
- Provenance field uniformity (`provenance = 'patent_disclosure'`).
- Valid `source_record_id` populated for all 300 rows.
- Explicit basis tagging (`basis IN ('mol%', 'wt%')`).
- **Audit conservation check**: Verifies $0/300$ rows exceed $0.1\%$ gap between included oxide sum and `composition_sum`, and $0/300$ rows exceed $0.001\%$. Max discrepancy is $\le 0.001\%$.
- Exact provenance matching against `glass_composition_database_unified.json` when that local source file is available; otherwise this check is skipped.
- Zero omitted source oxides (all 24 components match source records).
- Physical bounds compliance for all non-null properties.
- Quality labeling (`source_reported_patent_example`) and disclaimer assertions.

To execute the validation test:
```powershell
powershell -ExecutionPolicy Bypass -NoProfile -File "data\validate_fixture.ps1"
```
**Test Results**: `31 / 31 Tests Passed` (100% pass rate).

