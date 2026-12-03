use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const OXIDES: &[(&str, f64)] = &[
    ("SiO2", 60.0843),
    ("Al2O3", 101.9613),
    ("B2O3", 69.6202),
    ("MgO", 40.3044),
    ("CaO", 56.0774),
    ("SrO", 103.619),
    ("BaO", 153.326),
    ("ZnO", 81.38),
    ("Li2O", 29.8814),
    ("Na2O", 61.9789),
    ("K2O", 94.196),
    ("P2O5", 141.9445),
    ("TiO2", 79.866),
    ("ZrO2", 123.222),
    ("SnO2", 150.71),
    ("Fe2O3", 159.688),
    ("Sb2O3", 291.518),
    ("As2O3", 197.841),
    ("La2O3", 325.809),
    ("Y2O3", 225.81),
    ("Bi2O3", 465.959),
    ("CeO2", 172.115),
    ("GeO2", 104.63),
    ("Cr2O3", 151.99),
    ("MnO", 70.937),
    // Chlorine fining reported as Cl2 in patent tables (not an oxide, but part of the batch total).
    ("Cl2", 70.906),
];

/// Primary oxides shown in quick-adjust controls in the workbench UI.
pub const PRIMARY_OXIDES: &[&str] = &[
    "SiO2", "Al2O3", "B2O3", "MgO", "CaO", "SrO", "BaO", "ZnO", "Li2O", "Na2O", "K2O", "P2O5",
    "ZrO2", "TiO2", "SnO2",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Basis {
    Wt,
    Mol,
}

impl Basis {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Wt => "wt%",
            Self::Mol => "mol%",
        }
    }

    /// Alias of `as_str()`, used by the UI.
    pub fn label(&self) -> &'static str {
        self.as_str()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Component {
    pub oxide: String,
    pub amount: f64,
}

/// A glass in the unified database (`glasses` + `glass_components` + `property_values`).
///
/// The five property fields hold **reported or measured** values only (a patent table, a lab
/// measurement, a value a person typed in). They are `None` when nobody reported a value.
/// Model predictions are never stored here: they live in `property_values` with
/// `kind='predicted'` and are excluded from training.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Composition {
    pub id: String,
    pub name: String,
    pub source: String,
    /// Origin of the glass: `patent_example`, `internal_reference`, `benchmark`, `lab`,
    /// `user_updated`, `ai_agent`, `patent_embodiment` (ingested by the app), `sciglass`...
    pub source_kind: String,
    pub basis: Basis,
    pub components: Vec<Component>,
    pub density: Option<f64>,
    pub young_modulus: Option<f64>,
    /// Strain point (°C). Older JSON called this field `tg`; it never held a glass-transition
    /// temperature.
    #[serde(alias = "tg")]
    pub strain_point: Option<f64>,
    pub cte: Option<f64>,
    pub liquidus: Option<f64>,
    pub notes: String,
    /// Patent this glass was taken from (patent examples only).
    #[serde(default)]
    pub patent_id: Option<String>,
}

/// Converts full company/manufacturer names into standardized short code names
/// (e.g., Corning -> C, NEG -> N, AGC -> A, AvanStrate -> AS, Schott -> S, HKC -> H).
pub fn anonymize_manufacturer(raw: &str) -> String {
    let trimmed = raw.trim();
    let upper = trimmed.to_ascii_uppercase();
    if upper.contains("CORNING")
        || trimmed.contains("康寧")
        || trimmed.contains("康宁")
        || upper == "C"
    {
        "C".into()
    } else if upper.contains("NIPPON ELECTRIC")
        || upper == "NEG"
        || upper.starts_with("NEG ")
        || trimmed.contains("電氣硝子")
        || trimmed.contains("电气硝子")
        || upper == "N"
    {
        "N".into()
    } else if upper.contains("ASAHI")
        || upper == "AGC"
        || upper.starts_with("AGC ")
        || trimmed.contains("旭硝子")
        || upper == "A"
    {
        "A".into()
    } else if upper.contains("AVANSTRATE")
        || upper.contains("NH TECHNO")
        || trimmed.contains("安瀚視特")
        || upper == "AS"
    {
        "AS".into()
    } else if upper.contains("SCHOTT") || trimmed.contains("肖特") || upper == "S" {
        "S".into()
    } else if upper.contains("HKC") || trimmed.contains("惠科") || upper == "H" {
        "H".into()
    } else if upper.contains("CNBM")
        || upper.contains("TRIUMPH")
        || trimmed.contains("中建材")
        || trimmed.contains("凱盛")
    {
        "CN-B".into()
    } else if upper.contains("IRICO") || upper.contains("CAIHONG") || trimmed.contains("彩虹") {
        "CN-R".into()
    } else if upper.contains("BJUT")
        || trimmed.contains("北工大")
        || trimmed.contains("北京工業大學")
    {
        "CN-U".into()
    } else if upper.contains("CHINA") || upper.contains("DOMESTIC") {
        "CN".into()
    } else if upper.contains("LG ") || upper == "LG" {
        "L".into()
    } else if upper.contains("WHITE-SPACE") || upper.contains("WHITESPACE") || upper == "WS" {
        "WS".into()
    } else {
        anonymize_text(trimmed)
    }
}

/// True when `text` contains a company or brand name that [`anonymize_text`] would replace.
/// `anonymize_text` matches particular spellings, so the usual ones (as typed, UPPER, Capitalised)
/// are tried; used for ids that must never carry a company name.
pub fn contains_company_name(text: &str) -> bool {
    let mut cap = text.to_string();
    if let Some(f) = cap.get_mut(0..1) {
        f.make_ascii_uppercase();
    }
    [text.to_string(), text.to_ascii_uppercase(), cap]
        .iter()
        .any(|v| anonymize_text(v) != *v)
}

/// Replaces full company and brand names in arbitrary text (titles, family groups, notes)
/// with their anonymized code equivalents (Corning -> C, NEG -> N, AGC -> A, AvanStrate -> AS, etc.).
pub fn anonymize_text(text: &str) -> String {
    let replacements: &[(&str, &str)] = &[
        ("Corning Incorporated", "C"),
        ("Corning Inc.", "C"),
        ("Corning", "C"),
        ("CORNING", "C"),
        ("康寧", "C"),
        ("康宁", "C"),
        ("EAGLE XG", "EXG"),
        ("Eagle XG", "EXG"),
        ("Lotus NXT", "LNXT"),
        ("Gorilla Glass", "GG"),
        ("Nippon Electric Glass Co., Ltd.", "N"),
        ("Nippon Electric Glass", "N"),
        ("NEG", "N"),
        ("日本電氣硝子", "N"),
        ("日本电气硝子", "N"),
        ("Asahi Glass Co., Ltd.", "A"),
        ("Asahi Glass", "A"),
        ("AGC Inc.", "A"),
        ("AGC", "A"),
        ("旭硝子", "A"),
        ("AvanStrate Inc.", "AS"),
        ("AvanStrate", "AS"),
        ("NH Techno Glass", "AS"),
        ("安瀚視特", "AS"),
        ("Schott AG", "S"),
        ("Schott", "S"),
        ("SCHOTT", "S"),
        ("肖特", "S"),
        ("HKC", "H"),
        ("惠科", "H"),
        ("LG Chem", "L"),
        ("LG Display", "L"),
        ("CNBM", "CN-B"),
        ("IRICO", "CN-R"),
        ("Caihong", "CN-R"),
        ("BJUT", "CN-U"),
    ];
    let mut out = text.to_string();
    for &(from, to) in replacements {
        if out.contains(from) {
            out = out.replace(from, to);
        }
    }
    out
}

pub fn molecular_weight(oxide: &str) -> Option<f64> {
    let trimmed = oxide.trim();
    OXIDES
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case(trimmed))
        .map(|(_, mw)| *mw)
}

pub fn canonical_oxide_name(oxide: &str) -> String {
    let trimmed = oxide.trim();
    OXIDES
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case(trimmed))
        .map(|(name, _)| (*name).to_string())
        .unwrap_or_else(|| trimmed.to_string())
}

pub fn normalize(parts: &[Component]) -> Result<Vec<Component>> {
    let mut merged = BTreeMap::<String, f64>::new();
    for item in parts {
        if item.amount < 0.0 || !item.amount.is_finite() {
            bail!("Invalid amount for {}", item.oxide);
        }
        if item.amount == 0.0 {
            continue;
        }
        let canon = canonical_oxide_name(&item.oxide);
        if molecular_weight(&canon).is_none() {
            bail!("Unsupported oxide: {}", item.oxide);
        }
        *merged.entry(canon).or_insert(0.0) += item.amount;
    }
    let sum: f64 = merged.values().sum();
    if sum <= 0.0 {
        bail!("Composition sum must be > 0");
    }
    let mut out: Vec<Component> = merged
        .into_iter()
        .map(|(oxide, amount)| Component {
            oxide,
            amount: amount * 100.0 / sum,
        })
        .collect();
    out.sort_by_key(|c| {
        OXIDES
            .iter()
            .position(|(name, _)| *name == c.oxide)
            .unwrap_or(999)
    });
    Ok(out)
}

/// Normalizes a composition and rounds each oxide to an integer percentage summing to 100%.
pub fn round_components_to_integers(parts: &[Component]) -> Result<Vec<Component>> {
    let norm = normalize(parts)?;
    let mut rounded: Vec<Component> = norm
        .into_iter()
        .map(|c| Component {
            oxide: c.oxide,
            amount: c.amount.round(),
        })
        .filter(|c| c.amount >= 1.0)
        .collect();
    if rounded.is_empty() {
        bail!("Empty composition after integer rounding");
    }
    let sum: f64 = rounded.iter().map(|c| c.amount).sum();
    let diff = 100.0 - sum;
    if diff.abs() > 1e-4 {
        if let Some(first) = rounded.iter_mut().find(|c| c.oxide == "SiO2") {
            first.amount = (first.amount + diff).max(1.0);
        } else if let Some(first) = rounded.first_mut() {
            first.amount = (first.amount + diff).max(1.0);
        }
    }
    Ok(rounded)
}

pub fn convert(parts: &[Component], from: Basis, to: Basis) -> Result<Vec<Component>> {
    let normalized = normalize(parts)?;
    if from == to {
        return Ok(normalized);
    }
    let transformed: Vec<Component> = normalized
        .iter()
        .map(|item| {
            let mw = molecular_weight(&item.oxide).unwrap_or(60.0);
            let raw = match (from, to) {
                (Basis::Wt, Basis::Mol) => item.amount / mw,
                (Basis::Mol, Basis::Wt) => item.amount * mw,
                _ => item.amount,
            };
            Component {
                oxide: item.oxide.clone(),
                amount: raw,
            }
        })
        .collect();
    normalize(&transformed)
}

pub fn parse_components_raw(spec: &str) -> Result<Vec<Component>> {
    let mut parts = Vec::new();
    for token in spec.split([',', ';', '\n']) {
        let trimmed = token.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (mut oxide, mut val) = trimmed
            .split_once(':')
            .or_else(|| trimmed.split_once('='))
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "請使用 氧化物:數值 格式 (例如 SiO2:69, Al2O3:10)，收到: {trimmed}"
                )
            })?;
        if molecular_weight(oxide.trim()).is_none() && (val.contains(':') || val.contains('=')) {
            if let Some((ox2, val2)) = val.split_once(':').or_else(|| val.split_once('=')) {
                oxide = ox2;
                val = val2;
            }
        }
        let canon = canonical_oxide_name(oxide);
        if molecular_weight(&canon).is_none() {
            bail!("不支援的氧化物名稱: {}", oxide.trim());
        }
        let clean_val = val.trim().trim_end_matches('%').trim();
        let amount: f64 = clean_val.parse()?;
        if amount < 0.0 || !amount.is_finite() {
            bail!("氧化物數值必須為非負數: {}", oxide.trim());
        }
        parts.push(Component {
            oxide: canon,
            amount,
        });
    }
    if parts.is_empty() {
        bail!("配方不可為空");
    }
    Ok(parts)
}

pub fn parse_components(spec: &str) -> Result<Vec<Component>> {
    normalize(&parse_components_raw(spec)?)
}

/// Formats components cleanly: integer values print without decimals (e.g. `SiO2:69, Al2O3:10`),
/// while fractional values print up to 1 or 2 decimal places.
pub fn format_components(parts: &[Component]) -> String {
    parts
        .iter()
        .filter(|c| c.amount > 0.0001)
        .map(|c| {
            let r0 = c.amount.round();
            if (c.amount - r0).abs() < 0.005 {
                format!("{}:{:.0}", c.oxide, r0)
            } else if (c.amount * 10.0 - (c.amount * 10.0).round()).abs() < 0.01 {
                format!("{}:{:.1}", c.oxide, c.amount)
            } else {
                format!("{}:{:.2}", c.oxide, c.amount)
            }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// Adjusts a single oxide by `delta` while compensating with `SiO2` (or re-normalizing to 100%).
pub fn adjust_oxide(parts: &[Component], oxide: &str, delta: f64) -> Result<Vec<Component>> {
    let mut norm = normalize(parts)?;
    let canon = canonical_oxide_name(oxide);
    if molecular_weight(&canon).is_none() {
        bail!("Unsupported oxide: {oxide}");
    }
    let mut found = false;
    for item in &mut norm {
        if item.oxide == canon {
            item.amount = (item.amount + delta).clamp(0.0, 95.0);
            found = true;
            break;
        }
    }
    if !found && delta > 0.0 {
        norm.push(Component {
            oxide: canon.clone(),
            amount: delta.clamp(0.0, 95.0),
        });
    }
    if canon != "SiO2" {
        let non_sio2_sum: f64 = norm
            .iter()
            .filter(|c| c.oxide != "SiO2")
            .map(|c| c.amount)
            .sum();
        if let Some(sio2) = norm.iter_mut().find(|c| c.oxide == "SiO2") {
            sio2.amount = (100.0 - non_sio2_sum).max(40.0);
        }
    }
    normalize(&norm)
}

/// Built-in reference formulas. Names are neutral (`<family>-REF-<n>`): no company, brand, product
/// or production-line wording appears in a code, label or note.
#[derive(Debug, Clone)]
pub struct CommercialPreset {
    pub code: &'static str,
    pub label: &'static str,
    /// Always empty now: reference formulas are not attributed to a company. Kept so older
    /// callers that read the field keep compiling.
    pub manufacturer: &'static str,
    pub application: &'static str,
    pub basis: Basis,
    pub spec: &'static str,
}

/// Old preset ids -> new neutral ids. `DatabaseService` renames existing rows once at startup so a
/// database created by an earlier version carries no company-flavoured names either.
pub const LEGACY_PRESET_RENAMES: &[(&str, &str)] = &[
    ("C-EXG", "AF-REF-1"),
    ("N-OA11", "AF-REF-2"),
    ("A-AN100", "AF-REF-3"),
    ("AS-NA32", "LA-REF-1"),
    ("H-L2", "AF-REF-4"),
    ("WS-WinB", "LP-REF-1"),
    ("N-2026", "LP-REF-2"),
    ("LAS-GG", "CG-REF-1"),
    ("ALK-AS", "CG-REF-2"),
    ("SLS-STD", "SL-REF-1"),
];

impl CommercialPreset {
    /// Parses the preset's spec string into normalized components (in the preset's own basis).
    pub fn to_components(&self) -> Vec<Component> {
        parse_components(self.spec).expect("built-in preset spec must parse")
    }
}

/// Integer-approximate reference formulas (all integers in mol%, summing to 100%).
pub const COMMERCIAL_PRESETS: &[CommercialPreset] = &[
    CommercialPreset {
        code: "AF-REF-1",
        label: "無鹼 TFT 基板參考配方 1 (整數近似)",
        manufacturer: "",
        application: "TFT a-Si / AMLCD 顯示基板",
        basis: Basis::Mol,
        spec: "SiO2:69, Al2O3:10, B2O3:10, MgO:2, CaO:8, SrO:1",
    },
    CommercialPreset {
        code: "AF-REF-2",
        label: "無鹼溢流下拉基板參考配方 2 (整數近似)",
        manufacturer: "",
        application: "TFT-LCD / OLED 溢流下拉顯示基板",
        basis: Basis::Mol,
        spec: "SiO2:67, Al2O3:10, B2O3:9, MgO:1, CaO:9, SrO:4",
    },
    CommercialPreset {
        code: "AF-REF-3",
        label: "無鹼浮法高應變點參考配方 3 (整數近似)",
        manufacturer: "",
        application: "TFT-LCD / OLED 浮法高應變點基板",
        basis: Basis::Mol,
        spec: "SiO2:69, Al2O3:11, B2O3:10, MgO:2, CaO:6, SrO:2",
    },
    CommercialPreset {
        code: "LA-REF-1",
        label: "低鹼澄清基板參考配方 1 (整數近似)",
        manufacturer: "",
        application: "TFT-LCD 低鹼輔助澄清基板",
        basis: Basis::Mol,
        spec: "SiO2:65, Al2O3:12, B2O3:8, MgO:6, CaO:8, SrO:1",
    },
    CommercialPreset {
        code: "AF-REF-4",
        label: "無鹼溢流下拉量產參考配方 4 (整數近似)",
        manufacturer: "",
        application: "TFT a-Si LCD 溢流下拉量產基準",
        basis: Basis::Mol,
        spec: "SiO2:67, Al2O3:11, B2O3:11, MgO:2, CaO:8, SrO:1",
    },
    CommercialPreset {
        code: "LP-REF-1",
        label: "高應變點 FTO 白區設計配方 1 (整數近似)",
        manufacturer: "",
        application: "LTPS / AMOLED 高應變點設計區 (FTO 掃描無字面重疊，仍須專利人員確認)",
        basis: Basis::Mol,
        spec: "SiO2:67, Al2O3:16, B2O3:5, MgO:6, CaO:4, BaO:2",
    },
    CommercialPreset {
        code: "LP-REF-2",
        label: "高模數 LTPS/OLED 參考配方 2 (整數近似)",
        manufacturer: "",
        application: "LTPS / OLED 高楊氏模數新世代面板",
        basis: Basis::Mol,
        spec: "SiO2:68, Al2O3:15, B2O3:2, MgO:8, CaO:6, SrO:1",
    },
    CommercialPreset {
        code: "CG-REF-1",
        label: "鋰鋁矽化學強化蓋板參考配方 1 (整數近似)",
        manufacturer: "",
        application: "Li-Aluminosilicate Cover Glass",
        basis: Basis::Mol,
        spec: "SiO2:65, Al2O3:14, B2O3:2, Li2O:10, Na2O:5, MgO:3, ZrO2:1",
    },
    CommercialPreset {
        code: "CG-REF-2",
        label: "鹼鋁矽強化蓋板參考配方 2 (整數近似)",
        manufacturer: "",
        application: "Alkali-Aluminosilicate Glass",
        basis: Basis::Mol,
        spec: "SiO2:66, Al2O3:11, Na2O:14, K2O:2, MgO:6, CaO:1",
    },
    CommercialPreset {
        code: "SL-REF-1",
        label: "鈉鈣矽商用參考配方 1 (整數近似)",
        manufacturer: "",
        application: "Soda-Lime Silicate Float Glass",
        basis: Basis::Mol,
        spec: "SiO2:72, Al2O3:1, Na2O:13, CaO:9, MgO:5",
    },
];
/// Classifies any oxide glass composition (in mol%) into its chemical glass family.
pub fn classify_glass_family(mol_parts: &[Component]) -> &'static str {
    let get = |ox: &str| -> f64 {
        mol_parts
            .iter()
            .filter(|c| c.oxide.eq_ignore_ascii_case(ox))
            .map(|c| c.amount)
            .sum()
    };
    let sio2 = get("SiO2");
    let al2o3 = get("Al2O3");
    let b2o3 = get("B2O3");
    let li2o = get("Li2O");
    let na2o = get("Na2O");
    let k2o = get("K2O");
    let p2o5 = get("P2O5");
    let r2o = li2o + na2o + k2o;
    let ro = get("MgO") + get("CaO") + get("SrO") + get("BaO") + get("ZnO");

    if p2o5 >= 15.0 {
        "Phosphate Glass (磷酸鹽玻璃)"
    } else if li2o >= 2.0 && al2o3 >= 7.0 {
        "Li-Aluminosilicate (LAS 鋰鋁矽玻璃)"
    } else if r2o >= 6.0 && al2o3 >= 6.0 {
        "Alkali-Aluminosilicate (高鹼鋁矽玻璃)"
    } else if r2o >= 8.0 && al2o3 < 6.0 && ro >= 5.0 {
        "Soda-Lime Silicate (鈉鈣矽玻璃)"
    } else if b2o3 >= 7.0 && al2o3 < 9.0 {
        "Borosilicate (硼矽酸鹽玻璃)"
    } else if r2o <= 1.0 && al2o3 >= 8.0 && sio2 >= 50.0 {
        if b2o3 <= 2.0 && ro >= 12.0 {
            "High-Modulus Alkaline-Earth Aluminosilicate (高模數無鹼鋁矽)"
        } else {
            "Alkali-Free Aluminoborosilicate (無鹼鋁硼矽玻璃)"
        }
    } else {
        "General Oxide Silicate (通用氧化物玻璃)"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_wt_mol_and_integer_presets() {
        for p in COMMERCIAL_PRESETS {
            let c = p.to_components();
            let s = format_components(&c);
            assert!(!s.contains('.'), "Preset {} should format as integers: {}", p.code, s);
        }
        let wt = parse_components("SiO2:60,Al2O3:16,B2O3:10,CaO:8,MgO:6").unwrap();
        let mol = convert(&wt, Basis::Wt, Basis::Mol).unwrap();
        let back = convert(&mol, Basis::Mol, Basis::Wt).unwrap();
        for (a, b) in wt.iter().zip(back.iter()) {
            assert_eq!(a.oxide, b.oxide);
            assert!((a.amount - b.amount).abs() < 1e-6);
        }
    }
}
