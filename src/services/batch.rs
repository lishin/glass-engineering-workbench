use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use crate::domain::composition::{Basis, Component, convert, normalize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchLine {
    pub oxide: String,
    pub raw_material: String,
    pub formula_code: String,
    pub mass: f64,
    pub oxide_mass: f64,
    pub loi: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BSource {
    H3BO3,
    B2O3,
    Na2B4O7,
}
impl Default for BSource { fn default() -> Self { Self::H3BO3 } }
impl BSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::H3BO3 => "H3BO3",
            Self::B2O3 => "B2O3",
            Self::Na2B4O7 => "Na2B4O7",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AlSource {
    Al2O3,
    AlOH3,
    AlPO4,
    Kaolin,
}
impl Default for AlSource { fn default() -> Self { Self::Al2O3 } }
impl AlSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Al2O3 => "Al2O3",
            Self::AlOH3 => "Al(OH)3",
            Self::AlPO4 => "AlPO4",
            Self::Kaolin => "Kaolin",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MgSource {
    MgCO3,
    MgO,
    MgOH2,
    MgNO32,
    Dolomite,
}
impl Default for MgSource { fn default() -> Self { Self::MgCO3 } }
impl MgSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::MgCO3 => "MgCO3",
            Self::MgO => "MgO",
            Self::MgOH2 => "Mg(OH)2",
            Self::MgNO32 => "Mg(NO3)2",
            Self::Dolomite => "CaMg(CO3)2",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CaSource {
    CaCO3,
    CaO,
    CaOH2,
    CaNO32,
    Dolomite,
}
impl Default for CaSource { fn default() -> Self { Self::CaCO3 } }
impl CaSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::CaCO3 => "CaCO3",
            Self::CaO => "CaO",
            Self::CaOH2 => "Ca(OH)2",
            Self::CaNO32 => "Ca(NO3)2",
            Self::Dolomite => "CaMg(CO3)2",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SrSource {
    SrCO3,
    SrNO32,
    SrO,
}
impl Default for SrSource { fn default() -> Self { Self::SrCO3 } }
impl SrSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SrCO3 => "SrCO3",
            Self::SrNO32 => "Sr(NO3)2",
            Self::SrO => "SrO",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BaSource {
    BaCO3,
    BaNO32,
    BaSO4,
    BaO,
}
impl Default for BaSource { fn default() -> Self { Self::BaCO3 } }
impl BaSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::BaCO3 => "BaCO3",
            Self::BaNO32 => "Ba(NO3)2",
            Self::BaSO4 => "BaSO4",
            Self::BaO => "BaO",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NaSource {
    Na2CO3,
    NaNO3,
    Na2SO4,
}
impl Default for NaSource { fn default() -> Self { Self::Na2CO3 } }
impl NaSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Na2CO3 => "Na2CO3",
            Self::NaNO3 => "NaNO3",
            Self::Na2SO4 => "Na2SO4",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KSource {
    K2CO3,
    KNO3,
}
impl Default for KSource { fn default() -> Self { Self::K2CO3 } }
impl KSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::K2CO3 => "K2CO3",
            Self::KNO3 => "KNO3",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LiSource {
    Li2CO3,
    LiNO3,
    Spodumene,
}
impl Default for LiSource { fn default() -> Self { Self::Li2CO3 } }
impl LiSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Li2CO3 => "Li2CO3",
            Self::LiNO3 => "LiNO3",
            Self::Spodumene => "LiAlSi2O6",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PSource {
    NH4H2PO4,
    AlPO33,
    P2O5,
}
impl Default for PSource { fn default() -> Self { Self::NH4H2PO4 } }
impl PSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NH4H2PO4 => "NH4H2PO4",
            Self::AlPO33 => "Al(PO3)3",
            Self::P2O5 => "P2O5",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FiningSource {
    SnO2,
    CeO2,
    Sb2O3,
}
impl Default for FiningSource { fn default() -> Self { Self::SnO2 } }
impl FiningSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SnO2 => "SnO2",
            Self::CeO2 => "CeO2",
            Self::Sb2O3 => "Sb2O3",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct BatchConfig {
    /// Target finished glass mass in kg (e.g. 0.5 for 500g lab crucible, 1.0 for 1kg, 100.0 for pilot batch).
    pub glass_mass_kg: f64,
    /// Fraction of B2O3 retained in melt after volatilization (e.g. 1.00 ideal, 0.95 standard, 0.92 high-temp).
    pub b2o3_retention: f64,
    /// Legacy compatibility flag: true selects Al(OH)3 when al_source is default.
    #[serde(default)]
    pub use_hydrated_alumina: bool,
    #[serde(default)]
    pub b_source: BSource,
    #[serde(default)]
    pub al_source: AlSource,
    #[serde(default)]
    pub mg_source: MgSource,
    #[serde(default)]
    pub ca_source: CaSource,
    #[serde(default)]
    pub sr_source: SrSource,
    #[serde(default)]
    pub ba_source: BaSource,
    #[serde(default)]
    pub na_source: NaSource,
    #[serde(default)]
    pub k_source: KSource,
    #[serde(default)]
    pub li_source: LiSource,
    #[serde(default)]
    pub p_source: PSource,
    #[serde(default)]
    pub fining_source: FiningSource,
}

impl Default for BatchConfig {
    fn default() -> Self {
        Self {
            glass_mass_kg: 1.0,
            b2o3_retention: 0.95,
            use_hydrated_alumina: false,
            b_source: BSource::H3BO3,
            al_source: AlSource::Al2O3,
            mg_source: MgSource::MgCO3,
            ca_source: CaSource::CaCO3,
            sr_source: SrSource::SrCO3,
            ba_source: BaSource::BaCO3,
            na_source: NaSource::Na2CO3,
            k_source: KSource::K2CO3,
            li_source: LiSource::Li2CO3,
            p_source: PSource::NH4H2PO4,
            fining_source: FiningSource::SnO2,
        }
    }
}

impl BatchConfig {
    /// Applies flexible user/AI raw material overrides (accepts chemical formulas, Chinese names, or English names).
    pub fn apply_source_override(&mut self, key_or_oxide: &str, raw_val: &str) {
        let k = key_or_oxide.trim().to_ascii_lowercase();
        let v = raw_val.trim();
        let vl = v.to_ascii_lowercase();

        if k.contains("b2o3") || k == "b" || k == "b_source" || k.contains("boron") || k.contains("硼") {
            if vl.contains("b2o3") || v.contains("氧化硼") || v.contains("無水硼") {
                self.b_source = BSource::B2O3;
            } else if vl.contains("b4o7") || vl.contains("borax") || v.contains("硼砂") {
                self.b_source = BSource::Na2B4O7;
            } else {
                self.b_source = BSource::H3BO3;
            }
        } else if k.contains("al2o3") || k == "al" || k == "al_source" || k.contains("alumina") || k.contains("鋁") {
            if vl.contains("oh") || vl.contains("hydr") || v.contains("氫氧化鋁") || vl.contains("h氧化鋁") {
                self.al_source = AlSource::AlOH3;
                self.use_hydrated_alumina = true;
            } else if vl.contains("po4") || vl.contains("po3") || v.contains("磷酸鋁") {
                self.al_source = AlSource::AlPO4;
                self.use_hydrated_alumina = false;
            } else if vl.contains("kaolin") || v.contains("高嶺土") || v.contains("高岭土") {
                self.al_source = AlSource::Kaolin;
                self.use_hydrated_alumina = false;
            } else {
                self.al_source = AlSource::Al2O3;
                self.use_hydrated_alumina = false;
            }
        } else if k.contains("mgo") || k == "mg" || k == "mg_source" || k.contains("鎂") {
            if vl.contains("dolomite") || vl.contains("camg") || v.contains("白雲石") || v.contains("白云石") {
                self.mg_source = MgSource::Dolomite;
            } else if vl == "mgo" || v.contains("氧化鎂") || vl.contains("calcined") {
                self.mg_source = MgSource::MgO;
            } else if vl.contains("oh") || v.contains("氫氧化鎂") {
                self.mg_source = MgSource::MgOH2;
            } else if vl.contains("no3") || v.contains("硝酸鎂") {
                self.mg_source = MgSource::MgNO32;
            } else {
                self.mg_source = MgSource::MgCO3;
            }
        } else if k.contains("cao") || k == "ca" || k == "ca_source" || k.contains("鈣") {
            if vl.contains("dolomite") || vl.contains("camg") || v.contains("白雲石") || v.contains("白云石") {
                self.ca_source = CaSource::Dolomite;
            } else if vl == "cao" || v.contains("生石灰") || v.contains("氧化鈣") {
                self.ca_source = CaSource::CaO;
            } else if vl.contains("oh") || v.contains("消石灰") || v.contains("氫氧化鈣") {
                self.ca_source = CaSource::CaOH2;
            } else if vl.contains("no3") || v.contains("硝酸鈣") {
                self.ca_source = CaSource::CaNO32;
            } else {
                self.ca_source = CaSource::CaCO3;
            }
        } else if k.contains("sro") || k == "sr" || k == "sr_source" || k.contains("鍶") {
            if vl.contains("no3") || v.contains("硝酸鍶") {
                self.sr_source = SrSource::SrNO32;
            } else if vl == "sro" || v.contains("氧化鍶") {
                self.sr_source = SrSource::SrO;
            } else {
                self.sr_source = SrSource::SrCO3;
            }
        } else if k.contains("bao") || k == "ba" || k == "ba_source" || k.contains("鋇") {
            if vl.contains("no3") || v.contains("硝酸鋇") {
                self.ba_source = BaSource::BaNO32;
            } else if vl.contains("so4") || v.contains("硫酸鋇") || v.contains("重晶石") {
                self.ba_source = BaSource::BaSO4;
            } else if vl == "bao" || v.contains("氧化鋇") {
                self.ba_source = BaSource::BaO;
            } else {
                self.ba_source = BaSource::BaCO3;
            }
        } else if k.contains("na2o") || k == "na" || k == "na_source" || k.contains("鈉") {
            if vl.contains("no3") || v.contains("硝酸鈉") {
                self.na_source = NaSource::NaNO3;
            } else if vl.contains("so4") || v.contains("芒硝") || v.contains("硫酸鈉") {
                self.na_source = NaSource::Na2SO4;
            } else {
                self.na_source = NaSource::Na2CO3;
            }
        } else if k.contains("k2o") || k == "k" || k == "k_source" || k.contains("鉀") {
            if vl.contains("no3") || v.contains("硝酸鉀") {
                self.k_source = KSource::KNO3;
            } else {
                self.k_source = KSource::K2CO3;
            }
        } else if k.contains("li2o") || k == "li" || k == "li_source" || k.contains("鋰") {
            if vl.contains("spod") || vl.contains("lial") || v.contains("鋰輝石") || v.contains("锂辉石") {
                self.li_source = LiSource::Spodumene;
            } else if vl.contains("no3") || v.contains("硝酸鋰") {
                self.li_source = LiSource::LiNO3;
            } else {
                self.li_source = LiSource::Li2CO3;
            }
        } else if k.contains("p2o5") || k == "p" || k == "p_source" || k.contains("磷") {
            if vl == "p2o5" || v.contains("五氧化二磷") {
                self.p_source = PSource::P2O5;
            } else if vl.contains("al") || v.contains("偏磷酸鋁") {
                self.p_source = PSource::AlPO33;
            } else {
                self.p_source = PSource::NH4H2PO4;
            }
        } else if k.contains("sno2") || k.contains("fining") || k.contains("澄清") {
            if vl.contains("ceo2") || v.contains("鈰") {
                self.fining_source = FiningSource::CeO2;
            } else if vl.contains("sb2o3") || v.contains("銻") {
                self.fining_source = FiningSource::Sb2O3;
            } else {
                self.fining_source = FiningSource::SnO2;
            }
        }
    }

    pub fn apply_map(&mut self, map: &HashMap<String, String>) {
        for (k, v) in map {
            self.apply_source_override(k, v);
        }
    }
}

/// Checks whether a specific raw material code (especially multi-oxide compound materials like
/// `Na2B4O7`, `AlPO4`, `CaMg(CO3)2`, `Kaolin`, `LiAlSi2O6`, `Al(PO3)3`) can be used for a given glass composition.
/// Returns `(is_allowed, reason_if_disallowed)`.
pub fn check_raw_material_eligibility(parts: &[Component], code: &str) -> (bool, String) {
    let has = |ox: &str| -> bool {
        parts
            .iter()
            .any(|c| c.oxide.eq_ignore_ascii_case(ox) && c.amount > 1e-4)
    };
    match code {
        "Na2B4O7" => {
            if !has("B2O3") {
                (false, "⛔ 配方不含 B2O3，無需使用硼源".into())
            } else if !has("Na2O") {
                (
                    false,
                    "⛔ 配方未設計 Na2O (0%)，無法使用「無水硼砂 Na2B4O7」（會帶入非預期 Na2O）".into(),
                )
            } else {
                (true, "✓ 複合原料：同時提供 B2O3 + Na2O（自動聯立扣除純鹼用量）".into())
            }
        }
        "AlPO4" => {
            if !has("Al2O3") {
                (false, "⛔ 配方不含 Al2O3".into())
            } else if !has("P2O5") {
                (
                    false,
                    "⛔ 配方未設計 P2O5 (0%)，無法使用「磷酸鋁 AlPO4」（會帶入非預期 P2O5）".into(),
                )
            } else {
                (true, "✓ 複合原料：同時提供 Al2O3 + P2O5（自動聯立扣除磷源）".into())
            }
        }
        "Al(PO3)3" => {
            if !has("P2O5") {
                (false, "⛔ 配方不含 P2O5，無需使用磷源".into())
            } else if !has("Al2O3") {
                (
                    false,
                    "⛔ 配方未設計 Al2O3 (0%)，無法使用「偏磷酸鋁 Al(PO3)3」".into(),
                )
            } else {
                (true, "✓ 複合原料：同時提供 P2O5 + Al2O3（自動聯立扣除鋁源）".into())
            }
        }
        "Kaolin" => {
            if !has("Al2O3") || !has("SiO2") {
                (
                    false,
                    "⛔ 配方需同時含 Al2O3 與 SiO2 方可使用「高嶺土 Kaolin (Al2O3·2SiO2·2H2O)」".into(),
                )
            } else {
                (true, "✓ 複合原料：同時提供 Al2O3 + 2SiO2（自動聯立扣除石英砂用量）".into())
            }
        }
        "CaMg(CO3)2" => {
            if !has("MgO") || !has("CaO") {
                (
                    false,
                    "⛔ 配方需同時含 MgO 與 CaO 方可使用複合原料「白雲石 CaMg(CO3)2」".into(),
                )
            } else {
                (true, "✓ 複合原料：1:1 莫耳比同時提供 CaO + MgO（自動聯立扣除剩餘鎂/鈣源）".into())
            }
        }
        "LiAlSi2O6" => {
            if !has("Li2O") || !has("Al2O3") || !has("SiO2") {
                (
                    false,
                    "⛔ 配方需同時含 Li2O、Al2O3 與 SiO2 方可使用「鋰輝石 LiAlSi2O6」".into(),
                )
            } else {
                (true, "✓ 複合原料：同時提供 Li2O + Al2O3 + 4SiO2（LAS 鋰鋁矽玻璃專用）".into())
            }
        }
        _ => (true, String::new()),
    }
}

/// Validates all selected sources in `BatchConfig` against `parts` and returns any incompatibility warnings.
pub fn validate_batch_sources(parts: &[Component], cfg: &BatchConfig) -> Vec<String> {
    let mut warnings = Vec::new();
    for code in [
        cfg.b_source.as_str(),
        cfg.al_source.as_str(),
        cfg.mg_source.as_str(),
        cfg.ca_source.as_str(),
        cfg.li_source.as_str(),
        cfg.p_source.as_str(),
    ] {
        let (ok, msg) = check_raw_material_eligibility(parts, code);
        if !ok && !msg.is_empty() && !warnings.contains(&msg) {
            warnings.push(msg);
        }
    }
    warnings
}

pub fn calculate_batch(target: &[Component], glass_mass: f64) -> Result<Vec<BatchLine>> {
    calculate_batch_configured(
        target,
        &BatchConfig {
            glass_mass_kg: glass_mass,
            b2o3_retention: 1.0,
            ..BatchConfig::default()
        },
    )
}

/// Calculates raw material batch weights with full simultaneous multi-oxide solver:
/// 1. Validates multi-oxide raw materials (`Na2B4O7`, `CaMg(CO3)2`, `Kaolin`, `AlPO4`, `Al(PO3)3`, `LiAlSi2O6`).
///    If a partner oxide is missing in the formula (e.g., `Na2O == 0` when `Na2B4O7` is requested),
///    it automatically blocks the incompatible compound material and falls back to the pure single-oxide source!
/// 2. Solves coupled multi-oxide deductions first, then supplies remaining oxide balances with single-oxide raw materials.
pub fn calculate_batch_configured(
    target: &[Component],
    cfg: &BatchConfig,
) -> Result<Vec<BatchLine>> {
    let norm = normalize(target)?;
    let retention = cfg.b2o3_retention.clamp(0.50, 1.00);

    // Build mutable remaining oxide mass map (in kg) for target finished glass
    let mut rem_kg = HashMap::<String, f64>::new();
    let mut ordered_oxides = Vec::<String>::new();
    for c in &norm {
        if c.amount > 1e-6 {
            let m = cfg.glass_mass_kg * c.amount / 100.0;
            *rem_kg.entry(c.oxide.clone()).or_insert(0.0) += m;
            if !ordered_oxides.contains(&c.oxide) {
                ordered_oxides.push(c.oxide.clone());
            }
        }
    }

    let mut lines = Vec::<BatchLine>::new();

    // Molecular weights
    const MW_SIO2: f64 = 60.0843;
    const MW_AL2O3: f64 = 101.9613;
    const MW_B2O3: f64 = 69.6202;
    const MW_MGO: f64 = 40.3044;
    const MW_CAO: f64 = 56.0774;
    const MW_NA2O: f64 = 61.9789;
    const MW_LI2O: f64 = 29.8814;
    const MW_P2O5: f64 = 141.9445;

    // -------------------------------------------------------------------------
    // Phase 1: Multi-Oxide Simultaneous Deductions (only when all coupled oxides > 0)
    // -------------------------------------------------------------------------

    // 1A. 無水硼砂 Anhydrous Borax (Na2B4O7 = Na2O + 2 B2O3, MW = 201.2193)
    if cfg.b_source == BSource::Na2B4O7 {
        let b_need = *rem_kg.get("B2O3").unwrap_or(&0.0);
        let na_need = *rem_kg.get("Na2O").unwrap_or(&0.0);
        if b_need > 1e-6 && na_need > 1e-6 {
            // 1 mol Na2B4O7 provides (2 * MW_B2O3 * retention) of retained B2O3 and MW_NA2O of Na2O
            let b_per_mol = 2.0 * MW_B2O3 * retention;
            let na_per_mol = MW_NA2O;
            let mol_borax = (b_need / b_per_mol).min(na_need / na_per_mol);
            if mol_borax > 1e-7 {
                let raw_mass = mol_borax * 201.2193;
                let b_supplied = mol_borax * b_per_mol;
                let na_supplied = mol_borax * na_per_mol;
                let ox_mass = b_supplied + na_supplied;
                *rem_kg.get_mut("B2O3").unwrap() = (b_need - b_supplied).max(0.0);
                *rem_kg.get_mut("Na2O").unwrap() = (na_need - na_supplied).max(0.0);
                lines.push(BatchLine {
                    oxide: "B2O3+Na2O".into(),
                    raw_material: "無水硼砂 Anhydrous Borax (Na2B4O7 · 聯立扣除 B2O3+Na2O)".into(),
                    formula_code: "Na2B4O7".into(),
                    mass: raw_mass,
                    oxide_mass: ox_mass,
                    loi: (raw_mass - ox_mass).max(0.0),
                });
            }
        }
    }

    // 1B. 鋰輝石 Spodumene (Li2O·Al2O3·4SiO2, MW = 372.1798)
    if cfg.li_source == LiSource::Spodumene {
        let li_need = *rem_kg.get("Li2O").unwrap_or(&0.0);
        let al_need = *rem_kg.get("Al2O3").unwrap_or(&0.0);
        let si_need = *rem_kg.get("SiO2").unwrap_or(&0.0);
        if li_need > 1e-6 && al_need > 1e-6 && si_need > 1e-6 {
            let mol_spod = (li_need / MW_LI2O)
                .min(al_need / MW_AL2O3)
                .min(si_need / (4.0 * MW_SIO2));
            if mol_spod > 1e-7 {
                let raw_mass = mol_spod * 372.1798;
                let li_sup = mol_spod * MW_LI2O;
                let al_sup = mol_spod * MW_AL2O3;
                let si_sup = mol_spod * 4.0 * MW_SIO2;
                let ox_mass = li_sup + al_sup + si_sup;
                *rem_kg.get_mut("Li2O").unwrap() = (li_need - li_sup).max(0.0);
                *rem_kg.get_mut("Al2O3").unwrap() = (al_need - al_sup).max(0.0);
                *rem_kg.get_mut("SiO2").unwrap() = (si_need - si_sup).max(0.0);
                lines.push(BatchLine {
                    oxide: "Li2O+Al2O3+SiO2".into(),
                    raw_material: "鋰輝石 Spodumene (LiAlSi2O6 · 聯立扣除 Li2O+Al2O3+4SiO2)".into(),
                    formula_code: "LiAlSi2O6".into(),
                    mass: raw_mass,
                    oxide_mass: ox_mass,
                    loi: 0.0,
                });
            }
        }
    }

    // 1C. 磷酸鋁 AlPO4 (2 AlPO4 = Al2O3 + P2O5, MW = 2 * 121.9529 = 243.9058)
    if cfg.al_source == AlSource::AlPO4 {
        let al_need = *rem_kg.get("Al2O3").unwrap_or(&0.0);
        let p_need = *rem_kg.get("P2O5").unwrap_or(&0.0);
        if al_need > 1e-6 && p_need > 1e-6 {
            let mol_pair = (al_need / MW_AL2O3).min(p_need / MW_P2O5);
            if mol_pair > 1e-7 {
                let raw_mass = mol_pair * 243.9058;
                let al_sup = mol_pair * MW_AL2O3;
                let p_sup = mol_pair * MW_P2O5;
                let ox_mass = al_sup + p_sup;
                *rem_kg.get_mut("Al2O3").unwrap() = (al_need - al_sup).max(0.0);
                *rem_kg.get_mut("P2O5").unwrap() = (p_need - p_sup).max(0.0);
                lines.push(BatchLine {
                    oxide: "Al2O3+P2O5".into(),
                    raw_material: "磷酸鋁 Aluminum Phosphate (AlPO4 · 聯立扣除 Al2O3+P2O5)".into(),
                    formula_code: "AlPO4".into(),
                    mass: raw_mass,
                    oxide_mass: ox_mass,
                    loi: 0.0,
                });
            }
        }
    }

    // 1D. 偏磷酸鋁 Al(PO3)3 (2 Al(PO3)3 = Al2O3 + 3 P2O5, MW = 2 * 263.896 = 527.792)
    if cfg.p_source == PSource::AlPO33 {
        let al_need = *rem_kg.get("Al2O3").unwrap_or(&0.0);
        let p_need = *rem_kg.get("P2O5").unwrap_or(&0.0);
        if al_need > 1e-6 && p_need > 1e-6 {
            let mol_pair = (al_need / MW_AL2O3).min(p_need / (3.0 * MW_P2O5));
            if mol_pair > 1e-7 {
                let raw_mass = mol_pair * 527.792;
                let al_sup = mol_pair * MW_AL2O3;
                let p_sup = mol_pair * 3.0 * MW_P2O5;
                let ox_mass = al_sup + p_sup;
                *rem_kg.get_mut("Al2O3").unwrap() = (al_need - al_sup).max(0.0);
                *rem_kg.get_mut("P2O5").unwrap() = (p_need - p_sup).max(0.0);
                lines.push(BatchLine {
                    oxide: "P2O5+Al2O3".into(),
                    raw_material: "偏磷酸鋁 Aluminum Metaphosphate (Al(PO3)3 · 聯立扣除 P2O5+Al2O3)".into(),
                    formula_code: "Al(PO3)3".into(),
                    mass: raw_mass,
                    oxide_mass: ox_mass,
                    loi: 0.0,
                });
            }
        }
    }

    // 1E. 高嶺土 Kaolin (Al2O3·2SiO2·2H2O, MW = 258.1604)
    if cfg.al_source == AlSource::Kaolin {
        let al_need = *rem_kg.get("Al2O3").unwrap_or(&0.0);
        let si_need = *rem_kg.get("SiO2").unwrap_or(&0.0);
        if al_need > 1e-6 && si_need > 1e-6 {
            let mol_kaolin = (al_need / MW_AL2O3).min(si_need / (2.0 * MW_SIO2));
            if mol_kaolin > 1e-7 {
                let raw_mass = mol_kaolin * 258.1604;
                let al_sup = mol_kaolin * MW_AL2O3;
                let si_sup = mol_kaolin * 2.0 * MW_SIO2;
                let ox_mass = al_sup + si_sup;
                *rem_kg.get_mut("Al2O3").unwrap() = (al_need - al_sup).max(0.0);
                *rem_kg.get_mut("SiO2").unwrap() = (si_need - si_sup).max(0.0);
                lines.push(BatchLine {
                    oxide: "Al2O3+SiO2".into(),
                    raw_material: "高嶺土 Kaolin (Al2O3·2SiO2·2H2O · 聯立扣除 Al2O3+2SiO2)".into(),
                    formula_code: "Kaolin".into(),
                    mass: raw_mass,
                    oxide_mass: ox_mass,
                    loi: (raw_mass - ox_mass).max(0.0),
                });
            }
        }
    }

    // 1F. 白雲石 Dolomite (CaMg(CO3)2 = CaO + MgO + 2 CO2, MW = 184.4008)
    if cfg.mg_source == MgSource::Dolomite || cfg.ca_source == CaSource::Dolomite {
        let mg_need = *rem_kg.get("MgO").unwrap_or(&0.0);
        let ca_need = *rem_kg.get("CaO").unwrap_or(&0.0);
        if mg_need > 1e-6 && ca_need > 1e-6 {
            let mol_dol = (mg_need / MW_MGO).min(ca_need / MW_CAO);
            if mol_dol > 1e-7 {
                let raw_mass = mol_dol * 184.4008;
                let mg_sup = mol_dol * MW_MGO;
                let ca_sup = mol_dol * MW_CAO;
                let ox_mass = mg_sup + ca_sup;
                *rem_kg.get_mut("MgO").unwrap() = (mg_need - mg_sup).max(0.0);
                *rem_kg.get_mut("CaO").unwrap() = (ca_need - ca_sup).max(0.0);
                lines.push(BatchLine {
                    oxide: "MgO+CaO".into(),
                    raw_material: "白雲石 Dolomite (CaMg(CO3)2 · 聯立扣除 MgO+CaO)".into(),
                    formula_code: "CaMg(CO3)2".into(),
                    mass: raw_mass,
                    oxide_mass: ox_mass,
                    loi: (raw_mass - ox_mass).max(0.0),
                });
            }
        }
    }

    // -------------------------------------------------------------------------
    // Phase 2: Supply all remaining oxide balances with single-oxide raw materials
    // -------------------------------------------------------------------------
    for ox in ordered_oxides {
        let oxide_mass = *rem_kg.get(&ox).unwrap_or(&0.0);
        if oxide_mass <= 1e-6 {
            continue;
        }
        let (material, code, factor) = match ox.as_str() {
            "SiO2" => ("高純石英砂 Quartz (SiO2)", "SiO2", 1.0),
            "Al2O3" => {
                if cfg.use_hydrated_alumina || cfg.al_source == AlSource::AlOH3 {
                    (
                        "氫氧化鋁 Hydrated Alumina (Al(OH)3)",
                        "Al(OH)3",
                        101.9613 / (2.0 * 78.0036),
                    )
                } else {
                    ("煅燒氧化鋁 Calcined Alumina (Al2O3)", "Al2O3", 1.0)
                }
            }
            "B2O3" => match cfg.b_source {
                BSource::B2O3 => (
                    "無水氧化硼 Anhydrous Boron Oxide (B2O3)",
                    "B2O3",
                    1.0 * retention,
                ),
                // If Na2B4O7 was selected but Na2O was 0 (or exhausted), fallback to H3BO3 for remaining B2O3
                BSource::Na2B4O7 | BSource::H3BO3 => (
                    "硼酸 Boric Acid (H3BO3)",
                    "H3BO3",
                    (69.6202 / (2.0 * 61.833)) * retention,
                ),
            },
            "MgO" => match cfg.mg_source {
                MgSource::MgO => ("輕燒氧化鎂 Calcined Magnesia (MgO)", "MgO", 1.0),
                MgSource::MgOH2 => (
                    "氫氧化鎂 Magnesium Hydroxide (Mg(OH)2)",
                    "Mg(OH)2",
                    40.3044 / 58.3197,
                ),
                MgSource::MgNO32 => (
                    "六水硝酸鎂 Magnesium Nitrate (Mg(NO3)2·6H2O)",
                    "Mg(NO3)2·6H2O",
                    40.3044 / 256.4065,
                ),
                MgSource::MgCO3 | MgSource::Dolomite => (
                    "菱鎂礦/碳酸鎂 Magnesite (MgCO3)",
                    "MgCO3",
                    40.3044 / 84.3139,
                ),
            },
            "CaO" => match cfg.ca_source {
                CaSource::CaO => ("生石灰/氧化鈣 Quicklime (CaO)", "CaO", 1.0),
                CaSource::CaOH2 => (
                    "消石灰/氫氧化鈣 Slaked Lime (Ca(OH)2)",
                    "Ca(OH)2",
                    56.0774 / 74.0930,
                ),
                CaSource::CaNO32 => (
                    "四水硝酸鈣 Calcium Nitrate (Ca(NO3)2·4H2O)",
                    "Ca(NO3)2·4H2O",
                    56.0774 / 236.1489,
                ),
                CaSource::CaCO3 | CaSource::Dolomite => (
                    "石灰石/碳酸鈣 Limestone (CaCO3)",
                    "CaCO3",
                    56.0774 / 100.0869,
                ),
            },
            "SrO" => match cfg.sr_source {
                SrSource::SrNO32 => (
                    "硝酸鍶 Strontium Nitrate (Sr(NO3)2)",
                    "Sr(NO3)2",
                    103.6190 / 211.6298,
                ),
                SrSource::SrO => ("氧化鍶 Strontium Oxide (SrO)", "SrO", 1.0),
                SrSource::SrCO3 => (
                    "碳酸鍶 Strontium Carbonate (SrCO3)",
                    "SrCO3",
                    103.6190 / 147.6280,
                ),
            },
            "BaO" => match cfg.ba_source {
                BaSource::BaNO32 => (
                    "硝酸鋇 Barium Nitrate (Ba(NO3)2)",
                    "Ba(NO3)2",
                    153.3260 / 261.3370,
                ),
                BaSource::BaSO4 => (
                    "重晶石/硫酸鋇 Barium Sulfate (BaSO4)",
                    "BaSO4",
                    153.3260 / 233.3800,
                ),
                BaSource::BaO => ("氧化鋇 Barium Oxide (BaO)", "BaO", 1.0),
                BaSource::BaCO3 => (
                    "碳酸鋇 Barium Carbonate (BaCO3)",
                    "BaCO3",
                    153.3260 / 197.3350,
                ),
            },
            "Na2O" => match cfg.na_source {
                NaSource::NaNO3 => (
                    "硝酸鈉 Sodium Nitrate (NaNO3)",
                    "NaNO3",
                    61.9789 / (2.0 * 84.9947),
                ),
                NaSource::Na2SO4 => (
                    "芒硝/硫酸鈉 Sodium Sulfate (Na2SO4)",
                    "Na2SO4",
                    61.9789 / 142.04,
                ),
                NaSource::Na2CO3 => ("純鹼 Soda Ash (Na2CO3)", "Na2CO3", 61.9789 / 105.9888),
            },
            "K2O" => match cfg.k_source {
                KSource::KNO3 => (
                    "硝酸鉀 Potassium Nitrate (KNO3)",
                    "KNO3",
                    94.1960 / (2.0 * 101.1032),
                ),
                KSource::K2CO3 => ("碳酸鉀 Potash (K2CO3)", "K2CO3", 94.1960 / 138.2055),
            },
            "Li2O" => match cfg.li_source {
                LiSource::LiNO3 => (
                    "硝酸鋰 Lithium Nitrate (LiNO3)",
                    "LiNO3",
                    29.8814 / (2.0 * 68.9460),
                ),
                LiSource::Li2CO3 | LiSource::Spodumene => (
                    "碳酸鋰 Lithium Carbonate (Li2CO3)",
                    "Li2CO3",
                    29.8814 / 73.8909,
                ),
            },
            "P2O5" => match cfg.p_source {
                PSource::P2O5 => ("五氧化二磷 Phosphorus Pentoxide (P2O5)", "P2O5", 1.0),
                PSource::NH4H2PO4 | PSource::AlPO33 => (
                    "磷酸二氫銨 Ammonium Phosphate (NH4H2PO4)",
                    "NH4H2PO4",
                    141.9445 / (2.0 * 115.0250),
                ),
            },
            "SnO2" => match cfg.fining_source {
                FiningSource::CeO2 => ("澄清劑氧化鈰 Cerium Oxide (CeO2)", "CeO2", 1.0),
                FiningSource::Sb2O3 => ("澄清劑三氧化二銻 Antimony Trioxide (Sb2O3)", "Sb2O3", 1.0),
                FiningSource::SnO2 => ("澄清劑氧化錫 Tin Oxide (SnO2)", "SnO2", 1.0),
            },
            "ZrO2" => ("氧化鋯 Zirconia (ZrO2)", "ZrO2", 1.0),
            "ZnO" => ("氧化鋅 Zinc Oxide (ZnO)", "ZnO", 1.0),
            "TiO2" => ("二氧化鈦 Titania (TiO2)", "TiO2", 1.0),
            "Fe2O3" => ("氧化鐵 Red Iron Oxide (Fe2O3)", "Fe2O3", 1.0),
            "La2O3" => ("氧化鑭 Lanthanum Oxide (La2O3)", "La2O3", 1.0),
            "Y2O3" => ("氧化釔 Yttria (Y2O3)", "Y2O3", 1.0),
            "Bi2O3" => ("氧化鉍 Bismuth Oxide (Bi2O3)", "Bi2O3", 1.0),
            other => (other, other, 1.0),
        };
        let raw_material = material.to_string();
        let formula_code = code.to_string();
        let raw_mass = oxide_mass / factor;
        lines.push(BatchLine {
            oxide: ox,
            raw_material,
            formula_code,
            mass: raw_mass,
            oxide_mass,
            loi: (raw_mass - oxide_mass).max(0.0),
        });
    }
    Ok(lines)
}

pub fn calculate_batch_with_basis(
    target: &[Component],
    basis: Basis,
    glass_mass: f64,
) -> Result<Vec<BatchLine>> {
    let wt_parts = convert(target, basis, Basis::Wt)?;
    calculate_batch(&wt_parts, glass_mass)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn borax_blocked_when_no_na2o_and_solved_when_na2o_present() {
        // 1. Alkali-free glass (No Na2O): Na2B4O7 must be rejected and fallback to H3BO3
        let af_comp = vec![
            Component { oxide: "SiO2".into(), amount: 70.0 },
            Component { oxide: "Al2O3".into(), amount: 15.0 },
            Component { oxide: "B2O3".into(), amount: 10.0 },
            Component { oxide: "CaO".into(), amount: 5.0 },
        ];
        let mut cfg = BatchConfig::default();
        cfg.b_source = BSource::Na2B4O7;
        let warnings = validate_batch_sources(&af_comp, &cfg);
        assert!(!warnings.is_empty());
        let lines = calculate_batch_configured(&af_comp, &cfg).unwrap();
        assert!(lines.iter().any(|l| l.formula_code == "H3BO3"));
        assert!(!lines.iter().any(|l| l.formula_code == "Na2B4O7"));

        // 2. Alkali-containing glass (Has Na2O + B2O3): Na2B4O7 simultaneously deducts both!
        let alk_comp = vec![
            Component { oxide: "SiO2".into(), amount: 70.0 },
            Component { oxide: "B2O3".into(), amount: 10.0 },
            Component { oxide: "Na2O".into(), amount: 15.0 },
            Component { oxide: "CaO".into(), amount: 5.0 },
        ];
        let lines_alk = calculate_batch_configured(&alk_comp, &cfg).unwrap();
        assert!(lines_alk.iter().any(|l| l.formula_code == "Na2B4O7"));
    }
}
