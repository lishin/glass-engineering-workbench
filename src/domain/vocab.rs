//! Canonical property vocabulary shared by the glass database, the patent claim sets, the
//! models, the training CSV and the API.
//!
//! One key per property, with its unit. Every other spelling found in the data files or sent by
//! callers is an alias and is mapped here (`canonical_property`). `tg_C` is the glass-transition
//! temperature and is NOT an alias of the strain point.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PropertyDef {
    pub key: &'static str,
    pub unit: &'static str,
    pub label_en: &'static str,
    /// Other spellings (case-insensitive) that mean exactly this property in this unit.
    pub aliases: &'static [&'static str],
}

pub const PROPERTIES: &[PropertyDef] = &[
    PropertyDef { key: "youngs_modulus_GPa", unit: "GPa", label_en: "Young's modulus", aliases: &["youngs_modulus_gpa", "young_modulus", "e", "modulus"] },
    PropertyDef { key: "strain_point_C", unit: "°C", label_en: "Strain point", aliases: &["strain_point_c", "strain_point", "ts", "t_strain"] },
    PropertyDef { key: "anneal_point_C", unit: "°C", label_en: "Annealing point", aliases: &["anneal_point_c", "anneal_point", "annealing_point"] },
    PropertyDef { key: "softening_point_C", unit: "°C", label_en: "Softening point", aliases: &["softening_point_c", "softening_point"] },
    PropertyDef { key: "tg_C", unit: "°C", label_en: "Glass-transition temperature", aliases: &["tg_c", "glass_transition"] },
    PropertyDef { key: "cte_10e7_per_C", unit: "1e-7/°C", label_en: "Thermal expansion (CTE)", aliases: &["cte_1e7_per_k", "cte_10e7", "cte"] },
    PropertyDef { key: "density_g_cm3", unit: "g/cm³", label_en: "Density", aliases: &["density", "rho"] },
    PropertyDef { key: "liquidus_temp_C", unit: "°C", label_en: "Liquidus temperature", aliases: &["liquidus_temp_c", "liquidus", "tl", "liquidus_c"] },
    PropertyDef { key: "liquidus_viscosity_kP", unit: "kP", label_en: "Liquidus viscosity", aliases: &["liquidus_viscosity_kp"] },
    PropertyDef { key: "liquidus_viscosity_log10_P", unit: "log10(P)", label_en: "Liquidus viscosity (log10 P)", aliases: &["liquidus_viscosity_log10_p"] },
    PropertyDef { key: "melting_temp_T200P_C", unit: "°C", label_en: "Melting temperature (200 P)", aliases: &["melting_temp_t200p_c", "t200p"] },
    PropertyDef { key: "forming_temp_T4_C", unit: "°C", label_en: "Forming temperature (10^4 P)", aliases: &["forming_temp_t4_c", "t4"] },
    PropertyDef { key: "specific_modulus_GPa_cm3_g", unit: "GPa·cm³/g", label_en: "Specific modulus", aliases: &["specific_modulus_gpa_cm3_g", "specific_modulus"] },
    PropertyDef { key: "poisson_ratio", unit: "", label_en: "Poisson ratio", aliases: &["poisson"] },
    PropertyDef { key: "refractive_index_nd", unit: "", label_en: "Refractive index nd", aliases: &["nd", "refractive_index"] },
];

/// Canonical definition for a key or alias (case-insensitive). `None` for unknown names.
pub fn canonical_property(name: &str) -> Option<&'static PropertyDef> {
    let n = name.trim();
    PROPERTIES.iter().find(|p| {
        p.key.eq_ignore_ascii_case(n) || p.aliases.iter().any(|a| a.eq_ignore_ascii_case(n))
    })
}

/// Canonical key for a name, or the trimmed input when it is not in the registry.
pub fn canonical_property_key(name: &str) -> String {
    canonical_property(name)
        .map(|p| p.key.to_string())
        .unwrap_or_else(|| name.trim().to_string())
}

/// The five properties carried on `Composition` (and their canonical keys).
pub const KEY_E: &str = "youngs_modulus_GPa";
pub const KEY_STRAIN: &str = "strain_point_C";
pub const KEY_CTE: &str = "cte_10e7_per_C";
pub const KEY_DENSITY: &str = "density_g_cm3";
pub const KEY_LIQUIDUS: &str = "liquidus_temp_C";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aliases_resolve_and_tg_is_not_strain_point() {
        assert_eq!(canonical_property_key("cte_1e7_per_k"), KEY_CTE);
        assert_eq!(canonical_property_key("Strain_Point_c"), KEY_STRAIN);
        assert_eq!(canonical_property_key("youngs_modulus_gpa"), KEY_E);
        assert_eq!(canonical_property_key("tg_c"), "tg_C");
        assert_ne!(canonical_property_key("tg"), KEY_STRAIN);
        assert_eq!(canonical_property_key("unknown_prop"), "unknown_prop");
    }

    #[test]
    fn every_claim_property_key_is_canonical() {
        let bundle: serde_json::Value =
            serde_json::from_str(include_str!("../../data/patents.json")).unwrap();
        for p in bundle["patents"].as_array().unwrap() {
            for k in p["property_bounds"].as_object().unwrap().keys() {
                let def = canonical_property(k).unwrap_or_else(|| panic!("unknown property key {k}"));
                assert_eq!(def.key, k, "claim property key {k} is an alias, not the canonical key");
            }
        }
    }
}
