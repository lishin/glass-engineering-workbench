//! Edge normalisation for AI-supplied arguments.
//!
//! The old bridge accepted ~80 optional fields with dozens of `serde(alias)` entries so that weak
//! models "never hit field-name traps". The side effects were real: `spec_wt` and `spec_mol` both
//! aliased to `spec` (the unit was silently lost and defaulted to mol%), and misspelled fields were
//! silently ignored. Here aliases live in ONE table at the edge; the typed `Command` contract in
//! `command.rs` is strict. Errors are written for a model to act on: they list the valid fields
//! and suggest the closest one.

use serde_json::{Map, Value, json};
use std::fmt;

/// Cross-cutting fields accepted on every command (not part of any single verb).
pub const ENVELOPE_FIELDS: &[&str] = &[
    "agent",
    "model_id",
    "dry_run",
    "expected_rev",
    "idempotency_key",
    "background",
];

/// alias (lower-case) -> canonical field name.
const FIELD_ALIASES: &[(&str, &str)] = &[
    ("glass_id", "id"),
    ("code", "id"),
    ("label", "name"),
    ("title", "name"),
    ("formula", "spec"),
    ("composition", "spec"),
    ("glass", "spec"),
    ("oxides", "spec"),
    ("unit", "basis"),
    ("mode", "basis"),
    ("mass_kg", "batch_kg"),
    ("weight_kg", "batch_kg"),
    ("scale_kg", "batch_kg"),
    ("batch_mass", "batch_kg"),
    ("b2o3_ret", "b2o3_retention"),
    ("boron_retention", "b2o3_retention"),
    ("retention", "b2o3_retention"),
    ("ret", "b2o3_retention"),
    ("min_e", "min_modulus"),
    ("e_min", "min_modulus"),
    ("modulus_min", "min_modulus"),
    ("min_young_modulus", "min_modulus"),
    ("min_ts", "min_strain_point"),
    ("min_tg", "min_strain_point"),
    ("ts_min", "min_strain_point"),
    ("tg_min", "min_strain_point"),
    ("strain_point_min", "min_strain_point"),
    ("cte_max", "max_cte"),
    ("max_alpha", "max_cte"),
    ("max_tl", "max_liquidus"),
    ("tl_max", "max_liquidus"),
    ("liquidus_max", "max_liquidus"),
    ("fto_clear", "require_fto_clear"),
    ("fto_safe", "require_fto_clear"),
    ("top", "top_k"),
    ("limit", "top_k"),
    ("count", "top_k"),
    ("n", "top_k"),
    ("max_results", "top_k"),
    ("query", "sql"),
    ("push_gui", "sync_gui"),
    ("push_to_gui", "sync_gui"),
    ("integer", "integer_only"),
    ("round_int", "integer_only"),
    ("delta_e", "delta_modulus"),
    ("d_e", "delta_modulus"),
    ("add_e", "delta_modulus"),
    ("target_delta_e", "delta_modulus"),
    ("target_e", "target_modulus"),
    ("goal_e", "target_modulus"),
    ("safe_brands", "avoid_brands"),
    ("clear_brands", "avoid_brands"),
    ("fto_brands", "avoid_brands"),
    ("patent", "patent_id"),
    ("pub_no", "patent_id"),
    ("publication_number", "patent_id"),
    ("manufacturer", "brand_code"),
    ("assignee", "brand_code"),
    ("brand", "brand_code"),
    ("company", "brand_code"),
    ("text", "raw_text"),
    ("content", "raw_text"),
    ("patent_text", "raw_text"),
    ("claims_text", "raw_text"),
    ("path", "file_path"),
    ("file", "file_path"),
    ("filename", "file_path"),
    ("half_span", "span"),
    ("e", "young_modulus"),
    ("ts", "strain_point"),
    ("strain_point_c", "strain_point"),
    ("rho", "density"),
    ("tl", "liquidus"),
    ("boron_source", "b_source"),
    ("b2o3_source", "b_source"),
    ("alumina_source", "al_source"),
    ("al2o3_source", "al_source"),
    ("magnesia_source", "mg_source"),
    ("mgo_source", "mg_source"),
    ("lime_source", "ca_source"),
    ("cao_source", "ca_source"),
    ("strontium_source", "sr_source"),
    ("sro_source", "sr_source"),
    ("barium_source", "ba_source"),
    ("bao_source", "ba_source"),
    ("soda_source", "na_source"),
    ("na2o_source", "na_source"),
    ("potash_source", "k_source"),
    ("k2o_source", "k_source"),
    ("lithia_source", "li_source"),
    ("li2o_source", "li_source"),
    ("phosphorus_source", "p_source"),
    ("p2o5_source", "p_source"),
    ("sn_source", "fining_source"),
    ("sno2_source", "fining_source"),
    ("sources", "raw_materials"),
    ("materials", "raw_materials"),
    ("batch_sources", "raw_materials"),
    ("model", "model_id"),
    ("active_model", "model_id"),
    ("target_model", "model_id"),
    ("model_name", "model_id"),
    ("dataset", "training_source"),
    ("source", "training_source"),
    ("data_source", "training_source"),
    ("train_source", "training_source"),
    ("dryrun", "dry_run"),
    ("rev", "expected_rev"),
    ("idempotency", "idempotency_key"),
    ("async", "background"),
];

const ACTION_KEYS: &[&str] = &["action", "cmd", "command", "tool", "method", "type"];

/// action alias -> canonical action.
const ACTION_ALIASES: &[(&str, &str)] = &[
    ("", "schema"),
    ("help", "schema"),
    ("predict", "analyze"),
    ("set_gui", "analyze"),
    ("evaluate", "analyze"),
    ("design", "inverse_design"),
    ("search", "inverse_design"),
    ("tune", "auto_tune"),
    ("optimize", "auto_tune"),
    ("modify", "auto_tune"),
    ("fix_fto", "auto_tune"),
    ("sensitivity", "sweep"),
    ("parse_patent", "ingest_patent"),
    ("add_patent", "ingest_patent"),
    ("import_patent", "ingest_patent"),
    ("patents", "list_patents"),
    ("save_glass", "upsert_glass"),
    ("update_preset", "upsert_glass"),
    ("add_glass", "upsert_glass"),
    ("update_data", "upsert_glass"),
    ("fit_model", "train_model"),
    ("retrain", "train_model"),
    ("models", "list_models"),
    ("use_model", "select_model"),
    ("load_model", "select_model"),
    ("switch_model", "select_model"),
    ("query", "sql"),
    ("list_presets", "presets"),
    ("proposals", "list_proposals"),
    ("jobs", "list_jobs"),
    ("job", "get_job"),
    ("job_status", "get_job"),
    ("cancel", "cancel_job"),
    ("sources", "list_sources"),
    ("datasets", "list_sources"),
    ("databases", "list_sources"),
    ("add_source", "load_source"),
    ("import_source", "load_source"),
    ("load_database", "load_source"),
    ("activate_source", "set_source_active"),
    ("enable_source", "set_source_active"),
    ("use_source", "set_source_active"),
    ("delete_source", "remove_source"),
    ("unload_source", "remove_source"),
    ("template", "source_template"),
    ("create_source", "source_template"),
    ("import_model", "import_network"),
    ("load_network", "import_network"),
    ("add_network", "import_network"),
];

const NUMERIC_FIELDS: &[&str] = &[
    "batch_kg",
    "b2o3_retention",
    "span",
    "min_modulus",
    "min_strain_point",
    "max_cte",
    "max_liquidus",
    "delta_modulus",
    "target_modulus",
    "young_modulus",
    "strain_point",
    "tg",
    "cte",
    "density",
    "liquidus",
];
const INTEGER_FIELDS: &[&str] = &["top_k", "expected_rev", "limit_rows", "steps"];
const BOOL_FIELDS: &[&str] = &[
    "save_to_db",
    "sync_gui",
    "integer_only",
    "require_fto_clear",
    "use_hydrated_alumina",
    "activate",
    "active",
    "dry_run",
    "background",
];

#[derive(Debug, Clone)]
pub struct NormError {
    pub code: &'static str,
    pub message: String,
    pub detail: Option<Value>,
}

impl NormError {
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            detail: None,
        }
    }
    pub fn with_detail(mut self, detail: Value) -> Self {
        self.detail = Some(detail);
        self
    }
    pub fn to_json(&self) -> Value {
        let mut v = json!({"status": "error", "code": self.code, "error": self.message});
        if let (Some(d), Some(obj)) = (&self.detail, v.as_object_mut()) {
            if let Some(dm) = d.as_object() {
                for (k, val) in dm {
                    obj.insert(k.clone(), val.clone());
                }
            }
        }
        v
    }
}

impl fmt::Display for NormError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.message)
    }
}
impl std::error::Error for NormError {}

#[derive(Debug, Clone)]
pub struct Normalized {
    pub action: String,
    pub args: Map<String, Value>,
    /// Human/agent readable notes about rewrites that happened (aliases applied, coercions).
    pub notes: Vec<String>,
}

pub fn canonical_action(raw: &str) -> String {
    let a = raw.trim().to_ascii_lowercase();
    ACTION_ALIASES
        .iter()
        .find(|(alias, _)| *alias == a)
        .map(|(_, canon)| (*canon).to_string())
        .unwrap_or(a)
}

pub fn canonical_basis(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "wt" | "wt%" | "weight" | "weight%" | "mass%" | "wt.%" => Some("wt%"),
        "mol" | "mol%" | "mole" | "mole%" | "mol.%" => Some("mol%"),
        _ => None,
    }
}

/// Normalise a raw JSON request. `default_action` is used when the payload carries none
/// (e.g. an MCP tool name already identifies the verb).
pub fn normalize(raw: Value, default_action: Option<&str>) -> Result<Normalized, NormError> {
    let Value::Object(obj) = raw else {
        return Err(NormError::new(
            "invalid_request",
            "Request must be a JSON object, e.g. {\"action\":\"status\"}",
        ));
    };

    let mut notes = Vec::new();
    let mut action: Option<String> = None;
    let mut args: Map<String, Value> = Map::new();

    // Pass 1: action
    for (k, v) in &obj {
        if ACTION_KEYS.contains(&k.to_ascii_lowercase().as_str()) {
            if let Some(s) = v.as_str() {
                if action.is_none() {
                    action = Some(s.to_string());
                }
            }
        }
    }
    let action = canonical_action(
        action
            .as_deref()
            .or(default_action)
            .unwrap_or("schema"),
    );

    // Pass 2: fields
    let mut spec_wt: Option<Value> = None;
    let mut spec_mol: Option<Value> = None;
    for (k, v) in obj {
        let lk = k.to_ascii_lowercase();
        if ACTION_KEYS.contains(&lk.as_str()) && v.is_string() {
            continue;
        }
        match lk.as_str() {
            "spec_wt" => {
                spec_wt = Some(v);
                continue;
            }
            "spec_mol" => {
                spec_mol = Some(v);
                continue;
            }
            _ => {}
        }
        let canon = FIELD_ALIASES
            .iter()
            .find(|(alias, _)| *alias == lk)
            .map(|(_, c)| (*c).to_string())
            .unwrap_or_else(|| lk.clone());
        if canon != lk {
            notes.push(format!("field '{k}' interpreted as '{canon}'"));
        }
        if let Some(prev) = args.get(&canon) {
            if *prev != v {
                return Err(NormError::new(
                    "conflicting_fields",
                    format!("Field '{canon}' was given more than once with different values (via '{k}')"),
                ));
            }
        }
        args.insert(canon, v);
    }

    // Unit-carrying spec fields: the unit is part of the field name, never defaulted.
    match (spec_wt, spec_mol) {
        (Some(_), Some(_)) => {
            return Err(NormError::new(
                "conflicting_fields",
                "Give either 'spec_wt' or 'spec_mol', not both",
            ));
        }
        (Some(v), None) => {
            put_spec(&mut args, v, "wt%", "spec_wt")?;
            notes.push("'spec_wt' sets spec and basis=wt%".into());
        }
        (None, Some(v)) => {
            put_spec(&mut args, v, "mol%", "spec_mol")?;
            notes.push("'spec_mol' sets spec and basis=mol%".into());
        }
        (None, None) => {}
    }

    // Basis canonicalisation (never silently defaults, never silently guesses).
    if let Some(b) = args.get("basis").cloned() {
        match b.as_str().and_then(canonical_basis) {
            Some(c) => {
                args.insert("basis".into(), Value::String(c.into()));
            }
            None => {
                return Err(NormError::new(
                    "invalid_basis",
                    format!("basis must be 'mol%' or 'wt%' (got {b})"),
                ));
            }
        }
    }

    // Coercions for weak-model quirks: "0.5" -> 0.5, "true" -> true, "C,N" -> ["C","N"].
    for key in NUMERIC_FIELDS {
        if let Some(Value::String(s)) = args.get(*key).cloned() {
            let parsed: f64 = s.trim().parse().map_err(|_| {
                NormError::new("invalid_number", format!("field '{key}' must be a number (got \"{s}\")"))
            })?;
            args.insert((*key).into(), json!(parsed));
            notes.push(format!("field '{key}' coerced from string to number"));
        }
    }
    for key in INTEGER_FIELDS {
        match args.get(*key).cloned() {
            Some(Value::String(s)) => {
                let parsed: u64 = s.trim().parse().map_err(|_| {
                    NormError::new("invalid_integer", format!("field '{key}' must be a non-negative integer (got \"{s}\")"))
                })?;
                args.insert((*key).into(), json!(parsed));
                notes.push(format!("field '{key}' coerced from string to integer"));
            }
            Some(Value::Number(n)) if n.as_u64().is_none() => {
                if let Some(f) = n.as_f64() {
                    if f >= 0.0 && f.fract() == 0.0 {
                        args.insert((*key).into(), json!(f as u64));
                    } else {
                        return Err(NormError::new(
                            "invalid_integer",
                            format!("field '{key}' must be a non-negative integer"),
                        ));
                    }
                }
            }
            _ => {}
        }
    }
    for key in BOOL_FIELDS {
        if let Some(Value::String(s)) = args.get(*key).cloned() {
            let b = match s.trim().to_ascii_lowercase().as_str() {
                "true" | "1" | "yes" | "y" => true,
                "false" | "0" | "no" | "n" => false,
                _ => {
                    return Err(NormError::new(
                        "invalid_boolean",
                        format!("field '{key}' must be true or false (got \"{s}\")"),
                    ));
                }
            };
            args.insert((*key).into(), json!(b));
            notes.push(format!("field '{key}' coerced from string to boolean"));
        }
    }
    for key in ["avoid_brands", "source_ids"] {
        if let Some(Value::String(s)) = args.get(key).cloned() {
            let list: Vec<Value> = s
                .split(',')
                .map(|p| p.trim())
                .filter(|p| !p.is_empty())
                .map(|p| json!(p))
                .collect();
            args.insert(key.into(), Value::Array(list));
            notes.push(format!("field '{key}' split from comma-separated string"));
        }
    }

    Ok(Normalized { action, args, notes })
}

fn put_spec(
    args: &mut Map<String, Value>,
    value: Value,
    basis: &str,
    from: &str,
) -> Result<(), NormError> {
    if args.contains_key("spec") {
        return Err(NormError::new(
            "conflicting_fields",
            format!("'{from}' cannot be combined with another composition field"),
        ));
    }
    if let Some(b) = args.get("basis").and_then(|b| b.as_str()).and_then(canonical_basis) {
        if b != basis {
            return Err(NormError::new(
                "conflicting_fields",
                format!("'{from}' implies basis {basis} but basis={b} was given"),
            ));
        }
    }
    args.insert("spec".into(), value);
    args.insert("basis".into(), Value::String(basis.into()));
    Ok(())
}

// ---------------------------------------------------------------------------
// "Did you mean" support
// ---------------------------------------------------------------------------

pub fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for i in 1..=a.len() {
        let mut cur = vec![i; b.len() + 1];
        for j in 1..=b.len() {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + cost);
        }
        prev = cur;
    }
    prev[b.len()]
}

pub fn closest<'a>(word: &str, candidates: impl IntoIterator<Item = &'a str>) -> Option<&'a str> {
    let mut best: Option<(&str, usize)> = None;
    for c in candidates {
        let d = edit_distance(&word.to_ascii_lowercase(), c);
        if d <= 2.max(word.len() / 3) && best.map_or(true, |(_, bd)| d < bd) {
            best = Some((c, d));
        }
    }
    best.map(|(c, _)| c)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn n(v: Value) -> Normalized {
        normalize(v, None).unwrap()
    }

    #[test]
    fn action_aliases_and_default() {
        assert_eq!(n(json!({"cmd": "tune"})).action, "auto_tune");
        assert_eq!(n(json!({"tool": "predict", "spec": "SiO2:70"})).action, "analyze");
        assert_eq!(n(json!({})).action, "schema");
        assert_eq!(normalize(json!({"spec":"SiO2:70"}), Some("sweep")).unwrap().action, "sweep");
    }

    #[test]
    fn field_aliases_map_to_canonical() {
        let r = n(json!({"action":"inverse_design","min_e":80,"MAX_TL":1250,"top":5}));
        assert_eq!(r.args["min_modulus"], json!(80));
        assert_eq!(r.args["max_liquidus"], json!(1250));
        assert_eq!(r.args["top_k"], json!(5));
        assert!(r.notes.iter().any(|s| s.contains("min_e")));
    }

    #[test]
    fn spec_wt_and_spec_mol_carry_their_unit() {
        let r = n(json!({"action":"analyze","spec_wt":"SiO2:60, Al2O3:20"}));
        assert_eq!(r.args["basis"], json!("wt%"));
        assert_eq!(r.args["spec"], json!("SiO2:60, Al2O3:20"));
        let r = n(json!({"action":"analyze","spec_mol":"SiO2:70"}));
        assert_eq!(r.args["basis"], json!("mol%"));
        let e = normalize(json!({"spec_wt":"a","spec_mol":"b"}), Some("analyze")).unwrap_err();
        assert_eq!(e.code, "conflicting_fields");
        let e = normalize(json!({"spec_wt":"SiO2:60","basis":"mol%"}), Some("analyze")).unwrap_err();
        assert_eq!(e.code, "conflicting_fields");
    }

    #[test]
    fn plain_spec_keeps_basis_absent_so_the_contract_can_demand_it() {
        let r = n(json!({"action":"analyze","formula":"SiO2:70"}));
        assert_eq!(r.args["spec"], json!("SiO2:70"));
        assert!(!r.args.contains_key("basis"));
    }

    #[test]
    fn basis_is_canonicalised_or_rejected() {
        assert_eq!(n(json!({"action":"analyze","spec":"x","unit":"Weight"})).args["basis"], json!("wt%"));
        assert_eq!(n(json!({"action":"analyze","spec":"x","basis":"MOL"})).args["basis"], json!("mol%"));
        let e = normalize(json!({"action":"analyze","spec":"x","basis":"atomic"}), None).unwrap_err();
        assert_eq!(e.code, "invalid_basis");
    }

    #[test]
    fn conflicting_alias_values_are_rejected_but_equal_ones_pass() {
        let e = normalize(json!({"action":"sql","sql":"SELECT 1","query":"SELECT 2"}), None).unwrap_err();
        assert_eq!(e.code, "conflicting_fields");
        assert!(normalize(json!({"action":"sql","sql":"SELECT 1","query":"SELECT 1"}), None).is_ok());
    }

    #[test]
    fn weak_model_coercions() {
        let r = n(json!({"action":"analyze","spec":"x","basis":"mol%","batch_kg":"0.5","save_to_db":"false","top_k":"3"}));
        assert_eq!(r.args["batch_kg"], json!(0.5));
        assert_eq!(r.args["save_to_db"], json!(false));
        assert_eq!(r.args["top_k"], json!(3));
        let r = n(json!({"action":"auto_tune","avoid_brands":"C, N"}));
        assert_eq!(r.args["avoid_brands"], json!(["C", "N"]));
        let e = normalize(json!({"action":"analyze","batch_kg":"lots"}), None).unwrap_err();
        assert_eq!(e.code, "invalid_number");
        let e = normalize(json!({"action":"sql","top_k":-1}), None).unwrap_err();
        assert_eq!(e.code, "invalid_integer");
    }

    #[test]
    fn non_object_is_rejected() {
        assert_eq!(normalize(json!([1, 2]), None).unwrap_err().code, "invalid_request");
    }

    #[test]
    fn did_you_mean() {
        assert_eq!(closest("min_modules", ["min_modulus", "max_cte"]), Some("min_modulus"));
        assert_eq!(closest("zzzzzz", ["min_modulus", "max_cte"]), None);
        assert_eq!(edit_distance("kitten", "sitting"), 3);
    }
}
