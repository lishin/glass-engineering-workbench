use crate::db::DatabaseService;
use crate::domain::composition::{
    Basis, COMMERCIAL_PRESETS, Component, Composition, anonymize_text, classify_glass_family,
    convert, format_components, parse_components, round_components_to_integers,
};
use crate::domain::design::{
    BUILTIN_MODEL_ID, CustomTrainedModel, FtoSummaryReport, OxideSensitivityRow, PatentClaimRecord,
    Prediction, PropertyBound, RelationalConstraint, Target, auto_tune_formula,
    compute_oxide_jacobian, evaluate_fto_with_custom, fto_bundle, generate_candidates_with_context,
    parse_patent_text, predict_with_model, sweep_oxide_sensitivity, train_custom_model_with_source,
};
use crate::services::batch::{BatchConfig, BatchLine, calculate_batch_configured, validate_batch_sources};
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

pub const DEFAULT_AI_PORT: u16 = 17890;

/// Shared state between the GPUI desktop window, the background HTTP server, and the CLI/MCP bridge file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AiBridgeSnapshot {
    pub updated_at: String,
    /// Engine revision at which this snapshot was published (0 = not yet published by an engine).
    #[serde(default)]
    pub rev: u64,
    pub source_agent: String,
    pub action_summary: String,
    pub active_model_id: String,
    pub id: String,
    pub name: String,
    pub basis: String,
    pub spec_wt: String,
    pub spec_mol: String,
    pub wt_components: Vec<Component>,
    pub mol_components: Vec<Component>,
    pub prediction: Prediction,
    pub evaluated_patents_total: usize,
    pub fto_high_risk: usize,
    pub fto_watch: usize,
    pub fto_borderline: usize,
    pub fto_clear: usize,
    pub fto_expired: usize,
    pub batch_config: BatchConfig,
    pub batch_lines: Vec<BatchLine>,
    pub total_batch_raw_g: f64,
    pub sensitivity_jacobian: Vec<OxideSensitivityRow>,
}

/// Foolproof request payload accepted by `POST http://127.0.0.1:17890/api/command` and `gew ai json '<payload>'`.
/// Includes comprehensive `#[serde(alias = ...)]` mappings so even small/weak AI models (e.g. `hy3`) never hit field-name traps.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct AiCommandRequest {
    #[serde(alias = "cmd", alias = "command", alias = "tool", alias = "method", alias = "type")]
    pub action: String,

    #[serde(default)]
    pub agent: Option<String>,

    #[serde(default, alias = "glass_id", alias = "code")]
    pub id: Option<String>,

    #[serde(default, alias = "label", alias = "title")]
    pub name: Option<String>,

    #[serde(
        default,
        alias = "formula",
        alias = "composition",
        alias = "glass",
        alias = "oxides",
        alias = "spec_mol",
        alias = "spec_wt"
    )]
    pub spec: Option<String>,

    #[serde(default, alias = "unit", alias = "mode")]
    pub basis: Option<String>,

    #[serde(
        default,
        alias = "mass_kg",
        alias = "weight_kg",
        alias = "scale_kg",
        alias = "batch_mass"
    )]
    pub batch_kg: Option<f64>,

    #[serde(
        default,
        alias = "b2o3_ret",
        alias = "boron_retention",
        alias = "retention",
        alias = "ret"
    )]
    pub b2o3_retention: Option<f64>,

    #[serde(default)]
    pub use_hydrated_alumina: Option<bool>,

    #[serde(default)]
    pub oxide: Option<String>,

    #[serde(default, alias = "half_span")]
    pub span: Option<f64>,

    #[serde(
        default,
        alias = "min_e",
        alias = "min_E",
        alias = "e_min",
        alias = "modulus_min",
        alias = "min_young_modulus"
    )]
    pub min_modulus: Option<f64>,

    #[serde(
        default,
        alias = "min_ts",
        alias = "min_tg",
        alias = "ts_min",
        alias = "tg_min",
        alias = "strain_point_min"
    )]
    pub min_strain_point: Option<f64>,

    #[serde(default, alias = "cte_max", alias = "max_alpha")]
    pub max_cte: Option<f64>,

    #[serde(default, alias = "max_tl", alias = "tl_max", alias = "liquidus_max")]
    pub max_liquidus: Option<f64>,

    #[serde(default, alias = "fto_clear", alias = "fto_safe")]
    pub require_fto_clear: Option<bool>,

    #[serde(
        default,
        alias = "top",
        alias = "limit",
        alias = "count",
        alias = "n",
        alias = "max_results"
    )]
    pub top_k: Option<usize>,

    #[serde(default, alias = "query")]
    pub sql: Option<String>,

    #[serde(default)]
    pub save_to_db: Option<bool>,

    #[serde(default, alias = "push_gui", alias = "push_to_gui")]
    pub sync_gui: Option<bool>,

    #[serde(default, alias = "integer", alias = "round_int")]
    pub integer_only: Option<bool>,

    // Auto-tune fields
    #[serde(
        default,
        alias = "delta_e",
        alias = "d_e",
        alias = "add_e",
        alias = "target_delta_e"
    )]
    pub delta_modulus: Option<f64>,

    #[serde(default, alias = "target_e", alias = "goal_e")]
    pub target_modulus: Option<f64>,

    #[serde(default, alias = "safe_brands", alias = "clear_brands", alias = "fto_brands")]
    pub avoid_brands: Option<Vec<String>>,

    // Patent ingestion & CRUD fields
    #[serde(default, alias = "patent", alias = "pub_no", alias = "publication_number")]
    pub patent_id: Option<String>,

    #[serde(default, alias = "manufacturer", alias = "assignee", alias = "brand", alias = "company")]
    pub brand_code: Option<String>,

    #[serde(default, alias = "text", alias = "content", alias = "patent_text", alias = "claims_text")]
    pub raw_text: Option<String>,

    #[serde(default, alias = "path", alias = "file", alias = "filename")]
    pub file_path: Option<String>,

    #[serde(default)]
    pub expiry_date: Option<String>,

    #[serde(default)]
    pub oxide_bounds: Option<HashMap<String, [f64; 2]>>,

    #[serde(default)]
    pub relational_constraints: Option<Vec<RelationalConstraint>>,

    #[serde(default)]
    pub property_bounds: Option<HashMap<String, PropertyBound>>,

    // Direct property values for `upsert_glass`
    #[serde(default, alias = "e", alias = "E")]
    pub young_modulus: Option<f64>,

    #[serde(default, alias = "ts", alias = "strain_point")]
    pub tg: Option<f64>,

    #[serde(default)]
    pub cte: Option<f64>,

    #[serde(default, alias = "rho")]
    pub density: Option<f64>,

    #[serde(default, alias = "tl")]
    pub liquidus: Option<f64>,

    #[serde(default)]
    pub notes: Option<String>,

    // Raw material source selection fields
    #[serde(default, alias = "boron_source", alias = "b2o3_source")]
    pub b_source: Option<String>,

    #[serde(default, alias = "alumina_source", alias = "al2o3_source")]
    pub al_source: Option<String>,

    #[serde(default, alias = "magnesia_source", alias = "mgo_source")]
    pub mg_source: Option<String>,

    #[serde(default, alias = "lime_source", alias = "cao_source")]
    pub ca_source: Option<String>,

    #[serde(default, alias = "strontium_source", alias = "sro_source")]
    pub sr_source: Option<String>,

    #[serde(default, alias = "barium_source", alias = "bao_source")]
    pub ba_source: Option<String>,

    #[serde(default, alias = "soda_source", alias = "na2o_source")]
    pub na_source: Option<String>,

    #[serde(default, alias = "potash_source", alias = "k2o_source")]
    pub k_source: Option<String>,

    #[serde(default, alias = "lithia_source", alias = "li2o_source")]
    pub li_source: Option<String>,

    #[serde(default, alias = "phosphorus_source", alias = "p2o5_source")]
    pub p_source: Option<String>,

    #[serde(default, alias = "sn_source", alias = "sno2_source")]
    pub fining_source: Option<String>,

    #[serde(default, alias = "sources", alias = "materials", alias = "batch_sources")]
    pub raw_materials: Option<HashMap<String, String>>,

    // Model training & selection fields
    #[serde(
        default,
        alias = "model",
        alias = "active_model",
        alias = "target_model",
        alias = "model_name"
    )]
    pub model_id: Option<String>,

    #[serde(
        default,
        alias = "dataset",
        alias = "source",
        alias = "data_source",
        alias = "train_source"
    )]
    pub training_source: Option<String>,

    #[serde(default)]
    pub description: Option<String>,

    #[serde(default)]
    pub activate: Option<bool>,

    // Data-source catalog fields (list_sources, load_source, set_source_active, remove_source,
    // source_template, train_model)
    #[serde(default)]
    pub source_id: Option<String>,

    /// `glass` or `patent`.
    #[serde(default)]
    pub kind: Option<String>,

    #[serde(default)]
    pub format: Option<String>,

    #[serde(default)]
    pub active: Option<bool>,

    /// Glass sources to train on (default: the active glass sources).
    #[serde(default)]
    pub source_ids: Option<Vec<String>>,
}

pub fn bridge_file_path(db_path: &Path) -> PathBuf {
    db_path.with_file_name("ai_bridge_state.json")
}

/// Atomic (tmp + rename) so a reader never sees a half-written snapshot.
pub fn save_bridge_snapshot(db_path: &Path, snap: &AiBridgeSnapshot) {
    let path = bridge_file_path(db_path);
    if let Ok(text) = serde_json::to_string_pretty(snap) {
        let tmp = path.with_extension("json.tmp");
        if std::fs::write(&tmp, text).is_ok() && std::fs::rename(&tmp, &path).is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
    }
}

pub fn load_bridge_snapshot(db_path: &Path) -> Option<AiBridgeSnapshot> {
    let path = bridge_file_path(db_path);
    let text = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}

pub fn build_snapshot_from_parts(
    id: &str,
    name: &str,
    parts: &[Component],
    basis: Basis,
    batch_cfg: BatchConfig,
    source_agent: &str,
    action_summary: &str,
    custom_model: Option<&CustomTrainedModel>,
    custom_patents: &[PatentClaimRecord],
) -> Result<(AiBridgeSnapshot, FtoSummaryReport)> {
    let (wt_parts, mol_parts) = match basis {
        Basis::Wt => {
            let mol = convert(parts, Basis::Wt, Basis::Mol)?;
            (parts.to_vec(), mol)
        }
        Basis::Mol => {
            let wt = convert(parts, Basis::Mol, Basis::Wt)?;
            (wt, parts.to_vec())
        }
    };
    let pred = predict_with_model(&mol_parts, Basis::Mol, custom_model);
    let fto = evaluate_fto_with_custom(&mol_parts, Basis::Mol, &pred, custom_patents);
    let batch_lines = calculate_batch_configured(&wt_parts, &batch_cfg)?;
    let total_batch_raw_g: f64 = batch_lines.iter().map(|b| b.mass * 1000.0).sum();
    let jacobian = compute_oxide_jacobian(&mol_parts, Basis::Mol);
    let active_model_id = custom_model
        .map(|m| m.model_id.clone())
        .unwrap_or_else(|| BUILTIN_MODEL_ID.to_string());

    let snap = AiBridgeSnapshot {
        // Millisecond resolution: second-resolution stamps made two analyses within one second
        // indistinguishable, so the GUI silently missed the second one.
        updated_at: chrono::Utc::now().format("%Y-%m-%d %H:%M:%S%.3f UTC").to_string(),
        rev: 0,
        source_agent: source_agent.to_string(),
        action_summary: action_summary.to_string(),
        active_model_id,
        id: anonymize_text(id),
        name: anonymize_text(name),
        basis: basis.as_str().to_string(),
        spec_wt: format_components(&wt_parts),
        spec_mol: format_components(&mol_parts),
        wt_components: wt_parts,
        mol_components: mol_parts,
        prediction: pred,
        evaluated_patents_total: fto.results.len(),
        fto_high_risk: fto.high_risk_count,
        fto_watch: fto.watch_count,
        fto_borderline: fto.borderline_count,
        fto_clear: fto.clear_count,
        fto_expired: fto.expired_count,
        batch_config: batch_cfg,
        batch_lines,
        total_batch_raw_g,
        sensitivity_jacobian: jacobian,
    };
    Ok((snap, fto))
}

/// Distinct claim sets in an FTO scan (an approved ingested version replaces the built-in one).
fn evaluated_patent_count(custom: &[crate::domain::design::PatentClaimRecord]) -> usize {
    let builtin = &fto_bundle().patents;
    if !crate::domain::design::builtin_patent_scan() {
        return custom.len();
    }
    builtin.len()
        + custom
            .iter()
            .filter(|c| !builtin.iter().any(|b| b.patent_id.eq_ignore_ascii_case(&c.patent_id)))
            .count()
}

/// What the FTO scan covers right now (shown by `status`, `list_sources` and `analyze` callers).
fn scan_scope_json(db: &DatabaseService) -> Value {
    let list = db.list_sources(Some("patent")).unwrap_or_default();
    let extra: Vec<&str> = list
        .iter()
        .filter(|s| s.active && s.origin == "loaded")
        .map(|s| s.source_id.as_str())
        .collect();
    let ingested = db.custom_patents().map(|v| v.len()).unwrap_or(0);
    let scanned = db.scan_patents().unwrap_or_default();
    json!({
        "builtin_patents": db.builtin_patents_active(),
        "ingested_patents": ingested,
        "patent_sources": extra,
        "claim_sets_scanned": evaluated_patent_count(&scanned),
        "note": "the scan covers exactly these claim sets; say so when reporting an FTO result",
    })
}

/// One line per source for `status`.
fn sources_brief(db: &DatabaseService) -> Value {
    let list = db.list_sources(None).unwrap_or_default();
    json!({
        "active_glass_sources": list.iter().filter(|s| s.kind == "glass" && s.active).map(|s| s.source_id.as_str()).collect::<Vec<_>>(),
        "active_patent_sources": list.iter().filter(|s| s.kind == "patent" && s.active).map(|s| s.source_id.as_str()).collect::<Vec<_>>(),
        "loaded_sources": list.iter().filter(|s| s.origin == "loaded").count(),
        "scan_scope": scan_scope_json(db),
        "hint": "action 'list_sources' shows every source; only 'verified' sources are active by default",
    })
}

/// A free file name in `dir` (never overwrites a template the person already edited).
fn free_file_name(dir: &std::path::Path, name: &str) -> std::path::PathBuf {
    let p = std::path::Path::new(name);
    let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("template");
    let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("txt");
    let mut cand = dir.join(name);
    let mut n = 2;
    while cand.exists() {
        cand = dir.join(format!("{stem}_{n}.{ext}"));
        n += 1;
    }
    cand
}

/// Strict basis parsing: an unknown unit is an error, never silently mol%.
fn parse_basis(raw: Option<&str>) -> Result<Basis> {
    match raw.unwrap_or("mol%").trim().to_ascii_lowercase().as_str() {
        "mol" | "mol%" | "mole" | "mole%" => Ok(Basis::Mol),
        "wt" | "wt%" | "wt.%" | "weight" | "weight%" => Ok(Basis::Wt),
        other => bail!("Unknown basis '{other}': use \"mol%\" or \"wt%\" (the unit is never guessed)."),
    }
}

pub const BATCH_KG_RANGE: (f64, f64) = (0.05, 100_000.0);
pub const B2O3_RETENTION_RANGE: (f64, f64) = (0.50, 1.00);

/// Batch inputs outside the supported range are rejected instead of being clamped silently.
fn validate_batch_req(req: &AiCommandRequest) -> Result<()> {
    if let Some(k) = req.batch_kg {
        if !k.is_finite() || k < BATCH_KG_RANGE.0 || k > BATCH_KG_RANGE.1 {
            bail!("batch_kg={k} is outside the supported range {}–{} kg.", BATCH_KG_RANGE.0, BATCH_KG_RANGE.1);
        }
    }
    if let Some(r) = req.b2o3_retention {
        if !r.is_finite() || r < B2O3_RETENTION_RANGE.0 || r > B2O3_RETENTION_RANGE.1 {
            bail!(
                "b2o3_retention={r} is outside the supported range {}–{} (fraction of B2O3 kept in the melt).",
                B2O3_RETENTION_RANGE.0, B2O3_RETENTION_RANGE.1
            );
        }
    }
    Ok(())
}

/// Checks a composition string before it is normalised. Duplicate oxides are an error (the
/// old code merged them silently); an entered total away from 100 is reported, not hidden.
pub fn check_composition_input(spec: &str) -> Result<Vec<String>> {
    let raw = crate::domain::composition::parse_components_raw(spec)?;
    let mut seen = std::collections::HashSet::new();
    for c in &raw {
        if !seen.insert(c.oxide.clone()) {
            bail!("Oxide {} is listed more than once; give each oxide a single value.", c.oxide);
        }
    }
    let total: f64 = raw.iter().map(|c| c.amount).sum();
    let mut notes = Vec::new();
    if (total - 100.0).abs() > 0.5 {
        notes.push(format!(
            "Entered total is {total:.2}%, not 100%: the values were rescaled proportionally to 100% before \
             prediction. Check the input if that was not intended."
        ));
    }
    Ok(notes)
}

/// Reported property values must be physically plausible; predictions never belong here.
pub fn reported_property_problems(
    density: Option<f64>,
    young_modulus: Option<f64>,
    strain_point: Option<f64>,
    cte: Option<f64>,
    liquidus: Option<f64>,
) -> Vec<String> {
    let checks: [(&str, Option<f64>, f64, f64); 5] = [
        ("density", density, 1.0, 8.0),
        ("young_modulus", young_modulus, 10.0, 200.0),
        ("strain_point", strain_point, 200.0, 1000.0),
        ("cte", cte, 0.0, 200.0),
        ("liquidus", liquidus, 400.0, 2000.0),
    ];
    checks
        .into_iter()
        .filter_map(|(name, v, lo, hi)| {
            let v = v?;
            (!v.is_finite() || v < lo || v > hi).then(|| {
                format!("{name}={v} is outside the plausible range {lo}–{hi}; only reported or measured values may be stored.")
            })
        })
        .collect()
}

fn validate_reported_properties(req: &AiCommandRequest) -> Result<()> {
    let p = reported_property_problems(req.density, req.young_modulus, req.tg, req.cte, req.liquidus);
    if let Some(first) = p.into_iter().next() {
        bail!("{first}");
    }
    Ok(())
}

fn build_batch_cfg_from_req(req: &AiCommandRequest) -> BatchConfig {
    let mut cfg = BatchConfig {
        glass_mass_kg: req.batch_kg.unwrap_or(0.5).clamp(BATCH_KG_RANGE.0, BATCH_KG_RANGE.1),
        b2o3_retention: req.b2o3_retention.unwrap_or(0.95).clamp(B2O3_RETENTION_RANGE.0, B2O3_RETENTION_RANGE.1),
        use_hydrated_alumina: req.use_hydrated_alumina.unwrap_or(false),
        ..BatchConfig::default()
    };
    if cfg.use_hydrated_alumina {
        cfg.apply_source_override("Al2O3", "Al(OH)3");
    }
    if let Some(s) = &req.b_source { cfg.apply_source_override("B2O3", s); }
    if let Some(s) = &req.al_source { cfg.apply_source_override("Al2O3", s); }
    if let Some(s) = &req.mg_source { cfg.apply_source_override("MgO", s); }
    if let Some(s) = &req.ca_source { cfg.apply_source_override("CaO", s); }
    if let Some(s) = &req.sr_source { cfg.apply_source_override("SrO", s); }
    if let Some(s) = &req.ba_source { cfg.apply_source_override("BaO", s); }
    if let Some(s) = &req.na_source { cfg.apply_source_override("Na2O", s); }
    if let Some(s) = &req.k_source { cfg.apply_source_override("K2O", s); }
    if let Some(s) = &req.li_source { cfg.apply_source_override("Li2O", s); }
    if let Some(s) = &req.p_source { cfg.apply_source_override("P2O5", s); }
    if let Some(s) = &req.fining_source { cfg.apply_source_override("SnO2", s); }
    if let Some(map) = &req.raw_materials {
        cfg.apply_map(map);
    }
    cfg
}

fn format_batch_with_grams(lines: &[BatchLine]) -> Vec<Value> {
    lines
        .iter()
        .map(|b| {
            json!({
                "oxide": b.oxide,
                "formula_code": b.formula_code,
                "raw_material": b.raw_material,
                "mass_kg": (b.mass * 10000.0).round() / 10000.0,
                "mass_g": (b.mass * 10000.0).round() / 10.0,
                "oxide_mass_kg": (b.oxide_mass * 10000.0).round() / 10000.0,
                "loi_kg": (b.loi * 10000.0).round() / 10000.0,
            })
        })
        .collect()
}

/// Executes any structured `AiCommandRequest` against the ML/FTO/Batch/Patent/Model engine and DuckDB.
pub fn execute_ai_command(
    req: &AiCommandRequest,
    db: &DatabaseService,
    shared: Option<&Arc<Mutex<Option<AiBridgeSnapshot>>>>,
) -> Result<Value> {
    // Seed benchmark presets once per process. Running this on every command re-created deleted
    // presets (silently defeating delete/undo) and re-scanned the whole compositions table.
    static BOOTSTRAPPED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !BOOTSTRAPPED.swap(true, std::sync::atomic::Ordering::SeqCst) {
        let _ = db.bootstrap_workbench();
    }
    let agent_name = req.agent.as_deref().unwrap_or("AI-Agent");
    // The FTO scan uses the built-in claim sets (when that source is active), ingested claim sets
    // and every active patent source. `custom_patents` below is therefore the *scan list*.
    db.apply_scan_scope();
    let custom_patents = db.scan_patents().unwrap_or_default();

    // Resolve active or requested custom model
    let custom_model: Option<CustomTrainedModel> = if let Some(mid) = &req.model_id {
        if mid == BUILTIN_MODEL_ID || mid.eq_ignore_ascii_case("builtin") || mid.eq_ignore_ascii_case("default") {
            None
        } else {
            db.trained_models()
                .unwrap_or_default()
                .into_iter()
                .find(|m| m.model_id.eq_ignore_ascii_case(mid))
        }
    } else {
        db.get_active_custom_model()
    };

    match req.action.trim().to_ascii_lowercase().as_str() {
        "" | "schema" | "help" => Ok(json!({"status": "ok", "message": "Use the engine `schema` action (gew ai schema)."})),
        "status" => {
            let active_model_id = db.get_active_model_id();
            if let Some(lock) = shared {
                if let Ok(guard) = lock.lock() {
                    if let Some(snap) = guard.as_ref() {
                        return Ok(json!({
                            "status": "ok",
                            "version": "GEW v4.0",
                            "bridge_port": DEFAULT_AI_PORT,
                            "active_model_id": active_model_id,
                            "custom_patents_count": custom_patents.len(),
                            "evaluated_patents_total": evaluated_patent_count(&custom_patents),
                            "database": db.unified_summary(),
                            "data_sources": sources_brief(db),
                            "active_snapshot": snap,
                        }));
                    }
                }
            }
            if let Some(snap) = load_bridge_snapshot(&db.path) {
                Ok(json!({
                    "status": "ok",
                    "version": "GEW v4.0",
                    "bridge_port": DEFAULT_AI_PORT,
                    "active_model_id": active_model_id,
                    "custom_patents_count": custom_patents.len(),
                    "evaluated_patents_total": evaluated_patent_count(&custom_patents),
                    "database": db.unified_summary(),
                            "data_sources": sources_brief(db),
                    "active_snapshot": snap,
                }))
            } else {
                // Build the default reference-formula snapshot if none exists yet
                let p0 = &COMMERCIAL_PRESETS[0];
                let (snap, _) = build_snapshot_from_parts(
                    p0.code,
                    p0.label,
                    &p0.to_components(),
                    Basis::Mol,
                    BatchConfig::default(),
                    "Default-Init",
                    "Initial reference formula",
                    custom_model.as_ref(),
                    &custom_patents,
                )?;
                Ok(json!({
                    "status": "ok",
                    "version": "GEW v4.0",
                    "bridge_port": DEFAULT_AI_PORT,
                    "active_model_id": active_model_id,
                    "custom_patents_count": custom_patents.len(),
                    "evaluated_patents_total": evaluated_patent_count(&custom_patents),
                    "database": db.unified_summary(),
                            "data_sources": sources_brief(db),
                    "active_snapshot": snap,
                }))
            }
        }
        "presets" | "list_presets" => {
            let db_comps = db.compositions().unwrap_or_default();
            let mut list = Vec::new();
            for p in COMMERCIAL_PRESETS {
                // If user updated this preset in DuckDB, use the updated components
                let mol = if let Some(saved) = db_comps.iter().find(|c| c.id == p.code) {
                    convert(&saved.components, saved.basis, Basis::Mol)
                        .unwrap_or_else(|_| p.to_components())
                } else {
                    p.to_components()
                };
                let wt = convert(&mol, Basis::Mol, Basis::Wt).unwrap_or_else(|_| mol.clone());
                let pred = predict_with_model(&mol, Basis::Mol, custom_model.as_ref());
                let fto = evaluate_fto_with_custom(&mol, Basis::Mol, &pred, &custom_patents);
                list.push(json!({
                    "code": p.code,
                    "label": p.label,
                    "brand_code": p.manufacturer,
                    "application": p.application,
                    "spec_mol": format_components(&mol),
                    "spec_wt": format_components(&wt),
                    "young_modulus_gpa": pred.young_modulus,
                    "strain_point_c": pred.strain_point_c,
                    "cte_10e7": pred.cte,
                    "density_g_cm3": pred.density,
                    "liquidus_c": pred.liquidus,
                    "ro_over_al2o3_mol": pred.features.ro_over_al2o3_mol,
                    "fto_high_risk": fto.high_risk_count,
                    "fto_watch": fto.watch_count,
                    "fto_borderline": fto.borderline_count,
                }));
            }
            Ok(json!({
                "status": "ok",
                "active_model_id": custom_model.as_ref().map_or(BUILTIN_MODEL_ID, |m| m.model_id.as_str()),
                "count": list.len(),
                "presets": list
            }))
        }
        "analyze" | "predict" | "set_gui" | "evaluate" => {
            let spec = req.spec.as_deref().ok_or_else(|| {
                anyhow::anyhow!(
                    "Missing 'spec' (or 'formula') field, e.g. 'SiO2:67, Al2O3:16, B2O3:5, MgO:6, CaO:4, BaO:2'"
                )
            })?;
            let basis = parse_basis(req.basis.as_deref())?;
            validate_batch_req(req)?;
            let input_notices = check_composition_input(spec)?;
            let raw_parts = parse_components(spec)?;
            let parts = if req.integer_only.unwrap_or(false) {
                round_components_to_integers(&raw_parts)?
            } else {
                raw_parts
            };
            let id = req.id.as_deref().unwrap_or("AI-GLASS-01");
            let name = req.name.as_deref().unwrap_or("AI Formula");
            let batch_cfg = build_batch_cfg_from_req(req);
            let summary = format!("{agent_name} analyzed [{id}] ({})", basis.as_str());
            let (snap, fto) = build_snapshot_from_parts(
                id,
                name,
                &parts,
                basis,
                batch_cfg,
                agent_name,
                &summary,
                custom_model.as_ref(),
                &custom_patents,
            )?;

            if req.save_to_db.unwrap_or(true) {
                let comp = Composition {
                    id: snap.id.clone(),
                    name: snap.name.clone(),
                    source: format!("AI Agent ({agent_name})"),
                    source_kind: "ai_agent".into(),
                    basis: Basis::Mol,
                    components: snap.mol_components.clone(),
                    // Predictions are not data: stored separately as kind='predicted'.
                    density: None,
                    young_modulus: None,
                    strain_point: None,
                    cte: None,
                    liquidus: None,
                    notes: format!(
                        "AI ({agent_name}) · predicted E={:.2} GPa, Ts={:.1}°C, CTE={:.2}",
                        snap.prediction.young_modulus,
                        snap.prediction.strain_point_c,
                        snap.prediction.cte
                    ),
                    patent_id: None,
                };
                if let Ok(stored) = db.save_composition(&comp) {
                    let _ = db.save_predictions(&stored, &snap.prediction, &db.get_active_model_id());
                }
            }

            if req.sync_gui.unwrap_or(true) {
                save_bridge_snapshot(&db.path, &snap);
                if let Some(lock) = shared {
                    if let Ok(mut guard) = lock.lock() {
                        *guard = Some(snap.clone());
                    }
                }
            }

            let all_patents: Vec<Value> = fto
                .results
                .iter()
                .map(|r| {
                    json!({
                        "patent_id": r.patent_id,
                        "brand_code": r.manufacturer_group,
                        "family_group": r.family_group,
                        "verdict": r.verdict.short_badge(),
                        "safe_harbors": r.safe_harbors,
                        "property_escapes": r.property_escapes,
                    })
                })
                .collect();
            let top_patents: Vec<Value> = all_patents.iter().take(15).cloned().collect();
            let batch_with_grams = format_batch_with_grams(&snap.batch_lines);

            Ok(json!({
                "status": "ok",
                "synced_to_gui": req.sync_gui.unwrap_or(true),
                "saved_to_db": req.save_to_db.unwrap_or(true),
                "active_model_id": snap.active_model_id,
                "evaluated_patents_total": fto.results.len(),
                "glass_family": classify_glass_family(&snap.mol_components),
                "input_notices": input_notices,
                "batch_summary": {
                    "target_glass_kg": batch_cfg.glass_mass_kg,
                    "target_glass_g": batch_cfg.glass_mass_kg * 1000.0,
                    "b2o3_retention": batch_cfg.b2o3_retention,
                    "total_raw_batch_g": (snap.total_batch_raw_g * 10.0).round() / 10.0,
                    "compatibility_warnings": validate_batch_sources(&snap.mol_components, &batch_cfg),
                    "lines": batch_with_grams,
                },
                "snapshot": snap,
                "fto_top_patents": top_patents,
                "fto_all_patents": all_patents,
            }))
        }
        "inverse_design" | "design" | "search" => {
            let target = Target {
                min_modulus: req.min_modulus.unwrap_or(78.0),
                min_strain_point: req.min_strain_point.unwrap_or(705.0),
                max_cte: req.max_cte.unwrap_or(38.0),
                max_liquidus: req.max_liquidus.unwrap_or(1230.0),
                require_fto_clear: req.require_fto_clear.unwrap_or(true),
            };
            let top_k = req.top_k.unwrap_or(10).clamp(1, 50);
            let candidates = generate_candidates_with_context(
                &target,
                top_k,
                custom_model.as_ref(),
                &custom_patents,
            );

            validate_batch_req(req)?;
            let batch_cfg = build_batch_cfg_from_req(req);

            // A candidate list is not a success: say which candidates actually meet the targets.
            let meets = |c: &crate::domain::design::Candidate| {
                c.prediction.young_modulus >= target.min_modulus
                    && c.prediction.strain_point_c >= target.min_strain_point
                    && c.prediction.cte <= target.max_cte
                    && c.prediction.liquidus <= target.max_liquidus
            };
            let targets_met_count = candidates.iter().filter(|c| meets(c)).count();
            let top1_meets = candidates.first().map(|c| meets(c)).unwrap_or(false);

            let mut top1_batch_json = Value::Null;
            if let Some(best) = candidates.first().filter(|_| top1_meets) {
                let summary = format!(
                    "{agent_name} inverse design (E>={:.1}, Ts>={:.0}) -> Top: {}",
                    target.min_modulus, target.min_strain_point, best.name
                );
                if let Ok((snap, _)) = build_snapshot_from_parts(
                    req.id.as_deref().unwrap_or(&best.name),
                    req.name.as_deref().unwrap_or(&format!("{} (Inverse Design #1)", best.name)),
                    &best.components,
                    Basis::Mol,
                    batch_cfg,
                    agent_name,
                    &summary,
                    custom_model.as_ref(),
                    &custom_patents,
                ) {
                    top1_batch_json = json!({
                        "formula_id": snap.id,
                        "id": snap.id,
                        "spec_mol": snap.spec_mol,
                        "spec_wt": snap.spec_wt,
                        "target_glass_kg": batch_cfg.glass_mass_kg,
                        "b2o3_retention": batch_cfg.b2o3_retention,
                        "total_raw_batch_g": (snap.total_batch_raw_g * 10.0).round() / 10.0,
                        "young_modulus": snap.prediction.young_modulus,
                        "young_modulus_gpa": snap.prediction.young_modulus,
                        "strain_point_c": snap.prediction.strain_point_c,
                        "tg": snap.prediction.strain_point_c,
                        "cte": snap.prediction.cte,
                        "cte_10e7": snap.prediction.cte,
                        "density": snap.prediction.density,
                        "density_g_cm3": snap.prediction.density,
                        "liquidus": snap.prediction.liquidus,
                        "liquidus_c": snap.prediction.liquidus,
                        "fto_high_risk": snap.fto_high_risk,
                        "prediction": {
                            "young_modulus": snap.prediction.young_modulus,
                            "young_modulus_gpa": snap.prediction.young_modulus,
                            "strain_point_c": snap.prediction.strain_point_c,
                            "tg": snap.prediction.strain_point_c,
                            "cte": snap.prediction.cte,
                            "cte_10e7": snap.prediction.cte,
                            "density": snap.prediction.density,
                            "density_g_cm3": snap.prediction.density,
                            "liquidus": snap.prediction.liquidus,
                            "liquidus_c": snap.prediction.liquidus,
                            "ro_over_al2o3_mol": snap.prediction.features.ro_over_al2o3_mol,
                        },
                        "lines": format_batch_with_grams(&snap.batch_lines),
                    });
                    if req.sync_gui.unwrap_or(true) {
                        save_bridge_snapshot(&db.path, &snap);
                        if let Some(lock) = shared {
                            if let Ok(mut guard) = lock.lock() {
                                *guard = Some(snap);
                            }
                        }
                    }
                }
            }

            let formatted_cands: Vec<Value> = candidates
                .iter()
                .map(|c| {
                    json!({
                        "name": c.name,
                        "id": c.name,
                        "score": (c.score * 100.0).round() / 100.0,
                        "spec_mol": format_components(&c.components),
                        "spec": format_components(&c.components),
                        "young_modulus": c.prediction.young_modulus,
                        "young_modulus_gpa": c.prediction.young_modulus,
                        "strain_point_c": c.prediction.strain_point_c,
                        "tg": c.prediction.strain_point_c,
                        "cte": c.prediction.cte,
                        "cte_10e7": c.prediction.cte,
                        "density": c.prediction.density,
                        "density_g_cm3": c.prediction.density,
                        "liquidus": c.prediction.liquidus,
                        "liquidus_c": c.prediction.liquidus,
                        "ro_over_al2o3_mol": c.prediction.features.ro_over_al2o3_mol,
                        "fto_high_risk_or_watch": c.fto_high_risk_count,
                        "fto_borderline": c.fto_borderline_count,
                        "key_safe_harbor": c.key_safe_harbor,
                        "meets_targets": meets(c),
                    })
                })
                .collect();

            let no_match_note = if targets_met_count == 0 {
                Some("No candidate meets all targets (E, strain point, CTE, liquidus). The list shows the closest ones; nothing was pushed to the window.")
            } else {
                None
            };
            Ok(json!({
                "status": "ok",
                "active_model_id": custom_model.as_ref().map_or(BUILTIN_MODEL_ID, |m| m.model_id.as_str()),
                "synced_top1_to_gui": req.sync_gui.unwrap_or(true) && top1_meets,
                "targets_met_count": targets_met_count,
                "no_candidate_meets_targets": targets_met_count == 0,
                "note": no_match_note,
                "target": target,
                "candidates_returned": formatted_cands.len(),
                "candidates": formatted_cands,
                "top1_batch_recipe": top1_batch_json,
            }))
        }
        "auto_tune" | "tune" | "optimize" | "modify" | "fix_fto" => {
            // 1. Determine base composition: either `req.spec`, or current GUI active snapshot, or the first reference formula
            let (base_parts, base_basis, base_id) = if let Some(s) = &req.spec {
                let b = parse_basis(req.basis.as_deref())?;
                validate_batch_req(req)?;
                (parse_components(s)?, b, req.id.clone().unwrap_or_else(|| "AI-TUNED".into()))
            } else if let Some(snap) = shared
                .and_then(|l| l.lock().ok().and_then(|g| g.clone()))
                .or_else(|| load_bridge_snapshot(&db.path))
            {
                (snap.mol_components, Basis::Mol, format!("{}-TUNED", snap.id))
            } else {
                let p0 = &COMMERCIAL_PRESETS[0];
                (p0.to_components(), Basis::Mol, "AF-REF-1-TUNED".into())
            };

            let delta_e = req.delta_modulus.unwrap_or(2.0);
            let avoid = req
                .avoid_brands
                .clone()
                .unwrap_or_else(|| vec!["C".into(), "N".into()]);
            let int_only = req.integer_only.unwrap_or(true);

            let outcome = auto_tune_formula(
                &base_parts,
                base_basis,
                delta_e,
                req.target_modulus,
                req.max_cte,
                req.max_liquidus,
                req.min_strain_point,
                &avoid,
                int_only,
                custom_model.as_ref(),
                &custom_patents,
            )?;

            let final_id = req.id.as_deref().unwrap_or(&base_id);
            let final_name = req
                .name
                .as_deref()
                .unwrap_or("AI Auto-Tuned FTO-Safe Formula");
            let batch_cfg = build_batch_cfg_from_req(req);
            let summary = format!(
                "{agent_name} auto-tuned [{final_id}]: E {:.2} -> {:.2} GPa ({})",
                outcome.base_prediction.young_modulus,
                outcome.tuned_prediction.young_modulus,
                outcome.oxide_changes_summary
            );
            let (snap, fto) = build_snapshot_from_parts(
                final_id,
                final_name,
                &outcome.tuned_components_mol,
                Basis::Mol,
                batch_cfg,
                agent_name,
                &summary,
                custom_model.as_ref(),
                &custom_patents,
            )?;

            if req.save_to_db.unwrap_or(true) {
                let saved = db.save_composition(&Composition {
                    id: snap.id.clone(),
                    name: snap.name.clone(),
                    source: format!("AI Auto-Tune ({agent_name})"),
                    source_kind: "ai_agent".into(),
                    basis: Basis::Mol,
                    components: snap.mol_components.clone(),
                    density: None,
                    young_modulus: None,
                    strain_point: None,
                    cte: None,
                    liquidus: None,
                    notes: outcome.oxide_changes_summary.clone(),
                    patent_id: None,
                });
                if let Ok(stored) = saved {
                    let _ = db.save_predictions(&stored, &snap.prediction, &db.get_active_model_id());
                }
            }

            if req.sync_gui.unwrap_or(true) {
                save_bridge_snapshot(&db.path, &snap);
                if let Some(lock) = shared {
                    if let Ok(mut guard) = lock.lock() {
                        *guard = Some(snap.clone());
                    }
                }
            }

            Ok(json!({
                "status": "ok",
                "synced_to_gui": req.sync_gui.unwrap_or(true),
                "avoid_brands_requested": avoid,
                "avoid_brands_high_risk_after_tune": outcome.avoided_brands_high_risk,
                "oxide_changes_summary": outcome.oxide_changes_summary,
                "before": {
                    "spec_mol": outcome.base_spec_mol,
                    "spec": outcome.base_spec_mol,
                    "young_modulus": outcome.base_prediction.young_modulus,
                    "young_modulus_gpa": outcome.base_prediction.young_modulus,
                    "strain_point_c": outcome.base_prediction.strain_point_c,
                    "tg": outcome.base_prediction.strain_point_c,
                    "cte": outcome.base_prediction.cte,
                    "cte_10e7": outcome.base_prediction.cte,
                    "density": outcome.base_prediction.density,
                    "density_g_cm3": outcome.base_prediction.density,
                    "liquidus": outcome.base_prediction.liquidus,
                    "liquidus_c": outcome.base_prediction.liquidus,
                    "fto_high_risk": outcome.base_fto_high_risk,
                },
                "after": {
                    "id": snap.id,
                    "spec_mol": outcome.tuned_spec_mol,
                    "spec": outcome.tuned_spec_mol,
                    "young_modulus": outcome.tuned_prediction.young_modulus,
                    "young_modulus_gpa": outcome.tuned_prediction.young_modulus,
                    "delta_modulus": outcome.tuned_prediction.young_modulus - outcome.base_prediction.young_modulus,
                    "delta_modulus_gpa": outcome.tuned_prediction.young_modulus - outcome.base_prediction.young_modulus,
                    "strain_point_c": outcome.tuned_prediction.strain_point_c,
                    "tg": outcome.tuned_prediction.strain_point_c,
                    "cte": outcome.tuned_prediction.cte,
                    "cte_10e7": outcome.tuned_prediction.cte,
                    "density": outcome.tuned_prediction.density,
                    "density_g_cm3": outcome.tuned_prediction.density,
                    "liquidus": outcome.tuned_prediction.liquidus,
                    "liquidus_c": outcome.tuned_prediction.liquidus,
                    "fto_high_risk": fto.high_risk_count,
                    "fto_high_risk_total": fto.high_risk_count,
                },
                "batch_summary": {
                    "target_glass_kg": batch_cfg.glass_mass_kg,
                    "b2o3_retention": batch_cfg.b2o3_retention,
                    "total_raw_batch_g": (snap.total_batch_raw_g * 10.0).round() / 10.0,
                    "lines": format_batch_with_grams(&snap.batch_lines),
                },
                "snapshot": snap,
            }))
        }
        "sweep" | "sensitivity" => {
            let spec_str = if let Some(s) = &req.spec {
                s.clone()
            } else if let Some(snap) = shared
                .and_then(|l| l.lock().ok().and_then(|g| g.clone()))
                .or_else(|| load_bridge_snapshot(&db.path))
            {
                snap.spec_mol
            } else {
                COMMERCIAL_PRESETS[0].spec.to_string()
            };
            let basis = parse_basis(req.basis.as_deref())?;
            let oxide_in = req.oxide.as_deref().unwrap_or("Al2O3");
            if crate::domain::composition::molecular_weight(oxide_in).is_none() {
                bail!("Unsupported oxide '{oxide_in}' for sweep.");
            }
            let oxide = oxide_in;
            let span = req.span.unwrap_or(4.0);
            if !span.is_finite() || !(0.5..=10.0).contains(&span) {
                bail!("span={span} is outside the supported range 0.5–10 mol%.");
            }
            let parts = parse_components(&spec_str)?;
            let pts = sweep_oxide_sensitivity(&parts, basis, oxide, span, 17);

            // Compute exact least-squares linear slope per +1.0 mol% so weak AI doesn't need to do math
            let n = pts.len() as f64;
            let mean_x = pts.iter().map(|p| p.delta_mol).sum::<f64>() / n.max(1.0);
            let var_x = pts
                .iter()
                .map(|p| (p.delta_mol - mean_x).powi(2))
                .sum::<f64>()
                .max(1e-9);
            let calc_slope = |f: fn(&Prediction) -> f64| -> f64 {
                let mean_y = pts.iter().map(|p| f(&p.prediction)).sum::<f64>() / n.max(1.0);
                let cov = pts
                    .iter()
                    .map(|p| (p.delta_mol - mean_x) * (f(&p.prediction) - mean_y))
                    .sum::<f64>();
                (cov / var_x * 1000.0).round() / 1000.0
            };

            let rows: Vec<Value> = pts
                .iter()
                .map(|sp| {
                    json!({
                        "delta_mol": sp.delta_mol,
                        "oxide_mol": sp.oxide_mol,
                        "young_modulus_gpa": sp.prediction.young_modulus,
                        "strain_point_c": sp.prediction.strain_point_c,
                        "cte_10e7": sp.prediction.cte,
                        "density_g_cm3": sp.prediction.density,
                        "liquidus_c": sp.prediction.liquidus,
                    })
                })
                .collect();

            Ok(json!({
                "status": "ok",
                "oxide": oxide,
                "base_spec": spec_str,
                "half_span_mol": span,
                "slope_per_1mol": {
                    "d_young_modulus_gpa": calc_slope(|p| p.young_modulus),
                    "d_strain_point_c": calc_slope(|p| p.strain_point_c),
                    "d_cte_10e7": calc_slope(|p| p.cte),
                    "d_density_g_cm3": calc_slope(|p| p.density),
                    "d_liquidus_c": calc_slope(|p| p.liquidus),
                },
                "points": rows,
            }))
        }
        "ingest_patent" | "parse_patent" | "add_patent" | "import_patent" => {
            let mut text_content = req.raw_text.clone().unwrap_or_default();
            if let Some(fp) = &req.file_path {
                if !fp.trim().is_empty() {
                    let loaded = std::fs::read_to_string(fp.trim())
                        .map_err(|e| anyhow::anyhow!("無法讀取專利文字檔 '{}': {e}", fp))?;
                    if text_content.is_empty() {
                        text_content = loaded;
                    } else {
                        text_content.push('\n');
                        text_content.push_str(&loaded);
                    }
                }
            }

            let mut parsed = parse_patent_text(
                &text_content,
                req.patent_id.as_deref(),
                req.brand_code.as_deref(),
                req.name.as_deref(),
            );

            // Merge any explicitly provided JSON fields (`oxide_bounds`, `relational_constraints`, `property_bounds`, `expiry_date`)
            if let Some(ob) = &req.oxide_bounds {
                for (k, v) in ob {
                    parsed.patent_claim.oxide_bounds.insert(k.clone(), *v);
                }
            }
            if let Some(rc) = &req.relational_constraints {
                parsed.patent_claim.relational_constraints.extend(rc.clone());
            }
            if let Some(pb) = &req.property_bounds {
                for (k, v) in pb {
                    parsed.patent_claim.property_bounds.insert(k.clone(), v.clone());
                }
            }
            if let Some(exp) = &req.expiry_date {
                parsed.patent_claim.expiry_date = exp.clone();
            }

            if req.expiry_date.is_none() && parsed.patent_claim.expiry_date.is_empty() {
                parsed.warnings.push("expiry_date not given: expiry is not checked for this claim set".into());
            }
            let replaces_builtin = fto_bundle()
                .patents
                .iter()
                .any(|b| b.patent_id.eq_ignore_ascii_case(&parsed.patent_claim.patent_id));
            db.save_custom_patent(&parsed.patent_claim, &text_content)?;
            let mut saved_embodiments = Vec::new();
            let mut rejected_embodiments = Vec::new();
            for emb in &parsed.embodiments {
                match db.save_composition(emb) {
                    Ok(stored) => saved_embodiments.push(json!({
                        "id": stored,
                        "patent_id": emb.patent_id,
                        "basis": emb.basis.as_str(),
                        "spec_reported": format_components(&emb.components),
                        "reported_young_modulus_gpa": emb.young_modulus,
                        "reported_strain_point_c": emb.strain_point,
                        "reported_cte_10e7": emb.cte,
                        "reported_density_g_cm3": emb.density,
                        "reported_liquidus_c": emb.liquidus,
                    })),
                    Err(e) => rejected_embodiments.push(json!({"id": emb.id, "error": e.to_string()})),
                }
            }

            Ok(json!({
                "status": "ok",
                "summary": parsed.summary,
                "warnings": parsed.warnings,
                "stored_in": {
                    "patent": "patents / claims / claim_oxide_bounds / claim_relations / claim_property_bounds (origin='ingested')",
                    "examples": "glasses / glass_components / property_values (kind='reported')",
                    "views": ["patent_ranges", "composition_properties"],
                },
                "version": db.ingested_patent_version(&parsed.patent_claim.patent_id),
                "replaces_builtin_claim_set": replaces_builtin,
                "patent_claim": parsed.patent_claim,
                "embodiments_saved_count": saved_embodiments.len(),
                "embodiments": saved_embodiments,
                "embodiments_rejected": rejected_embodiments,
                "total_custom_patents_in_db": db.custom_patents().map(|v| v.len()).unwrap_or(0),
            }))
        }
        "list_patents" | "patents" => {
            let custom = db.custom_patents().unwrap_or_default();
            let builtin = &fto_bundle().patents;
            Ok(json!({
                "status": "ok",
                "builtin_patents_count": builtin.len(),
                "builtin_patent_ids": builtin.iter().map(|p| p.patent_id.as_str()).collect::<Vec<_>>(),
                "custom_patents_count": custom.len(),
                "total_evaluated_patents": evaluated_patent_count(&custom_patents),
                "claim_granularity": "one combined claim set per patent (not split per claim)",
                "scan_scope": scan_scope_json(db),
                "custom_patents": custom,
            }))
        }
        "delete_patent" => {
            let pid = req
                .patent_id
                .as_deref()
                .or(req.id.as_deref())
                .ok_or_else(|| anyhow::anyhow!("Missing 'patent_id' to delete"))?;
            db.delete_custom_patent(pid)?;
            Ok(json!({
                "status": "ok",
                "deleted_patent_id": pid,
                "custom_patents_remaining": db.custom_patents().map(|v| v.len()).unwrap_or(0),
            }))
        }
        "upsert_glass" | "save_glass" | "update_preset" | "add_glass" | "update_data" => {
            let id = req
                .id
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("Missing 'id' (e.g. 'AF-REF-1' or 'EXP-101')"))?;
            let spec = req.spec.as_deref().ok_or_else(|| {
                anyhow::anyhow!(
                    "Missing 'spec' (e.g. 'SiO2:69, Al2O3:10, B2O3:10, MgO:2, CaO:8, SrO:1')"
                )
            })?;
            let basis = parse_basis(req.basis.as_deref())?;
            validate_reported_properties(req)?;
            let input_notices = check_composition_input(spec)?;
            let raw_parts = parse_components(spec)?;
            // Stored exactly as sent unless the caller explicitly asks for integer rounding.
            let rounded = req.integer_only.unwrap_or(false);
            let parts = if rounded {
                round_components_to_integers(&raw_parts)?
            } else {
                raw_parts
            };
            let pred = predict_with_model(&parts, basis, custom_model.as_ref());
            let is_benchmark = COMMERCIAL_PRESETS.iter().any(|p| p.code == id);
            let comp = Composition {
                id: anonymize_text(id),
                name: anonymize_text(req.name.as_deref().unwrap_or(id)),
                source: if is_benchmark {
                    "Updated Benchmark".into()
                } else {
                    format!("Updated by {agent_name}")
                },
                source_kind: if is_benchmark {
                    "benchmark".into()
                } else {
                    "user_updated".into()
                },
                basis,
                components: parts.clone(),
                // Only values the caller supplied are stored (as reported data).
                density: req.density,
                young_modulus: req.young_modulus,
                strain_point: req.tg,
                cte: req.cte,
                liquidus: req.liquidus,
                notes: req.notes.clone().unwrap_or_else(|| "Updated via AI/User DB API".into()),
                patent_id: None,
            };
            let stored_id = db.save_composition(&comp)?;
            let _ = db.save_predictions(&stored_id, &pred, &db.get_active_model_id());

            Ok(json!({
                "status": "ok",
                "saved_composition": {
                    "id": stored_id,
                    "name": comp.name,
                    "basis": comp.basis.as_str(),
                    "spec": format_components(&comp.components),
                    "rounded_to_integers": rounded,
                    "reported_young_modulus_gpa": comp.young_modulus,
                    "reported_strain_point_c": comp.strain_point,
                    "reported_cte_10e7": comp.cte,
                    "reported_density_g_cm3": comp.density,
                    "reported_liquidus_c": comp.liquidus,
                },
                "input_notices": input_notices,
                "prediction_stored_as": "property_values kind='predicted' (not used as data)",
                "predicted": {
                    "young_modulus_gpa": pred.young_modulus,
                    "strain_point_c": pred.strain_point_c,
                    "cte_10e7": pred.cte,
                    "density_g_cm3": pred.density,
                    "liquidus_c": pred.liquidus,
                },
            }))
        }
        "delete_glass" => {
            let id = req
                .id
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("Missing 'id' to delete"))?;
            db.delete_composition(id)?;
            Ok(json!({
                "status": "ok",
                "deleted_id": id,
            }))
        }
        "train_model" | "fit_model" | "retrain" => {
            // Which data trains the model: explicit `source_ids`; else, when the person activated
            // glass sources other than the default, those; else the legacy `training_source`.
            let explicit_ids = req.source_ids.clone().filter(|v| !v.is_empty());
            let active_ids = db.active_glass_source_ids().unwrap_or_default();
            let default_ids = vec![crate::db::SRC_BUILTIN_GLASSES.to_string()];
            let chosen: Option<Vec<String>> = match (&explicit_ids, req.training_source.as_deref()) {
                (Some(ids), _) => Some(ids.clone()),
                (None, Some(_)) => None,
                (None, None) if active_ids != default_ids => Some(active_ids.clone()),
                _ => None,
            };
            if chosen.as_ref().is_some_and(|c| c.is_empty()) {
                bail!("no glass source is active: activate one with set_source_active or pass source_ids");
            }
            let src_key_owned: String = match &chosen {
                Some(ids) => format!("sources:{}", ids.join("+")),
                None => req.training_source.clone().unwrap_or_else(|| "patents_and_lab".into()),
            };
            let src_key = src_key_owned.as_str();
            let is_sciglass = chosen.is_none() && src_key.to_ascii_lowercase().contains("sciglass");
            let model_id: String = req
                .model_id
                .clone()
                .or_else(|| req.id.clone())
                .unwrap_or_else(|| {
                    if chosen.is_some() {
                        "custom_sources_v1"
                    } else if is_sciglass {
                        "sciglass_model_v1"
                    } else {
                        "custom_glass_v1"
                    }
                    .to_string()
                });
            let model_name: String = req.name.clone().unwrap_or_else(|| match &chosen {
                Some(ids) => format!("自訓玻璃物性預測模型 (資料來源: {})", ids.join(", ")),
                None if is_sciglass => "SciGlass 國際資料庫訓練模型 (sciglass.feather)".to_string(),
                None => "自訓玻璃物性預測模型 (含最新專利與實驗數據)".to_string(),
            });
            let (records, source_reports): (Vec<crate::domain::composition::Composition>, Vec<Value>) = match &chosen {
                Some(ids) => db.training_from_sources(ids)?,
                None => (db.collect_training_compositions_with_source(src_key)?, Vec::new()),
            };
            let unverified_sources: Vec<String> = match &chosen {
                Some(ids) => ids
                    .iter()
                    .filter(|id| db.source(id).ok().flatten().map(|s| s.status != "verified").unwrap_or(true))
                    .cloned()
                    .collect(),
                None => Vec::new(),
            };
            let mut train_warnings: Vec<String> = Vec::new();
            if !unverified_sources.is_empty() {
                train_warnings.push(format!(
                    "trained on sources that are format-checked only (content not verified): {}",
                    unverified_sources.join(", ")
                ));
            }
            if source_reports.iter().any(|r| r["format"] == "sciglass_wide") {
                train_warnings.push(
                    "SciGlass rows are validated in groups of author+year (a proxy for the paper): the cv_r2 values are optimistic and NOT comparable with the patent-grouped cv_r2 of the built-in model; check the model on your own glasses before relying on it"
                        .into(),
                );
            }
            for rep in &source_reports {
                let n = rep["details"]["excluded_no_declared_basis"].as_i64().unwrap_or(0);
                if n > 0 {
                    train_warnings.push(format!(
                        "source '{}': {n} rows were left out because their basis (mol%/wt%) is not declared",
                        rep["source_id"].as_str().unwrap_or("?")
                    ));
                }
            }
            let desc: String = req.description.clone().unwrap_or_else(|| match &chosen {
                Some(ids) => format!(
                    "Trained on data sources: {}{}",
                    ids.join(", "),
                    if unverified_sources.is_empty() {
                        String::new()
                    } else {
                        format!(" (not verified: {})", unverified_sources.join(", "))
                    }
                ),
                None if is_sciglass => "Trained on SciGlass (sciglass.feather) oxide glass dataset in DuckDB".to_string(),
                None => "Trained on DuckDB compositions + patent embodiments + lab measurements".to_string(),
            });

            let trained = train_custom_model_with_source(&model_id, &model_name, &desc, src_key, &records)?;
            db.save_trained_model(&trained)?;

            let activate = req.activate.unwrap_or(true);
            if activate {
                let _ = db.set_active_model_id(&trained.model_id);
                // Recompute active snapshot under newly trained model so GUI & status reflect it immediately
                if let Some(prev) = shared
                    .and_then(|l| l.lock().ok().and_then(|g| g.clone()))
                    .or_else(|| load_bridge_snapshot(&db.path))
                {
                    if let Ok((new_snap, _)) = build_snapshot_from_parts(
                        &prev.id,
                        &prev.name,
                        &prev.mol_components,
                        Basis::Mol,
                        prev.batch_config,
                        agent_name,
                        &format!("Re-evaluated with trained model {}", trained.model_id),
                        Some(&trained),
                        &custom_patents,
                    ) {
                        save_bridge_snapshot(&db.path, &new_snap);
                        if let Some(lock) = shared {
                            if let Ok(mut guard) = lock.lock() {
                                *guard = Some(new_snap);
                            }
                        }
                    }
                }
            }

            let r2_e = (trained.cv_r2_e * 1000.0).round() / 1000.0;
            let r2_ts = (trained.cv_r2_ts * 1000.0).round() / 1000.0;
            let r2_cte = (trained.cv_r2_cte * 1000.0).round() / 1000.0;
            let r2_mean = ((r2_e + r2_ts + r2_cte) / 3.0 * 1000.0).round() / 1000.0;

            Ok(json!({
                "status": "ok",
                "activated": activate,
                "active_model_id": db.get_active_model_id(),
                "training_source": trained.training_source,
                "data_sources_used": source_reports,
                "unverified_sources": unverified_sources,
                "warnings": train_warnings,
                "trained_model": {
                    "model_id": trained.model_id,
                    "algorithm": "XGBoost (GBDT) + Ridge Ensemble",
                    "name": trained.name,
                    "training_source": trained.training_source,
                    "sample_count": trained.sample_count,
                    "r2": r2_mean,
                    "cv_r2_young_modulus": r2_e,
                    "cv_r2_strain_point": r2_ts,
                    "cv_r2_cte": r2_cte,
                    "cv": {
                        "young_modulus_r2": r2_e,
                        "strain_point_r2": r2_ts,
                        "cte_r2": r2_cte,
                        "r2_young_modulus": r2_e,
                        "r2_strain_point": r2_ts,
                        "r2_cte": r2_cte,
                        "mean_r2": r2_mean,
                    },
                    "cv_r2": {
                        "young_modulus": r2_e,
                        "strain_point_c": r2_ts,
                        "cte": r2_cte,
                        "mean": r2_mean,
                    },
                    "created_at": trained.created_at,
                }
            }))
        }
        "list_models" | "models" => {
            let active_id = db.get_active_model_id();
            let custom_list = db.trained_models().unwrap_or_default();
            // Every number below is read from the embedded bundle (written by the training script);
            // nothing is hard-coded. R² is patent-grouped cross-validation.
            let bundle = crate::domain::design::model_bundle();
            let r2_of = |k: &str| bundle.models.get(k).map_or(0.0, |m| m.cv_r2_ensemble);
            let (b_e, b_ts, b_cte) = (
                r2_of("youngs_modulus_GPa"),
                r2_of("strain_point_C"),
                r2_of("cte_10e7_per_C"),
            );
            let b_mean = (b_e + b_ts + b_cte) / 3.0;
            let mut per_property: Vec<(&String, serde_json::Value)> = bundle
                .models
                .iter()
                .map(|(k, m)| {
                    (
                        k,
                        json!({
                            "n_samples": m.n_samples,
                            "cv_r2": m.cv_r2_ensemble,
                            "cv_valid": m.cv_valid,
                            "cv_scheme": m.cv_scheme,
                            "cv_mae": m.cv_mae,
                            "cv_abs_err_q90": m.cv_abs_err_q90,
                            "train_range": [m.train_min, m.train_max],
                            "usable_as_constraint": m.cv_valid
                                && m.cv_r2_ensemble >= crate::domain::design::MIN_USABLE_CV_R2,
                        }),
                    )
                })
                .collect();
            per_property.sort_by(|a, b| a.0.cmp(b.0));
            let per_property: serde_json::Map<String, serde_json::Value> =
                per_property.into_iter().map(|(k, v)| (k.clone(), v)).collect();
            let mut models_out = vec![json!({
                "model_id": BUILTIN_MODEL_ID,
                "name": "內建預訓練三模型集成 (GBDT + MLP + Ridge)",
                "training_source": format!("builtin_{}_embodiments", bundle.dataset_rows),
                "sample_count": bundle.dataset_rows,
                "r2": b_mean,
                "cv_r2_young_modulus": b_e,
                "cv_r2_strain_point": b_ts,
                "cv_r2_cte": b_cte,
                "cv": {
                    "young_modulus_r2": b_e,
                    "strain_point_r2": b_ts,
                    "cte_r2": b_cte,
                    "r2_young_modulus": b_e,
                    "r2_strain_point": b_ts,
                    "r2_cte": b_cte,
                    "mean_r2": b_mean,
                },
                "cv_r2": {
                    "young_modulus": b_e,
                    "strain_point_c": b_ts,
                    "cte": b_cte,
                    "mean": b_mean,
                },
                "per_property": per_property,
                "validation": "patent-grouped cross-validation; see per_property[*].cv_valid and training/TRAINING_REPORT.md",
                "is_active": active_id == BUILTIN_MODEL_ID,
            })];
            for cm in custom_list {
                let r2_e = (cm.cv_r2_e * 1000.0).round() / 1000.0;
                let r2_ts = (cm.cv_r2_ts * 1000.0).round() / 1000.0;
                let r2_cte = (cm.cv_r2_cte * 1000.0).round() / 1000.0;
                let r2_mean = ((r2_e + r2_ts + r2_cte) / 3.0 * 1000.0).round() / 1000.0;
                models_out.push(json!({
                    "model_id": cm.model_id,
                    "name": cm.name,
                    "algorithm": "XGBoost (GBDT) + Ridge Ensemble",
                    "description": cm.description,
                    "training_source": cm.training_source,
                    "sample_count": cm.sample_count,
                    "r2": r2_mean,
                    "cv_r2_young_modulus": r2_e,
                    "cv_r2_strain_point": r2_ts,
                    "cv_r2_cte": r2_cte,
                    "cv": {
                        "young_modulus_r2": r2_e,
                        "strain_point_r2": r2_ts,
                        "cte_r2": r2_cte,
                        "r2_young_modulus": r2_e,
                        "r2_strain_point": r2_ts,
                        "r2_cte": r2_cte,
                        "mean_r2": r2_mean,
                    },
                    "cv_r2": {
                        "young_modulus": r2_e,
                        "strain_point_c": r2_ts,
                        "cte": r2_cte,
                        "mean": r2_mean,
                    },
                    "created_at": cm.created_at,
                    "is_active": active_id.eq_ignore_ascii_case(&cm.model_id),
                }));
            }
            Ok(json!({
                "status": "ok",
                "active_model_id": active_id,
                "models_count": models_out.len(),
                "models": models_out,
            }))
        }
        "select_model" | "use_model" | "load_model" | "switch_model" => {
            let target_id = req
                .model_id
                .as_deref()
                .or(req.id.as_deref())
                .or(req.name.as_deref())
                .unwrap_or(BUILTIN_MODEL_ID);
            let all_custom = db.trained_models().unwrap_or_default();
            let resolved_id = if target_id.eq_ignore_ascii_case("builtin")
                || target_id.eq_ignore_ascii_case("default")
                || target_id.eq_ignore_ascii_case(BUILTIN_MODEL_ID)
            {
                BUILTIN_MODEL_ID.to_string()
            } else if let Some(found) = all_custom.iter().find(|m| {
                m.model_id.eq_ignore_ascii_case(target_id) || m.name.eq_ignore_ascii_case(target_id)
            }) {
                found.model_id.clone()
            } else {
                bail!(
                    "Model '{}' not found. Use action='list_models' or action='train_model' first.",
                    target_id
                );
            };
            db.set_active_model_id(&resolved_id)?;
            let selected_custom = all_custom
                .into_iter()
                .find(|m| m.model_id.eq_ignore_ascii_case(&resolved_id));

            // Immediately recompute the active snapshot under the newly selected model
            let mut updated_pred = Value::Null;
            if let Some(prev) = shared
                .and_then(|l| l.lock().ok().and_then(|g| g.clone()))
                .or_else(|| load_bridge_snapshot(&db.path))
            {
                if let Ok((new_snap, _)) = build_snapshot_from_parts(
                    &prev.id,
                    &prev.name,
                    &prev.mol_components,
                    Basis::Mol,
                    prev.batch_config,
                    agent_name,
                    &format!("Switched model to {resolved_id}"),
                    selected_custom.as_ref(),
                    &custom_patents,
                ) {
                    updated_pred = json!({
                        "id": new_snap.id,
                        "spec_mol": new_snap.spec_mol,
                        "young_modulus": new_snap.prediction.young_modulus,
                        "young_modulus_gpa": new_snap.prediction.young_modulus,
                        "strain_point_c": new_snap.prediction.strain_point_c,
                        "cte": new_snap.prediction.cte,
                        "density": new_snap.prediction.density,
                        "liquidus": new_snap.prediction.liquidus,
                    });
                    save_bridge_snapshot(&db.path, &new_snap);
                    if let Some(lock) = shared {
                        if let Ok(mut guard) = lock.lock() {
                            *guard = Some(new_snap);
                        }
                    }
                }
            }

            Ok(json!({
                "status": "ok",
                "active_model_id": resolved_id,
                "active_formula_prediction": updated_pred,
                "message": format!("已切換預測模型為: {resolved_id}"),
            }))
        }
        "sql" | "query" => {
            let q = req.sql.as_deref().unwrap_or(
                "SELECT glass_id, patent_id, SiO2, Al2O3, B2O3, MgO, CaO, young_modulus, strain_point_c, cte, density FROM composition_properties WHERE young_modulus IS NOT NULL ORDER BY young_modulus DESC LIMIT 15",
            );
            let page = db.query(q, req.top_k.unwrap_or(50))?;
            Ok(json!({
                "status": "ok",
                "elapsed_ms": page.elapsed_ms,
                "columns": page.columns,
                "row_count": page.rows.len(),
                "rows": page.rows,
            }))
        }
        "list_sources" | "sources" | "datasets" => {
            let list = db.list_sources(req.kind.as_deref())?;
            Ok(json!({
                "status": "ok",
                "policy": "only verified sources are active by default; a loaded source is format-checked only (readable, columns mapped, values range-checked) until a person confirms its content",
                "training_default_sources": db.active_glass_source_ids().unwrap_or_default(),
                "scan_scope": scan_scope_json(db),
                "count": list.len(),
                "sources": list,
            }))
        }
        "load_source" | "add_source" | "import_source" => {
            let sid = req
                .source_id
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("Missing 'source_id' (2-40 characters of a-z, 0-9, - or _)"))?;
            let path_s = req
                .file_path
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("Missing 'file_path' (a .csv/.tsv/.parquet glass file or a .json patent file inside the inbox folder)"))?;
            let path = Path::new(path_s);
            let kind = match req.kind.as_deref().map(|k| k.trim().to_ascii_lowercase()) {
                Some(k) if k == "glass" || k == "patent" => k,
                Some(k) if !k.is_empty() => bail!("kind must be 'glass' or 'patent' (got '{k}')"),
                _ => {
                    if path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("json")) {
                        "patent".to_string()
                    } else {
                        "glass".to_string()
                    }
                }
            };
            let info = if kind == "patent" {
                db.load_patent_source(sid, req.name.as_deref(), path)?
            } else {
                db.load_glass_source(&crate::db::GlassLoad {
                    source_id: sid,
                    name: req.name.as_deref(),
                    path,
                    format: req.format.as_deref(),
                    basis: req.basis.as_deref(),
                })?
            };
            let warnings = info.report.get("warnings").cloned().unwrap_or(json!([]));
            Ok(json!({
                "status": "ok",
                "kind": kind,
                "loaded": true,
                "active": info.active,
                "format_check": "passed",
                "verified": false,
                "message": "The file was read and checked for format only. The source is NOT active yet: review the report, then run set_source_active to use it.",
                "warnings": warnings,
                "source": info,
            }))
        }
        "set_source_active" | "activate_source" | "enable_source" => {
            let sid = req
                .source_id
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("Missing 'source_id'"))?;
            let active = req
                .active
                .ok_or_else(|| anyhow::anyhow!("Missing 'active' (true or false)"))?;
            let info = db.set_source_active(sid, active)?;
            db.apply_scan_scope();
            let mut notes: Vec<String> = Vec::new();
            if active && info.status != "verified" {
                notes.push(format!(
                    "'{}' is format-checked only (not verified): say so whenever you report a result that uses it",
                    info.source_id
                ));
            }
            if info.kind == "glass" {
                notes.push("glass sources take effect the next time a model is trained (train_model); the active model is unchanged".into());
            }
            Ok(json!({
                "status": "ok",
                "source": info,
                "training_default_sources": db.active_glass_source_ids().unwrap_or_default(),
                "scan_scope": scan_scope_json(db),
                "notes": notes,
            }))
        }
        "remove_source" | "delete_source" | "unload_source" => {
            let sid = req
                .source_id
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("Missing 'source_id'"))?;
            db.remove_source(sid)?;
            db.apply_scan_scope();
            Ok(json!({
                "status": "ok",
                "removed_source_id": sid,
                "message": "The loaded data was removed from the database; the original file is untouched and can be loaded again.",
                "scan_scope": scan_scope_json(db),
            }))
        }
        "import_network" | "import_model" | "load_network" => {
            let path_s = req
                .file_path
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("Missing 'file_path' (a gew_network_v1 .json file inside the inbox folder; see source_template kind=network)"))?;
            let text = std::fs::read_to_string(path_s)
                .map_err(|e| anyhow::anyhow!("cannot read the network file (UTF-8 JSON expected): {e}"))?;
            let model_id = req
                .model_id
                .clone()
                .or_else(|| req.id.clone())
                .unwrap_or_else(|| "imported_network_v1".to_string());
            let replaced = db
                .trained_models()
                .unwrap_or_default()
                .iter()
                .any(|m| m.model_id == model_id);
            let (model, report) = crate::domain::network_import::import_network(
                &text,
                &model_id,
                req.name.as_deref(),
                req.description.as_deref(),
            )?;
            db.save_trained_model(&model)?;
            Ok(json!({
                "status": "ok",
                "model_id": model.model_id,
                "name": model.name,
                "replaced_existing_model": replaced,
                "activated": false,
                "active_model_id": db.get_active_model_id(),
                "validated": false,
                "message": "Network imported as a model but NOT active and NOT validated by GEW. Use select_model to predict with it and check it against your own measured glasses.",
                "warnings": report["warnings"].clone(),
                "import_report": report,
            }))
        }
        "source_template" | "create_source" | "template" => {
            let kind = req
                .kind
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("Missing 'kind' ('glass', 'patent' or 'network')"))?;
            let (file_name, content, help) = DatabaseService::source_template(kind)?;
            let dir = db
                .path
                .parent()
                .map(|p| p.join("inbox"))
                .ok_or_else(|| anyhow::anyhow!("database folder unknown"))?;
            std::fs::create_dir_all(&dir)?;
            let target = free_file_name(&dir, &file_name);
            std::fs::write(&target, content)?;
            Ok(json!({
                "status": "ok",
                "kind": kind,
                "template_path": target.to_string_lossy(),
                "how_to": help,
                "next": "fill the file in (Excel or a text editor), keep it in the inbox folder, then run load_source",
            }))
        }
        other => bail!(
            "Unsupported AI action '{}'. Supported actions: analyze, inverse_design, auto_tune, sweep, ingest_patent, list_patents, upsert_glass, train_model, list_models, select_model, presets, sql, status, schema, list_sources, load_source, set_source_active, remove_source, source_template, import_network",
            other
        ),
    }
}


// ---------------------------------------------------------------------------
// Agent configuration files
//
// The old generator overwrote AGENTS.md, CLAUDE.md and .mcp.json in the *current directory* on
// every GUI start (clobbering a user's own files) and pointed .mcp.json at `cargo run`. Now:
//  * a file is (re)generated only if it does not exist or carries our marker / is an older GEW file;
//  * the MCP command is the running executable.
// ---------------------------------------------------------------------------

fn is_ours(path: &Path, needles: &[&str]) -> bool {
    match std::fs::read_to_string(path) {
        Err(_) => true, // does not exist (or unreadable): safe to create
        Ok(text) => needles.iter().any(|n| text.contains(n)),
    }
}

pub fn write_agent_config_files() -> Result<Vec<String>> {
    use super::engine::AgentPolicy;
    use super::guide::{GENERATED_MARKER, agent_guide_markdown};

    let guide = agent_guide_markdown(AgentPolicy::from_env(), DEFAULT_AI_PORT);
    let exe = std::env::current_exe()
        .ok()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|| "gew".to_string());
    let mcp_json = serde_json::to_string_pretty(&json!({
        "mcpServers": {
            "gew-glass-workbench": { "command": exe, "args": ["mcp"] }
        }
    }))? + "\n";
    let skill_md = format!(
        "{GENERATED_MARKER}\n---\nname: gew-agent\ndescription: Operate the GEW glass workbench (predict properties, FTO scan, auto-tune, patents, models) through its MCP/HTTP bridge.\n---\n\n{guide}"
    );

    let mut out = Vec::new();
    let ours_md = [GENERATED_MARKER, "GEW v4.0"];
    for name in ["AGENTS.md", "CLAUDE.md"] {
        if is_ours(Path::new(name), &ours_md) {
            std::fs::write(name, &guide)?;
            out.push(name.to_string());
        } else {
            out.push(format!("{name} (kept: not generated by GEW)"));
        }
    }
    if is_ours(Path::new(".mcp.json"), &["gew-glass-workbench"]) {
        std::fs::write(".mcp.json", &mcp_json)?;
        out.push(".mcp.json".to_string());
    } else {
        out.push(".mcp.json (kept: not generated by GEW; add the gew server manually)".to_string());
    }
    let wb_dir = Path::new(".workbuddy").join("skills").join("gew-agent");
    let skill = wb_dir.join("SKILL.md");
    if is_ours(&skill, &[GENERATED_MARKER, "gew-agent"]) && std::fs::create_dir_all(&wb_dir).is_ok() {
        std::fs::write(&skill, skill_md)?;
        out.push(".workbuddy/skills/gew-agent/SKILL.md".to_string());
    }
    Ok(out)
}

pub use super::cli::try_handle_cli_args;
