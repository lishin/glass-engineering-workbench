//! Unified glass + patent-scope database (schema 4).
//!
//! Glasses
//!   glasses(glass_id, origin, patent_id, basis, ...)      one row per glass
//!   glass_components(glass_id, oxide, amount)             as reported, in `glasses.basis`
//!   property_values(glass_id, property, value, kind, ...) kind = reported | measured |
//!                                                         predicted | legacy_unverified
//! Patent scope
//!   patents(patent_id, origin, ...)                       origin = builtin | ingested
//!   claims(claim_id, patent_id, origin, granularity, basis)
//!   claim_oxide_bounds / claim_relations / claim_property_bounds
//!   patent_events(patent_id, kind, text)
//! Views (never copies): v_glass_mol, v_glass_wt, v_glass_property_best,
//!   composition_properties (wide, mol%), patent_ranges (wide claim bounds).
//!
//! Built-in data comes from `data/glasses.csv` and `data/patents.json` (compiled in). Their
//! content hash is stored in `metadata`; when the files change the built-in rows are replaced.
//! Predictions are only ever stored with kind='predicted' and never read back as data.

use super::{DatabaseService, literal};
use crate::domain::composition::{
    Basis, COMMERCIAL_PRESETS, Component, Composition, OXIDES, anonymize_manufacturer,
    anonymize_text, canonical_oxide_name, classify_glass_family, convert, molecular_weight,
};
use crate::domain::design::{
    FTO_PATENTS_JSON, PatentClaimRecord, Prediction, PropertyBound, RelationalConstraint,
    fto_bundle,
};
use crate::domain::vocab::{
    KEY_CTE, KEY_DENSITY, KEY_E, KEY_LIQUIDUS, KEY_STRAIN, PROPERTIES, canonical_property,
    canonical_property_key,
};
use anyhow::{Result, bail};
use duckdb::{Connection, params};
use std::collections::HashMap;

pub const SCHEMA_VERSION: i64 = 4;
const BUILTIN_GLASSES_CSV: &str = include_str!("../../data/glasses.csv");

/// Origins of the built-in dataset (read-only through the API).
const BUILTIN_GLASS_ORIGINS: &[&str] = &["patent_example", "internal_reference"];
/// Group/derived bounds that are not single oxides.
const PSEUDO_OXIDES: &[&str] = &["R2O_total", "RO_total"];

fn fnv64(s: &str) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}

fn table_kind(conn: &Connection, name: &str) -> Option<String> {
    conn.query_row(
        "SELECT table_type FROM information_schema.tables WHERE table_schema='main' AND table_name=?",
        params![name],
        |r| r.get::<_, String>(0),
    )
    .ok()
}

fn meta_get(conn: &Connection, key: &str) -> Option<String> {
    conn.query_row("SELECT value FROM metadata WHERE key=?", params![key], |r| {
        r.get::<_, String>(0)
    })
    .ok()
}

fn meta_set(conn: &Connection, key: &str, value: &str) -> Result<()> {
    conn.execute("DELETE FROM metadata WHERE key=?", params![key])?;
    conn.execute("INSERT INTO metadata (key,value) VALUES (?,?)", params![key, value])?;
    Ok(())
}

/// Canonical claim-bound oxide name (keeps the R2O_total / RO_total group bounds).
fn canonical_bound_key(k: &str) -> String {
    PSEUDO_OXIDES
        .iter()
        .find(|p| p.eq_ignore_ascii_case(k.trim()))
        .map(|p| p.to_string())
        .unwrap_or_else(|| canonical_oxide_name(k))
}

fn basis_of(s: &str) -> Basis {
    if s.trim().eq_ignore_ascii_case("wt%") { Basis::Wt } else { Basis::Mol }
}

fn kind_for_origin(origin: &str) -> &'static str {
    if origin == "lab" { "measured" } else { "reported" }
}

const SCHEMA_SQL: &str = "
CREATE TABLE IF NOT EXISTS oxide_registry (oxide VARCHAR PRIMARY KEY, molar_mass DOUBLE NOT NULL, sort_order INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS property_registry (property VARCHAR PRIMARY KEY, unit VARCHAR, label_en VARCHAR, aliases VARCHAR);
CREATE TABLE IF NOT EXISTS glasses (
    glass_id VARCHAR PRIMARY KEY, name VARCHAR NOT NULL, origin VARCHAR NOT NULL, source VARCHAR,
    patent_id VARCHAR, sample_label VARCHAR, brand_code VARCHAR, glass_family VARCHAR,
    quality_tier VARCHAR, basis VARCHAR NOT NULL, sum_reported DOUBLE, sum_flag VARCHAR,
    duplicate_of VARCHAR, fixture_id VARCHAR, in_model_training BOOLEAN DEFAULT FALSE,
    source_url VARCHAR, read_only BOOLEAN DEFAULT FALSE, revision INTEGER DEFAULT 1, notes VARCHAR,
    created_at TIMESTAMP DEFAULT current_timestamp);
CREATE TABLE IF NOT EXISTS glass_components (glass_id VARCHAR NOT NULL, oxide VARCHAR NOT NULL, amount DOUBLE NOT NULL, PRIMARY KEY (glass_id, oxide));
CREATE TABLE IF NOT EXISTS property_values (
    glass_id VARCHAR NOT NULL, property VARCHAR NOT NULL, value DOUBLE NOT NULL, unit VARCHAR,
    kind VARCHAR NOT NULL, model_id VARCHAR, method VARCHAR, source VARCHAR,
    recorded_at TIMESTAMP DEFAULT current_timestamp);
CREATE TABLE IF NOT EXISTS patents (
    patent_id VARCHAR NOT NULL, origin VARCHAR NOT NULL, version INTEGER NOT NULL DEFAULT 1,
    brand_code VARCHAR NOT NULL, family_group VARCHAR, title VARCHAR, jurisdiction VARCHAR,
    filing_date VARCHAR, grant_date VARCHAR, expiry_date VARCHAR, status VARCHAR,
    application_domain VARCHAR, basis VARCHAR NOT NULL, url VARCHAR, raw_source VARCHAR,
    replaces_builtin BOOLEAN DEFAULT FALSE, created_at TIMESTAMP DEFAULT current_timestamp,
    PRIMARY KEY (patent_id, origin));
CREATE TABLE IF NOT EXISTS claims (
    claim_id VARCHAR PRIMARY KEY, patent_id VARCHAR NOT NULL, origin VARCHAR NOT NULL,
    claim_no VARCHAR, independent BOOLEAN, depends_on VARCHAR, granularity VARCHAR NOT NULL,
    basis VARCHAR NOT NULL);
CREATE TABLE IF NOT EXISTS claim_oxide_bounds (claim_id VARCHAR NOT NULL, oxide VARCHAR NOT NULL, min_value DOUBLE NOT NULL, max_value DOUBLE NOT NULL, PRIMARY KEY (claim_id, oxide));
CREATE TABLE IF NOT EXISTS claim_relations (claim_id VARCHAR NOT NULL, seq INTEGER NOT NULL, name VARCHAR, expr VARCHAR NOT NULL, basis VARCHAR, min_value DOUBLE NOT NULL, max_value DOUBLE NOT NULL, PRIMARY KEY (claim_id, seq));
CREATE TABLE IF NOT EXISTS claim_property_bounds (claim_id VARCHAR NOT NULL, property VARCHAR NOT NULL, min_value DOUBLE, max_value DOUBLE, unit VARCHAR, PRIMARY KEY (claim_id, property));
CREATE TABLE IF NOT EXISTS patent_events (patent_id VARCHAR NOT NULL, origin VARCHAR NOT NULL, kind VARCHAR NOT NULL, text VARCHAR NOT NULL);
";

fn claim_id(patent_id: &str, origin: &str) -> String {
    format!("{patent_id}#{origin}#set1")
}

impl DatabaseService {
    /// Creates the unified schema, migrates a pre-v4 database, seeds the built-in data when the
    /// embedded files changed, and (re)creates the views.
    pub(super) fn migrate_unified(&self) -> Result<()> {
        let mut conn = self.rw()?;
        conn.execute_batch(SCHEMA_SQL)?;
        {
            let tx = conn.transaction()?;
            tx.execute("DELETE FROM oxide_registry", [])?;
            for (i, (ox, mm)) in OXIDES.iter().enumerate() {
                tx.execute(
                    "INSERT INTO oxide_registry VALUES (?,?,?)",
                    params![ox, mm, i as i64],
                )?;
            }
            tx.execute("DELETE FROM property_registry", [])?;
            for p in PROPERTIES {
                tx.execute(
                    "INSERT INTO property_registry VALUES (?,?,?,?)",
                    params![p.key, p.unit, p.label_en, p.aliases.join(",")],
                )?;
            }
            tx.commit()?;
        }
        Self::migrate_legacy_v3(&mut conn)?;
        Self::rename_legacy_presets(&mut conn)?;
        Self::seed_builtin_patents(&mut conn)?;
        Self::seed_builtin_glasses(&mut conn)?;
        Self::create_views(&conn)?;
        meta_set(&conn, "schema_version", &SCHEMA_VERSION.to_string())?;
        Ok(())
    }

    /// One-time rename of reference formulas saved by older versions under company/product-flavoured
    /// ids (`C-EXG`, `H-L2`, ...) to the neutral ids in `LEGACY_PRESET_RENAMES`. Nothing is deleted:
    /// rows are copied to the new id first, every table that references the id is repointed, and the
    /// old rows are removed in the same transaction. A new id that already exists is left alone.
    fn rename_legacy_presets(conn: &mut Connection) -> Result<()> {
        use crate::domain::composition::LEGACY_PRESET_RENAMES;
        let tx = conn.transaction()?;
        for (old, new) in LEGACY_PRESET_RENAMES {
            let has_old: i64 = tx.query_row("SELECT count(*) FROM glasses WHERE glass_id=?", params![old], |r| r.get(0))?;
            let has_new: i64 = tx.query_row("SELECT count(*) FROM glasses WHERE glass_id=?", params![new], |r| r.get(0))?;
            if has_old == 0 || has_new > 0 {
                continue;
            }
            let label = COMMERCIAL_PRESETS.iter().find(|p| p.code == *new).map(|p| p.label).unwrap_or(new);
            tx.execute(
                "INSERT INTO glasses SELECT * REPLACE (? AS glass_id, ? AS name, ? AS source, NULL AS brand_code) FROM glasses WHERE glass_id=?",
                params![new, label, "內建參考配方", old],
            )?;
            tx.execute(
                "INSERT INTO glass_components SELECT * REPLACE (? AS glass_id) FROM glass_components WHERE glass_id=?",
                params![new, old],
            )?;
            for table in ["property_values", "samples", "experiments", "defects"] {
                // Optional tables may not exist yet; a failed statement would abort the transaction.
                let exists: i64 = tx.query_row(
                    "SELECT count(*) FROM information_schema.tables WHERE table_name=?",
                    params![table],
                    |r| r.get(0),
                )?;
                if exists > 0 {
                    tx.execute(&format!("UPDATE {table} SET glass_id=? WHERE glass_id=?"), params![new, old])?;
                }
            }
            tx.execute("DELETE FROM glass_components WHERE glass_id=?", params![old])?;
            tx.execute("DELETE FROM glasses WHERE glass_id=?", params![old])?;
        }
        tx.commit()?;
        Ok(())
    }

    // ------------------------------------------------------------------ legacy migration

    /// Moves a v3 database (compositions / composition_components / custom_patents / fixed
    /// tables) into the unified tables. Old tables are renamed `legacy_v3_*`, never dropped,
    /// except the generated `synthetic_glass` demo table.
    fn migrate_legacy_v3(conn: &mut Connection) -> Result<()> {
        let has_legacy = table_kind(conn, "compositions").as_deref() == Some("BASE TABLE");
        let has_custom = table_kind(conn, "custom_patents").as_deref() == Some("BASE TABLE");
        let mut report: Vec<String> = Vec::new();
        let tx = conn.transaction()?;
        if has_legacy {
            let rows: Vec<(String, String, String, String, String, [Option<f64>; 5], String)> = {
                let mut st = tx.prepare(
                    "SELECT id,name,coalesce(source,''),coalesce(source_kind,''),basis,density,young_modulus,tg,cte,liquidus,coalesce(notes,'') FROM compositions",
                )?;
                st.query_map([], |r| {
                    Ok((
                        r.get(0)?,
                        r.get(1)?,
                        r.get(2)?,
                        r.get(3)?,
                        r.get(4)?,
                        [r.get(5)?, r.get(6)?, r.get(7)?, r.get(8)?, r.get(9)?],
                        r.get(10)?,
                    ))
                })?
                .collect::<duckdb::Result<Vec<_>>>()?
            };
            let mut comps: HashMap<String, Vec<Component>> = HashMap::new();
            if table_kind(&tx, "composition_components").is_some() {
                let mut st = tx.prepare("SELECT glass_id,oxide,amount FROM composition_components")?;
                let it = st.query_map([], |r| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, f64>(2)?))
                })?;
                for row in it {
                    let (g, o, a) = row?;
                    comps.entry(g).or_default().push(Component { oxide: o, amount: a });
                }
            }
            let keys = [KEY_DENSITY, KEY_E, KEY_STRAIN, KEY_CTE, KEY_LIQUIDUS];
            let (mut n_pred, mut n_unverified) = (0usize, 0usize);
            for (id, name, source, kind, basis, vals, notes) in &rows {
                let parts = comps.get(id).cloned().unwrap_or_default();
                let patent_id = if kind == "patent_embodiment" {
                    source
                        .strip_prefix("Patent ")
                        .and_then(|s| s.split_whitespace().next())
                        .map(str::to_string)
                } else {
                    None
                };
                let mol = match basis_of(basis) {
                    Basis::Mol => parts.clone(),
                    Basis::Wt => convert(&parts, Basis::Wt, Basis::Mol).unwrap_or_default(),
                };
                tx.execute("DELETE FROM glasses WHERE glass_id=?", params![id])?;
                tx.execute(
                    "INSERT INTO glasses (glass_id,name,origin,source,patent_id,basis,glass_family,notes) VALUES (?,?,?,?,?,?,?,?)",
                    params![id, name, kind, source, patent_id, basis, classify_glass_family(&mol), notes],
                )?;
                for p in &parts {
                    tx.execute(
                        "INSERT OR REPLACE INTO glass_components VALUES (?,?,?)",
                        params![id, canonical_oxide_name(&p.oxide), p.amount],
                    )?;
                }
                // v3 filled missing properties with model predictions and could not tell them
                // apart from real values. Rows written by benchmark seeding and agents were
                // always predictions; everything else is kept but marked unverified.
                let value_kind = match kind.as_str() {
                    "benchmark" | "ai_agent" | "active" | "synthetic" => "predicted",
                    _ => "legacy_unverified",
                };
                for (k, v) in keys.iter().zip(vals.iter()) {
                    if let Some(v) = v.filter(|v| v.is_finite()) {
                        tx.execute(
                            "INSERT INTO property_values (glass_id,property,value,unit,kind,model_id,source) VALUES (?,?,?,?,?,?,?)",
                            params![id, k, v, canonical_property(k).map(|d| d.unit), value_kind,
                                (value_kind == "predicted").then_some("legacy_v3"), "migrated from v3 compositions"],
                        )?;
                        if value_kind == "predicted" { n_pred += 1 } else { n_unverified += 1 }
                    }
                }
            }
            report.push(format!(
                "migrated {} glasses; {} property values marked predicted, {} marked legacy_unverified (excluded from training until re-entered)",
                rows.len(), n_pred, n_unverified
            ));
            // Measurements recorded in v3 also overwrote compositions; re-derive them from experiments.
            if table_kind(&tx, "experiments").is_some() {
                let n = tx.execute(
                    "INSERT INTO property_values (glass_id,property,value,unit,kind,method,source)
                     SELECT glass_id,
                            CASE lower(property) WHEN 'young_modulus' THEN 'youngs_modulus_GPa' WHEN 'e' THEN 'youngs_modulus_GPa'
                                 WHEN 'strain_point' THEN 'strain_point_C' WHEN 'strain_point_c' THEN 'strain_point_C' WHEN 'ts' THEN 'strain_point_C'
                                 WHEN 'tg' THEN 'tg_C' WHEN 'cte' THEN 'cte_10e7_per_C' WHEN 'density' THEN 'density_g_cm3' WHEN 'rho' THEN 'density_g_cm3'
                                 WHEN 'liquidus' THEN 'liquidus_temp_C' WHEN 'tl' THEN 'liquidus_temp_C' ELSE property END,
                            measured_value, unit, 'measured', method, 'experiment:' || id
                     FROM experiments WHERE measured_value IS NOT NULL",
                    [],
                )?;
                if n > 0 {
                    report.push(format!("{n} experiment measurements linked as measured values"));
                }
            }
        }
        if has_custom {
            let rows: Vec<(String, String, String, String, String, String, String, String, String, String, Option<String>)> = {
                let mut st = tx.prepare(
                    "SELECT patent_id,manufacturer_group,family_group,title,basis,expiry_date,status,oxide_bounds_json,relational_json,property_bounds_json,raw_source FROM custom_patents",
                )?;
                st.query_map([], |r| {
                    Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?, r.get(6)?, r.get(7)?, r.get(8)?, r.get(9)?, r.get(10)?))
                })?
                .collect::<duckdb::Result<Vec<_>>>()?
            };
            for (pid, mfg, fam, title, basis, exp, status, ob, rel, pb, raw) in &rows {
                let rec = PatentClaimRecord {
                    patent_id: pid.clone(),
                    family_group: fam.clone(),
                    title: title.clone(),
                    assignee: mfg.clone(),
                    manufacturer_group: mfg.clone(),
                    filing_date: String::new(),
                    grant_date: String::new(),
                    // v3 ingest wrote placeholder dates; they were never parsed from the text.
                    expiry_date: if exp == "2044-01-01" { String::new() } else { exp.clone() },
                    status: if status == "Active (AI Ingested)" {
                        "Unverified (AI ingested; legal status not parsed)".into()
                    } else {
                        status.clone()
                    },
                    application_domain: "Custom Ingested Patent".into(),
                    basis: basis.clone(),
                    oxide_bounds: serde_json::from_str(ob).unwrap_or_default(),
                    relational_constraints: serde_json::from_str(rel).unwrap_or_default(),
                    property_bounds: serde_json::from_str(pb).unwrap_or_default(),
                    itc_337_status: String::new(),
                    url: String::new(),
                };
                Self::insert_patent(&tx, &rec, "ingested", 1, raw.as_deref())?;
            }
            report.push(format!(
                "migrated {} ingested patents (placeholder 2044 expiry dates removed; claim bounds inferred by v3 from examples cannot be told apart and are kept — review them)",
                rows.len()
            ));
        }
        for old in [
            "compositions",
            "composition_components",
            "custom_patents",
            "composition_properties",
            "patent_ranges",
            "properties",
            "predictions",
        ] {
            if table_kind(&tx, old).as_deref() == Some("BASE TABLE") {
                tx.execute_batch(&format!(
                    "DROP TABLE IF EXISTS legacy_v3_{old}; ALTER TABLE {old} RENAME TO legacy_v3_{old};"
                ))?;
            }
        }
        if table_kind(&tx, "synthetic_glass").is_some() {
            tx.execute_batch("DROP TABLE synthetic_glass;")?;
            tx.execute("DELETE FROM datasets WHERE id='synthetic-demo'", [])?;
            report.push("removed the generated synthetic_glass demo table".into());
        }
        if !report.is_empty() {
            meta_set(&tx, "migration_v4_report", &report.join("; "))?;
        }
        tx.commit()?;
        Ok(())
    }

    // ------------------------------------------------------------------ built-in data

    fn seed_builtin_patents(conn: &mut Connection) -> Result<()> {
        let hash = fnv64(FTO_PATENTS_JSON);
        if meta_get(conn, "builtin_patents_hash").as_deref() == Some(hash.as_str()) {
            return Ok(());
        }
        let tx = conn.transaction()?;
        for t in ["claim_oxide_bounds", "claim_relations", "claim_property_bounds"] {
            tx.execute(
                &format!("DELETE FROM {t} WHERE claim_id IN (SELECT claim_id FROM claims WHERE origin='builtin')"),
                [],
            )?;
        }
        tx.execute("DELETE FROM claims WHERE origin='builtin'", [])?;
        tx.execute("DELETE FROM patent_events WHERE origin='builtin'", [])?;
        tx.execute("DELETE FROM patents WHERE origin='builtin'", [])?;
        for p in &fto_bundle().patents {
            Self::insert_patent(&tx, p, "builtin", 1, None)?;
        }
        tx.execute(
            "UPDATE patents SET replaces_builtin = (patent_id IN (SELECT patent_id FROM patents WHERE origin='builtin')) WHERE origin='ingested'",
            [],
        )?;
        meta_set(&tx, "builtin_patents_hash", &hash)?;
        tx.commit()?;
        Ok(())
    }

    fn insert_patent(
        conn: &Connection,
        p: &PatentClaimRecord,
        origin: &str,
        version: i64,
        raw_source: Option<&str>,
    ) -> Result<()> {
        let jurisdiction: String = p.patent_id.chars().take_while(|c| c.is_ascii_alphabetic()).collect();
        let cid = claim_id(&p.patent_id, origin);
        conn.execute(
            "INSERT INTO patents (patent_id,origin,version,brand_code,family_group,title,jurisdiction,filing_date,grant_date,expiry_date,status,application_domain,basis,url,raw_source,replaces_builtin)
             VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            params![
                p.patent_id, origin, version, anonymize_manufacturer(&p.manufacturer_group),
                anonymize_text(&p.family_group), anonymize_text(&p.title), jurisdiction,
                p.filing_date, p.grant_date, p.expiry_date, p.status, p.application_domain,
                p.basis, p.url, raw_source,
                origin == "ingested" && fto_bundle().patents.iter().any(|b| b.patent_id.eq_ignore_ascii_case(&p.patent_id))
            ],
        )?;
        conn.execute(
            "INSERT INTO claims (claim_id,patent_id,origin,claim_no,independent,depends_on,granularity,basis) VALUES (?,?,?,NULL,NULL,NULL,'combined_claim_set',?)",
            params![cid, p.patent_id, origin, p.basis],
        )?;
        for (ox, [lo, hi]) in &p.oxide_bounds {
            conn.execute(
                "INSERT OR REPLACE INTO claim_oxide_bounds VALUES (?,?,?,?)",
                params![cid, canonical_bound_key(ox), lo, hi],
            )?;
        }
        for (i, rc) in p.relational_constraints.iter().enumerate() {
            conn.execute(
                "INSERT INTO claim_relations VALUES (?,?,?,?,?,?,?)",
                params![cid, i as i64, rc.name, rc.expr, rc.basis, rc.min, rc.max],
            )?;
        }
        for (k, b) in &p.property_bounds {
            let key = canonical_property_key(k);
            conn.execute(
                "INSERT OR REPLACE INTO claim_property_bounds VALUES (?,?,?,?,?)",
                params![cid, key, b.min, b.max, canonical_property(&key).map(|d| d.unit)],
            )?;
        }
        if !p.itc_337_status.trim().is_empty() {
            conn.execute(
                "INSERT INTO patent_events VALUES (?,?,'litigation',?)",
                params![p.patent_id, origin, anonymize_text(&p.itc_337_status)],
            )?;
        }
        Ok(())
    }

    fn seed_builtin_glasses(conn: &mut Connection) -> Result<()> {
        let hash = fnv64(BUILTIN_GLASSES_CSV);
        if meta_get(conn, "builtin_glasses_hash").as_deref() == Some(hash.as_str()) {
            return Ok(());
        }
        let mut rdr = csv::Reader::from_reader(BUILTIN_GLASSES_CSV.as_bytes());
        let headers = rdr.headers()?.clone();
        let col = |name: &str| headers.iter().position(|h| h == name);
        let need = |name: &str| col(name).ok_or_else(|| anyhow::anyhow!("data/glasses.csv lacks column {name}"));
        let i_name = need("display_name")?;
        let (i_id, i_pat, i_label, i_brand, i_origin, i_family, i_tier, i_basis, i_sum, i_flag, i_dup, i_fix, i_train, i_url) = (
            need("glass_id")?, need("patent_id")?, need("sample_label")?, need("brand_code")?,
            need("origin")?, need("glass_family")?, need("quality_tier")?, need("basis_reported")?,
            need("sum_reported")?, need("sum_flag")?, need("duplicate_of")?, need("fixture_id")?,
            need("in_model_training")?, need("source_url")?,
        );
        let ox_cols: Vec<(String, usize, usize)> = OXIDES
            .iter()
            .filter_map(|(ox, _)| Some((ox.to_string(), col(&format!("{ox}_mol"))?, col(&format!("{ox}_wt"))?)))
            .collect();
        let prop_cols: Vec<(&'static str, &'static str, usize)> = PROPERTIES
            .iter()
            .filter_map(|p| Some((p.key, p.unit, col(p.key)?)))
            .collect();
        let num = |s: &str| s.trim().parse::<f64>().ok().filter(|v| v.is_finite());

        let tx = conn.transaction()?;
        let origins = BUILTIN_GLASS_ORIGINS.iter().map(|o| literal(o)).collect::<Vec<_>>().join(",");
        let ids_sql = format!("SELECT glass_id FROM glasses WHERE read_only AND origin IN ({origins})");
        tx.execute(&format!("DELETE FROM property_values WHERE glass_id IN ({ids_sql})"), [])?;
        tx.execute(&format!("DELETE FROM glass_components WHERE glass_id IN ({ids_sql})"), [])?;
        tx.execute(&format!("DELETE FROM glasses WHERE read_only AND origin IN ({origins})"), [])?;
        {
            // Batched multi-row INSERTs (row-by-row inserts take seconds for ~30k rows).
            let lit = |s: &str| literal(s);
            let opt = |s: &str| if s.trim().is_empty() { "NULL".to_string() } else { literal(s.trim()) };
            let numsql = |v: Option<f64>| v.map(|x| format!("{x:?}")).unwrap_or_else(|| "NULL".into());
            let mut g_rows: Vec<String> = Vec::new();
            let mut c_rows: Vec<String> = Vec::new();
            let mut p_rows: Vec<String> = Vec::new();
            for rec in rdr.records() {
                let rec = rec?;
                let id = &rec[i_id];
                let basis = if rec[i_basis].trim() == "wt%" { "wt%" } else { "mol%" };
                let label = &rec[i_label];
                let patent = rec[i_pat].trim();
                // Neutral generated name (e.g. AF-0001); the source patent stays in `patent_id`.
                let name = rec[i_name].trim().to_string();
                let train = rec[i_train].trim().eq_ignore_ascii_case("true");
                g_rows.push(format!(
                    "({},{},{},'data/glasses.csv',{},{},{},{},{},'{}',{},{},{},{},{},{},TRUE)",
                    lit(id), lit(&name), lit(&rec[i_origin]), opt(patent), lit(label),
                    lit(&rec[i_brand]), lit(&rec[i_family]), lit(&rec[i_tier]), basis,
                    numsql(num(&rec[i_sum])), lit(&rec[i_flag]), opt(&rec[i_dup]), opt(&rec[i_fix]),
                    train, lit(&rec[i_url])
                ));
                for (ox, im, iw) in &ox_cols {
                    let v = if basis == "wt%" { num(&rec[*iw]) } else { num(&rec[*im]) };
                    if let Some(v) = v.filter(|v| *v > 0.0) {
                        c_rows.push(format!("({},'{ox}',{v:?})", lit(id)));
                    }
                }
                let source = if patent.is_empty() { "data/glasses.csv".to_string() } else { format!("patent {patent}") };
                for (key, unit, i) in &prop_cols {
                    if let Some(v) = num(&rec[*i]) {
                        p_rows.push(format!("({},'{key}',{v:?},{},'reported',{})", lit(id), lit(unit), lit(&source)));
                    }
                }
            }
            let insert = |head: &str, rows: &[String]| -> Result<()> {
                for chunk in rows.chunks(1000) {
                    tx.execute_batch(&format!("{head} VALUES {};", chunk.join(",")))?;
                }
                Ok(())
            };
            insert(
                "INSERT INTO glasses (glass_id,name,origin,source,patent_id,sample_label,brand_code,glass_family,quality_tier,basis,sum_reported,sum_flag,duplicate_of,fixture_id,in_model_training,source_url,read_only)",
                &g_rows,
            )?;
            insert("INSERT INTO glass_components (glass_id,oxide,amount)", &c_rows)?;
            insert("INSERT INTO property_values (glass_id,property,value,unit,kind,source)", &p_rows)?;
        }
        meta_set(&tx, "builtin_glasses_hash", &hash)?;
        tx.commit()?;
        Ok(())
    }

    // ------------------------------------------------------------------ views

    fn create_views(conn: &Connection) -> Result<()> {
        let ox_names: Vec<&str> = OXIDES.iter().map(|(o, _)| *o).collect();
        let pivot_ox = ox_names
            .iter()
            .map(|o| format!("coalesce(max(CASE WHEN oxide='{o}' THEN mol_pct END),0) AS \"{o}\""))
            .collect::<Vec<_>>()
            .join(", ");
        let pivot_props = |kind_filter: &str| {
            PROPERTIES
                .iter()
                .map(|p| format!("max(CASE WHEN property='{}' THEN value END) AS \"{}\"", p.key, p.key))
                .collect::<Vec<_>>()
                .join(", ")
                + &format!(", bool_or(kind='measured') AS is_measured {kind_filter}")
        };
        let mut bound_cols: Vec<String> = Vec::new();
        for o in ox_names.iter().copied().chain(PSEUDO_OXIDES.iter().copied()) {
            bound_cols.push(format!(
                "max(CASE WHEN b.oxide='{o}' THEN b.min_value END) AS \"{o}_min\", max(CASE WHEN b.oxide='{o}' THEN b.max_value END) AS \"{o}_max\""
            ));
        }
        let prop_bound = |alias: &str, key: &str| {
            format!(
                "max(CASE WHEN pb.property='{key}' THEN pb.min_value END) AS \"{alias}_min\", max(CASE WHEN pb.property='{key}' THEN pb.max_value END) AS \"{alias}_max\""
            )
        };
        let sql = format!(
            "
CREATE OR REPLACE VIEW v_glass_mol AS
  WITH c AS (SELECT gc.glass_id, gc.oxide, CASE WHEN g.basis='wt%' THEN gc.amount / o.molar_mass ELSE gc.amount END AS q
             FROM glass_components gc JOIN glasses g USING (glass_id) JOIN oxide_registry o USING (oxide))
  SELECT glass_id, oxide, q * 100.0 / sum(q) OVER (PARTITION BY glass_id) AS mol_pct FROM c;
CREATE OR REPLACE VIEW v_glass_wt AS
  WITH c AS (SELECT gc.glass_id, gc.oxide, CASE WHEN g.basis='wt%' THEN gc.amount ELSE gc.amount * o.molar_mass END AS q
             FROM glass_components gc JOIN glasses g USING (glass_id) JOIN oxide_registry o USING (oxide))
  SELECT glass_id, oxide, q * 100.0 / sum(q) OVER (PARTITION BY glass_id) AS wt_pct FROM c;
CREATE OR REPLACE VIEW v_glass_property_best AS
  SELECT glass_id, property, value, unit, kind, source FROM (
    SELECT *, row_number() OVER (PARTITION BY glass_id, property
              ORDER BY CASE kind WHEN 'measured' THEN 0 ELSE 1 END, recorded_at DESC) AS rn
    FROM property_values WHERE kind IN ('measured','reported')) WHERE rn = 1;
CREATE OR REPLACE VIEW composition_properties AS
  WITH m AS (SELECT glass_id, {pivot_ox} FROM v_glass_mol GROUP BY glass_id),
       p AS (SELECT glass_id, {props} FROM v_glass_property_best GROUP BY glass_id)
  SELECT g.glass_id, g.name, g.origin AS source_type, coalesce(g.patent_id, g.source, '') AS source_ref,
         g.patent_id, g.brand_code, coalesce(g.glass_family,'') AS glass_family, 'mol%' AS basis,
         g.basis AS basis_reported, m.* EXCLUDE (glass_id),
         p.\"youngs_modulus_GPa\" AS young_modulus, p.\"strain_point_C\" AS strain_point_c, p.\"tg_C\" AS tg_c,
         p.\"cte_10e7_per_C\" AS cte, p.\"density_g_cm3\" AS density, p.\"liquidus_temp_C\" AS liquidus,
         p.* EXCLUDE (glass_id, \"youngs_modulus_GPa\", \"strain_point_C\", \"tg_C\", \"cte_10e7_per_C\", \"density_g_cm3\", \"liquidus_temp_C\", is_measured),
         (m.MgO + m.CaO + m.SrO + m.BaO) / nullif(m.Al2O3, 0) AS ro_over_al2o3,
         m.Li2O + m.Na2O + m.K2O AS r2o_total,
         coalesce(p.is_measured, FALSE) AS is_measured,
         g.quality_tier, g.sum_flag, g.duplicate_of, g.in_model_training, g.read_only, g.notes
  FROM glasses g LEFT JOIN m USING (glass_id) LEFT JOIN p USING (glass_id);
CREATE OR REPLACE VIEW patent_ranges AS
  SELECT pa.patent_id, pa.origin, pa.version, pa.brand_code, pa.family_group, pa.title, c.basis,
         pa.status, pa.expiry_date, c.granularity,
         (SELECT count(*) FROM claim_oxide_bounds x WHERE x.claim_id = c.claim_id) AS oxide_bound_count,
         {bounds},
         max(CASE WHEN lower(replace(r.expr,' ','')) IN ('(mgo+cao+sro+bao)/al2o3','ro/al2o3') THEN r.min_value END) AS RO_over_Al2O3_min,
         max(CASE WHEN lower(replace(r.expr,' ','')) IN ('(mgo+cao+sro+bao)/al2o3','ro/al2o3') THEN r.max_value END) AS RO_over_Al2O3_max,
         {e}, {ts}, {tg}, {cte}, {tl},
         (SELECT string_agg(coalesce(name,'') || ': ' || expr || ' in ' || min_value || '..' || max_value, ' | ' ORDER BY seq)
            FROM claim_relations x WHERE x.claim_id = c.claim_id) AS relational_summary,
         (SELECT string_agg(property || ' ' || coalesce(CAST(min_value AS VARCHAR),'') || '..' || coalesce(CAST(max_value AS VARCHAR),''), ' | ' ORDER BY property)
            FROM claim_property_bounds x WHERE x.claim_id = c.claim_id) AS property_summary
  FROM patents pa JOIN claims c ON c.patent_id = pa.patent_id AND c.origin = pa.origin
  LEFT JOIN claim_oxide_bounds b ON b.claim_id = c.claim_id
  LEFT JOIN (SELECT DISTINCT claim_id, seq, expr, min_value, max_value FROM claim_relations) r ON r.claim_id = c.claim_id
  LEFT JOIN claim_property_bounds pb ON pb.claim_id = c.claim_id
  GROUP BY ALL;
",
            props = pivot_props(""),
            bounds = bound_cols.join(",\n         "),
            e = prop_bound("E", KEY_E),
            ts = prop_bound("Ts", KEY_STRAIN),
            tg = prop_bound("Tg", "tg_C"),
            cte = prop_bound("CTE", KEY_CTE),
            tl = prop_bound("TL", KEY_LIQUIDUS),
        );
        conn.execute_batch(&sql)?;
        for (id, name, table, source) in [
            ("unified-glasses", "玻璃資料庫 (glasses, unified)", "glasses", "data/glasses.csv + workbench"),
            ("fixed-comp-props", "成分性質總表 (composition_properties view, mol%)", "composition_properties", "view over glasses / glass_components / property_values"),
            ("fixed-patent-ranges", "專利範圍總表 (patent_ranges view)", "patent_ranges", "view over patents / claims / claim_*"),
            ("unified-property-values", "物性值 (property_values: reported / measured / predicted)", "property_values", "unified"),
        ] {
            let rows: i64 = conn
                .query_row(&format!("SELECT count(*) FROM {table}"), [], |r| r.get(0))
                .unwrap_or(0);
            conn.execute("DELETE FROM datasets WHERE id=? OR table_name=?", params![id, table])?;
            conn.execute(
                "INSERT INTO datasets (id,name,table_name,source,row_count) VALUES (?,?,?,?,?)",
                params![id, name, table, source, rows],
            )?;
        }
        Ok(())
    }

    // ------------------------------------------------------------------ glasses API

    fn read_glasses(&self, where_sql: &str) -> Result<Vec<Composition>> {
        let conn = self.rw()?;
        let mut out: Vec<Composition> = Vec::new();
        let mut index: HashMap<String, usize> = HashMap::new();
        {
            let mut st = conn.prepare(&format!(
                "SELECT glass_id,name,coalesce(source,''),origin,basis,coalesce(notes,''),patent_id FROM glasses {where_sql} ORDER BY created_at DESC, glass_id"
            ))?;
            let mut rows = st.query([])?;
            while let Some(r) = rows.next()? {
                let id: String = r.get(0)?;
                let basis: String = r.get(4)?;
                index.insert(id.clone(), out.len());
                out.push(Composition {
                    id,
                    name: r.get(1)?,
                    source: r.get(2)?,
                    source_kind: r.get(3)?,
                    basis: basis_of(&basis),
                    components: Vec::new(),
                    density: None,
                    young_modulus: None,
                    strain_point: None,
                    cte: None,
                    liquidus: None,
                    notes: r.get(5)?,
                    patent_id: r.get(6)?,
                });
            }
        }
        {
            let mut st = conn.prepare(&format!(
                "SELECT gc.glass_id, gc.oxide, gc.amount FROM glass_components gc JOIN glasses USING (glass_id) {where_sql}
                 ORDER BY gc.glass_id, (SELECT sort_order FROM oxide_registry o WHERE o.oxide = gc.oxide)"
            ))?;
            let mut rows = st.query([])?;
            while let Some(r) = rows.next()? {
                let g: String = r.get(0)?;
                if let Some(&i) = index.get(&g) {
                    out[i].components.push(Component { oxide: r.get(1)?, amount: r.get(2)? });
                }
            }
        }
        {
            let keys = [KEY_DENSITY, KEY_E, KEY_STRAIN, KEY_CTE, KEY_LIQUIDUS];
            let in_keys = keys.iter().map(|k| literal(k)).collect::<Vec<_>>().join(",");
            let mut st = conn.prepare(&format!(
                "SELECT b.glass_id, b.property, b.value FROM v_glass_property_best b JOIN glasses USING (glass_id) {where_sql} {} b.property IN ({in_keys})",
                if where_sql.trim().is_empty() { "WHERE" } else { "AND" }
            ))?;
            let mut rows = st.query([])?;
            while let Some(r) = rows.next()? {
                let g: String = r.get(0)?;
                let k: String = r.get(1)?;
                let v: f64 = r.get(2)?;
                if let Some(&i) = index.get(&g) {
                    let c = &mut out[i];
                    match k.as_str() {
                        KEY_DENSITY => c.density = Some(v),
                        KEY_E => c.young_modulus = Some(v),
                        KEY_STRAIN => c.strain_point = Some(v),
                        KEY_CTE => c.cte = Some(v),
                        KEY_LIQUIDUS => c.liquidus = Some(v),
                        _ => {}
                    }
                }
            }
        }
        Ok(out)
    }

    /// The working set: every glass that is not part of the built-in read-only dataset
    /// (presets, user/lab glasses, agent formulas, examples from ingested patents). No row limit.
    pub fn compositions(&self) -> Result<Vec<Composition>> {
        self.read_glasses("WHERE NOT read_only")
    }

    /// Every glass including the built-in patent-example dataset.
    pub fn all_glasses(&self) -> Result<Vec<Composition>> {
        self.read_glasses("")
    }

    pub(super) fn read_glasses_for_training(&self) -> Result<Vec<Composition>> {
        self.read_glasses(
            "WHERE coalesce(sum_flag,'ok') = 'ok' AND coalesce(quality_tier,'') NOT ILIKE '%restored%'",
        )
    }

    /// One glass by id (working set or built-in), after the same id anonymisation as saving.
    pub fn glass(&self, id: &str) -> Result<Option<Composition>> {
        let clean = anonymize_text(id);
        Ok(self
            .read_glasses(&format!("WHERE glass_id = {}", literal(&clean)))?
            .into_iter()
            .next())
    }

    /// True when the id belongs to the built-in dataset (cannot be changed through the API).
    pub fn is_builtin_glass(&self, id: &str) -> bool {
        let clean = anonymize_text(id);
        self.rw()
            .ok()
            .and_then(|c| {
                c.query_row("SELECT read_only FROM glasses WHERE glass_id=?", params![clean], |r| r.get::<_, bool>(0))
                    .ok()
            })
            .unwrap_or(false)
    }

    /// Insert or overwrite a working-set glass. Returns the stored (anonymised) id.
    /// Property fields are stored as `reported` (or `measured` for origin `lab`); `None` means
    /// "not reported" and nothing is stored for it.
    pub fn save_composition(&self, c: &Composition) -> Result<String> {
        let total: f64 = c.components.iter().map(|v| v.amount).sum();
        if !total.is_finite()
            || total <= 0.0
            || total > 110.0
            || c.components.iter().any(|p| !p.amount.is_finite() || p.amount < 0.0)
        {
            bail!("composition amounts or total are invalid");
        }
        if let Some(bad) = c.components.iter().find(|p| molecular_weight(&p.oxide).is_none()) {
            bail!("Unsupported oxide: {}", bad.oxide);
        }
        let clean_id = anonymize_text(&c.id);
        if self.is_builtin_glass(&clean_id) {
            bail!("'{clean_id}' is part of the built-in patent-example dataset (read-only); save it under a new id");
        }
        let mol = match c.basis {
            Basis::Mol => c.components.clone(),
            Basis::Wt => convert(&c.components, Basis::Wt, Basis::Mol)?,
        };
        let mut conn = self.rw()?;
        let tx = conn.transaction()?;
        let revision: i64 = tx
            .query_row("SELECT revision FROM glasses WHERE glass_id=?", params![clean_id], |r| r.get(0))
            .unwrap_or(0);
        tx.execute("DELETE FROM glass_components WHERE glass_id=?", params![clean_id])?;
        tx.execute("DELETE FROM glasses WHERE glass_id=?", params![clean_id])?;
        tx.execute(
            "INSERT INTO glasses (glass_id,name,origin,source,patent_id,basis,glass_family,revision,notes,brand_code) VALUES (?,?,?,?,?,?,?,?,?,?)",
            params![
                clean_id,
                anonymize_text(&c.name),
                c.source_kind,
                anonymize_text(&c.source),
                c.patent_id,
                c.basis.as_str(),
                classify_glass_family(&mol),
                revision + 1,
                anonymize_text(&c.notes),
                None::<&str>,
            ],
        )?;
        let mut merged: Vec<(String, f64)> = Vec::new();
        for p in &c.components {
            let ox = canonical_oxide_name(&p.oxide);
            match merged.iter_mut().find(|(o, _)| *o == ox) {
                Some(m) => m.1 += p.amount,
                None => merged.push((ox, p.amount)),
            }
        }
        for (ox, amount) in merged.into_iter().filter(|(_, a)| *a > 0.0) {
            tx.execute("INSERT INTO glass_components VALUES (?,?,?)", params![clean_id, ox, amount])?;
        }
        tx.execute(
            "DELETE FROM property_values WHERE glass_id=? AND (kind='reported' OR (kind='measured' AND coalesce(source,'') NOT LIKE 'experiment:%'))",
            params![clean_id],
        )?;
        let kind = kind_for_origin(&c.source_kind);
        for (key, v) in [
            (KEY_DENSITY, c.density),
            (KEY_E, c.young_modulus),
            (KEY_STRAIN, c.strain_point),
            (KEY_CTE, c.cte),
            (KEY_LIQUIDUS, c.liquidus),
        ] {
            if let Some(v) = v.filter(|v| v.is_finite()) {
                tx.execute(
                    "INSERT INTO property_values (glass_id,property,value,unit,kind,source) VALUES (?,?,?,?,?,?)",
                    params![clean_id, key, v, canonical_property(key).map(|d| d.unit), kind, anonymize_text(&c.source)],
                )?;
            }
        }
        tx.commit()?;
        Ok(clean_id)
    }

    /// Store model predictions for a glass as `kind='predicted'` (replacing older predictions).
    /// They are for the record only: no reader treats them as data.
    pub fn save_predictions(&self, glass_id: &str, pred: &Prediction, model_id: &str) -> Result<()> {
        let clean = anonymize_text(glass_id);
        let mut conn = self.rw()?;
        let tx = conn.transaction()?;
        tx.execute("DELETE FROM property_values WHERE glass_id=? AND kind='predicted'", params![clean])?;
        for b in &pred.breakdowns {
            tx.execute(
                "INSERT INTO property_values (glass_id,property,value,unit,kind,model_id,source) VALUES (?,?,?,?,'predicted',?,'model')",
                params![clean, canonical_property_key(&b.property_key), b.ensemble_val, b.unit, model_id],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    pub fn delete_composition(&self, glass_id: &str) -> Result<()> {
        let clean = anonymize_text(glass_id);
        if self.is_builtin_glass(&clean) {
            bail!("'{clean}' is part of the built-in patent-example dataset (read-only)");
        }
        let mut conn = self.rw()?;
        let tx = conn.transaction()?;
        tx.execute("DELETE FROM property_values WHERE glass_id=?", params![clean])?;
        tx.execute("DELETE FROM glass_components WHERE glass_id=?", params![clean])?;
        tx.execute("DELETE FROM glasses WHERE glass_id=?", params![clean])?;
        tx.commit()?;
        Ok(())
    }

    /// Record a measurement: the experiment row plus a `measured` property value.
    pub fn save_experiment(&self, e: &crate::domain::experiment::Experiment) -> Result<()> {
        e.validate()?;
        let key = match e.property.trim().to_ascii_lowercase().as_str() {
            "young_modulus" | "e" => KEY_E.to_string(),
            "strain_point" | "strain_point_c" | "ts" => KEY_STRAIN.to_string(),
            // "tg" is a glass-transition temperature, not a strain point.
            "tg" => "tg_C".to_string(),
            other => canonical_property_key(other),
        };
        let mut conn = self.rw()?;
        let tx = conn.transaction()?;
        tx.execute("DELETE FROM experiments WHERE id=?", params![e.id])?;
        tx.execute(
            "INSERT INTO experiments (id,glass_id,sample_id,method,measured_at,property,measured_value,unit,status,notes) VALUES (?,?,?,?,current_timestamp,?,?,?,?,?)",
            params![e.id, e.glass_id, e.sample_id, e.method, key, e.measured_value, e.unit, e.status, e.notes],
        )?;
        let src = format!("experiment:{}", e.id);
        tx.execute("DELETE FROM property_values WHERE source=?", params![src])?;
        if e.status != "OUTLIER" {
            let unit = if e.unit.trim().is_empty() {
                canonical_property(&key).map(|d| d.unit.to_string())
            } else {
                Some(e.unit.clone())
            };
            tx.execute(
                "INSERT INTO property_values (glass_id,property,value,unit,kind,method,source) VALUES (?,?,?,?,'measured',?,?)",
                params![e.glass_id, key, e.measured_value, unit, e.method, src],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    // ------------------------------------------------------------------ patents API

    fn read_patents(&self, origin: &str) -> Result<Vec<PatentClaimRecord>> {
        let conn = self.rw()?;
        let mut out: Vec<PatentClaimRecord> = Vec::new();
        let mut index: HashMap<String, usize> = HashMap::new();
        {
            let mut st = conn.prepare(
                "SELECT pa.patent_id, pa.brand_code, coalesce(pa.family_group,''), coalesce(pa.title,''), coalesce(pa.filing_date,''),
                        coalesce(pa.grant_date,''), coalesce(pa.expiry_date,''), coalesce(pa.status,''), coalesce(pa.application_domain,''),
                        pa.basis, coalesce(pa.url,''), c.claim_id,
                        coalesce((SELECT string_agg(text, ' | ') FROM patent_events e WHERE e.patent_id = pa.patent_id AND e.origin = pa.origin), '')
                 FROM patents pa JOIN claims c ON c.patent_id = pa.patent_id AND c.origin = pa.origin
                 WHERE pa.origin = ? ORDER BY pa.created_at DESC, pa.patent_id",
            )?;
            let mut rows = st.query(params![origin])?;
            while let Some(r) = rows.next()? {
                let brand: String = r.get(1)?;
                let cid: String = r.get(11)?;
                index.insert(cid, out.len());
                out.push(PatentClaimRecord {
                    patent_id: r.get(0)?,
                    family_group: r.get(2)?,
                    title: r.get(3)?,
                    assignee: brand.clone(),
                    manufacturer_group: brand,
                    filing_date: r.get(4)?,
                    grant_date: r.get(5)?,
                    expiry_date: r.get(6)?,
                    status: r.get(7)?,
                    application_domain: r.get(8)?,
                    basis: r.get(9)?,
                    oxide_bounds: HashMap::new(),
                    relational_constraints: Vec::new(),
                    property_bounds: HashMap::new(),
                    itc_337_status: r.get(12)?,
                    url: r.get(10)?,
                });
            }
        }
        let mut st = conn.prepare("SELECT claim_id, oxide, min_value, max_value FROM claim_oxide_bounds")?;
        let mut rows = st.query([])?;
        while let Some(r) = rows.next()? {
            let cid: String = r.get(0)?;
            if let Some(&i) = index.get(&cid) {
                out[i].oxide_bounds.insert(r.get(1)?, [r.get(2)?, r.get(3)?]);
            }
        }
        let mut st = conn.prepare("SELECT claim_id, name, expr, basis, min_value, max_value FROM claim_relations ORDER BY claim_id, seq")?;
        let mut rows = st.query([])?;
        while let Some(r) = rows.next()? {
            let cid: String = r.get(0)?;
            if let Some(&i) = index.get(&cid) {
                out[i].relational_constraints.push(RelationalConstraint {
                    name: r.get::<_, Option<String>>(1)?.unwrap_or_default(),
                    expr: r.get(2)?,
                    basis: r.get(3)?,
                    min: r.get(4)?,
                    max: r.get(5)?,
                });
            }
        }
        let mut st = conn.prepare("SELECT claim_id, property, min_value, max_value FROM claim_property_bounds")?;
        let mut rows = st.query([])?;
        while let Some(r) = rows.next()? {
            let cid: String = r.get(0)?;
            if let Some(&i) = index.get(&cid) {
                out[i].property_bounds.insert(r.get(1)?, PropertyBound { min: r.get(2)?, max: r.get(3)? });
            }
        }
        Ok(out)
    }

    /// Ingested (non built-in) claim sets, as used by the FTO scan.
    pub fn custom_patents(&self) -> Result<Vec<PatentClaimRecord>> {
        self.read_patents("ingested")
    }

    /// Built-in claim sets as stored in the database (mirror of data/patents.json).
    pub fn builtin_patents(&self) -> Result<Vec<PatentClaimRecord>> {
        self.read_patents("builtin")
    }

    /// Version of the stored ingested claim set (0 when none).
    pub fn ingested_patent_version(&self, patent_id: &str) -> i64 {
        self.rw()
            .ok()
            .and_then(|c| {
                c.query_row(
                    "SELECT version FROM patents WHERE patent_id=? AND origin='ingested'",
                    params![patent_id],
                    |r| r.get::<_, i64>(0),
                )
                .ok()
            })
            .unwrap_or(0)
    }

    /// Store (or replace) an ingested claim set. Keys are canonicalised; nothing is inferred.
    /// Callers that go through the engine get human approval before an existing id is replaced.
    pub fn save_custom_patent(&self, claim: &PatentClaimRecord, raw_source: &str) -> Result<()> {
        let mut rec = claim.clone();
        rec.manufacturer_group = anonymize_manufacturer(&rec.manufacturer_group);
        rec.assignee = rec.manufacturer_group.clone();
        rec.oxide_bounds = claim
            .oxide_bounds
            .iter()
            .map(|(k, v)| (canonical_bound_key(k), *v))
            .collect();
        rec.property_bounds = claim
            .property_bounds
            .iter()
            .map(|(k, v)| (canonical_property_key(k), v.clone()))
            .collect();
        let version = self.ingested_patent_version(&rec.patent_id) + 1;
        let mut conn = self.rw()?;
        let tx = conn.transaction()?;
        Self::delete_patent_rows(&tx, &rec.patent_id, "ingested")?;
        Self::insert_patent(&tx, &rec, "ingested", version, Some(raw_source))?;
        tx.commit()?;
        Ok(())
    }

    fn delete_patent_rows(conn: &Connection, patent_id: &str, origin: &str) -> Result<()> {
        let cid = claim_id(patent_id, origin);
        for t in ["claim_oxide_bounds", "claim_relations", "claim_property_bounds"] {
            conn.execute(&format!("DELETE FROM {t} WHERE claim_id=?"), params![cid])?;
        }
        conn.execute("DELETE FROM claims WHERE claim_id=?", params![cid])?;
        conn.execute("DELETE FROM patent_events WHERE patent_id=? AND origin=?", params![patent_id, origin])?;
        conn.execute("DELETE FROM patents WHERE patent_id=? AND origin=?", params![patent_id, origin])?;
        Ok(())
    }

    /// Deletes an ingested claim set only; built-in claim sets cannot be deleted.
    pub fn delete_custom_patent(&self, patent_id: &str) -> Result<()> {
        let mut conn = self.rw()?;
        let tx = conn.transaction()?;
        Self::delete_patent_rows(&tx, patent_id, "ingested")?;
        tx.commit()?;
        Ok(())
    }

    /// Original ingested text of a custom patent (kept so that undoing a delete restores it fully).
    pub fn custom_patent_raw_source(&self, patent_id: &str) -> Option<String> {
        let conn = self.rw().ok()?;
        conn.query_row(
            "SELECT raw_source FROM patents WHERE patent_id=? AND origin='ingested'",
            params![patent_id],
            |r| r.get::<_, Option<String>>(0),
        )
        .ok()
        .flatten()
    }

    /// Summary of the unified database for status/reporting.
    pub fn unified_summary(&self) -> serde_json::Value {
        let conn = match self.rw() {
            Ok(c) => c,
            Err(e) => return serde_json::json!({"error": e.to_string()}),
        };
        let count = |sql: &str| conn.query_row(sql, [], |r| r.get::<_, i64>(0)).unwrap_or(-1);
        serde_json::json!({
            "schema_version": meta_get(&conn, "schema_version"),
            "glasses_total": count("SELECT count(*) FROM glasses"),
            "glasses_builtin": count("SELECT count(*) FROM glasses WHERE read_only"),
            "glasses_working_set": count("SELECT count(*) FROM glasses WHERE NOT read_only"),
            "property_values_reported": count("SELECT count(*) FROM property_values WHERE kind='reported'"),
            "property_values_measured": count("SELECT count(*) FROM property_values WHERE kind='measured'"),
            "property_values_predicted": count("SELECT count(*) FROM property_values WHERE kind='predicted'"),
            "property_values_legacy_unverified": count("SELECT count(*) FROM property_values WHERE kind='legacy_unverified'"),
            "patents_builtin": count("SELECT count(*) FROM patents WHERE origin='builtin'"),
            "patents_ingested": count("SELECT count(*) FROM patents WHERE origin='ingested'"),
            "patents_with_examples": count("SELECT count(DISTINCT p.patent_id) FROM patents p JOIN glasses g ON g.patent_id = p.patent_id"),
            "migration_report": meta_get(&conn, "migration_v4_report"),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::design::{evaluate_fto_at, predict_with_basis};

    fn temp_db() -> (tempfile::TempDir, DatabaseService) {
        let dir = tempfile::tempdir().unwrap();
        let db = DatabaseService::new(dir.path().join("u.duckdb")).unwrap();
        (dir, db)
    }

    fn user_glass(id: &str, e: Option<f64>) -> Composition {
        Composition {
            id: id.into(),
            name: id.into(),
            source: "lab book".into(),
            source_kind: "user_updated".into(),
            basis: Basis::Mol,
            components: vec![
                Component { oxide: "SiO2".into(), amount: 67.25 },
                Component { oxide: "Al2O3".into(), amount: 16.5 },
                Component { oxide: "B2O3".into(), amount: 4.75 },
                Component { oxide: "MgO".into(), amount: 6.0 },
                Component { oxide: "CaO".into(), amount: 5.5 },
            ],
            density: None,
            young_modulus: e,
            strain_point: None,
            cte: None,
            liquidus: None,
            notes: String::new(),
            patent_id: None,
        }
    }

    #[test]
    fn builtin_claim_sets_are_mirrored_without_loss() {
        let (_d, db) = temp_db();
        let stored = db.builtin_patents().unwrap();
        let bundle = &fto_bundle().patents;
        assert_eq!(stored.len(), bundle.len());
        for p in bundle {
            let s = stored.iter().find(|s| s.patent_id == p.patent_id).unwrap();
            assert_eq!(s.oxide_bounds.len(), p.oxide_bounds.len(), "{}: oxide bounds lost", p.patent_id);
            for (k, v) in &p.oxide_bounds {
                assert_eq!(s.oxide_bounds.get(k), Some(v), "{} {k}", p.patent_id);
            }
            assert_eq!(s.relational_constraints.len(), p.relational_constraints.len(), "{}", p.patent_id);
            assert_eq!(s.property_bounds.len(), p.property_bounds.len(), "{}", p.patent_id);
        }
        // The wide view keeps the bounds the old fixed table dropped (fining agents, R2O_total, Tg...).
        let page = db
            .query("SELECT As2O3_max, Sb2O3_max, R2O_total_max FROM patent_ranges WHERE patent_id='FAKE-0001' AND origin='builtin'", 5)
            .unwrap();
        assert_eq!(page.rows.len(), 1);
        assert_eq!(page.rows[0], vec!["0.051", "0.05", "0.097"]);
        let n: i64 = db
            .query("SELECT count(*) FROM patent_ranges WHERE origin='builtin'", 5)
            .unwrap()
            .rows[0][0]
            .parse()
            .unwrap();
        assert_eq!(n as usize, bundle.len());
    }

    #[test]
    fn builtin_patent_examples_are_seeded_linked_and_read_only() {
        let (_d, db) = temp_db();
        let expected = BUILTIN_GLASSES_CSV.lines().count() - 1;
        let all = db.all_glasses().unwrap();
        let builtin: Vec<_> = all.iter().filter(|g| g.source_kind == "patent_example").collect();
        assert!(builtin.len() + 1 >= expected, "{} of {expected}", builtin.len());
        assert!(builtin.iter().all(|g| g.patent_id.is_some()));
        // Examples link to stored claim sets where one exists.
        let linked: i64 = db
            .query("SELECT count(DISTINCT g.patent_id) FROM glasses g JOIN patents p ON p.patent_id = g.patent_id", 5)
            .unwrap()
            .rows[0][0]
            .parse()
            .unwrap();
        assert!(linked >= 10, "{linked}");
        // The working set does not contain them; the API refuses to change them.
        assert!(db.compositions().unwrap().iter().all(|c| c.source_kind != "patent_example"));
        let id = builtin[0].id.clone();
        let mut edited = builtin[0].clone();
        edited.young_modulus = Some(99.0);
        assert!(db.save_composition(&edited).is_err());
        assert!(db.delete_composition(&id).is_err());
        assert!(db.is_builtin_glass(&id));
        // Reported values only: no row of the built-in dataset carries a predicted value.
        let pred: i64 = db
            .query("SELECT count(*) FROM property_values v JOIN glasses g USING (glass_id) WHERE g.read_only AND v.kind <> 'reported'", 5)
            .unwrap()
            .rows[0][0]
            .parse()
            .unwrap();
        assert_eq!(pred, 0);
    }

    #[test]
    fn working_set_is_not_truncated_at_500() {
        let (_d, db) = temp_db();
        let before = db.compositions().unwrap().len();
        for i in 0..520 {
            db.save_composition(&user_glass(&format!("BULK-{i:04}"), None)).unwrap();
        }
        assert_eq!(db.compositions().unwrap().len(), before + 520);
    }

    #[test]
    fn predictions_are_never_read_back_as_data() {
        let (_d, db) = temp_db();
        let g = user_glass("EXP-PRED", None);
        let id = db.save_composition(&g).unwrap();
        let pred = predict_with_basis(&g.components, Basis::Mol);
        db.save_predictions(&id, &pred, "builtin").unwrap();
        let back = db.glass(&id).unwrap().unwrap();
        assert!(back.young_modulus.is_none() && back.strain_point.is_none() && back.density.is_none());
        assert!(!db.training_glasses().unwrap().iter().any(|c| c.id == id));
        let page = db
            .query(&format!("SELECT young_modulus FROM composition_properties WHERE glass_id='{id}'"), 5)
            .unwrap();
        assert_eq!(page.rows[0][0], "—");
        // A reported value is data, and composition decimals are kept as sent.
        db.save_composition(&user_glass("EXP-PRED", Some(82.5))).unwrap();
        let back = db.glass(&id).unwrap().unwrap();
        assert_eq!(back.young_modulus, Some(82.5));
        assert_eq!(back.components.iter().find(|c| c.oxide == "SiO2").unwrap().amount, 67.25);
        assert!(db.training_glasses().unwrap().iter().any(|c| c.id == id));
    }

    #[test]
    fn measurements_are_measured_values_and_tg_is_not_strain_point() {
        let (_d, db) = temp_db();
        let id = db.save_composition(&user_glass("EXP-MEAS", Some(80.0))).unwrap();
        let exp = |eid: &str, prop: &str, v: f64| crate::domain::experiment::Experiment {
            id: eid.into(),
            glass_id: id.clone(),
            sample_id: "S1".into(),
            property: prop.into(),
            measured_value: v,
            unit: String::new(),
            status: "MEASURED".into(),
            method: "test".into(),
            notes: String::new(),
            measured_at: String::new(),
        };
        db.save_experiment(&exp("X1", "young_modulus", 83.0)).unwrap();
        db.save_experiment(&exp("X2", "tg", 760.0)).unwrap();
        let g = db.glass(&id).unwrap().unwrap();
        assert_eq!(g.young_modulus, Some(83.0), "measured beats reported");
        assert_eq!(g.strain_point, None, "a Tg measurement is not a strain point");
        let page = db
            .query(&format!("SELECT tg_c, is_measured FROM composition_properties WHERE glass_id='{id}'"), 5)
            .unwrap();
        assert_eq!(page.rows[0], vec![760.0f64.to_string(), "true".to_string()]);
    }

    #[test]
    fn ingested_version_of_a_builtin_patent_is_separate_and_deletable() {
        let (_d, db) = temp_db();
        let mut p = fto_bundle().patents.iter().find(|p| p.patent_id == "FAKE-0001").unwrap().clone();
        p.oxide_bounds.insert("SiO2".into(), [60.0, 75.0]);
        db.save_custom_patent(&p, "raw").unwrap();
        db.save_custom_patent(&p, "raw v2").unwrap();
        assert_eq!(db.ingested_patent_version("FAKE-0001"), 2);
        assert_eq!(db.custom_patent_raw_source("FAKE-0001").as_deref(), Some("raw v2"));
        let comp = crate::domain::composition::parse_components("SiO2:68, Al2O3:10.5, B2O3:10, MgO:2, CaO:8.5, SrO:1").unwrap();
        let pred = predict_with_basis(&comp, Basis::Mol);
        let rep = evaluate_fto_at(&comp, Basis::Mol, &pred, &db.custom_patents().unwrap(), (2026, 1, 1));
        let r = rep.results.iter().find(|r| r.patent_id == "FAKE-0001").unwrap();
        assert!(r.notes.iter().any(|n| n.contains("replaces the built-in claim set")));
        db.delete_custom_patent("FAKE-0001").unwrap();
        assert!(db.custom_patents().unwrap().is_empty());
        assert_eq!(db.builtin_patents().unwrap().len(), fto_bundle().patents.len(), "built-in claim set must survive");
    }

    #[test]
    fn legacy_v3_database_is_migrated_and_predictions_are_separated() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("old.duckdb");
        {
            let c = Connection::open(&path).unwrap();
            c.execute_batch(
                "CREATE TABLE metadata (key VARCHAR PRIMARY KEY, value VARCHAR);
                 CREATE TABLE datasets (id VARCHAR PRIMARY KEY, name VARCHAR NOT NULL, table_name VARCHAR UNIQUE NOT NULL, source VARCHAR NOT NULL, row_count BIGINT NOT NULL, created_at TIMESTAMP DEFAULT current_timestamp);
                 CREATE TABLE compositions (id VARCHAR PRIMARY KEY, name VARCHAR NOT NULL, description VARCHAR, source VARCHAR, source_kind VARCHAR, basis VARCHAR NOT NULL, revision INTEGER DEFAULT 1, tags VARCHAR, created_at TIMESTAMP DEFAULT current_timestamp, density DOUBLE, young_modulus DOUBLE, tg DOUBLE, cte DOUBLE, liquidus DOUBLE, notes VARCHAR);
                 CREATE TABLE composition_components (glass_id VARCHAR NOT NULL, oxide VARCHAR NOT NULL, amount DOUBLE NOT NULL, PRIMARY KEY(glass_id, oxide));
                 CREATE TABLE custom_patents (patent_id VARCHAR PRIMARY KEY, manufacturer_group VARCHAR NOT NULL, family_group VARCHAR NOT NULL, title VARCHAR NOT NULL, basis VARCHAR NOT NULL, expiry_date VARCHAR NOT NULL, status VARCHAR NOT NULL, oxide_bounds_json VARCHAR NOT NULL, relational_json VARCHAR NOT NULL, property_bounds_json VARCHAR NOT NULL, raw_source VARCHAR, created_at TIMESTAMP DEFAULT current_timestamp);
                 CREATE TABLE patent_ranges (patent_id VARCHAR PRIMARY KEY);
                 CREATE TABLE composition_properties (glass_id VARCHAR PRIMARY KEY);
                 CREATE TABLE synthetic_glass AS SELECT 1 AS id;
                 INSERT INTO compositions (id,name,source,source_kind,basis,density,young_modulus,tg,cte,liquidus,notes) VALUES
                   ('AF-REF-1','bench','C','benchmark','mol%',2.4,74.0,670.0,32.0,1150.0,''),
                   ('EXP-1','mine','lab book','user_updated','mol%',NULL,81.0,700.0,NULL,NULL,'');
                 INSERT INTO composition_components VALUES ('AF-REF-1','SiO2',69),('AF-REF-1','Al2O3',10),('AF-REF-1','B2O3',10),('AF-REF-1','CaO',11),
                   ('EXP-1','SiO2',67),('EXP-1','Al2O3',16),('EXP-1','B2O3',5),('EXP-1','MgO',6),('EXP-1','CaO',6);
                 INSERT INTO custom_patents VALUES ('US99999999B2','C','fam','t','mol%','2044-01-01','Active (AI Ingested)','{\"SiO2\":[60.0,70.0]}','[]','{}','text',current_timestamp);",
            )
            .unwrap();
        }
        let db = DatabaseService::new(&path).unwrap();
        let exp1 = db.glass("EXP-1").unwrap().unwrap();
        assert_eq!(exp1.components.len(), 5);
        assert_eq!(exp1.young_modulus, None, "unverified legacy values are not served as data");
        let mut kinds = db
            .query("SELECT glass_id, kind, count(*) FROM property_values WHERE glass_id IN ('AF-REF-1','EXP-1') GROUP BY ALL", 10)
            .unwrap()
            .rows;
        kinds.sort();
        assert_eq!(kinds, vec![vec!["AF-REF-1", "predicted", "5"], vec!["EXP-1", "legacy_unverified", "2"]]);
        let p = db.custom_patents().unwrap();
        assert_eq!(p.len(), 1);
        assert_eq!(p[0].expiry_date, "", "placeholder expiry removed");
        assert!(p[0].status.starts_with("Unverified"));
        for t in ["legacy_v3_compositions", "legacy_v3_custom_patents", "legacy_v3_patent_ranges"] {
            assert!(db.query(&format!("SELECT count(*) FROM {t}"), 1).is_ok(), "{t} kept");
        }
        assert!(db.query("SELECT count(*) FROM synthetic_glass", 1).is_err());
        // composition_properties / patent_ranges are now views over the unified tables.
        assert!(db.query("SELECT young_modulus, strain_point_c, is_measured FROM composition_properties", 1).is_ok());
        assert!(db.unified_summary()["migration_report"].as_str().unwrap_or("").contains("legacy_unverified"));
        // Re-opening is idempotent.
        drop(db);
        let db = DatabaseService::new(&path).unwrap();
        assert_eq!(db.custom_patents().unwrap().len(), 1);
    }
}
