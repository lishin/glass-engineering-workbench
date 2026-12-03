//! Data-source catalog: which glass (composition) databases and patent databases are loaded and
//! active.
//!
//! * `data_sources` lists every source. Shipped, validated data is `status = 'verified'`
//!   (`builtin-glasses`, `builtin-patents`) and is the only thing active by default. Everything a
//!   person loads is `status = 'format_checked'`: the file was read, its columns were mapped and
//!   its values were range-checked, but nobody has confirmed the *content* (basis, provenance).
//! * Glass sources are stored as standardised tables `gsrc_<id>` (columns: `rid`, `basis`,
//!   `group_id`, one column per oxide the app knows, `other_oxides`, six canonical properties).
//!   Two input formats are understood: `gew_glass_v1` (the user-made format, see
//!   [`glass_template_csv`]) and `sciglass_wide` (the full SciGlass table).
//! * Patent sources keep one JSON record per claim set in `patent_source_items`.
//!
//! Nothing here guesses: a source without a declared composition basis is kept but excluded from
//! training; implausible property values are removed (and counted), never "fixed".

use super::{DatabaseService, ident, literal};
use crate::domain::composition::{
    Basis, Component, Composition, OXIDES, anonymize_manufacturer, anonymize_text, molecular_weight,
};
use crate::domain::design::{PatentClaimRecord, PropertyBound, RelationalConstraint, fto_bundle};
use crate::domain::vocab::canonical_property_key;
use anyhow::{Context as _, Result, bail};
use duckdb::{Connection, params};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

pub const SRC_BUILTIN_GLASSES: &str = "builtin-glasses";
pub const SRC_BUILTIN_PATENTS: &str = "builtin-patents";
pub const SRC_SCIGLASS_CURATED: &str = "sciglass-curated";
/// Virtual patent source: claim sets ingested through `ingest_patent` (always scanned).
pub const SRC_INGESTED: &str = "ingested-patents";

pub const FORMAT_GLASS_V1: &str = "gew_glass_v1";
pub const FORMAT_SCIGLASS_WIDE: &str = "sciglass_wide";
pub const FORMAT_PATENT_V1: &str = "gew_patent_v1";

/// Rows read per source when training (deterministic pseudo-random sample).
pub const TRAIN_MAX_ROWS_PER_SOURCE: usize = 20_000;

/// Canonical properties of a standardised glass table: (column, plausible low, plausible high).
const PROP_COLS: &[(&str, f64, f64)] = &[
    ("density_g_cm3", 1.0, 8.0),
    ("youngs_modulus_GPa", 10.0, 200.0),
    ("strain_point_C", 200.0, 1000.0),
    ("tg_C", 100.0, 1200.0),
    ("cte_10e7_per_C", 0.0, 200.0),
    ("liquidus_temp_C", 400.0, 2000.0),
];

/// Accepted input column names (lower-case) of the `gew_glass_v1` format. `tg` alone is NOT
/// accepted (the app uses it as an alias of the strain point); glass transition is `tg_C`.
fn prop_aliases(key: &str) -> &'static [&'static str] {
    match key {
        "density_g_cm3" => &["density_g_cm3", "density"],
        "youngs_modulus_GPa" => &["youngs_modulus_gpa", "young_modulus", "youngs_modulus"],
        "strain_point_C" => &["strain_point_c", "strain_point"],
        "tg_C" => &["tg_c"],
        "cte_10e7_per_C" => &["cte_10e7_per_c", "cte"],
        "liquidus_temp_C" => &["liquidus_temp_c", "liquidus"],
        _ => &[],
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct SourceInfo {
    pub source_id: String,
    /// `glass` or `patent`.
    pub kind: String,
    pub name: String,
    /// `builtin`, `loaded` (a file someone loaded) or `user` (virtual: ingested patents).
    pub origin: String,
    /// `verified` (shipped and validated) or `format_checked` (readable, content not confirmed).
    pub status: String,
    pub format: String,
    /// `mol%`, `wt%`, `per_row` or `unverified` (glass sources).
    pub basis: String,
    pub basis_note: String,
    pub table_name: String,
    pub file: String,
    pub rows: i64,
    pub active: bool,
    pub note: String,
    pub report: Value,
    pub created_at: String,
}

fn num_expr(col: &str) -> String {
    format!("TRY_CAST({} AS DOUBLE)", ident(col))
}

fn find_ci<'a>(cols: &'a [String], names: &[&str]) -> Option<&'a String> {
    names
        .iter()
        .find_map(|n| cols.iter().find(|c| c.trim().eq_ignore_ascii_case(n)))
}

fn looks_like_oxide(n: &str) -> bool {
    let mut chars = n.chars();
    let Some(first) = chars.next() else { return false };
    if !first.is_ascii_uppercase() || !n.chars().all(|c| c.is_ascii_alphanumeric()) {
        return false;
    }
    let t = n.trim_end_matches(|c: char| c.is_ascii_digit());
    t.len() >= 2 && t.ends_with('O')
}

/// Source ids: 2-40 characters of a-z, 0-9, '-' or '_', starting with a letter or digit.
pub fn valid_source_id(id: &str) -> bool {
    let l = id.len();
    (2..=40).contains(&l)
        && id
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_')
        && id.chars().next().is_some_and(|c| c.is_ascii_alphanumeric())
}

fn known_sum_sql() -> String {
    OXIDES
        .iter()
        .map(|(n, _)| ident(n))
        .collect::<Vec<_>>()
        .join(" + ")
}

fn reader_sql(path: &Path) -> Result<String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let p = literal(&path.to_string_lossy());
    Ok(match ext.as_str() {
        "parquet" => format!("read_parquet({p})"),
        "csv" => format!("read_csv_auto({p}, all_varchar=true, sample_size=-1)"),
        "tsv" => format!("read_csv_auto({p}, all_varchar=true, sample_size=-1, delim='\\t')"),
        other => bail!("glass sources must be .csv, .tsv or .parquet (got '.{other}')"),
    })
}

fn describe_columns(conn: &Connection, reader: &str) -> Result<Vec<String>> {
    let mut stmt = conn.prepare(&format!("DESCRIBE SELECT * FROM {reader}"))?;
    let cols = stmt
        .query_map([], |r| r.get::<_, String>(0))?
        .collect::<duckdb::Result<Vec<_>>>()?;
    Ok(cols)
}

fn basis_literal(b: &str) -> Result<&'static str> {
    match b.trim().to_ascii_lowercase().as_str() {
        "mol%" | "mol" | "mole%" => Ok("mol%"),
        "wt%" | "wt" | "weight%" => Ok("wt%"),
        "unverified" | "" => Ok("unverified"),
        other => bail!("basis must be 'mol%' or 'wt%' (got '{other}')"),
    }
}

/// Header-only CSV for a user-made glass database (`gew_glass_v1`).
pub fn glass_template_csv() -> String {
    let mut cols: Vec<String> = vec!["id".into(), "basis".into(), "group_id".into()];
    for ox in [
        "SiO2", "Al2O3", "B2O3", "MgO", "CaO", "SrO", "BaO", "ZnO", "Li2O", "Na2O", "K2O", "P2O5",
        "TiO2", "ZrO2", "SnO2",
    ] {
        cols.push(ox.into());
    }
    for (p, _, _) in PROP_COLS {
        cols.push((*p).into());
    }
    format!("{}\n", cols.join(","))
}

/// JSON template for a user-made patent database (`gew_patent_v1`). `patents` is empty; the
/// `_example_record` key documents the shape and is ignored by the loader.
pub fn patent_template_json() -> String {
    let v = json!({
        "format": FORMAT_PATENT_V1,
        "patents": [],
        "_example_record": {
            "patent_id": "XX-0000000-A",
            "title": "short neutral title",
            "assignee": "UNK",
            "manufacturer_group": "UNK",
            "basis": "mol%",
            "expiry_date": "2040-01-01",
            "status": "Unverified (entered by hand)",
            "oxide_bounds": {"SiO2": [60.0, 75.0], "Al2O3": [10.0, 20.0]},
            "relational_constraints": [
                {"name": "RO/Al2O3", "expr": "RO / Al2O3", "min": 0.5, "max": 1.2}
            ],
            "property_bounds": {"youngs_modulus_GPa": {"min": 75.0, "max": null}}
        }
    });
    serde_json::to_string_pretty(&v).unwrap_or_default() + "\n"
}

#[derive(Debug, Deserialize)]
struct RawPatent {
    patent_id: String,
    #[serde(default)]
    family_group: String,
    #[serde(default)]
    title: String,
    #[serde(default)]
    assignee: String,
    #[serde(default)]
    manufacturer_group: String,
    #[serde(default)]
    filing_date: String,
    #[serde(default)]
    grant_date: String,
    #[serde(default)]
    expiry_date: String,
    #[serde(default)]
    status: String,
    #[serde(default)]
    application_domain: String,
    #[serde(default)]
    basis: String,
    #[serde(default)]
    oxide_bounds: HashMap<String, [f64; 2]>,
    #[serde(default)]
    relational_constraints: Vec<RelationalConstraint>,
    #[serde(default)]
    property_bounds: HashMap<String, PropertyBound>,
    #[serde(default)]
    itc_337_status: String,
    #[serde(default)]
    url: String,
}

const PSEUDO_BOUNDS: &[&str] = &["R2O_total", "RO_total"];

fn convert_patent(raw: RawPatent, source_id: &str) -> std::result::Result<PatentClaimRecord, String> {
    let id = raw.patent_id.trim().to_string();
    if id.is_empty() || id.len() > 64 || id.chars().any(|c| c.is_control()) {
        return Err("patent_id is empty, longer than 64 characters or has control characters".into());
    }
    let basis = match raw.basis.trim().to_ascii_lowercase().as_str() {
        "mol%" | "mol" => "mol%",
        "wt%" | "wt" => "wt%",
        "" => return Err(format!("{id}: 'basis' is required (mol% or wt%); it is never guessed")),
        other => return Err(format!("{id}: basis '{other}' is not mol% or wt%")),
    };
    let mut bounds = HashMap::new();
    for (k, v) in &raw.oxide_bounds {
        let key = crate::domain::composition::canonical_oxide_name(k);
        if molecular_weight(&key).is_none() && !PSEUDO_BOUNDS.contains(&key.as_str()) {
            return Err(format!("{id}: unknown oxide '{k}' in oxide_bounds"));
        }
        if !v[0].is_finite() || !v[1].is_finite() || v[0] > v[1] || v[0] < 0.0 || v[1] > 100.0 {
            return Err(format!("{id}: bound for {k} must satisfy 0 <= min <= max <= 100 (got {v:?})"));
        }
        bounds.insert(key, *v);
    }
    let mut pb = HashMap::new();
    for (k, v) in &raw.property_bounds {
        let key = canonical_property_key(k);
        if v.min.is_some_and(|x| !x.is_finite())
            || v.max.is_some_and(|x| !x.is_finite())
            || matches!((v.min, v.max), (Some(a), Some(b)) if a > b)
        {
            return Err(format!("{id}: property bound for {k} is not finite or min > max"));
        }
        pb.insert(key, v.clone());
    }
    for rc in &raw.relational_constraints {
        if rc.expr.trim().is_empty() || !rc.min.is_finite() || !rc.max.is_finite() || rc.min > rc.max {
            return Err(format!("{id}: relational constraint '{}' is invalid", rc.name));
        }
    }
    let assignee = if raw.assignee.trim().is_empty() {
        "UNK".to_string()
    } else {
        anonymize_manufacturer(&raw.assignee)
    };
    let group = if raw.manufacturer_group.trim().is_empty() {
        assignee.clone()
    } else {
        anonymize_manufacturer(&raw.manufacturer_group)
    };
    Ok(PatentClaimRecord {
        patent_id: id,
        family_group: anonymize_text(&raw.family_group),
        title: anonymize_text(&raw.title),
        assignee,
        manufacturer_group: group,
        filing_date: raw.filing_date,
        grant_date: raw.grant_date,
        expiry_date: raw.expiry_date,
        status: if raw.status.trim().is_empty() {
            format!("Unverified (loaded from source {source_id})")
        } else {
            anonymize_text(&raw.status)
        },
        application_domain: raw.application_domain,
        basis: basis.to_string(),
        oxide_bounds: bounds,
        relational_constraints: raw.relational_constraints,
        property_bounds: pb,
        itc_337_status: anonymize_text(&raw.itc_337_status),
        url: raw.url,
    })
}

/// Options of [`DatabaseService::load_glass_source`].
pub struct GlassLoad<'a> {
    pub source_id: &'a str,
    pub name: Option<&'a str>,
    pub path: &'a Path,
    /// `gew_glass_v1` or `sciglass_wide`; detected from the columns when `None`.
    pub format: Option<&'a str>,
    /// Basis of rows that do not carry their own `basis` value (`mol%` or `wt%`).
    pub basis: Option<&'a str>,
}

impl DatabaseService {
    /// Create the catalog tables and the shipped sources (idempotent). Called by `migrate()`.
    pub(super) fn ensure_sources(&self) -> Result<()> {
        let conn = self.rw()?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS data_sources (
               source_id VARCHAR PRIMARY KEY, kind VARCHAR NOT NULL, name VARCHAR NOT NULL,
               origin VARCHAR NOT NULL, status VARCHAR NOT NULL, format VARCHAR NOT NULL,
               basis VARCHAR, basis_note VARCHAR, table_name VARCHAR, file VARCHAR,
               rows BIGINT NOT NULL DEFAULT 0, active BOOLEAN NOT NULL DEFAULT FALSE,
               note VARCHAR, report VARCHAR, created_at TIMESTAMP DEFAULT current_timestamp);
             CREATE TABLE IF NOT EXISTS patent_source_items (
               source_id VARCHAR NOT NULL, patent_id VARCHAR NOT NULL, record_json VARCHAR NOT NULL,
               PRIMARY KEY (source_id, patent_id));",
        )?;
        let glasses: i64 = conn
            .query_row("SELECT COUNT(*) FROM glasses", [], |r| r.get(0))
            .unwrap_or(0);
        let curated: i64 = conn
            .query_row("SELECT COUNT(*) FROM sciglass", [], |r| r.get(0))
            .unwrap_or(58499);
        let patents = fto_bundle().patents.len() as i64;
        let shipped: [(&str, &str, &str, &str, &str, &str, &str, &str, i64, bool, &str); 3] = [
            (
                SRC_BUILTIN_GLASSES,
                "glass",
                "Built-in patent examples + your own glasses",
                "builtin",
                "verified",
                "builtin",
                "per_row",
                "reported basis of each patent example (data/glasses.csv)",
                glasses,
                true,
                "Shipped data checked by the data build (sum flags, duplicates, restored rows excluded).",
            ),
            (
                SRC_BUILTIN_PATENTS,
                "patent",
                "Built-in patent claim sets",
                "builtin",
                "verified",
                "builtin",
                "",
                "",
                patents,
                true,
                "Shipped claim sets (data/patents.json); the patent team must confirm every result.",
            ),
            (
                SRC_SCIGLASS_CURATED,
                "glass",
                "SciGlass curated oxide glasses (embedded subset)",
                "builtin",
                "format_checked",
                "sciglass_curated",
                "mol%",
                "convention of the existing built-in sciglass table; not independently confirmed",
                curated,
                false,
                "Some strain-point values were filled as Tg-38 C and some Tg copied from strain point; use measured values only.",
            ),
        ];
        for (id, kind, name, origin, status, fmt, basis, bnote, rows, active, note) in shipped {
            conn.execute(
                "INSERT INTO data_sources (source_id,kind,name,origin,status,format,basis,basis_note,table_name,rows,active,note,report) \
                 VALUES (?,?,?,?,?,?,?,?,?,?,?,?,'{}') ON CONFLICT (source_id) DO NOTHING",
                params![id, kind, name, origin, status, fmt, basis, bnote, "", rows, active, note],
            )?;
            conn.execute(
                "UPDATE data_sources SET rows=? WHERE source_id=?",
                params![rows, id],
            )?;
        }
        Ok(())
    }

    fn source_from_row(r: &duckdb::Row<'_>) -> duckdb::Result<SourceInfo> {
        let report: String = r.get(13)?;
        Ok(SourceInfo {
            source_id: r.get(0)?,
            kind: r.get(1)?,
            name: r.get(2)?,
            origin: r.get(3)?,
            status: r.get(4)?,
            format: r.get(5)?,
            basis: r.get(6)?,
            basis_note: r.get(7)?,
            table_name: r.get(8)?,
            file: r.get(9)?,
            rows: r.get(10)?,
            active: r.get(11)?,
            note: r.get(12)?,
            report: serde_json::from_str(&report).unwrap_or(Value::Null),
            created_at: r.get(14)?,
        })
    }

    const SOURCE_COLS: &'static str = "source_id, kind, name, origin, status, format, coalesce(basis,''), coalesce(basis_note,''), \
         coalesce(table_name,''), coalesce(file,''), rows, active, coalesce(note,''), coalesce(report,'{}'), CAST(created_at AS VARCHAR)";

    /// All sources (optionally one `kind`: `glass` or `patent`), shipped first. The virtual
    /// `ingested-patents` source is included with the current number of ingested claim sets.
    pub fn list_sources(&self, kind: Option<&str>) -> Result<Vec<SourceInfo>> {
        let mut out = {
            let conn = self.rw()?;
            let mut stmt = conn.prepare(&format!(
                "SELECT {} FROM data_sources ORDER BY CASE origin WHEN 'builtin' THEN 0 ELSE 1 END, created_at, source_id",
                Self::SOURCE_COLS
            ))?;
            stmt.query_map([], Self::source_from_row)?
                .collect::<duckdb::Result<Vec<_>>>()?
        };
        let ingested = self.custom_patents().map(|v| v.len() as i64).unwrap_or(0);
        out.push(SourceInfo {
            source_id: SRC_INGESTED.into(),
            kind: "patent".into(),
            name: "Patents you ingested (ingest_patent)".into(),
            origin: "user".into(),
            status: "user_ingested".into(),
            format: "ingested".into(),
            basis: String::new(),
            basis_note: String::new(),
            table_name: String::new(),
            file: String::new(),
            rows: ingested,
            active: true,
            note: "Always scanned. Claim ranges are never inferred; check scope_unknown_count.".into(),
            report: Value::Null,
            created_at: String::new(),
        });
        if let Some(k) = kind {
            let k = k.trim().to_ascii_lowercase();
            if !matches!(k.as_str(), "glass" | "patent") {
                bail!("kind must be 'glass' or 'patent' (got '{k}')");
            }
            out.retain(|s| s.kind == k);
        }
        Ok(out)
    }

    pub fn source(&self, source_id: &str) -> Result<Option<SourceInfo>> {
        Ok(self
            .list_sources(None)?
            .into_iter()
            .find(|s| s.source_id.eq_ignore_ascii_case(source_id.trim())))
    }

    /// Active glass sources (ids), shipped first.
    pub fn active_glass_source_ids(&self) -> Result<Vec<String>> {
        Ok(self
            .list_sources(Some("glass"))?
            .into_iter()
            .filter(|s| s.active)
            .map(|s| s.source_id)
            .collect())
    }

    /// Whether the built-in claim sets are part of the FTO scan.
    pub fn builtin_patents_active(&self) -> bool {
        self.source(SRC_BUILTIN_PATENTS)
            .ok()
            .flatten()
            .map(|s| s.active)
            .unwrap_or(true)
    }

    /// Push the catalog's choice into the process-wide FTO switch. Call after activating or
    /// deactivating `builtin-patents` and at startup.
    pub fn apply_scan_scope(&self) {
        crate::domain::design::set_builtin_patent_scan(self.builtin_patents_active());
    }

    pub fn set_source_active(&self, source_id: &str, active: bool) -> Result<SourceInfo> {
        let Some(src) = self.source(source_id)? else {
            bail!("unknown source '{source_id}' (see list_sources)");
        };
        if src.source_id == SRC_INGESTED {
            bail!("'{SRC_INGESTED}' is always scanned; delete a claim set with delete_patent instead");
        }
        let conn = self.rw()?;
        conn.execute(
            "UPDATE data_sources SET active=? WHERE source_id=?",
            params![active, src.source_id],
        )?;
        drop(conn);
        Ok(self.source(&src.source_id)?.expect("source exists"))
    }

    /// Remove a loaded source and its data. Shipped sources cannot be removed (deactivate them).
    pub fn remove_source(&self, source_id: &str) -> Result<()> {
        let Some(src) = self.source(source_id)? else {
            bail!("unknown source '{source_id}'");
        };
        if src.origin != "loaded" {
            bail!("'{}' is a shipped source and cannot be removed; deactivate it instead", src.source_id);
        }
        let mut conn = self.rw()?;
        let tx = conn.transaction()?;
        if src.kind == "glass" && !src.table_name.is_empty() {
            tx.execute_batch(&format!("DROP TABLE IF EXISTS {}", ident(&src.table_name)))?;
        }
        tx.execute("DELETE FROM patent_source_items WHERE source_id=?", params![src.source_id])?;
        tx.execute("DELETE FROM data_sources WHERE source_id=?", params![src.source_id])?;
        tx.commit()?;
        Ok(())
    }

    /// Claim sets the FTO scan uses besides the built-in ones: ingested claim sets plus every
    /// active patent source. Ingested sets win on equal ids; when the built-in set is active it
    /// wins over a source record with the same id (so a loaded file cannot silently replace it).
    pub fn scan_patents(&self) -> Result<Vec<PatentClaimRecord>> {
        let mut out = self.custom_patents()?;
        let mut seen: HashSet<String> = out.iter().map(|p| p.patent_id.to_ascii_lowercase()).collect();
        if self.builtin_patents_active() {
            for p in &fto_bundle().patents {
                seen.insert(p.patent_id.to_ascii_lowercase());
            }
        }
        let active: Vec<String> = self
            .list_sources(Some("patent"))?
            .into_iter()
            .filter(|s| s.active && s.origin == "loaded")
            .map(|s| s.source_id)
            .collect();
        if active.is_empty() {
            return Ok(out);
        }
        let conn = self.rw()?;
        for sid in active {
            let mut stmt = conn.prepare(
                "SELECT record_json FROM patent_source_items WHERE source_id=? ORDER BY patent_id",
            )?;
            let rows = stmt
                .query_map(params![sid], |r| r.get::<_, String>(0))?
                .collect::<duckdb::Result<Vec<_>>>()?;
            for js in rows {
                if let Ok(rec) = serde_json::from_str::<PatentClaimRecord>(&js) {
                    if seen.insert(rec.patent_id.to_ascii_lowercase()) {
                        out.push(rec);
                    }
                }
            }
        }
        Ok(out)
    }

    fn check_new_source_id(&self, id: &str) -> Result<()> {
        if !valid_source_id(id) {
            bail!("source_id must be 2-40 characters of a-z, 0-9, '-' or '_' (got '{id}')");
        }
        if crate::domain::composition::contains_company_name(id) {
            bail!("source_id must not contain a company or brand name");
        }
        if self.source(id)?.is_some() {
            bail!("source '{id}' already exists; remove_source it first or pick another id");
        }
        Ok(())
    }

    /// Read a glass database file into a standardised table and register it. The file is only
    /// read; nothing is executed. Returns the catalog entry with the format-check report.
    pub fn load_glass_source(&self, o: &GlassLoad<'_>) -> Result<SourceInfo> {
        let id = o.source_id.trim();
        self.check_new_source_id(id)?;
        let table = format!("gsrc_{}", id.replace('-', "_"));
        let default_basis = match o.basis {
            Some(b) => basis_literal(b)?,
            None => "unverified",
        };
        let reader = reader_sql(o.path)?;
        let file_name = anonymize_text(
            &o.path
                .file_name()
                .map(|f| f.to_string_lossy().to_string())
                .unwrap_or_default(),
        );
        let name = anonymize_text(o.name.unwrap_or(id));

        let mut conn = self.rw()?;
        let cols = describe_columns(&conn, &reader)
            .with_context(|| format!("cannot read '{file_name}' as a data file"))?;
        let format = match o.format.map(|f| f.trim().to_ascii_lowercase()) {
            Some(f) if f == FORMAT_GLASS_V1 || f == FORMAT_SCIGLASS_WIDE => f,
            Some(f) if !f.is_empty() => bail!("format must be '{FORMAT_GLASS_V1}' or '{FORMAT_SCIGLASS_WIDE}' (got '{f}')"),
            _ => {
                if cols.iter().any(|c| c == "compounds.SiO2") && cols.iter().any(|c| c.starts_with("property.")) {
                    FORMAT_SCIGLASS_WIDE.to_string()
                } else {
                    FORMAT_GLASS_V1.to_string()
                }
            }
        };

        let known: Vec<&str> = OXIDES.iter().map(|(n, _)| *n).collect();
        let mut warnings: Vec<String> = Vec::new();
        let mut mapping: BTreeMap<String, String> = BTreeMap::new();
        let (select, basis_field, basis_note) = if format == FORMAT_SCIGLASS_WIDE {
            // Full SciGlass table: compositions are 0-1 fractions, temperatures K, CTE 1/K.
            let col = |n: &str| cols.iter().find(|c| c.as_str() == n).cloned();
            let mut ox_sql = Vec::new();
            let mut matched: HashSet<String> = HashSet::new();
            for n in &known {
                let src = format!("compounds.{n}");
                if let Some(c) = col(&src) {
                    ox_sql.push(format!("coalesce({}, 0.0) * 100.0 AS {}", num_expr(&c), ident(n)));
                    mapping.insert((*n).into(), c.clone());
                    matched.insert(c);
                } else {
                    ox_sql.push(format!("0.0 AS {}", ident(n)));
                }
            }
            let other: Vec<String> = cols
                .iter()
                .filter(|c| c.starts_with("compounds.") && !matched.contains(*c))
                .map(|c| format!("coalesce({}, 0.0)", num_expr(c)))
                .collect();
            // A flat list keeps the expression tree shallow: chaining hundreds of `+` overflows
            // DuckDB's recursive binder (the full SciGlass table has 600+ compound columns).
            let other_sql = if other.is_empty() {
                "0.0".to_string()
            } else {
                format!("list_sum([{}]) * 100.0", other.join(", "))
            };
            let prop = |key: &str, src: &str, conv: &str| -> String {
                match col(src) {
                    Some(c) => format!("({}){conv} AS {}", num_expr(&c), ident(key)),
                    None => format!("CAST(NULL AS DOUBLE) AS {}", ident(key)),
                }
            };
            let rid = match col("ID") {
                Some(c) => format!("CAST({} AS VARCHAR)", ident(&c)),
                None => "CAST(row_number() OVER () AS VARCHAR)".into(),
            };
            let group = match (col("metadata.Author"), col("metadata.Year")) {
                (Some(a), Some(y)) => format!(
                    "coalesce(CAST({} AS VARCHAR),'?') || '|' || coalesce(CAST({} AS VARCHAR),'?')",
                    ident(&a),
                    ident(&y)
                ),
                _ => rid.clone(),
            };
            warnings.push(
                "no paper id in this format: author+year is used as the validation group (a proxy); results inside this source are optimistic"
                    .into(),
            );
            let basis_sql = format!("'{}'", if default_basis == "unverified" { "mol%" } else { default_basis });
            let sel = format!(
                "SELECT {rid} AS rid, {basis_sql} AS basis, {group} AS group_id, {ox}, {other_sql} AS other_oxides, {d}, {e}, {s}, {t}, {c}, {l} FROM {reader}",
                ox = ox_sql.join(", "),
                d = prop("density_g_cm3", "property.Density293K", ""),
                e = prop("youngs_modulus_GPa", "property.YoungModulus", ""),
                s = prop("strain_point_C", "property.Tstrain", " - 273.15"),
                t = prop("tg_C", "property.Tg", " - 273.15"),
                c = prop("cte_10e7_per_C", "property.CTEbelowTg", " * 1e7"),
                l = prop("liquidus_temp_C", "property.Tliquidus", " - 273.15"),
            );
            (
                sel,
                if default_basis == "unverified" { "mol%".to_string() } else { default_basis.to_string() },
                if default_basis == "unverified" {
                    "format profile: SciGlass stores mole fractions (same convention as the built-in sciglass table); not independently confirmed".to_string()
                } else {
                    "declared by the person who loaded the file".to_string()
                },
            )
        } else {
            let rid = match find_ci(&cols, &["id", "glass_id", "rid", "name"]) {
                Some(c) => {
                    mapping.insert("id".into(), c.clone());
                    format!("CAST({} AS VARCHAR)", ident(c))
                }
                None => "CAST(row_number() OVER () AS VARCHAR)".into(),
            };
            let group = match find_ci(&cols, &["group_id", "source_group", "patent_id", "doi", "paper_id", "reference"]) {
                Some(c) => {
                    mapping.insert("group_id".into(), c.clone());
                    format!("coalesce(CAST({} AS VARCHAR), {rid})", ident(c))
                }
                None => {
                    warnings.push("no group_id/patent_id/doi column: every row is its own validation group (validation will be optimistic)".into());
                    rid.clone()
                }
            };
            let basis_col = find_ci(&cols, &["basis", "unit", "composition_basis"]);
            let basis_sql = match basis_col {
                Some(c) => {
                    mapping.insert("basis".into(), c.clone());
                    format!(
                        "CASE lower(trim(CAST({} AS VARCHAR))) WHEN 'mol%' THEN 'mol%' WHEN 'mol' THEN 'mol%' WHEN 'mole%' THEN 'mol%' \
                         WHEN 'wt%' THEN 'wt%' WHEN 'wt' THEN 'wt%' WHEN 'weight%' THEN 'wt%' ELSE '{default_basis}' END",
                        ident(c)
                    )
                }
                None => format!("'{default_basis}'"),
            };
            let mut ox_sql = Vec::new();
            let mut matched: HashSet<String> = HashSet::new();
            for n in &known {
                if let Some(c) = find_ci(&cols, &[n]) {
                    ox_sql.push(format!("coalesce({}, 0.0) AS {}", num_expr(c), ident(n)));
                    mapping.insert((*n).into(), c.clone());
                    matched.insert(c.clone());
                } else {
                    ox_sql.push(format!("0.0 AS {}", ident(n)));
                }
            }
            let mut used: HashSet<String> = matched.clone();
            for c in &cols {
                if let Some(m) = mapping.get("id") {
                    if m == c {
                        used.insert(c.clone());
                    }
                }
            }
            let mut prop_sql = Vec::new();
            for (key, _, _) in PROP_COLS {
                match find_ci(&cols, prop_aliases(key)) {
                    Some(c) => {
                        prop_sql.push(format!("{} AS {}", num_expr(c), ident(key)));
                        mapping.insert((*key).into(), c.clone());
                        used.insert(c.clone());
                    }
                    None => prop_sql.push(format!("CAST(NULL AS DOUBLE) AS {}", ident(key))),
                }
            }
            let other: Vec<String> = cols
                .iter()
                .filter(|c| !used.contains(*c) && looks_like_oxide(c))
                .map(|c| format!("coalesce({}, 0.0)", num_expr(c)))
                .collect();
            let other_sql = if other.is_empty() {
                "0.0".to_string()
            } else {
                format!("list_sum([{}])", other.join(", "))
            };
            let sel = format!(
                "SELECT {rid} AS rid, {basis_sql} AS basis, {group} AS group_id, {ox}, ({other_sql}) AS other_oxides, {props} FROM {reader}",
                ox = ox_sql.join(", "),
                props = prop_sql.join(", "),
            );
            let note = match (basis_col.is_some(), default_basis) {
                (true, _) => "per row (column in the file); rows without a valid value use the declared default".to_string(),
                (false, "unverified") => "not declared".to_string(),
                _ => "declared by the person who loaded the file".to_string(),
            };
            (
                sel,
                if basis_col.is_some() { "per_row".to_string() } else { default_basis.to_string() },
                note,
            )
        };

        let tx = conn.transaction()?;
        if tx
            .query_row(
                "SELECT COUNT(*) FROM information_schema.tables WHERE table_schema='main' AND table_name=?",
                params![table],
                |r| r.get::<_, i64>(0),
            )
            .unwrap_or(0)
            > 0
        {
            bail!("table '{table}' already exists; choose another source_id");
        }
        tx.execute_batch(&format!("CREATE TABLE {} AS {}", ident(&table), select))?;

        let ksum = known_sum_sql();
        let prop_counts = |tx: &Connection| -> Result<Vec<i64>> {
            let sql = format!(
                "SELECT {} FROM {}",
                PROP_COLS
                    .iter()
                    .map(|(k, _, _)| format!("count({})", ident(k)))
                    .collect::<Vec<_>>()
                    .join(", "),
                ident(&table)
            );
            Ok(tx.query_row(&sql, [], |r| {
                (0..PROP_COLS.len()).map(|i| r.get::<_, i64>(i)).collect::<duckdb::Result<Vec<_>>>()
            })?)
        };
        let before = prop_counts(&tx)?;
        for (k, lo, hi) in PROP_COLS {
            tx.execute_batch(&format!(
                "UPDATE {t} SET {c} = NULL WHERE {c} IS NOT NULL AND NOT ({c} BETWEEN {lo} AND {hi})",
                t = ident(&table),
                c = ident(k)
            ))?;
        }
        let after = prop_counts(&tx)?;
        let (rows, with_comp, sum_ok, n_mol, n_wt, n_unv, with_prop, negative): (i64, i64, i64, i64, i64, i64, i64, i64) = tx
            .query_row(
                &format!(
                    "SELECT count(*), \
                     count(*) FILTER (WHERE ({ksum}) + other_oxides > 0), \
                     count(*) FILTER (WHERE ({ksum}) + other_oxides BETWEEN 98 AND 102), \
                     count(*) FILTER (WHERE basis='mol%'), count(*) FILTER (WHERE basis='wt%'), count(*) FILTER (WHERE basis='unverified'), \
                     count(*) FILTER (WHERE {anyprop}), \
                     count(*) FILTER (WHERE least({all}) < 0) FROM {t}",
                    anyprop = PROP_COLS.iter().map(|(k, _, _)| format!("{} IS NOT NULL", ident(k))).collect::<Vec<_>>().join(" OR "),
                    all = known.iter().map(|n| ident(n)).collect::<Vec<_>>().join(", "),
                    t = ident(&table)
                ),
                [],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?, r.get(6)?, r.get(7)?)),
            )?;

        let found_oxides = if format == FORMAT_SCIGLASS_WIDE {
            mapping.keys().filter(|k| known.contains(&k.as_str())).count()
        } else {
            mapping.keys().filter(|k| known.contains(&k.as_str())).count()
        };
        if rows == 0 {
            bail!("'{file_name}' has no data rows");
        }
        if found_oxides == 0 {
            bail!(
                "no oxide column found. Expected columns named like {} (see source_template kind=glass)",
                known.iter().take(8).cloned().collect::<Vec<_>>().join(", ")
            );
        }
        if with_comp == 0 {
            bail!("no row has a positive composition");
        }
        if with_prop == 0 {
            bail!(
                "no property value survived the range check. Expected columns: {}",
                PROP_COLS.iter().map(|(k, _, _)| *k).collect::<Vec<_>>().join(", ")
            );
        }
        if n_unv > 0 {
            warnings.push(format!(
                "{n_unv} rows have no declared basis (mol%/wt%): they are excluded from training until you load the file again with a basis"
            ));
        }
        if negative > 0 {
            warnings.push(format!("{negative} rows have a negative oxide amount and are skipped in training"));
        }
        let mut props = serde_json::Map::new();
        for (i, (k, _, _)) in PROP_COLS.iter().enumerate() {
            props.insert(
                (*k).into(),
                json!({"present": after[i], "implausible_removed": before[i] - after[i]}),
            );
        }
        let report = json!({
            "format": format,
            "rows": rows,
            "rows_with_composition": with_comp,
            "rows_with_a_property": with_prop,
            "composition_sum_98_to_102": sum_ok,
            "basis_rows": {"mol%": n_mol, "wt%": n_wt, "unverified": n_unv},
            "properties": Value::Object(props),
            "column_mapping": mapping,
            "warnings": warnings,
        });
        tx.execute(
            "INSERT INTO data_sources (source_id,kind,name,origin,status,format,basis,basis_note,table_name,file,rows,active,note,report) \
             VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            params![
                id,
                "glass",
                name,
                "loaded",
                "format_checked",
                format,
                basis_field,
                basis_note,
                table,
                file_name,
                rows,
                false,
                "Format checked only: columns were mapped and values range-checked; content is not verified.",
                report.to_string()
            ],
        )?;
        tx.commit()?;
        drop(conn);
        Ok(self.source(id)?.expect("source was just registered"))
    }

    /// Read a patent database file (`gew_patent_v1`: `{"patents":[...]}` or a bare array) and
    /// register it. Company names are converted to code letters; records that fail the checks are
    /// listed in the report and skipped.
    pub fn load_patent_source(&self, source_id: &str, name: Option<&str>, path: &Path) -> Result<SourceInfo> {
        let id = source_id.trim();
        self.check_new_source_id(id)?;
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        if ext != "json" {
            bail!("patent sources must be a .json file (see source_template kind=patent)");
        }
        let text = std::fs::read_to_string(path).context("cannot read the patent file (it must be UTF-8 text)")?;
        // Windows editors (Notepad, PowerShell) save UTF-8 with a byte-order mark.
        let value: Value = serde_json::from_str(text.trim_start_matches('\u{feff}'))
            .context("the file is not valid JSON")?;
        let list = match &value {
            Value::Array(a) => a.clone(),
            Value::Object(o) => o
                .get("patents")
                .and_then(Value::as_array)
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("expected an array or an object with a 'patents' array"))?,
            _ => bail!("expected an array or an object with a 'patents' array"),
        };
        if list.is_empty() {
            bail!("the file contains no patents (the template is empty on purpose; add records first)");
        }
        let mut records: Vec<PatentClaimRecord> = Vec::new();
        let mut rejected: Vec<String> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        for (i, item) in list.into_iter().enumerate() {
            match serde_json::from_value::<RawPatent>(item) {
                Err(e) => rejected.push(format!("record {}: {e}", i + 1)),
                Ok(raw) => match convert_patent(raw, id) {
                    Err(m) => rejected.push(m),
                    Ok(rec) => {
                        if seen.insert(rec.patent_id.to_ascii_lowercase()) {
                            records.push(rec);
                        } else {
                            rejected.push(format!("{}: duplicate patent_id in the file", rec.patent_id));
                        }
                    }
                },
            }
        }
        if records.is_empty() {
            bail!("no valid patent record. First problems: {}", rejected.iter().take(5).cloned().collect::<Vec<_>>().join(" | "));
        }
        let builtin_ids: HashSet<String> = fto_bundle().patents.iter().map(|p| p.patent_id.to_ascii_lowercase()).collect();
        let same_as_builtin = records.iter().filter(|r| builtin_ids.contains(&r.patent_id.to_ascii_lowercase())).count();
        let scope_unknown = records
            .iter()
            .filter(|r| r.oxide_bounds.is_empty() && r.relational_constraints.is_empty())
            .count();
        let mut warnings: Vec<String> = Vec::new();
        if scope_unknown > 0 {
            warnings.push(format!("{scope_unknown} claim sets have no composition bound or relation: the scan reports them as SCOPE UNKNOWN"));
        }
        if same_as_builtin > 0 {
            warnings.push(format!("{same_as_builtin} ids equal built-in claim sets: while 'builtin-patents' is active the built-in version is scanned and this copy is skipped"));
        }
        let report = json!({
            "format": FORMAT_PATENT_V1,
            "records_in_file": records.len() + rejected.len(),
            "records_stored": records.len(),
            "records_rejected": rejected.len(),
            "rejected": rejected.iter().take(20).collect::<Vec<_>>(),
            "scope_unknown": scope_unknown,
            "same_id_as_builtin": same_as_builtin,
            "warnings": warnings,
        });
        let file_name = anonymize_text(&path.file_name().map(|f| f.to_string_lossy().to_string()).unwrap_or_default());
        let mut conn = self.rw()?;
        let tx = conn.transaction()?;
        for rec in &records {
            tx.execute(
                "INSERT INTO patent_source_items (source_id,patent_id,record_json) VALUES (?,?,?)",
                params![id, rec.patent_id, serde_json::to_string(rec)?],
            )?;
        }
        tx.execute(
            "INSERT INTO data_sources (source_id,kind,name,origin,status,format,basis,basis_note,table_name,file,rows,active,note,report) \
             VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            params![
                id,
                "patent",
                anonymize_text(name.unwrap_or(id)),
                "loaded",
                "format_checked",
                FORMAT_PATENT_V1,
                "per_row",
                "each claim set declares its own basis",
                "",
                file_name,
                records.len() as i64,
                false,
                "Format checked only: bounds were validated, claim scope is whatever the file says. The patent team must confirm.",
                report.to_string()
            ],
        )?;
        tx.commit()?;
        drop(conn);
        Ok(self.source(id)?.expect("source was just registered"))
    }

    /// Training rows of the chosen glass sources. Returns the compositions and one report object
    /// per source (rows read, rows excluded and why).
    pub fn training_from_sources(&self, ids: &[String]) -> Result<(Vec<Composition>, Vec<Value>)> {
        let mut all: Vec<Composition> = Vec::new();
        let mut reports: Vec<Value> = Vec::new();
        for id in ids {
            let Some(src) = self.source(id)? else {
                bail!("unknown source '{id}' (see list_sources)");
            };
            if src.kind != "glass" {
                bail!("'{}' is a {} source; only glass sources can be used for training", src.source_id, src.kind);
            }
            let mut rep = json!({
                "source_id": src.source_id, "status": src.status, "format": src.format,
            });
            match src.source_id.as_str() {
                SRC_BUILTIN_GLASSES => {
                    let v = self.training_glasses()?;
                    rep["rows_used"] = json!(v.len());
                    all.extend(v);
                }
                SRC_SCIGLASS_CURATED => {
                    let v = self.load_sciglass_training_rows(
                        "SiO2 >= 35.0 AND (young_modulus IS NOT NULL OR strain_point_c IS NOT NULL OR cte IS NOT NULL OR density IS NOT NULL)",
                        TRAIN_MAX_ROWS_PER_SOURCE,
                    );
                    rep["rows_used"] = json!(v.len());
                    all.extend(v);
                }
                _ => {
                    let (v, r) = self.read_source_training_rows(&src)?;
                    rep["rows_used"] = json!(v.len());
                    rep["details"] = r;
                    all.extend(v);
                }
            }
            reports.push(rep);
        }
        Ok((all, reports))
    }

    fn read_source_training_rows(&self, src: &SourceInfo) -> Result<(Vec<Composition>, Value)> {
        let conn = self.rw()?;
        let t = ident(&src.table_name);
        let ksum = known_sum_sql();
        let any_prop = PROP_COLS
            .iter()
            .filter(|(k, _, _)| *k != "tg_C")
            .map(|(k, _, _)| format!("{} IS NOT NULL", ident(k)))
            .collect::<Vec<_>>()
            .join(" OR ");
        let all_cols = OXIDES.iter().map(|(n, _)| ident(n)).collect::<Vec<_>>().join(", ");
        let (total, unverified, bad_sum): (i64, i64, i64) = conn.query_row(
            &format!(
                "SELECT count(*), count(*) FILTER (WHERE basis NOT IN ('mol%','wt%')), \
                 count(*) FILTER (WHERE basis IN ('mol%','wt%') AND NOT (({ksum}) >= 0.95 * (({ksum}) + other_oxides) AND ({ksum}) + other_oxides BETWEEN 90 AND 110 AND least({all_cols}) >= 0)) FROM {t}"
            ),
            [],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )?;
        let sql = format!(
            "SELECT rid, basis, group_id, {all_cols}, {props} FROM {t} \
             WHERE basis IN ('mol%','wt%') AND ({any_prop}) \
               AND ({ksum}) >= 0.95 * (({ksum}) + other_oxides) AND ({ksum}) + other_oxides BETWEEN 90 AND 110 \
               AND least({all_cols}) >= 0 \
             ORDER BY hash(rid) LIMIT {cap}",
            props = ["density_g_cm3", "youngs_modulus_GPa", "strain_point_C", "cte_10e7_per_C", "liquidus_temp_C"]
                .iter()
                .map(|k| ident(k))
                .collect::<Vec<_>>()
                .join(", "),
            cap = TRAIN_MAX_ROWS_PER_SOURCE
        );
        let mut stmt = conn.prepare(&sql)?;
        let n_ox = OXIDES.len();
        let kind = if src.format == FORMAT_SCIGLASS_WIDE { "sciglass" } else { "external_source" };
        let rows = stmt
            .query_map([], |r| {
                let rid: String = r.get(0)?;
                let basis: String = r.get(1)?;
                let group: String = r.get(2)?;
                let mut comps = Vec::new();
                for (i, (name, _)) in OXIDES.iter().enumerate() {
                    let v: f64 = r.get(3 + i)?;
                    if v.is_finite() && v > 0.0 {
                        comps.push(Component { oxide: (*name).to_string(), amount: v });
                    }
                }
                let p = |i: usize| r.get::<_, Option<f64>>(3 + n_ox + i);
                Ok(Composition {
                    id: format!("{}:{rid}", src.source_id),
                    name: format!("{} {rid}", src.source_id),
                    source: src.source_id.clone(),
                    source_kind: kind.to_string(),
                    basis: if basis == "wt%" { Basis::Wt } else { Basis::Mol },
                    components: comps,
                    density: p(0)?,
                    young_modulus: p(1)?,
                    strain_point: p(2)?,
                    cte: p(3)?,
                    liquidus: p(4)?,
                    notes: String::new(),
                    patent_id: Some(group),
                })
            })?
            .collect::<duckdb::Result<Vec<_>>>()?;
        let rows: Vec<Composition> = rows.into_iter().filter(|c| !c.components.is_empty()).collect();
        let details = json!({
            "rows_in_source": total,
            "excluded_no_declared_basis": unverified,
            "excluded_composition_check": bad_sum,
            "row_cap": TRAIN_MAX_ROWS_PER_SOURCE,
        });
        Ok((rows, details))
    }

    /// Template file for a user-made source: `(file name, content, help)`.
    pub fn source_template(kind: &str) -> Result<(String, String, Value)> {
        match kind.trim().to_ascii_lowercase().as_str() {
            "glass" => Ok((
                "gew_glass_template.csv".into(),
                glass_template_csv(),
                json!({
                    "format": FORMAT_GLASS_V1,
                    "rows": "one glass per row; amounts are plain numbers (not fractions)",
                    "id": "your glass id, any text (no company names)",
                    "basis": "mol% or wt% for that row; if the column is left out, declare it when loading (basis=...)",
                    "group_id": "paper/patent/batch the row comes from; validation never splits a group",
                    "oxides": "columns named exactly like the oxides (SiO2, Al2O3, ...); other oxide columns count towards the total",
                    "properties": {
                        "density_g_cm3": "g/cm3", "youngs_modulus_GPa": "GPa", "strain_point_C": "degC",
                        "tg_C": "degC (glass transition; never the strain point)", "cte_10e7_per_C": "1e-7 per degC",
                        "liquidus_temp_C": "degC"
                    },
                    "only_reported_or_measured": "leave a cell empty when the value was not measured; never type a prediction",
                    "example_row": "EX-1,mol%,my-batch-1,67,16,5,6,4,2,0,0,0,0,0,0,0,0,0,2.45,,,,,",
                    "then": "load it with: ai load_source --id my-glasses --file <file> (kind glass is detected)",
                }),
            )),
            "patent" => Ok((
                "gew_patent_template.json".into(),
                patent_template_json(),
                json!({
                    "format": FORMAT_PATENT_V1,
                    "required_per_record": ["patent_id", "basis (mol% or wt%)"],
                    "bounds": "oxide_bounds maps an oxide to [min, max] in the record's basis; no bounds means SCOPE UNKNOWN in the scan",
                    "names": "company names are converted to code letters; unknown assignee is UNK",
                    "then": "load it with: ai load_source --id my-patents --file <file> --kind patent",
                }),
            )),
            "network" => Ok((
                "gew_network_template.json".into(),
                crate::domain::network_import::network_template_json(),
                json!({
                    "format": crate::domain::network_import::NETWORK_FORMAT,
                    "what": "a neural network trained elsewhere, imported as a selectable prediction model",
                    "architecture": "per property: 29 features -> one hidden tanh layer -> 1 output; w1 is [29 inputs][hidden]",
                    "inputs": "the 29 workbench features (data/trained_models.json all_features): 20 oxides in mol% then 9 engineered ratios",
                    "metrics": "optional and declared by you; GEW cannot verify them and always marks the model as not validated",
                    "properties_without_a_network": "keep the built-in prediction",
                    "then": "import it with: ai import_network --file <file> --model my-net ; then select_model to use it",
                }),
            )),
            other => bail!("kind must be 'glass', 'patent' or 'network' (got '{other}')"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!(
            "gew-src-{tag}-{}-{}",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0)
        ));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn db(tag: &str) -> (DatabaseService, std::path::PathBuf) {
        let d = temp_dir(tag);
        (DatabaseService::new(d.join("t.duckdb")).unwrap(), d)
    }

    fn glass_csv(rows: &[&str]) -> String {
        let mut s = String::from(
            "id,basis,group_id,SiO2,Al2O3,B2O3,MgO,CaO,PbO,density_g_cm3,youngs_modulus_GPa,strain_point_C,cte_10e7_per_C\n",
        );
        for r in rows {
            s.push_str(r);
            s.push('\n');
        }
        s
    }

    #[test]
    fn shipped_sources_and_defaults() {
        let (d, _) = db("defaults");
        let all = d.list_sources(None).unwrap();
        let by = |id: &str| all.iter().find(|s| s.source_id == id).unwrap().clone();
        assert!(by(SRC_BUILTIN_GLASSES).active && by(SRC_BUILTIN_GLASSES).status == "verified");
        assert!(by(SRC_BUILTIN_PATENTS).active && by(SRC_BUILTIN_PATENTS).status == "verified");
        // other data is available but off, and never labelled verified
        assert!(!by(SRC_SCIGLASS_CURATED).active && by(SRC_SCIGLASS_CURATED).status == "format_checked");
        assert!(by(SRC_INGESTED).active);
        assert_eq!(d.active_glass_source_ids().unwrap(), vec![SRC_BUILTIN_GLASSES.to_string()]);
        assert!(d.builtin_patents_active());
        // a second migrate keeps a user's choice
        d.set_source_active(SRC_SCIGLASS_CURATED, true).unwrap();
        d.migrate().unwrap();
        assert!(d.source(SRC_SCIGLASS_CURATED).unwrap().unwrap().active);
        assert!(d.set_source_active(SRC_INGESTED, false).is_err());
        assert!(d.list_sources(Some("nope")).is_err());
    }

    #[test]
    fn load_user_glass_file_checks_format_and_never_guesses_basis() {
        let (d, dir) = db("glass");
        let rows = [
            "G1,mol%,P1,67,16,5,6,4,0,2.45,76,700,35",
            "G2,wt%,P1,70,12,8,5,5,0,2.40,70,680,38",
            "G3,,P2,66,17,6,5,4,2,2.50,999,690,34", // no basis; implausible E; 2 PbO (other oxide)
        ];
        let f = dir.join("mine.csv");
        std::fs::write(&f, glass_csv(&rows)).unwrap();
        let s = d
            .load_glass_source(&GlassLoad { source_id: "my-glasses", name: Some("Mine"), path: &f, format: None, basis: None })
            .unwrap();
        assert_eq!(s.status, "format_checked");
        assert_eq!(s.origin, "loaded");
        assert!(!s.active, "a loaded source starts inactive");
        assert_eq!(s.rows, 3);
        assert_eq!(s.report["basis_rows"]["unverified"], json!(1));
        assert_eq!(s.report["properties"]["youngs_modulus_GPa"]["implausible_removed"], json!(1));
        assert_eq!(s.report["properties"]["youngs_modulus_GPa"]["present"], json!(2));
        // the row without a basis is kept in the table but is not training data
        let (train, rep) = d.training_from_sources(&["my-glasses".to_string()]).unwrap();
        assert_eq!(train.len(), 2, "unverified row excluded: {rep:?}");
        assert!(train.iter().any(|c| c.basis == Basis::Wt));
        assert!(train.iter().all(|c| c.patent_id.as_deref() == Some("P1")));
        assert_eq!(rep[0]["details"]["excluded_no_declared_basis"], json!(1));
        // loading again with a declared basis makes the same rows usable
        let g = dir.join("mine2.csv");
        std::fs::write(&g, glass_csv(&rows)).unwrap();
        d.load_glass_source(&GlassLoad { source_id: "my-glasses-mol", name: None, path: &g, format: None, basis: Some("mol%") })
            .unwrap();
        let (train, _) = d.training_from_sources(&["my-glasses-mol".to_string()]).unwrap();
        assert_eq!(train.len(), 3);
        // querying the standardised table works
        assert_eq!(d.query("SELECT COUNT(*) FROM gsrc_my_glasses", 10).unwrap().rows[0][0], "3");
    }

    #[test]
    fn bad_files_and_ids_are_rejected_without_leaving_traces() {
        let (d, dir) = db("bad");
        let f = dir.join("empty.csv");
        std::fs::write(&f, glass_csv(&[])).unwrap();
        assert!(d.load_glass_source(&GlassLoad { source_id: "e1", name: None, path: &f, format: None, basis: None }).is_err());
        let g = dir.join("noox.csv");
        std::fs::write(&g, "id,foo\n1,2\n").unwrap();
        let e = d
            .load_glass_source(&GlassLoad { source_id: "e2", name: None, path: &g, format: None, basis: None })
            .unwrap_err();
        assert!(format!("{e:#}").contains("oxide"), "{e:#}");
        for bad in ["A", "Has Space", "UPPER", "x/y"] {
            assert!(d.check_new_source_id(bad).is_err(), "{bad}");
        }
        assert!(d.check_new_source_id("corning-lab").is_err(), "company names are refused in ids");
        assert!(d.source("e1").unwrap().is_none() && d.source("e2").unwrap().is_none());
        assert!(d.query("SELECT * FROM gsrc_e1", 1).is_err(), "failed load must not leave a table");
        let h = dir.join("x.xlsx");
        std::fs::write(&h, "x").unwrap();
        assert!(d.load_glass_source(&GlassLoad { source_id: "e3", name: None, path: &h, format: None, basis: None }).is_err());
    }

    #[test]
    fn sciglass_wide_profile_converts_units() {
        let (d, dir) = db("wide");
        let p = dir.join("wide.parquet");
        {
            let c = Connection::open_in_memory().unwrap();
            c.execute_batch(&format!(
                "COPY (SELECT 'A1' AS \"ID\", 'Smith' AS \"metadata.Author\", 2001 AS \"metadata.Year\", \
                  0.70 AS \"compounds.SiO2\", 0.20 AS \"compounds.Al2O3\", 0.10 AS \"compounds.Na2O\", 0.0 AS \"compounds.PbO\", \
                  2.5 AS \"property.Density293K\", 70.0 AS \"property.YoungModulus\", 973.15 AS \"property.Tstrain\", \
                  973.15 AS \"property.Tg\", 8.5e-6 AS \"property.CTEbelowTg\", 1473.15 AS \"property.Tliquidus\") \
                 TO {} (FORMAT PARQUET)",
                literal(&p.to_string_lossy())
            ))
            .unwrap();
        }
        let s = d
            .load_glass_source(&GlassLoad { source_id: "sg-wide", name: None, path: &p, format: None, basis: None })
            .unwrap();
        assert_eq!(s.format, FORMAT_SCIGLASS_WIDE);
        let q = d
            .query("SELECT \"SiO2\", strain_point_C, tg_C, cte_10e7_per_C, liquidus_temp_C, basis FROM gsrc_sg_wide", 5)
            .unwrap();
        let v: Vec<f64> = q.rows[0][..5].iter().map(|x| x.parse().unwrap()).collect();
        assert!((v[0] - 70.0).abs() < 1e-9, "fraction -> percent: {v:?}");
        assert!((v[1] - 700.0).abs() < 1e-6 && (v[2] - 700.0).abs() < 1e-6, "K -> C: {v:?}");
        assert!((v[3] - 85.0).abs() < 1e-6, "1/K -> 1e-7/C: {v:?}");
        assert!((v[4] - 1200.0).abs() < 1e-6);
        assert_eq!(q.rows[0][5], "mol%");
        assert!(s.basis_note.contains("not independently confirmed"));
    }

    #[test]
    fn wide_table_with_hundreds_of_columns_loads_without_stack_overflow() {
        // Regression: the full SciGlass table (625 compound columns) crashed the loader when the
        // "other compounds" total was built as one long chain of additions.
        let (d, dir) = db("wide700");
        let p = dir.join("wide700.parquet");
        let extra: Vec<String> = (0..700).map(|i| format!("0.0001 AS \"compounds.Zz{i}\"")).collect();
        {
            let c = Connection::open_in_memory().unwrap();
            c.execute_batch(&format!(
                "COPY (SELECT 'A1' AS \"ID\", 0.70 AS \"compounds.SiO2\", 0.20 AS \"compounds.Al2O3\", 0.0 AS \"compounds.Na2O\", \
                  2.5 AS \"property.Density293K\", {}) TO {} (FORMAT PARQUET)",
                extra.join(", "),
                literal(&p.to_string_lossy())
            ))
            .unwrap();
        }
        let s = d
            .load_glass_source(&GlassLoad { source_id: "sg-700", name: None, path: &p, format: None, basis: None })
            .unwrap();
        assert_eq!(s.rows, 1);
        let q = d.query("SELECT other_oxides FROM gsrc_sg_700", 1).unwrap();
        let other: f64 = q.rows[0][0].parse().unwrap();
        assert!((other - 7.0).abs() < 1e-6, "700 x 0.0001 x 100 = 7: {other}");
    }

    #[test]
    fn patent_sources_scan_list_and_precedence() {
        let (d, dir) = db("patents");
        let builtin_id = fto_bundle().patents[0].patent_id.clone();
        let f = dir.join("pats.json");
        std::fs::write(
            &f,
            json!({"patents": [
                {"patent_id": "TEST-1", "basis": "mol%", "assignee": "Corning Incorporated",
                 "oxide_bounds": {"SiO2": [60.0, 70.0], "Al2O3": [10.0, 20.0]}},
                {"patent_id": builtin_id, "basis": "mol%", "oxide_bounds": {"SiO2": [1.0, 2.0]}},
                {"patent_id": "NO-BASIS", "oxide_bounds": {"SiO2": [1.0, 2.0]}},
                {"patent_id": "BAD-OX", "basis": "mol%", "oxide_bounds": {"Foo2O": [1.0, 2.0]}},
                {"patent_id": "BAD-RANGE", "basis": "mol%", "oxide_bounds": {"SiO2": [9.0, 2.0]}},
                {"patent_id": "NOSCOPE", "basis": "wt%"}
            ]})
            .to_string(),
        )
        .unwrap();
        let s = d.load_patent_source("my-patents", Some("Mine"), &f).unwrap();
        assert_eq!((s.rows, s.report["records_rejected"].clone()), (3, json!(3)));
        assert_eq!(s.report["scope_unknown"], json!(1));
        assert!(!s.active);
        // inactive source: not scanned
        assert!(d.scan_patents().unwrap().is_empty());
        d.set_source_active("my-patents", true).unwrap();
        let ids: Vec<String> = d.scan_patents().unwrap().into_iter().map(|p| p.patent_id).collect();
        assert_eq!(ids, vec!["NOSCOPE".to_string(), "TEST-1".to_string()], "built-in id skipped while built-in is active");
        let rec = d.scan_patents().unwrap().into_iter().find(|p| p.patent_id == "TEST-1").unwrap();
        assert_ne!(rec.assignee, "Corning Incorporated", "company names become code letters");
        // with the built-in set off, the loaded copy of that id is scanned instead
        d.set_source_active(SRC_BUILTIN_PATENTS, false).unwrap();
        assert!(!d.builtin_patents_active());
        assert!(d.scan_patents().unwrap().iter().any(|p| p.patent_id == builtin_id));
        // remove: gone from the scan and from the catalog; shipped sources cannot be removed
        assert!(d.remove_source(SRC_BUILTIN_PATENTS).is_err());
        d.remove_source("my-patents").unwrap();
        assert!(d.source("my-patents").unwrap().is_none());
        assert!(d.scan_patents().unwrap().is_empty());
        // a file saved by Notepad/PowerShell starts with a UTF-8 byte-order mark: still readable
        let b = dir.join("bom.json");
        let mut bytes = vec![0xEF, 0xBB, 0xBF];
        bytes.extend_from_slice(json!({"patents": [{"patent_id": "BOM-1", "basis": "mol%", "oxide_bounds": {"SiO2": [1.0, 2.0]}}]}).to_string().as_bytes());
        std::fs::write(&b, bytes).unwrap();
        assert_eq!(d.load_patent_source("bom-ok", None, &b).unwrap().rows, 1);
        d.remove_source("bom-ok").unwrap();
        // an empty (template) file is refused
        let t = dir.join("tpl.json");
        std::fs::write(&t, patent_template_json()).unwrap();
        assert!(d.load_patent_source("tpl", None, &t).is_err());
    }

    #[test]
    fn templates_load_after_filling_in() {
        let (_, content, help) = DatabaseService::source_template("glass").unwrap();
        assert!(content.starts_with("id,basis,group_id,SiO2"));
        assert_eq!(help["format"], json!(FORMAT_GLASS_V1));
        assert!(DatabaseService::source_template("patent").is_ok());
        assert!(DatabaseService::source_template("x").is_err());
        // the example row in the help text matches the template columns
        let n_cols = content.trim().split(',').count();
        let ex = help["example_row"].as_str().unwrap();
        assert_eq!(ex.split(',').count(), n_cols);
        let (d, dir) = db("tpl");
        let f = dir.join("filled.csv");
        std::fs::write(&f, format!("{content}{ex}\n")).unwrap();
        let s = d
            .load_glass_source(&GlassLoad { source_id: "tpl-ok", name: None, path: &f, format: None, basis: None })
            .unwrap();
        assert_eq!(s.rows, 1);
    }
}
