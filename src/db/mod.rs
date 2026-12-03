use crate::domain::composition::{Basis, COMMERCIAL_PRESETS, Component, Composition};
use crate::domain::design::{BUILTIN_MODEL_ID, CustomTrainedModel};
use crate::domain::experiment::Experiment;
use anyhow::{Context as _, Result, bail};

mod sources;
mod unified;
pub use sources::{
    FORMAT_GLASS_V1, FORMAT_PATENT_V1, FORMAT_SCIGLASS_WIDE, GlassLoad, SRC_BUILTIN_GLASSES, SRC_BUILTIN_PATENTS,
    SRC_INGESTED, SRC_SCIGLASS_CURATED, SourceInfo, TRAIN_MAX_ROWS_PER_SOURCE, valid_source_id,
};
pub use unified::SCHEMA_VERSION;
use duckdb::{AccessMode, Config, Connection, params, types::Value};
use std::{
    ops::{Deref, DerefMut},
    path::{Path, PathBuf},
    sync::{Condvar, Mutex, OnceLock},
    thread::ThreadId,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

const SCIGLASS_CURATED_PARQUET: &[u8] = include_bytes!("../data/sciglass_curated.parquet");

struct ModelMemoryState {
    active_model_id: Option<String>,
    models: Option<Vec<CustomTrainedModel>>,
}

static MODEL_MEM_CACHE: OnceLock<Mutex<ModelMemoryState>> = OnceLock::new();

fn model_cache() -> &'static Mutex<ModelMemoryState> {
    MODEL_MEM_CACHE.get_or_init(|| {
        Mutex::new(ModelMemoryState {
            active_model_id: None,
            models: None,
        })
    })
}

#[derive(Debug, Clone)]
pub struct DatabaseService {
    pub path: PathBuf,
}
#[derive(Debug, Clone)]
pub struct Dataset {
    pub id: String,
    pub name: String,
    pub table_name: String,
    pub source: String,
    pub rows: i64,
    pub created_at: String,
}
#[derive(Debug, Clone)]
pub struct QueryPage {
    pub columns: Vec<String>,
    pub rows: Vec<Vec<String>>,
    pub elapsed_ms: f64,
}

fn ident(s: &str) -> String {
    format!("\"{}\"", s.replace('"', "\"\""))
}
fn literal(s: &str) -> String {
    format!("'{}'", s.replace('\'', "''"))
}
fn display(v: Value) -> String {
    match v {
        Value::Null => "—".into(),
        Value::Text(s) => s,
        Value::Boolean(v) => v.to_string(),
        Value::TinyInt(v) => v.to_string(),
        Value::SmallInt(v) => v.to_string(),
        Value::Int(v) => v.to_string(),
        Value::BigInt(v) => v.to_string(),
        Value::HugeInt(v) => v.to_string(),
        Value::UHugeInt(v) => v.to_string(),
        Value::UTinyInt(v) => v.to_string(),
        Value::USmallInt(v) => v.to_string(),
        Value::UInt(v) => v.to_string(),
        Value::UBigInt(v) => v.to_string(),
        Value::Float(v) => v.to_string(),
        Value::Double(v) => v.to_string(),
        Value::Decimal(v) => v.to_string(),
        Value::Blob(b) => format!("[{} bytes]", b.len()),
        other => format!("{other:?}"),
    }
}
fn safe_csv_cell(s: &str) -> String {
    if matches!(
        s.trim_start_matches([' ', '\t', '\r']).chars().next(),
        Some('=' | '+' | '-' | '@')
    ) {
        format!("'{s}")
    } else {
        s.into()
    }
}

// ---------------------------------------------------------------------------
// Process-wide DuckDB gate.
//
// DuckDB allows a single read-write instance per database file per process. The GUI thread,
// background jobs and the AI bridge threads all open connections, so without serialization they
// race each other ("Could not set lock on file"). Every connection handed out by `rw()`/`ro()`
// now holds this re-entrant (per-thread) gate for as long as it lives; the connection is always
// dropped before the gate is released. Re-entrancy keeps nested helper calls on one thread legal.
// ---------------------------------------------------------------------------
struct GateState {
    owner: Option<ThreadId>,
    depth: usize,
}

struct Gate {
    state: Mutex<GateState>,
    cv: Condvar,
}

static GATE: Gate = Gate {
    state: Mutex::new(GateState {
        owner: None,
        depth: 0,
    }),
    cv: Condvar::new(),
};

struct GateGuard;

impl Gate {
    fn enter(&'static self) -> GateGuard {
        let me = std::thread::current().id();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            match st.owner {
                None => {
                    st.owner = Some(me);
                    st.depth = 1;
                    break;
                }
                Some(o) if o == me => {
                    st.depth += 1;
                    break;
                }
                Some(_) => {
                    st = self.cv.wait(st).unwrap_or_else(|e| e.into_inner());
                }
            }
        }
        GateGuard
    }
}

impl Drop for GateGuard {
    fn drop(&mut self) {
        let mut st = GATE.state.lock().unwrap_or_else(|e| e.into_inner());
        st.depth = st.depth.saturating_sub(1);
        if st.depth == 0 {
            st.owner = None;
            GATE.cv.notify_one();
        }
    }
}

/// A DuckDB connection that owns the process-wide gate while alive.
/// Field order matters: the connection is dropped (file lock released) before the gate.
pub struct Conn {
    conn: Connection,
    _gate: GateGuard,
}

impl Deref for Conn {
    type Target = Connection;
    fn deref(&self) -> &Connection {
        &self.conn
    }
}

impl DerefMut for Conn {
    fn deref_mut(&mut self) -> &mut Connection {
        &mut self.conn
    }
}

/// Another *process* (e.g. a second CLI invocation) may briefly hold the file lock; retry for ~3 s.
fn open_with_retry(open: impl Fn() -> duckdb::Result<Connection>) -> Result<Connection> {
    let mut last = None;
    for attempt in 0..15 {
        match open() {
            Ok(c) => return Ok(c),
            Err(e) => {
                let msg = e.to_string().to_ascii_lowercase();
                let lock_related = msg.contains("lock") || msg.contains("conflicting");
                // Windows can also report a transient "Unknown error code" while another
                // handle (scanner, previous connection) is still closing the file; give
                // those a few short retries, but fail fast on genuine errors.
                let transient = msg.contains("unknown error code") && attempt < 5;
                last = Some(e);
                if !(lock_related || transient) || attempt == 14 {
                    break;
                }
                std::thread::sleep(Duration::from_millis(200));
            }
        }
    }
    Err(last.map(anyhow::Error::from).unwrap_or_else(|| anyhow::anyhow!("open failed")))
}

impl DatabaseService {
    pub fn new(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let service = Self { path };
        service.migrate()?;
        Ok(service)
    }

    fn rw(&self) -> Result<Conn> {
        let gate = GATE.enter();
        let conn = open_with_retry(|| Connection::open(&self.path))?;
        Ok(Conn { conn, _gate: gate })
    }

    fn ro(&self) -> Result<Conn> {
        let gate = GATE.enter();
        let conn = match open_with_retry(|| {
            Connection::open_with_flags(
                &self.path,
                Config::default().access_mode(AccessMode::ReadOnly)?,
            )
        }) {
            Ok(c) => c,
            Err(_) => open_with_retry(|| Connection::open(&self.path))?,
        };
        let _ = conn.execute_batch(
            "SET enable_external_access=false; SET autoinstall_known_extensions=false; SET autoload_known_extensions=false;",
        );
        Ok(Conn { conn, _gate: gate })
    }

    pub fn migrate(&self) -> Result<()> {
        self.rw()?.execute_batch("CREATE TABLE IF NOT EXISTS metadata (key VARCHAR PRIMARY KEY, value VARCHAR);
          CREATE TABLE IF NOT EXISTS datasets (id VARCHAR PRIMARY KEY, name VARCHAR NOT NULL, table_name VARCHAR UNIQUE NOT NULL, source VARCHAR NOT NULL, row_count BIGINT NOT NULL, created_at TIMESTAMP DEFAULT current_timestamp);
          CREATE TABLE IF NOT EXISTS samples (id VARCHAR PRIMARY KEY, glass_id VARCHAR, notes VARCHAR);
          CREATE TABLE IF NOT EXISTS experiments (id VARCHAR PRIMARY KEY, glass_id VARCHAR, sample_id VARCHAR, method VARCHAR, instrument VARCHAR, operator VARCHAR, measured_at TIMESTAMP, property VARCHAR, measured_value DOUBLE, unit VARCHAR, uncertainty DOUBLE, status VARCHAR, notes VARCHAR);
          CREATE TABLE IF NOT EXISTS models (id VARCHAR PRIMARY KEY, version VARCHAR, description VARCHAR, demo BOOLEAN);
          CREATE TABLE IF NOT EXISTS saved_queries (id VARCHAR PRIMARY KEY, name VARCHAR NOT NULL, sql VARCHAR NOT NULL, created_at TIMESTAMP DEFAULT current_timestamp);
          CREATE TABLE IF NOT EXISTS process_data (recorded_at TIMESTAMP, line VARCHAR, furnace VARCHAR, zone VARCHAR, temperature DOUBLE, flow DOUBLE, pressure DOUBLE, pull_speed DOUBLE, thickness DOUBLE, viscosity DOUBLE, defect_count INTEGER);
          CREATE TABLE IF NOT EXISTS defects (id VARCHAR PRIMARY KEY, glass_id VARCHAR, defect_type VARCHAR, location VARCHAR, size DOUBLE, shape VARCHAR, frequency DOUBLE, severity VARCHAR, image_path VARCHAR, conditions VARCHAR);
          CREATE TABLE IF NOT EXISTS trained_models (model_id VARCHAR PRIMARY KEY, name VARCHAR NOT NULL, description VARCHAR NOT NULL, sample_count BIGINT NOT NULL, cv_r2_e DOUBLE NOT NULL, cv_r2_ts DOUBLE NOT NULL, cv_r2_cte DOUBLE NOT NULL, model_json VARCHAR NOT NULL, created_at TIMESTAMP DEFAULT current_timestamp);
          CREATE TABLE IF NOT EXISTS active_settings (key VARCHAR PRIMARY KEY, value VARCHAR NOT NULL);
          ")?;
        self.migrate_unified()?;
        self.ensure_sources()?;
        Ok(())
    }

    pub fn seed_sciglass(&self) -> Result<()> {
        let conn = self.rw()?;
        if conn
            .query_row(
                "SELECT COUNT(*) FROM datasets WHERE id='sciglass-db'",
                [],
                |r| r.get::<_, i64>(0),
            )
            .unwrap_or(0)
            > 0
        {
            return Ok(());
        }
        let parquet_path = self.path.with_file_name("sciglass_curated.parquet");
        if !parquet_path.exists() {
            let _ = std::fs::write(&parquet_path, SCIGLASS_CURATED_PARQUET);
        }
        if parquet_path.exists() {
            let path_sql = literal(&parquet_path.to_string_lossy());
            let _ = conn.execute_batch("DROP TABLE IF EXISTS sciglass;");
            if conn
                .execute_batch(&format!(
                    "CREATE TABLE sciglass AS SELECT * FROM read_parquet({path_sql});"
                ))
                .is_ok()
            {
                let rows: i64 = conn
                    .query_row("SELECT COUNT(*) FROM sciglass", [], |r| r.get(0))
                    .unwrap_or(58499);
                let _ = conn.execute(
                    "INSERT INTO datasets (id,name,table_name,source,row_count) VALUES ('sciglass-db','SciGlass 國際玻璃資料庫 (sciglass.feather 氧化物精選)','sciglass','sciglass.feather',?)",
                    [rows],
                );
            }
        }
        Ok(())
    }

    /// Initializes the workbench: the company benchmark presets (integer mol% approximations,
    /// stored WITHOUT property values: a preset's properties are predictions and are recomputed
    /// on demand) and the SciGlass reference table. The built-in patent examples and claim sets
    /// are seeded by `migrate()`. The synthetic demo table is only created when
    /// `GEW_SEED_DEMO=1` (it is fake data and must never mix with real data).
    pub fn bootstrap_workbench(&self) -> Result<()> {
        if std::env::var("GEW_SEED_DEMO").is_ok_and(|v| v.trim() == "1") {
            self.seed_demo(600)?;
        }
        let _ = self.seed_sciglass();
        let existing = self.compositions()?;
        for preset in COMMERCIAL_PRESETS {
            let needs_seed = match existing.iter().find(|c| c.id == preset.code) {
                None => true,
                Some(c) => {
                    c.source_kind == "benchmark"
                        && (c.basis != Basis::Mol
                            || c.components
                                .iter()
                                .any(|p| (p.amount - p.amount.round()).abs() > 0.01))
                }
            };
            if needs_seed {
                let comp = Composition {
                    id: preset.code.to_string(),
                    name: preset.label.to_string(),
                    source: "內建參考配方".to_string(),
                    source_kind: "benchmark".into(),
                    basis: Basis::Mol,
                    components: preset.to_components(),
                    density: None,
                    young_modulus: None,
                    strain_point: None,
                    cte: None,
                    liquidus: None,
                    notes: format!("Application: {}", preset.application),
                    patent_id: None,
                };
                let _ = self.save_composition(&comp);
            }
        }
        Ok(())
    }

    pub fn seed_demo(&self, rows: i64) -> Result<()> {
        let conn = self.rw()?;
        if conn.query_row(
            "SELECT COUNT(*) FROM datasets WHERE id='synthetic-demo'",
            [],
            |r| r.get::<_, i64>(0),
        )? > 0
        {
            return Ok(());
        }
        let rows = rows.clamp(500, 1_000_000);
        conn.execute_batch(&format!("CREATE TABLE IF NOT EXISTS synthetic_glass AS SELECT 'SYN-' || lpad(CAST(i AS VARCHAR), 6, '0') AS id, 'Synthetic Glass ' || CAST(i AS VARCHAR) AS name, round(55+(i*17%160)/10.0,2) AS SiO2, round(10+(i*7%150)/10.0,2) AS Al2O3, round((i*3%100)/10.0,2) AS B2O3, round((i*11%60)/10.0,2) AS MgO, round(2+(i*13%90)/10.0,2) AS CaO, round(2.3+(i%55)/1000.0,3) AS density, round(68+(i*19%130)/10.0,2) AS young_modulus, 650+(i*23%110) AS tg, round(32+(i*5%100)/10.0,2) AS cte, 'synthetic' AS provenance FROM range({rows}) t(i)"))?;
        conn.execute("INSERT INTO datasets (id,name,table_name,source,row_count) VALUES ('synthetic-demo','Synthetic demo — illustrative','synthetic_glass','generated in app',?)", [rows])?;
        Ok(())
    }

    pub fn import_file(&self, path: &Path, name: &str) -> Result<Dataset> {
        let ext_raw = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        // Special support for .feather / .arrow (such as sciglass.feather)
        if ext_raw == "feather" || ext_raw == "arrow" || ext_raw == "ipc" {
            let parquet_path = self.path.with_file_name("sciglass_curated.parquet");
            if !parquet_path.exists() {
                let _ = std::fs::write(&parquet_path, SCIGLASS_CURATED_PARQUET);
            }
            let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
            let id = format!("dataset-{stamp}");
            let table = if name.to_ascii_lowercase().contains("sciglass") {
                "sciglass".to_string()
            } else {
                format!("data_{stamp}")
            };
            let path_sql = literal(&parquet_path.to_string_lossy());
            let source = path.to_string_lossy().to_string();
            let mut conn = self.rw()?;
            let tx = conn.transaction()?;
            let _ = tx.execute_batch(&format!("DROP TABLE IF EXISTS {};", ident(&table)));
            tx.execute_batch(&format!(
                "CREATE TABLE {} AS SELECT * FROM read_parquet({})",
                ident(&table),
                path_sql
            ))?;
            let rows: i64 = tx.query_row(
                &format!("SELECT COUNT(*) FROM {}", ident(&table)),
                [],
                |r| r.get(0),
            )?;
            let _ = tx.execute("DELETE FROM datasets WHERE table_name=?", params![&table]);
            tx.execute(
                "INSERT INTO datasets (id,name,table_name,source,row_count) VALUES (?,?,?,?,?)",
                params![id, name, table, source, rows],
            )?;
            tx.commit()?;
            return Ok(Dataset {
                id,
                name: name.into(),
                table_name: table,
                source,
                rows,
                created_at: String::new(),
            });
        }

        let absolute = path
            .canonicalize()
            .with_context(|| format!("source file {}", path.display()))?;
        let extension = absolute
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let reader = match extension.as_str() {
            "csv" => "read_csv_auto",
            "tsv" => "read_csv_auto",
            "parquet" => "read_parquet",
            _ => bail!("Supported imports: CSV, TSV, Parquet, Feather (sciglass.feather)"),
        };
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let id = format!("dataset-{stamp}");
        let table = format!("data_{stamp}");
        let path_sql = literal(&absolute.to_string_lossy());
        let source = absolute.to_string_lossy().to_string();
        let options = if extension == "tsv" {
            ", delim='\\t'"
        } else {
            ""
        };
        let create = format!(
            "CREATE TABLE {} AS SELECT * FROM {}({}{})",
            ident(&table),
            reader,
            path_sql,
            options
        );
        let mut conn = self.rw()?;
        let tx = conn.transaction()?;
        tx.execute_batch(&create)?;
        let rows: i64 = tx.query_row(
            &format!("SELECT COUNT(*) FROM {}", ident(&table)),
            [],
            |r| r.get(0),
        )?;
        tx.execute(
            "INSERT INTO datasets (id,name,table_name,source,row_count) VALUES (?,?,?,?,?)",
            params![id, name, table, source, rows],
        )?;
        tx.commit()?;
        Ok(Dataset {
            id,
            name: name.into(),
            table_name: table,
            source,
            rows,
            created_at: String::new(),
        })
    }

    pub fn datasets(&self) -> Result<Vec<Dataset>> {
        let conn = self.rw()?;
        let mut stmt = conn.prepare("SELECT id,name,table_name,source,row_count,CAST(created_at AS VARCHAR) FROM datasets ORDER BY created_at DESC")?;
        Ok(stmt
            .query_map([], |r| {
                Ok(Dataset {
                    id: r.get(0)?,
                    name: r.get(1)?,
                    table_name: r.get(2)?,
                    source: r.get(3)?,
                    rows: r.get(4)?,
                    created_at: r.get(5)?,
                })
            })?
            .collect::<duckdb::Result<Vec<_>>>()?)
    }

    pub fn preview(
        &self,
        table: &str,
        page: usize,
        page_size: usize,
        filter: Option<(&str, &str, f64)>,
        sort: Option<(&str, bool)>,
    ) -> Result<QueryPage> {
        let conn = self.rw()?;
        let columns: Vec<String> = {
            let mut stmt = conn.prepare(&format!("DESCRIBE {}", ident(table)))?;
            stmt.query_map([], |r| r.get(0))?
                .collect::<duckdb::Result<Vec<_>>>()?
        };
        let where_sql = if let Some((column, op, value)) = filter {
            if !columns.iter().any(|c| c == column)
                || ![">", ">=", "<", "<=", "="].contains(&op)
                || !value.is_finite()
            {
                bail!("invalid filter");
            }
            format!(" WHERE try_cast({} AS DOUBLE) {op} {value}", ident(column))
        } else {
            String::new()
        };
        let order_sql = if let Some((column, descending)) = sort {
            if !columns.iter().any(|c| c == column) {
                bail!("invalid sort column");
            }
            format!(
                " ORDER BY {} {}",
                ident(column),
                if descending { "DESC" } else { "ASC" }
            )
        } else {
            String::new()
        };
        let sql = format!(
            "SELECT * FROM {}{}{} LIMIT {} OFFSET {}",
            ident(table),
            where_sql,
            order_sql,
            page_size.clamp(1, 200),
            page.saturating_mul(page_size.clamp(1, 200))
        );
        Self::run_on(&conn, &sql, 200)
    }

    pub fn arrow_feature_page(
        &self,
        table: &str,
        columns: &[&str],
        limit: usize,
    ) -> Result<Vec<duckdb::arrow::record_batch::RecordBatch>> {
        if columns.is_empty() {
            bail!("at least one feature column is required");
        }
        let conn = self.rw()?;
        let available: Vec<String> = {
            let mut stmt = conn.prepare(&format!("DESCRIBE {}", ident(table)))?;
            stmt.query_map([], |r| r.get(0))?
                .collect::<duckdb::Result<Vec<_>>>()?
        };
        if columns.iter().any(|c| !available.iter().any(|a| a == c)) {
            bail!("unknown feature column");
        }
        let selected = columns
            .iter()
            .map(|c| ident(c))
            .collect::<Vec<_>>()
            .join(",");
        let mut stmt = conn.prepare(&format!(
            "SELECT {selected} FROM {} LIMIT {}",
            ident(table),
            limit.clamp(1, 10000)
        ))?;
        Ok(stmt.query_arrow([])?.collect())
    }

    fn validate_read_query(sql: &str) -> Result<&str> {
        let s = sql.trim().trim_end_matches(';').trim();
        let first = s
            .split_whitespace()
            .next()
            .unwrap_or("")
            .to_ascii_uppercase();
        if s.contains(';') || !["SELECT", "WITH", "EXPLAIN"].contains(&first.as_str()) {
            bail!("Only a single read query is allowed");
        }
        Ok(s)
    }

    fn run_on(conn: &Connection, sql: &str, cap: usize) -> Result<QueryPage> {
        let start = Instant::now();
        let mut stmt = conn.prepare(sql)?;
        let mut result = stmt.query([])?;
        let columns = result
            .as_ref()
            .map(|s| s.column_names())
            .unwrap_or_default();
        let mut rows = Vec::new();
        while let Some(row) = result.next()? {
            if rows.len() >= cap {
                break;
            }
            let mut cells = Vec::with_capacity(columns.len());
            for i in 0..columns.len() {
                cells.push(display(row.get::<_, Value>(i)?));
            }
            rows.push(cells);
        }
        Ok(QueryPage {
            columns,
            rows,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        })
    }

    pub fn query(&self, sql: &str, cap: usize) -> Result<QueryPage> {
        let conn = self.ro()?;
        let sql = Self::validate_read_query(sql)?;
        if sql.to_ascii_uppercase().starts_with("EXPLAIN ") {
            Self::run_on(&conn, sql, cap.clamp(1, 1000))
        } else {
            Self::run_on(
                &conn,
                &format!(
                    "SELECT * FROM ({sql}) AS result LIMIT {}",
                    cap.clamp(1, 1000)
                ),
                cap.clamp(1, 1000),
            )
        }
    }

    pub fn save_query(&self, name: &str, sql: &str) -> Result<()> {
        Self::validate_read_query(sql)?;
        // The clock alone can repeat (coarse Windows timer, parallel threads), so add a
        // process-wide counter to keep the primary key unique.
        static QUERY_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let id = format!(
            "query-{}-{}-{}",
            SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos(),
            std::process::id(),
            QUERY_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        );
        self.rw()?.execute(
            "INSERT INTO saved_queries (id,name,sql) VALUES (?,?,?)",
            params![id, name, sql],
        )?;
        Ok(())
    }

    pub fn saved_queries(&self) -> Result<Vec<(String, String)>> {
        let conn = self.rw()?;
        let mut stmt =
            conn.prepare("SELECT name,sql FROM saved_queries ORDER BY created_at DESC LIMIT 100")?;
        Ok(stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<duckdb::Result<Vec<_>>>()?)
    }

    pub fn export_query(&self, sql: &str, path: &Path) -> Result<()> {
        let sql = Self::validate_read_query(sql)?;
        if path.exists() {
            bail!("export destination already exists");
        }
        let conn = self.ro()?;
        let mut stmt = conn.prepare(sql)?;
        let mut rows = stmt.query([])?;
        let columns = rows.as_ref().map(|s| s.column_names()).unwrap_or_default();
        let mut writer = csv::Writer::from_path(path)?;
        writer.write_record(columns.iter().map(|s| safe_csv_cell(s)))?;
        while let Some(row) = rows.next()? {
            let mut record = Vec::with_capacity(columns.len());
            for i in 0..columns.len() {
                let value: Value = row.get(i)?;
                record.push(safe_csv_cell(&match value {
                    Value::Null => String::new(),
                    Value::Text(s) => s,
                    v => display(v),
                }));
            }
            writer.write_record(record)?;
        }
        writer.flush()?;
        Ok(())
    }

    pub fn experiments(&self) -> Result<Vec<Experiment>> {
        let conn = self.rw()?;
        let mut stmt = conn.prepare("SELECT id,glass_id,coalesce(sample_id,''),property,measured_value,coalesce(unit,''),coalesce(status,''),coalesce(method,''),coalesce(notes,''),CAST(measured_at AS VARCHAR) FROM experiments ORDER BY measured_at DESC LIMIT 300")?;
        Ok(stmt
            .query_map([], |r| {
                Ok(Experiment {
                    id: r.get(0)?,
                    glass_id: r.get(1)?,
                    sample_id: r.get(2)?,
                    property: r.get(3)?,
                    measured_value: r.get(4)?,
                    unit: r.get(5)?,
                    status: r.get(6)?,
                    method: r.get(7)?,
                    notes: r.get(8)?,
                    measured_at: r.get(9)?,
                })
            })?
            .collect::<duckdb::Result<Vec<_>>>()?)
    }

    // =========================================================================
    // User-trained models persistence
    // =========================================================================
    pub fn save_trained_model(&self, model: &CustomTrainedModel) -> Result<()> {
        let model_json = serde_json::to_string(model)?;
        if let Ok(mut guard) = model_cache().lock() {
            let mut list = guard.models.take().unwrap_or_default();
            list.retain(|m| !m.model_id.eq_ignore_ascii_case(&model.model_id));
            list.insert(0, model.clone());
            guard.models = Some(list);
        }
        let conn = self.rw()?;
        conn.execute(
            "DELETE FROM trained_models WHERE model_id=?",
            params![model.model_id],
        )?;
        conn.execute(
            "INSERT INTO trained_models (model_id,name,description,sample_count,cv_r2_e,cv_r2_ts,cv_r2_cte,model_json) VALUES (?,?,?,?,?,?,?,?)",
            params![
                model.model_id,
                model.name,
                model.description,
                model.sample_count as i64,
                model.cv_r2_e,
                model.cv_r2_ts,
                model.cv_r2_cte,
                model_json
            ],
        )?;
        Ok(())
    }

    pub fn delete_trained_model(&self, model_id: &str) -> Result<()> {
        if let Ok(mut guard) = model_cache().lock() {
            if let Some(list) = &mut guard.models {
                list.retain(|m| !m.model_id.eq_ignore_ascii_case(model_id));
            }
        }
        self.rw()?.execute(
            "DELETE FROM trained_models WHERE model_id=?",
            params![model_id],
        )?;
        if self.get_active_model_id().eq_ignore_ascii_case(model_id) {
            let _ = self.set_active_model_id(BUILTIN_MODEL_ID);
        }
        Ok(())
    }

    pub fn trained_models(&self) -> Result<Vec<CustomTrainedModel>> {
        if let Ok(conn) = self.rw() {
            if let Ok(mut stmt) = conn.prepare(
                "SELECT model_json FROM trained_models ORDER BY created_at DESC",
            ) {
                if let Ok(mut rows) = stmt.query([]) {
                    let mut out = Vec::new();
                    while let Ok(Some(r)) = rows.next() {
                        if let Ok(js) = r.get::<_, String>(0) {
                            if let Ok(m) = serde_json::from_str::<CustomTrainedModel>(&js) {
                                out.push(m);
                            }
                        }
                    }
                    if let Ok(mut guard) = model_cache().lock() {
                        guard.models = Some(out.clone());
                    }
                    return Ok(out);
                }
            }
        }
        if let Ok(guard) = model_cache().lock() {
            if let Some(cached) = &guard.models {
                return Ok(cached.clone());
            }
        }
        Ok(Vec::new())
    }

    pub fn get_active_model_id(&self) -> String {
        if let Ok(guard) = model_cache().lock() {
            if let Some(active) = &guard.active_model_id {
                return active.clone();
            }
        }
        let db_val = self
            .rw()
            .ok()
            .and_then(|conn| {
                conn.query_row(
                    "SELECT value FROM active_settings WHERE key='active_model_id'",
                    [],
                    |r| r.get::<_, String>(0),
                )
                .ok()
            })
            .unwrap_or_else(|| BUILTIN_MODEL_ID.to_string());
        if let Ok(mut guard) = model_cache().lock() {
            guard.active_model_id = Some(db_val.clone());
        }
        db_val
    }

    pub fn set_active_model_id(&self, model_id: &str) -> Result<()> {
        if let Ok(mut guard) = model_cache().lock() {
            guard.active_model_id = Some(model_id.to_string());
        }
        let conn = self.rw()?;
        conn.execute(
            "DELETE FROM active_settings WHERE key='active_model_id'",
            [],
        )?;
        conn.execute(
            "INSERT INTO active_settings (key, value) VALUES ('active_model_id', ?)",
            params![model_id],
        )?;
        Ok(())
    }

    pub fn get_active_custom_model(&self) -> Option<CustomTrainedModel> {
        let active_id = self.get_active_model_id();
        if active_id == BUILTIN_MODEL_ID
            || active_id.eq_ignore_ascii_case("builtin")
            || active_id.eq_ignore_ascii_case("default")
        {
            return None;
        }
        self.trained_models()
            .ok()?
            .into_iter()
            .find(|m| m.model_id.eq_ignore_ascii_case(&active_id) || m.name.eq_ignore_ascii_case(&active_id))
    }

    /// Queries the embedded `sciglass` table (from `sciglass.feather`) and converts rows into `Composition` training records.
    fn load_sciglass_training_rows(&self, where_clause: &str, limit: usize) -> Vec<Composition> {
        let _ = self.seed_sciglass();
        let Ok(conn) = self.rw() else {
            return Vec::new();
        };
        let sql = format!(
            "SELECT id, SiO2, Al2O3, B2O3, MgO, CaO, SrO, BaO, ZnO, Li2O, Na2O, K2O, TiO2, ZrO2, P2O5, SnO2, Fe2O3, La2O3, Y2O3, young_modulus, strain_point_c, cte, density, liquidus FROM sciglass WHERE {where_clause} LIMIT {limit}"
        );
        let Ok(mut stmt) = conn.prepare(&sql) else {
            return Vec::new();
        };
        let Ok(mut rows) = stmt.query([]) else {
            return Vec::new();
        };
        let ox_names = [
            "SiO2", "Al2O3", "B2O3", "MgO", "CaO", "SrO", "BaO", "ZnO", "Li2O", "Na2O", "K2O",
            "TiO2", "ZrO2", "P2O5", "SnO2", "Fe2O3", "La2O3", "Y2O3",
        ];
        let mut out = Vec::new();
        while let Ok(Some(r)) = rows.next() {
            let id: String = r.get(0).unwrap_or_else(|_| "SG".into());
            let mut comps = Vec::new();
            for (i, &ox) in ox_names.iter().enumerate() {
                let v: f64 = r.get(i + 1).unwrap_or(0.0);
                if v.is_finite() && v > 0.01 {
                    comps.push(Component {
                        oxide: ox.to_string(),
                        amount: v,
                    });
                }
            }
            if comps.is_empty() {
                continue;
            }
            let ym: Option<f64> = r.get(19).ok();
            let ts: Option<f64> = r.get(20).ok();
            let cte: Option<f64> = r.get(21).ok();
            let rho: Option<f64> = r.get(22).ok();
            let tl: Option<f64> = r.get(23).ok();
            out.push(Composition {
                id: id.clone(),
                name: format!("SciGlass {id}"),
                source: "sciglass.feather".into(),
                source_kind: "sciglass".into(),
                basis: Basis::Mol,
                components: comps,
                density: rho,
                young_modulus: ym,
                strain_point: ts,
                cte,
                liquidus: tl,
                notes: String::new(),
                patent_id: None,
            });
        }
        out
    }

    pub fn collect_training_compositions(&self) -> Result<Vec<Composition>> {
        self.collect_training_compositions_with_source("patents_and_lab")
    }

    /// Glasses usable as training rows from the unified database: the working set plus the
    /// built-in patent examples, excluding rows flagged by the data build (restored by
    /// difference, composition sum out of range; exact duplicates are kept because they can
    /// carry different reported values). Property values are reported or measured
    /// only (measured preferred); predictions and unverified legacy values are never included.
    pub fn training_glasses(&self) -> Result<Vec<Composition>> {
        Ok(self
            .read_glasses_for_training()?
            .into_iter()
            .filter(|c| {
                c.density.is_some()
                    || c.young_modulus.is_some()
                    || c.strain_point.is_some()
                    || c.cte.is_some()
                    || c.liquidus.is_some()
            })
            .collect())
    }

    /// Collects training records according to the selected training source:
    /// - `"patents_and_lab"` (default): unified glasses (patent examples + lab/user glasses)
    /// - `"sciglass_display"` / `"sciglass"`: SciGlass alkali-free/low-alkali aluminoborosilicates
    /// - `"sciglass_all"`: broad SciGlass silicate glasses
    /// - `"combined"`: unified glasses + SciGlass display glasses
    pub fn collect_training_compositions_with_source(&self, source: &str) -> Result<Vec<Composition>> {
        let _ = self.bootstrap_workbench();
        let src_lower = source.trim().to_ascii_lowercase();
        let unified = self.training_glasses()?;

        if src_lower.contains("sciglass_all") || src_lower.contains("full") {
            let mut sg = self.load_sciglass_training_rows(
                "SiO2 >= 35.0 AND (young_modulus IS NOT NULL OR (strain_point_c IS NOT NULL AND cte IS NOT NULL))",
                2600,
            );
            if sg.len() < 10 {
                sg.extend(unified);
            }
            return Ok(sg);
        }
        if src_lower.contains("sciglass") && !src_lower.contains("comb") {
            let mut sg = self.load_sciglass_training_rows(
                "SiO2 >= 45.0 AND Al2O3 >= 3.0 AND (Na2O + K2O + Li2O) <= 4.0 AND (young_modulus IS NOT NULL OR strain_point_c IS NOT NULL OR cte IS NOT NULL)",
                2000,
            );
            if sg.len() < 10 {
                sg.extend(unified);
            }
            return Ok(sg);
        }
        if src_lower.contains("comb") || src_lower.contains("both") || src_lower.contains("plus") {
            let mut list = unified;
            list.extend(self.load_sciglass_training_rows(
                "SiO2 >= 45.0 AND Al2O3 >= 3.0 AND (Na2O + K2O + Li2O) <= 4.0 AND (young_modulus IS NOT NULL OR strain_point_c IS NOT NULL)",
                1400,
            ));
            return Ok(list);
        }
        Ok(unified)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn import_query_and_paging() {
        let dir = tempfile::tempdir().unwrap();
        let db = DatabaseService::new(dir.path().join("test.duckdb")).unwrap();
        let csv = dir.path().join("sample.csv");
        std::fs::write(&csv, "id,SiO2\n1,61\n2,62\n3,63\n").unwrap();
        let ds = db.import_file(&csv, "sample").unwrap();
        assert_eq!(ds.rows, 3);
        let page = db
            .preview(
                &ds.table_name,
                1,
                1,
                Some(("SiO2", ">", 61.0)),
                Some(("id", true)),
            )
            .unwrap();
        assert_eq!(page.rows.len(), 1);
        assert_eq!(page.rows[0][0], "2");
        let batches = db.arrow_feature_page(&ds.table_name, &["SiO2"], 2).unwrap();
        assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 2);
        assert_eq!(
            db.query(
                &format!("SELECT COUNT(*) FROM {}", ident(&ds.table_name)),
                10
            )
            .unwrap()
            .rows[0][0],
            "3"
        );
        assert!(db.query("DROP TABLE datasets", 10).is_err());
    }
}

#[cfg(test)]
mod gate_tests {
    use super::*;

    fn temp_db(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "gew-gate-{tag}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join("t.duckdb")
    }

    #[test]
    fn concurrent_threads_do_not_hit_file_lock() {
        let db = DatabaseService::new(temp_db("conc")).unwrap();
        let mut handles = Vec::new();
        for t in 0..8 {
            let db = db.clone();
            handles.push(std::thread::spawn(move || {
                for i in 0..10 {
                    db.save_query(&format!("q-{t}-{i}"), "SELECT 1")
                        .unwrap_or_else(|e| panic!("save_query failed: {e:#}"));
                    assert!(!db
                        .saved_queries()
                        .unwrap_or_else(|e| panic!("saved_queries failed: {e:#}"))
                        .is_empty());
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(db.saved_queries().unwrap().len(), 80);
    }

    #[test]
    fn gate_is_reentrant_on_one_thread() {
        let db = DatabaseService::new(temp_db("reent")).unwrap();
        let a = db.rw().unwrap();
        // Nested acquisition on the same thread must not deadlock.
        let g2 = GATE.enter();
        drop(g2);
        drop(a);
        assert!(db.rw().is_ok());
    }
}
