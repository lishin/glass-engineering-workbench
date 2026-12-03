//! The engine: ONE path through which humans (the GUI) and agents (HTTP / MCP / CLI) act on GEW.
//!
//! What it adds on top of the legacy executor:
//!  * **Policy** per actor and capability [`Tier`] (`GEW_AGENT_POLICY`: readonly | propose |
//!    standard (default) | trusted). Writes that overwrite data and all destructive commands are
//!    turned into *proposals* that only a human (the GUI) can approve.
//!  * **Undo / redo** for every stored-data change, from before/after store images ([`store`]).
//!  * **Optimistic concurrency** (`expected_rev`), **idempotency keys**, **dry runs**.
//!  * An **event stream** with a monotonically increasing revision, replacing render-time polling.
//!  * An **append-only audit log** (`ai_audit.jsonl`) of every command, who ran it, and the outcome.
//!  * **Background jobs** for long computations, with rollback when a job is cancelled.
//!  * **Reliability annotations** on every prediction an agent receives.
//!
//! All results are plain JSON; failures are `{"status":"error","code":…,"error":…}` with fields an
//! agent can act on (valid fields, did-you-mean, current revision, proposal id, …).

use super::ai_bridge::{
    AiBridgeSnapshot, AiCommandRequest, execute_ai_command, load_bridge_snapshot,
    save_bridge_snapshot,
};
use super::command::{Actor, Command, Parsed, Tier, catalog, parse_command};
use super::jobs::{JobInfo, JobManager, JobState};
use super::normalize::NormError;
use super::reliability;
use super::security::PathPolicy;
use super::store::{Patch, StoreImage, patch_between};
use crate::db::DatabaseService;
use crate::domain::composition::{Basis, parse_components};
use crate::domain::design::{Prediction, predict_with_model};
use anyhow::Result;
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::atomic::{AtomicU16, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

pub const PROTOCOL_VERSION: &str = "gew-ai/2";
const EVENT_RING: usize = 500;
const UNDO_DEPTH: usize = 50;
const IDEMPOTENCY_CACHE: usize = 256;
const RESOLVED_KEEP: usize = 50;
const AUDIT_MAX_BYTES: u64 = 5 * 1024 * 1024;

// ---------------------------------------------------------------------------
// Policy
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentPolicy {
    /// Agents may only read.
    ReadOnly,
    /// Agents may read and push proposals to the UI; every stored-data change needs approval.
    Propose,
    /// Agents may read, propose and write (undoable, audited). Overwrites and deletes need approval.
    Standard,
    /// Agents may do everything (still audited and undoable).
    Trusted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    Allow,
    NeedsApproval,
    Deny,
}

impl AgentPolicy {
    pub fn from_env() -> Self {
        match std::env::var("GEW_AGENT_POLICY")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "readonly" | "read_only" | "read-only" => Self::ReadOnly,
            "propose" => Self::Propose,
            "trusted" => Self::Trusted,
            _ => Self::Standard,
        }
    }

    pub fn decide(self, tier: Tier, overwrites_existing: bool) -> Decision {
        match (self, tier) {
            (_, Tier::Read) => Decision::Allow,
            (Self::ReadOnly, _) => Decision::Deny,
            (_, Tier::Propose) => Decision::Allow,
            (Self::Propose, _) => Decision::NeedsApproval,
            (Self::Standard, Tier::Write) => {
                if overwrites_existing {
                    Decision::NeedsApproval
                } else {
                    Decision::Allow
                }
            }
            (Self::Standard, Tier::Destructive) => Decision::NeedsApproval,
            (Self::Trusted, _) => Decision::Allow,
        }
    }
}

#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub policy: AgentPolicy,
    pub paths: PathPolicy,
    pub audit_path: Option<PathBuf>,
}

// ---------------------------------------------------------------------------
// Events
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EventKind {
    /// The active formula changed (someone published a snapshot).
    Snapshot,
    /// Stored data (compositions, patents, models) changed.
    Store,
    Undo,
    Redo,
    /// The human changed something in the GUI that bypassed the engine.
    External,
    Proposal,
    ProposalResolved,
    Job,
}

#[derive(Debug, Clone, Serialize)]
pub struct Event {
    pub rev: u64,
    pub ts: String,
    pub actor: String,
    pub kind: EventKind,
    pub action: String,
    pub summary: String,
    pub data: Value,
}

#[derive(Debug, Clone)]
struct UndoEntry {
    id: u64,
    label: String,
    actor: String,
    rev: u64,
    ts: String,
    /// Patch that restores the state from BEFORE the command (for redo entries: re-applies it).
    patch: Patch,
}

#[derive(Debug, Clone)]
struct Proposal {
    id: u64,
    created_at: String,
    actor: Actor,
    tier: Tier,
    summary: String,
    parsed: Parsed,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProposalInfo {
    pub proposal_id: u64,
    pub created_at: String,
    pub actor: String,
    pub action: String,
    pub tier: Tier,
    pub summary: String,
    pub arguments: Value,
}

struct Inner {
    rev: u64,
    events: VecDeque<Event>,
    subs: Vec<Sender<Event>>,
    undo: Vec<UndoEntry>,
    redo: Vec<UndoEntry>,
    next_undo_id: u64,
    pending: Vec<Proposal>,
    next_proposal: u64,
    resolved: VecDeque<Value>,
    idem: VecDeque<(String, Value)>,
    mode: String,
}

// ---------------------------------------------------------------------------
// Backend: everything that touches DuckDB or the legacy executor.
// ---------------------------------------------------------------------------

pub trait Backend: Send + Sync {
    fn db_path(&self) -> PathBuf;
    /// Run a prepared legacy request. `cell` holds the active formula and receives a new snapshot
    /// when the command publishes one.
    fn execute(
        &self,
        req: &AiCommandRequest,
        cell: &Arc<Mutex<Option<AiBridgeSnapshot>>>,
    ) -> Result<Value>;
    fn store_image(&self) -> Result<StoreImage>;
    fn apply_patch(&self, patch: &Patch) -> Result<()>;
    /// Pre-image of whatever a mutating command targets (for dry runs and overwrite detection).
    fn describe_target(&self, cmd: &Command) -> Result<Value>;
    fn predict_spec(&self, spec_mol: &str) -> Option<Prediction>;
    fn load_snapshot(&self) -> Option<AiBridgeSnapshot>;
    fn persist_snapshot(&self, snap: &AiBridgeSnapshot);
}

pub struct DbBackend {
    pub db: DatabaseService,
}

impl Backend for DbBackend {
    fn db_path(&self) -> PathBuf {
        self.db.path.clone()
    }

    fn execute(
        &self,
        req: &AiCommandRequest,
        cell: &Arc<Mutex<Option<AiBridgeSnapshot>>>,
    ) -> Result<Value> {
        execute_ai_command(req, &self.db, Some(cell))
    }

    fn store_image(&self) -> Result<StoreImage> {
        let mut img = StoreImage::default();
        for c in self.db.compositions()? {
            img.compositions.insert(c.id.clone(), c);
        }
        for p in self.db.custom_patents()? {
            let raw = self.db.custom_patent_raw_source(&p.patent_id).unwrap_or_default();
            img.patent_raw.insert(p.patent_id.clone(), raw);
            img.patents.insert(p.patent_id.clone(), p);
        }
        for m in self.db.trained_models()? {
            img.models.insert(m.model_id.clone(), m);
        }
        img.active_model = self.db.get_active_model_id();
        Ok(img)
    }

    fn apply_patch(&self, patch: &Patch) -> Result<()> {
        for id in &patch.delete_compositions {
            self.db.delete_composition(id)?;
        }
        for c in &patch.put_compositions {
            self.db.save_composition(c)?;
        }
        for id in &patch.delete_patents {
            self.db.delete_custom_patent(id)?;
        }
        for (p, raw) in &patch.put_patents {
            self.db.save_custom_patent(p, raw)?;
        }
        for id in &patch.delete_models {
            self.db.delete_trained_model(id)?;
        }
        for m in &patch.put_models {
            self.db.save_trained_model(m)?;
        }
        if let Some(active) = &patch.set_active_model {
            self.db.set_active_model_id(active)?;
        }
        Ok(())
    }

    fn describe_target(&self, cmd: &Command) -> Result<Value> {
        Ok(match cmd {
            Command::UpsertGlass { id, .. } | Command::DeleteGlass { id } => {
                let existing = self.db.glass(id)?;
                let read_only = self.db.is_builtin_glass(id);
                json!({"kind": "glass", "id": id, "exists": existing.is_some(), "read_only": read_only, "existing": existing})
            }
            Command::IngestPatent { raw_text, file_path, patent_id, brand_code, name, .. } => {
                // Resolve the id the ingest would store, so replacing an existing claim set
                // (ingested or built-in) is detected and goes through human approval.
                let pid = match patent_id.as_deref().filter(|p| !p.trim().is_empty()) {
                    Some(p) => p.trim().to_string(),
                    None => {
                        let mut text = raw_text.clone().unwrap_or_default();
                        if let Some(fp) = file_path.as_deref().filter(|p| !p.trim().is_empty()) {
                            if let Ok(t) = std::fs::read_to_string(fp.trim()) {
                                text.push('\n');
                                text.push_str(&t);
                            }
                        }
                        crate::domain::design::parse_patent_text(&text, None, brand_code.as_deref(), name.as_deref())
                            .patent_claim
                            .patent_id
                    }
                };
                let ingested = self.db.custom_patents()?.into_iter().find(|p| p.patent_id.eq_ignore_ascii_case(&pid));
                let builtin = crate::domain::design::fto_bundle()
                    .patents
                    .iter()
                    .any(|p| p.patent_id.eq_ignore_ascii_case(&pid));
                json!({
                    "kind": "patent",
                    "id": pid,
                    "exists": ingested.is_some() || builtin,
                    "replaces_builtin_claim_set": builtin,
                    "existing_ingested_version": self.db.ingested_patent_version(&pid),
                    "existing": ingested,
                })
            }
            Command::DeletePatent { patent_id } => {
                let existing = self
                    .db
                    .custom_patents()?
                    .into_iter()
                    .find(|p| p.patent_id == *patent_id);
                json!({"kind": "patent", "id": patent_id, "exists": existing.is_some(), "existing": existing})
            }
            Command::SelectModel { model_id } => {
                let found = self
                    .db
                    .trained_models()?
                    .iter()
                    .any(|m| m.model_id.eq_ignore_ascii_case(model_id));
                json!({"kind": "model", "id": model_id, "exists": found, "active_model": self.db.get_active_model_id()})
            }
            Command::LoadSource { source_id, .. }
            | Command::SetSourceActive { source_id, .. }
            | Command::RemoveSource { source_id } => {
                let found = self.db.source(source_id)?;
                json!({"kind": "source", "id": source_id, "exists": found.is_some(), "source": found})
            }
            Command::ImportNetwork { model_id, .. } => {
                let id = model_id.clone().unwrap_or_else(|| "imported_network_v1".into());
                let found = self.db.trained_models()?.iter().any(|m| m.model_id == id);
                json!({"kind": "model", "id": id, "exists": found, "note": "importing replaces a model with the same id"})
            }
            Command::TrainModel { model_id, .. } => {
                let id = model_id.clone().unwrap_or_else(|| "custom_glass_v1".into());
                let found = self.db.trained_models()?.iter().any(|m| m.model_id == id);
                json!({"kind": "model", "id": id, "exists": found, "note": "training replaces a model with the same id"})
            }
            _ => json!({}),
        })
    }

    fn predict_spec(&self, spec_mol: &str) -> Option<Prediction> {
        let parts = parse_components(spec_mol).ok()?;
        let model = self.db.get_active_custom_model();
        Some(predict_with_model(&parts, Basis::Mol, model.as_ref()))
    }

    fn load_snapshot(&self) -> Option<AiBridgeSnapshot> {
        load_bridge_snapshot(&self.db.path)
    }

    fn persist_snapshot(&self, snap: &AiBridgeSnapshot) {
        save_bridge_snapshot(&self.db.path, snap);
    }
}

// ---------------------------------------------------------------------------
// Audit
// ---------------------------------------------------------------------------

struct Audit {
    path: PathBuf,
    lock: Mutex<()>,
}

impl Audit {
    fn append(&self, rec: &Value) {
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Ok(meta) = std::fs::metadata(&self.path) {
            if meta.len() > AUDIT_MAX_BYTES {
                let _ = std::fs::rename(&self.path, self.path.with_extension("jsonl.1"));
            }
        }
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
        {
            use std::io::Write;
            let _ = writeln!(f, "{rec}");
        }
    }
}

/// Keep audit lines small: long strings are replaced by their length.
fn shrink(v: &mut Value) {
    match v {
        Value::String(s) if s.chars().count() > 300 => {
            let n = s.chars().count();
            let head: String = s.chars().take(120).collect();
            *s = format!("{head}…({n} chars)");
        }
        Value::Array(a) => a.iter_mut().for_each(shrink),
        Value::Object(o) => o.values_mut().for_each(shrink),
        _ => {}
    }
}

fn now_iso() -> String {
    chrono::Utc::now().format("%Y-%m-%dT%H:%M:%S%.3fZ").to_string()
}

fn err(code: &'static str, msg: impl Into<String>) -> NormError {
    NormError::new(code, msg)
}

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------

pub struct Engine {
    backend: Arc<dyn Backend>,
    cfg: EngineConfig,
    inner: Mutex<Inner>,
    shared: Arc<Mutex<Option<AiBridgeSnapshot>>>,
    writer: Mutex<()>,
    jobs: JobManager,
    audit: Option<Audit>,
    port: AtomicU16,
}

fn snapshot_identity(s: &AiBridgeSnapshot) -> (String, String, String, String) {
    (
        s.updated_at.clone(),
        s.spec_mol.clone(),
        s.id.clone(),
        s.active_model_id.clone(),
    )
}

impl Engine {
    pub fn new(db: DatabaseService, cfg: EngineConfig) -> Arc<Self> {
        Self::with_backend(Arc::new(DbBackend { db }), cfg)
    }

    pub fn with_backend(backend: Arc<dyn Backend>, cfg: EngineConfig) -> Arc<Self> {
        let initial = backend.load_snapshot();
        let audit = cfg.audit_path.clone().map(|path| Audit {
            path,
            lock: Mutex::new(()),
        });
        Arc::new(Self {
            backend,
            cfg,
            inner: Mutex::new(Inner {
                rev: 0,
                events: VecDeque::new(),
                subs: Vec::new(),
                undo: Vec::new(),
                redo: Vec::new(),
                next_undo_id: 1,
                pending: Vec::new(),
                next_proposal: 1,
                resolved: VecDeque::new(),
                idem: VecDeque::new(),
                mode: "embedded".into(),
            }),
            shared: Arc::new(Mutex::new(initial)),
            writer: Mutex::new(()),
            jobs: JobManager::new(),
            audit,
            port: AtomicU16::new(super::ai_bridge::DEFAULT_AI_PORT),
        })
    }

    pub fn set_mode(&self, mode: &str) {
        self.lock().mode = mode.to_string();
    }

    pub fn set_port(&self, port: u16) {
        self.port.store(port, Ordering::Relaxed);
    }

    pub fn port(&self) -> u16 {
        self.port.load(Ordering::Relaxed)
    }

    pub fn recent_events(&self, limit: usize) -> Vec<Event> {
        let inner = self.lock();
        inner.events.iter().rev().take(limit).cloned().collect()
    }

    pub fn jobs_snapshot(&self) -> Vec<JobInfo> {
        self.jobs.list()
    }

    pub fn undo_redo_depth(&self) -> (usize, usize) {
        let inner = self.lock();
        (inner.undo.len(), inner.redo.len())
    }

    pub fn policy(&self) -> AgentPolicy {
        self.cfg.policy
    }

    pub fn path_policy(&self) -> &PathPolicy {
        &self.cfg.paths
    }

    pub fn db_path(&self) -> PathBuf {
        self.backend.db_path()
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn rev(&self) -> u64 {
        self.lock().rev
    }

    pub fn latest_snapshot(&self) -> Option<AiBridgeSnapshot> {
        self.shared.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn subscribe(&self) -> Receiver<Event> {
        let (tx, rx) = channel();
        self.lock().subs.push(tx);
        rx
    }

    pub fn events_since(&self, rev: u64) -> Vec<Event> {
        self.lock()
            .events
            .iter()
            .filter(|e| e.rev > rev)
            .cloned()
            .collect()
    }

    /// Record an event; `bump` marks a state change (advances the revision).
    fn emit(
        &self,
        kind: EventKind,
        bump: bool,
        actor: &str,
        action: &str,
        summary: String,
        data: Value,
    ) -> u64 {
        let mut inner = self.lock();
        if bump {
            inner.rev += 1;
        }
        let ev = Event {
            rev: inner.rev,
            ts: now_iso(),
            actor: actor.to_string(),
            kind,
            action: action.to_string(),
            summary,
            data,
        };
        inner.events.push_back(ev.clone());
        while inner.events.len() > EVENT_RING {
            inner.events.pop_front();
        }
        inner.subs.retain(|s| s.send(ev.clone()).is_ok());
        inner.rev
    }

    // ------------------------------------------------------------------ GUI-facing API

    /// The GUI (human) changed the active formula. Identical formulas are ignored so that a GUI
    /// applying an agent's snapshot does not echo it back as a new revision.
    pub fn publish_snapshot(&self, mut snap: AiBridgeSnapshot) -> Option<u64> {
        {
            let cur = self.shared.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(c) = cur.as_ref() {
                if c.spec_mol == snap.spec_mol && c.id == snap.id && c.active_model_id == snap.active_model_id {
                    return None;
                }
            }
        }
        let rev = self.emit(
            EventKind::Snapshot,
            true,
            "human",
            "publish_snapshot",
            format!("GUI formula {}", snap.id),
            json!({"id": snap.id, "spec_mol": snap.spec_mol}),
        );
        snap.rev = rev;
        self.backend.persist_snapshot(&snap);
        *self.shared.lock().unwrap_or_else(|e| e.into_inner()) = Some(snap);
        Some(rev)
    }

    /// The GUI changed stored data directly (button handlers that do not go through `handle`).
    pub fn note_external_change(&self, what: &str) -> u64 {
        self.emit(
            EventKind::External,
            true,
            "human",
            "external_change",
            what.to_string(),
            json!({}),
        )
    }

    pub fn pending_proposals(&self) -> Vec<ProposalInfo> {
        self.lock()
            .pending
            .iter()
            .map(|p| ProposalInfo {
                proposal_id: p.id,
                created_at: p.created_at.clone(),
                actor: p.actor.label(),
                action: p.parsed.command.action_name().to_string(),
                tier: p.tier,
                summary: p.summary.clone(),
                arguments: serde_json::to_value(&p.parsed.command).unwrap_or(Value::Null),
            })
            .collect()
    }

    /// Human approval (GUI only — there is deliberately no HTTP/MCP route to this).
    pub fn approve(self: &Arc<Self>, proposal_id: u64) -> Value {
        let proposal = {
            let mut inner = self.lock();
            let Some(pos) = inner.pending.iter().position(|p| p.id == proposal_id) else {
                return err("unknown_proposal", format!("No pending proposal #{proposal_id}")).to_json();
            };
            inner.pending.remove(pos)
        };
        let started = Instant::now();
        let res = self.run_authorized(&proposal.parsed, &proposal.actor, Some("human"));
        let out = match res {
            Ok(v) => v,
            Err(e) => e.to_json(),
        };
        self.audit_record(
            &proposal.actor,
            &proposal.parsed,
            &out,
            started,
            Some("approved by human"),
        );
        self.resolve_record(&proposal, "approved", &out);
        out
    }

    pub fn reject(&self, proposal_id: u64, reason: &str) -> Value {
        let proposal = {
            let mut inner = self.lock();
            let Some(pos) = inner.pending.iter().position(|p| p.id == proposal_id) else {
                return err("unknown_proposal", format!("No pending proposal #{proposal_id}")).to_json();
            };
            inner.pending.remove(pos)
        };
        let out = json!({"status": "rejected", "reason": reason});
        self.resolve_record(&proposal, "rejected", &out);
        json!({"status": "ok", "proposal_id": proposal_id, "result": "rejected"})
    }

    fn resolve_record(&self, p: &Proposal, outcome: &str, result: &Value) {
        let rec = json!({
            "proposal_id": p.id,
            "action": p.parsed.command.action_name(),
            "actor": p.actor.label(),
            "outcome": outcome,
            "resolved_at": now_iso(),
            "result": result,
        });
        {
            let mut inner = self.lock();
            inner.resolved.push_back(rec);
            while inner.resolved.len() > RESOLVED_KEEP {
                inner.resolved.pop_front();
            }
        }
        self.emit(
            EventKind::ProposalResolved,
            false,
            "human",
            p.parsed.command.action_name(),
            format!("proposal #{} {outcome}", p.id),
            json!({"proposal_id": p.id, "outcome": outcome}),
        );
    }

    // ------------------------------------------------------------------ entry points

    /// Parse + dispatch raw JSON. Never returns `Err`: failures are JSON.
    /// `human = true` for the GUI; HTTP/MCP/CLI callers are always agents.
    pub fn handle(self: &Arc<Self>, raw: Value, default_action: Option<&str>, human: bool) -> Value {
        let started = Instant::now();
        match parse_command(raw.clone(), default_action) {
            Err(e) => {
                let out = e.to_json();
                self.audit_raw(&raw, &out, started);
                out
            }
            Ok(parsed) => {
                let actor = if human {
                    Actor::Human
                } else {
                    Actor::Agent(
                        parsed
                            .envelope
                            .agent
                            .clone()
                            .filter(|a| !a.trim().is_empty())
                            .unwrap_or_else(|| "agent".into()),
                    )
                };
                self.dispatch(&parsed, &actor)
            }
        }
    }

    pub fn dispatch(self: &Arc<Self>, parsed: &Parsed, actor: &Actor) -> Value {
        let started = Instant::now();
        let mut out = match self.dispatch_inner(parsed, actor) {
            Ok(v) => v,
            Err(e) => e.to_json(),
        };
        if !parsed.notes.is_empty() {
            out["interpreted"] = json!(parsed.notes);
        }
        self.audit_record(actor, parsed, &out, started, None);
        out
    }

    fn dispatch_inner(self: &Arc<Self>, parsed: &Parsed, actor: &Actor) -> Result<Value, NormError> {
        let cmd = &parsed.command;
        let tier = cmd.tier();

        // 0. Idempotent replay: a retry returns the first result. Checked before policy and the
        //    revision check, because by then the original already ran and the revision moved on.
        if let Some(key) = parsed.envelope.idempotency_key.as_deref() {
            let inner = self.lock();
            if let Some((_, cached)) = inner.idem.iter().find(|(k, _)| k == key) {
                let mut v = cached.clone();
                v["idempotent_replay"] = json!(true);
                return Ok(v);
            }
        }

        // 0b. An ingest file must be inside the allowed folders before anything reads it
        //     (overwrite detection below parses it to find the patent id).
        if let Command::IngestPatent { file_path: Some(fp), .. } = cmd {
            if !fp.trim().is_empty() {
                self.cfg
                    .paths
                    .check_read(fp.trim())
                    .map_err(|e| err("path_not_allowed", format!("{e:#}")))?;
            }
        }
        if let Command::LoadSource { file_path, .. } | Command::ImportNetwork { file_path, .. } = cmd {
            if !file_path.trim().is_empty() {
                self.cfg
                    .paths
                    .check_read_data(file_path.trim())
                    .map_err(|e| err("path_not_allowed", format!("{e:#}")))?;
            }
        }

        // 1. Policy (humans are never gated).
        let mut decision = Decision::Allow;
        if !actor.is_human() {
            let overwrites = if matches!(
                cmd,
                Command::UpsertGlass { .. } | Command::IngestPatent { .. } | Command::ImportNetwork { .. }
            ) {
                self.backend
                    .describe_target(cmd)
                    .ok()
                    .and_then(|t| t.get("exists").and_then(Value::as_bool))
                    .unwrap_or(false)
            } else {
                // Switching a data source on or off changes what a scan covers and what
                // training uses: under the standard policy a human approves it.
                matches!(cmd, Command::SetSourceActive { .. })
            };
            decision = self.cfg.policy.decide(tier, overwrites);
            if decision == Decision::Deny {
                return Err(err(
                    "forbidden_by_policy",
                    format!(
                        "Policy '{}' does not allow {:?}-tier command '{}' for agents (GEW_AGENT_POLICY)",
                        serde_json::to_value(self.cfg.policy)
                            .ok()
                            .and_then(|v| v.as_str().map(str::to_string))
                            .unwrap_or_default(),
                        tier,
                        cmd.action_name()
                    ),
                ));
            }
        }

        // 2. Dry run: describe, do not execute (Read-tier commands have no effects to withhold).
        if parsed.envelope.dry_run && tier > Tier::Read {
            let target = self.backend.describe_target(cmd).unwrap_or(json!({}));
            // A dry run must say whether the real call would fail, not only what it would touch.
            let exists = target.get("exists").and_then(Value::as_bool);
            let mut problems: Vec<String> = Vec::new();
            match cmd {
                Command::UpsertGlass { spec, density, young_modulus, strain_point, tg, cte, liquidus, .. } => {
                    if let Err(e) = super::ai_bridge::check_composition_input(spec) {
                        problems.push(format!("{e:#}"));
                    }
                    problems.extend(super::ai_bridge::reported_property_problems(
                        *density,
                        *young_modulus,
                        strain_point.or(*tg),
                        *cte,
                        *liquidus,
                    ));
                }
                Command::SelectModel { model_id } => {
                    if exists == Some(false) && !model_id.eq_ignore_ascii_case(crate::domain::design::BUILTIN_MODEL_ID) {
                        problems.push(format!("model '{model_id}' does not exist (see list_models)"));
                    }
                }
                Command::ImportNetwork { file_path, model_id, .. } => {
                    let id = model_id.clone().unwrap_or_else(|| "imported_network_v1".into());
                    match self.cfg.paths.check_read_data(file_path.trim()) {
                        Err(e) => problems.push(format!("{e:#}")),
                        Ok(p) => match std::fs::read_to_string(&p) {
                            Err(e) => problems.push(format!("cannot read the file (UTF-8 JSON expected): {e}")),
                            Ok(t) => {
                                if let Err(e) = crate::domain::network_import::import_network(&t, &id, None, None) {
                                    problems.push(format!("{e:#}"));
                                }
                            }
                        },
                    }
                }
                Command::LoadSource { source_id, .. } => {
                    if !crate::db::valid_source_id(source_id.trim()) {
                        problems.push(format!(
                            "source_id '{source_id}' must be 2-40 characters of a-z, 0-9, '-' or '_'"
                        ));
                    }
                    if exists == Some(true) {
                        problems.push(format!("source '{source_id}' already exists (remove_source it first or pick another id)"));
                    }
                }
                Command::SetSourceActive { source_id, .. } | Command::RemoveSource { source_id } => {
                    if exists == Some(false) {
                        problems.push(format!("source '{source_id}' does not exist (see list_sources)"));
                    }
                    if matches!(cmd, Command::RemoveSource { .. })
                        && target.pointer("/source/origin").and_then(Value::as_str).is_some_and(|o| o != "loaded")
                    {
                        problems.push(format!("'{source_id}' is a shipped source and cannot be removed; deactivate it instead"));
                    }
                }
                Command::DeleteGlass { id } if exists == Some(false) => problems.push(format!("glass '{id}' does not exist")),
                Command::DeletePatent { patent_id } if exists == Some(false) => {
                    problems.push(format!("ingested patent '{patent_id}' does not exist"))
                }
                _ => {}
            }
            return Ok(json!({
                "status": "dry_run",
                "action": cmd.action_name(),
                "tier": tier,
                "would_succeed": problems.is_empty(),
                "problems": problems,
                "would_need_approval": decision == Decision::NeedsApproval,
                "mutates_stored_data": cmd.mutates_store(),
                "undoable": cmd.mutates_store(),
                "current_rev": self.rev(),
                "target": target,
                "arguments": serde_json::to_value(cmd).unwrap_or(Value::Null),
            }));
        }

        // 3. Approval gate.
        if decision == Decision::NeedsApproval {
            let summary = format!("{} wants to run {} ({:?})", actor.label(), cmd.action_name(), tier);
            let id = {
                let mut inner = self.lock();
                let id = inner.next_proposal;
                inner.next_proposal += 1;
                inner.pending.push(Proposal {
                    id,
                    created_at: now_iso(),
                    actor: actor.clone(),
                    tier,
                    summary: summary.clone(),
                    parsed: parsed.clone(),
                });
                id
            };
            self.emit(
                EventKind::Proposal,
                false,
                &actor.label(),
                cmd.action_name(),
                summary,
                json!({"proposal_id": id, "tier": tier}),
            );
            return Ok(json!({
                "status": "pending_approval",
                "proposal_id": id,
                "action": cmd.action_name(),
                "tier": tier,
                "message": "A human must approve this in the GEW window. Poll 'list_proposals' for the outcome; do not retry.",
            }));
        }

        self.run_authorized(parsed, actor, None)
    }

    /// Everything after the policy decision. `approved_by` is set when a human approved a proposal.
    fn run_authorized(
        self: &Arc<Self>,
        parsed: &Parsed,
        actor: &Actor,
        approved_by: Option<&str>,
    ) -> Result<Value, NormError> {
        let env = &parsed.envelope;

        // Optimistic concurrency (skipped for proposals a human has just approved). Enforced on every
        // tier: the schema promises it for every call, and ignoring it silently hid stale reads.
        if approved_by.is_none() {
            if let Some(expected) = env.expected_rev {
                let cur = self.rev();
                if expected != cur {
                    return Err(err(
                        "rev_conflict",
                        format!("expected_rev {expected} but the engine is at rev {cur}: state changed since you looked"),
                    )
                    .with_detail(json!({"current_rev": cur, "expected_rev": expected})));
                }
            }
        }

        let result = self.route(parsed, actor)?;

        if let Some(key) = env.idempotency_key.clone() {
            if result.get("status").and_then(Value::as_str) != Some("error") {
                let mut inner = self.lock();
                inner.idem.push_back((key, result.clone()));
                while inner.idem.len() > IDEMPOTENCY_CACHE {
                    inner.idem.pop_front();
                }
            }
        }
        Ok(result)
    }

    /// Engine-native verbs, jobs, or the legacy executor.
    fn route(self: &Arc<Self>, parsed: &Parsed, actor: &Actor) -> Result<Value, NormError> {
        let cmd = &parsed.command;
        match cmd {
            Command::Schema {} => Ok(self.schema_json()),
            Command::History { top_k } => {
                let n = top_k.unwrap_or(20).clamp(1, 200) as usize;
                let inner = self.lock();
                let evs: Vec<&Event> = inner.events.iter().rev().take(n).collect();
                Ok(json!({"status": "ok", "current_rev": inner.rev, "events": evs}))
            }
            Command::ListJobs {} => Ok(json!({"status": "ok", "jobs": self.jobs.list()})),
            Command::GetJob { job_id } => match self.jobs.get(job_id) {
                Some(j) => Ok(json!({"status": "ok", "job": j})),
                None => Err(err("unknown_job", format!("No job '{job_id}'"))),
            },
            Command::CancelJob { job_id } => match self.jobs.cancel(job_id) {
                Some(j) => Ok(json!({
                    "status": "ok",
                    "job": j,
                    "note": "Cancellation is cooperative: a running computation finishes, then its effects are rolled back.",
                })),
                None => Err(err("unknown_job", format!("No job '{job_id}'"))),
            },
            Command::ListProposals {} => {
                let resolved: Vec<Value> = self.lock().resolved.iter().cloned().collect();
                Ok(json!({
                    "status": "ok",
                    "pending": self.pending_proposals(),
                    "recently_resolved": resolved,
                }))
            }
            Command::Undo { steps } => self.do_undo(steps.unwrap_or(1).clamp(1, 20) as usize, actor),
            Command::Redo { steps } => self.do_redo(steps.unwrap_or(1).clamp(1, 20) as usize, actor),
            _ => {
                let background = cmd.job_capable()
                    && parsed
                        .envelope
                        .background
                        .unwrap_or_else(|| cmd.default_background());
                if background {
                    Ok(self.spawn_job(parsed.clone(), actor.clone()))
                } else {
                    let (v, _undo) = self.exec_legacy(parsed, actor, None)?;
                    Ok(v)
                }
            }
        }
    }

    // ------------------------------------------------------------------ legacy execution

    fn lock_writer(&self) -> Result<MutexGuard<'_, ()>, NormError> {
        let deadline = Instant::now() + Duration::from_secs(90);
        loop {
            match self.writer.try_lock() {
                Ok(g) => return Ok(g),
                Err(std::sync::TryLockError::Poisoned(p)) => return Ok(p.into_inner()),
                Err(std::sync::TryLockError::WouldBlock) => {
                    if Instant::now() > deadline {
                        let running: Vec<String> = self
                            .jobs
                            .list()
                            .into_iter()
                            .filter(|j| !j.state.is_final())
                            .map(|j| j.job_id)
                            .collect();
                        return Err(err(
                            "busy",
                            "Another write is still running (a background job may hold the writer); retry later",
                        )
                        .with_detail(json!({"running_jobs": running})));
                    }
                    std::thread::sleep(Duration::from_millis(25));
                }
            }
        }
    }

    fn confine_paths(&self, req: &mut AiCommandRequest) -> Result<(), NormError> {
        if let Some(fp) = req.file_path.clone() {
            if !fp.trim().is_empty() {
                let checked = if matches!(req.action.as_str(), "load_source" | "import_network") {
                    self.cfg.paths.check_read_data(fp.trim())
                } else {
                    self.cfg.paths.check_read(fp.trim())
                };
                let canon = checked.map_err(|e| err("path_not_allowed", format!("{e:#}")))?;
                req.file_path = Some(canon.to_string_lossy().into_owned());
            }
        }
        Ok(())
    }

    /// Run through the legacy executor with store imaging, snapshot publication and annotations.
    /// Returns the result and the undo-entry id if stored data changed.
    fn exec_legacy(
        self: &Arc<Self>,
        parsed: &Parsed,
        actor: &Actor,
        job_ctx: Option<&super::jobs::JobCtx>,
    ) -> Result<(Value, Option<u64>), NormError> {
        let cmd = &parsed.command;
        let mut req = cmd.into_request(&parsed.envelope)?;
        self.confine_paths(&mut req)?;
        let mutates = cmd.mutates_store();

        let _w = if mutates { Some(self.lock_writer()?) } else { None };
        if job_ctx.is_some_and(|c| c.is_cancelled()) {
            return Ok((json!({"status": "cancelled", "message": "cancelled before start"}), None));
        }
        let before = if mutates {
            Some(
                self.backend
                    .store_image()
                    .map_err(|e| err("execution_failed", format!("could not capture state: {e:#}")))?,
            )
        } else {
            None
        };

        let start_snapshot = self.latest_snapshot();
        let cell = Arc::new(Mutex::new(start_snapshot.clone()));
        let exec = self.backend.execute(&req, &cell);

        // Whether or not the command succeeded, it may have changed stored data: record it.
        let mut undo_id = None;
        let mut change_summary = Value::Null;
        if let Some(before) = &before {
            if let Ok(after) = self.backend.store_image() {
                let undo_patch = patch_between(&after, before);
                if !undo_patch.is_empty() {
                    let redo_patch = patch_between(before, &after);
                    change_summary = redo_patch.summary();
                    let summary = format!("{} {}", actor.label(), cmd.action_name());
                    let rev = self.emit(
                        EventKind::Store,
                        true,
                        &actor.label(),
                        cmd.action_name(),
                        summary.clone(),
                        json!({"changed": change_summary}),
                    );
                    let mut inner = self.lock();
                    let id = inner.next_undo_id;
                    inner.next_undo_id += 1;
                    inner.undo.push(UndoEntry {
                        id,
                        label: summary,
                        actor: actor.label(),
                        rev,
                        ts: now_iso(),
                        patch: undo_patch,
                    });
                    while inner.undo.len() > UNDO_DEPTH {
                        inner.undo.remove(0);
                    }
                    inner.redo.clear();
                    undo_id = Some(id);
                }
            }
        }

        let mut result = exec.map_err(|e| {
            err("execution_failed", format!("{e:#}")).with_detail(json!({
                "partial_changes_recorded": undo_id.is_some(),
                "undo_hint": if undo_id.is_some() { "action 'undo' reverts the partial change" } else { "" },
            }))
        })?;

        // Publish a snapshot if the command produced one.
        let new_snapshot = cell.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let changed = match (&start_snapshot, &new_snapshot) {
            (_, None) => false,
            (None, Some(_)) => true,
            (Some(a), Some(b)) => snapshot_identity(a) != snapshot_identity(b),
        };
        if changed {
            if let Some(mut snap) = new_snapshot {
                let rev = self.emit(
                    EventKind::Snapshot,
                    true,
                    &actor.label(),
                    cmd.action_name(),
                    format!("active formula → {}", snap.id),
                    json!({"id": snap.id, "spec_mol": snap.spec_mol}),
                );
                snap.rev = rev;
                self.backend.persist_snapshot(&snap);
                if let Some(s) = result.get_mut("snapshot") {
                    s["rev"] = json!(rev);
                }
                *self.shared.lock().unwrap_or_else(|e| e.into_inner()) = Some(snap);
            }
        }

        // Data-source changes are audited and shown to the window (it re-reads its lists on a
        // Store event) but have no undo entry: remove_source / set_source_active reverse them.
        if matches!(
            cmd,
            Command::LoadSource { .. } | Command::SetSourceActive { .. } | Command::RemoveSource { .. }
        ) {
            self.emit(
                EventKind::Store,
                true,
                &actor.label(),
                cmd.action_name(),
                format!("{} {}", actor.label(), cmd.action_name()),
                json!({"sources": true}),
            );
        }

        // Reliability annotations.
        let backend = Arc::clone(&self.backend);
        reliability::annotate(cmd.action_name(), &mut result, &|spec| backend.predict_spec(spec));

        // Engine metadata.
        if let Some(obj) = result.as_object_mut() {
            obj.insert("rev".into(), json!(self.rev()));
            obj.insert("tier".into(), json!(cmd.tier()));
            if undo_id.is_some() {
                obj.insert("undoable".into(), json!(true));
                obj.insert("changed".into(), change_summary);
            }
        }
        if cmd.action_name() == "status" {
            result["engine"] = self.engine_status();
        }
        Ok((result, undo_id))
    }

    fn spawn_job(self: &Arc<Self>, parsed: Parsed, actor: Actor) -> Value {
        let action = parsed.command.action_name().to_string();
        let engine = Arc::clone(self);
        let engine_for_events = Arc::clone(self);
        let actor_label = actor.label();
        let ev_actor = actor_label.clone();
        let job_id = self.jobs.spawn(
            &action,
            &actor_label,
            move |ctx| {
                let res = engine.exec_legacy(&parsed, &actor, Some(ctx));
                match res {
                    Ok((v, undo_id)) => {
                        if ctx.is_cancelled() {
                            // Roll back whatever the job changed.
                            let mut msg = "cancelled".to_string();
                            if let Some(id) = undo_id {
                                match engine.rollback(id) {
                                    Ok(()) => msg = "cancelled; changes rolled back".into(),
                                    Err(e) => msg = format!("cancelled; ROLLBACK FAILED: {e}"),
                                }
                            }
                            Ok((v, JobState::Cancelled, msg))
                        } else {
                            Ok((v, JobState::Succeeded, "done".into()))
                        }
                    }
                    Err(e) => Err(e.message),
                }
            },
            move |info: &JobInfo| {
                engine_for_events.emit(
                    EventKind::Job,
                    false,
                    &ev_actor,
                    &info.action,
                    format!("{} {:?}", info.job_id, info.state),
                    json!({"job_id": info.job_id, "state": info.state}),
                );
            },
        );
        json!({
            "status": "accepted",
            "job_id": job_id,
            "action": action,
            "message": "Running in the background. Poll action 'get_job' with this job_id (or pass background=false to wait).",
        })
    }

    /// Revert one specific undo entry (used when a job is cancelled).
    fn rollback(&self, entry_id: u64) -> Result<(), String> {
        let _w = self.lock_writer().map_err(|e| e.message)?;
        let entry = {
            let mut inner = self.lock();
            let Some(pos) = inner.undo.iter().position(|e| e.id == entry_id) else {
                return Err("undo entry no longer available".into());
            };
            inner.undo.remove(pos)
        };
        self.backend.apply_patch(&entry.patch).map_err(|e| format!("{e:#}"))?;
        self.emit(
            EventKind::Undo,
            true,
            &entry.actor,
            "rollback",
            format!("rolled back: {}", entry.label),
            json!({"changed": entry.patch.summary()}),
        );
        Ok(())
    }

    // ------------------------------------------------------------------ undo / redo

    fn do_undo(&self, steps: usize, actor: &Actor) -> Result<Value, NormError> {
        self.step_history(steps, actor, true)
    }

    fn do_redo(&self, steps: usize, actor: &Actor) -> Result<Value, NormError> {
        self.step_history(steps, actor, false)
    }

    fn step_history(&self, steps: usize, actor: &Actor, undo: bool) -> Result<Value, NormError> {
        let _w = self.lock_writer()?;
        let mut done = Vec::new();
        let mut summaries = Vec::new();
        for _ in 0..steps {
            let entry = {
                let mut inner = self.lock();
                if undo { inner.undo.pop() } else { inner.redo.pop() }
            };
            let Some(entry) = entry else { break };
            let before = self
                .backend
                .store_image()
                .map_err(|e| err("execution_failed", format!("{e:#}")))?;
            if let Err(e) = self.backend.apply_patch(&entry.patch) {
                let mut inner = self.lock();
                if undo { inner.undo.push(entry) } else { inner.redo.push(entry) }
                return Err(err("execution_failed", format!("could not apply patch: {e:#}")));
            }
            let after = self
                .backend
                .store_image()
                .map_err(|e| err("execution_failed", format!("{e:#}")))?;
            let reverse = patch_between(&after, &before);
            summaries.push(entry.patch.summary());
            let flipped = UndoEntry {
                patch: reverse,
                ..entry.clone()
            };
            {
                let mut inner = self.lock();
                if undo { inner.redo.push(flipped) } else { inner.undo.push(flipped) }
            }
            done.push(json!({"label": entry.label, "originally_by": entry.actor, "at_rev": entry.rev, "at": entry.ts}));
        }
        if done.is_empty() {
            return Err(err(
                "nothing_to_do",
                if undo { "Nothing to undo" } else { "Nothing to redo" },
            ));
        }
        let (kind, verb) = if undo { (EventKind::Undo, "undo") } else { (EventKind::Redo, "redo") };
        let rev = self.emit(
            kind,
            true,
            &actor.label(),
            verb,
            format!("{verb} {} step(s)", done.len()),
            json!({"changed": summaries}),
        );
        let (u, r) = {
            let inner = self.lock();
            (inner.undo.len(), inner.redo.len())
        };
        Ok(json!({
            "status": "ok",
            "steps": done.len(),
            "entries": done,
            "changed": summaries,
            "rev": rev,
            "undo_depth": u,
            "redo_depth": r,
        }))
    }

    // ------------------------------------------------------------------ introspection

    pub fn engine_status(&self) -> Value {
        let (rev, mode, undo, redo, pending) = {
            let i = self.lock();
            (i.rev, i.mode.clone(), i.undo.len(), i.redo.len(), i.pending.len())
        };
        let running = self.jobs.list().iter().filter(|j| !j.state.is_final()).count();
        let active = self.latest_snapshot().map(|s| {
            json!({"id": s.id, "spec_mol": s.spec_mol, "updated_at": s.updated_at,
                   "source_agent": s.source_agent, "active_model_id": s.active_model_id})
        });
        json!({
            "protocol": PROTOCOL_VERSION,
            "rev": rev,
            "mode": mode,
            "port": self.port(),
            "policy": self.cfg.policy,
            "pending_proposals": pending,
            "jobs_running": running,
            "undo_depth": undo,
            "redo_depth": redo,
            "active_formula": active,
            "allowed_read_dirs": self.cfg.paths.roots(),
        })
    }

    pub fn schema_json(&self) -> Value {
        let actions: Vec<Value> = catalog()
            .values()
            .map(|t| {
                json!({
                    "name": t.name,
                    "description": t.description,
                    "required": t.required,
                    "fields": t.fields,
                    "input_schema": t.input_schema,
                })
            })
            .collect();
        json!({
            "status": "ok",
            "protocol": PROTOCOL_VERSION,
            "actions": actions,
            "envelope_fields": {
                "agent": "Your name, recorded in the audit log and shown in the GUI",
                "model_id": "Predict with this model instead of the active one",
                "dry_run": "true = describe what would happen (tier, approval need, pre-image) without doing it",
                "expected_rev": "Fail with rev_conflict if the engine revision differs (optimistic concurrency)",
                "idempotency_key": "Retrying with the same key returns the first result instead of repeating a write",
                "background": "true = run as a job and return a job_id (default for train_model)",
            },
            "tiers": {
                "read": "no state change",
                "propose": "changes only the window's active formula",
                "write": "changes stored data; audited and undoable",
                "destructive": "deletes stored data; needs human approval under the default policy",
            },
            "policy": self.cfg.policy,
            "rules": [
                "Every composition needs an explicit basis ('mol%' or 'wt%'), or use spec_mol / spec_wt.",
                "analyze/auto_tune do not write to the database unless save_to_db=true.",
                "Each prediction carries a 'reliability' block; auto_tune says whether a success claim is allowed.",
                "File reads (ingest_patent.file_path) are confined to the inbox folder.",
            ],
        })
    }

    // ------------------------------------------------------------------ audit

    fn audit_record(&self, actor: &Actor, parsed: &Parsed, out: &Value, started: Instant, note: Option<&str>) {
        let Some(a) = &self.audit else { return };
        let mut args = serde_json::to_value(&parsed.command).unwrap_or(Value::Null);
        shrink(&mut args);
        let mut rec = json!({
            "ts": now_iso(),
            "rev": self.rev(),
            "actor": actor.label(),
            "action": parsed.command.action_name(),
            "tier": parsed.command.tier(),
            "dry_run": parsed.envelope.dry_run,
            "status": out.get("status").cloned().unwrap_or(Value::Null),
            "code": out.get("code").cloned().unwrap_or(Value::Null),
            "duration_ms": started.elapsed().as_millis() as u64,
            "args": args,
        });
        if let Some(e) = out.get("error").and_then(Value::as_str) {
            let mut e = Value::String(e.to_string());
            shrink(&mut e);
            rec["error"] = e;
        }
        if let Some(n) = note {
            rec["note"] = json!(n);
        }
        a.append(&rec);
    }

    fn audit_raw(&self, raw: &Value, out: &Value, started: Instant) {
        let Some(a) = &self.audit else { return };
        let mut raw = raw.clone();
        shrink(&mut raw);
        a.append(&json!({
            "ts": now_iso(),
            "rev": self.rev(),
            "actor": "unknown",
            "status": "error",
            "code": out.get("code").cloned().unwrap_or(Value::Null),
            "error": out.get("error").cloned().unwrap_or(Value::Null),
            "duration_ms": started.elapsed().as_millis() as u64,
            "raw": raw,
        }));
    }
}

#[cfg(test)]
mod tests;
