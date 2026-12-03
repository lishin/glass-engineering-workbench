//! Command line entry points: `gew ai …`, `gew mcp` (stdio) and `gew serve` (headless).
//!
//! The old CLI and MCP server each opened DuckDB themselves, so while the window was open they
//! fought it for the file lock and their snapshots only reached the GUI through a button. Now they
//! are thin clients: if a GEW window (or `gew serve`) is running — verified with an unauthenticated
//! `/api/ping` that must return the pid recorded in `ai_bridge.json` — every call is forwarded to
//! it, so there is one engine, one revision counter, one undo stack. Only when nothing is running
//! do they fall back to an embedded engine (clearly marked `mode: embedded`).

use super::ai_bridge::{DEFAULT_AI_PORT, write_agent_config_files};
use super::engine::{AgentPolicy, Engine, EngineConfig, EventKind};
use super::mcp::{RpcCtx, handle_rpc, resources_for_event};
use super::security::{BridgeInfo, PathPolicy, read_bridge_info};
use super::server::{self, client};
use crate::db::DatabaseService;
use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::io::{BufRead, Write};
use std::path::Path;
use std::sync::{Arc, Mutex};

pub fn default_engine_config(db_path: &Path) -> EngineConfig {
    EngineConfig {
        policy: AgentPolicy::from_env(),
        paths: PathPolicy::for_db(db_path),
        audit_path: Some(db_path.with_file_name("ai_audit.jsonl")),
    }
}

pub enum Link {
    Remote(BridgeInfo),
    Embedded(Arc<Engine>),
}

impl Link {
    /// Prefer a running window / headless server; otherwise run an embedded engine.
    pub fn connect(db: &DatabaseService) -> Link {
        if let Some(info) = read_bridge_info(&db.path) {
            if client::ping(&info) {
                return Link::Remote(info);
            }
        }
        let engine = Engine::new(db.clone(), default_engine_config(&db.path));
        engine.set_mode("embedded");
        Link::Embedded(engine)
    }

    pub fn is_remote(&self) -> bool {
        matches!(self, Link::Remote(_))
    }

    pub fn command(&self, body: Value, agent: &str) -> Value {
        match self {
            Link::Remote(info) => match client::post_json(info, "/api/command", &body, agent) {
                Ok((_, v)) => v,
                Err(e) => json!({"status": "error", "code": "bridge_unreachable", "error": format!("{e:#}")}),
            },
            Link::Embedded(engine) => {
                let mut body = body;
                if let Some(o) = body.as_object_mut() {
                    o.entry("agent").or_insert(json!(agent));
                }
                engine.handle(body, None, false)
            }
        }
    }

    pub fn rpc(&self, ctx: &mut RpcCtx, msg: Value, agent: &str) -> Option<Value> {
        match self {
            Link::Remote(info) => match client::post_json(info, "/mcp", &msg, agent) {
                Ok((202, _)) => None,
                Ok((_, v)) if v.is_null() => None,
                Ok((_, v)) => Some(v),
                Err(e) => {
                    let id = msg.get("id").cloned()?;
                    Some(json!({"jsonrpc": "2.0", "id": id, "error": {"code": -32000, "message": format!("GEW bridge unreachable: {e:#}")}}))
                }
            },
            Link::Embedded(engine) => handle_rpc(engine, ctx, msg),
        }
    }
}

static STDOUT_LOCK: Mutex<()> = Mutex::new(());

fn print_line(v: &Value) {
    let _g = STDOUT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{v}");
    let _ = out.flush();
}

fn notification(uri: &str) -> Value {
    json!({"jsonrpc": "2.0", "method": "notifications/resources/updated", "params": {"uri": uri}})
}

/// `gew mcp`: newline-delimited JSON-RPC on stdin/stdout. Nothing else may be written to stdout.
pub fn run_mcp_stdio(db: &DatabaseService) -> Result<()> {
    let link = Link::connect(db);
    match &link {
        Link::Remote(info) => {
            eprintln!("[gew-mcp] connected to the running GEW bridge on port {}", info.port);
            let info = info.clone();
            std::thread::spawn(move || {
                let _ = client::stream_events(&info, "/mcp", "gew-mcp-shim", |d| {
                    if let Ok(v) = serde_json::from_str::<Value>(d) {
                        print_line(&v);
                    }
                });
            });
        }
        Link::Embedded(engine) => {
            eprintln!(
                "[gew-mcp] no running GEW window found: using an embedded engine (no live GUI sync; \
                 the window will pick changes up when it starts). Run `gew serve` for a headless bridge."
            );
            let rx = engine.subscribe();
            std::thread::spawn(move || {
                while let Ok(ev) = rx.recv() {
                    let kind: EventKind = ev.kind;
                    for uri in resources_for_event(kind) {
                        print_line(&notification(uri));
                    }
                }
            });
        }
    }

    let mut ctx = RpcCtx::default();
    let stdin = std::io::stdin();
    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let msg: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                print_line(&json!({"jsonrpc":"2.0","id":null,"error":{"code":-32700,"message":format!("Parse error: {e}")}}));
                continue;
            }
        };
        let agent = ctx.client_name.clone().unwrap_or_else(|| "mcp-client".into());
        match msg {
            Value::Array(items) => {
                let outs: Vec<Value> = items
                    .into_iter()
                    .filter_map(|m| {
                        let r = link.rpc(&mut ctx, m.clone(), &agent);
                        remember_client(&mut ctx, &m);
                        r
                    })
                    .collect();
                if !outs.is_empty() {
                    print_line(&Value::Array(outs));
                }
            }
            single => {
                let out = link.rpc(&mut ctx, single.clone(), &agent);
                remember_client(&mut ctx, &single);
                if let Some(o) = out {
                    print_line(&o);
                }
            }
        }
    }
    Ok(())
}

/// Remote links are stateless HTTP calls, so remember the client's name ourselves.
fn remember_client(ctx: &mut RpcCtx, msg: &Value) {
    if msg.get("method").and_then(Value::as_str) == Some("initialize") {
        if let Some(n) = msg
            .get("params")
            .and_then(|p| p.get("clientInfo"))
            .and_then(|c| c.get("name"))
            .and_then(Value::as_str)
        {
            ctx.client_name = Some(n.to_string());
        }
    }
}

/// Translate `gew ai <action> [flags] [positional]` into a request object. Values stay strings;
/// the normaliser coerces numbers/bools and reports bad ones precisely.
pub fn cli_args_to_request(args: &[String]) -> Result<Value> {
    let sub = args.first().map(String::as_str).unwrap_or("schema");
    let mut obj = serde_json::Map::new();
    obj.insert("action".into(), json!(sub));
    let mut i = 1usize;
    let value_flags: &[(&str, &str)] = &[
        ("--basis", "basis"),
        ("--id", "id"),
        ("--name", "name"),
        ("--agent", "agent"),
        ("--batch-kg", "batch_kg"),
        ("--b2o3-ret", "b2o3_retention"),
        ("--b2o3-retention", "b2o3_retention"),
        ("--oxide", "oxide"),
        ("--span", "span"),
        ("--min-e", "min_modulus"),
        ("--min-modulus", "min_modulus"),
        ("--min-ts", "min_strain_point"),
        ("--min-strain-point", "min_strain_point"),
        ("--max-cte", "max_cte"),
        ("--max-tl", "max_liquidus"),
        ("--max-liquidus", "max_liquidus"),
        ("--top", "top_k"),
        ("--limit", "top_k"),
        ("--delta-e", "delta_modulus"),
        ("--delta-modulus", "delta_modulus"),
        ("--target-e", "target_modulus"),
        ("--file", "file_path"),
        ("--path", "file_path"),
        ("--patent-id", "patent_id"),
        ("--brand", "brand_code"),
        ("--avoid", "avoid_brands"),
        ("--model", "model_id"),
        ("--model-id", "model_id"),
        ("--fto-clear", "require_fto_clear"),
        ("--expected-rev", "expected_rev"),
        ("--job", "job_id"),
        ("--steps", "steps"),
        ("--save", "save_to_db"),
        ("--source", "training_source"),
        ("--source-id", "source_id"),
        ("--kind", "kind"),
        ("--format", "format"),
        ("--active", "active"),
        ("--sources", "source_ids"),
    ];
    let mut positional_used = false;
    while i < args.len() {
        let tok = args[i].as_str();
        match tok {
            "--wt" => {
                obj.insert("basis".into(), json!("wt%"));
                i += 1;
            }
            "--mol" => {
                obj.insert("basis".into(), json!("mol%"));
                i += 1;
            }
            "--no-sync" => {
                // Do not push the result into the open window (and keep the call read-only).
                obj.insert("sync_gui".into(), json!(false));
                i += 1;
            }
            "--dry-run" => {
                obj.insert("dry_run".into(), json!(true));
                i += 1;
            }
            _ => {
                if let Some((_, key)) = value_flags.iter().find(|(f, _)| *f == tok) {
                    let v = args
                        .get(i + 1)
                        .with_context(|| format!("{tok} needs a value"))?;
                    obj.insert((*key).into(), json!(v));
                    i += 2;
                } else if tok.starts_with("--") {
                    bail!("unknown flag {tok}. Try `gew ai schema`.");
                } else {
                    let key = match sub {
                        "sql" | "query" => "sql",
                        "ingest_patent" | "parse_patent" => "raw_text",
                        "select_model" | "use_model" | "train_model" => "model_id",
                        "get_job" | "cancel_job" => "job_id",
                        "delete_glass" => "id",
                        "delete_patent" => "patent_id",
                        "load_source" | "add_source" | "import_source" | "set_source_active" | "activate_source"
                        | "enable_source" | "remove_source" | "delete_source" | "unload_source" => "source_id",
                        "source_template" | "create_source" | "template" | "list_sources" => "kind",
                        "import_network" | "import_model" | "load_network" => "file_path",
                        _ => "spec",
                    };
                    if positional_used {
                        bail!("unexpected extra argument '{tok}'");
                    }
                    obj.insert(key.into(), json!(tok));
                    positional_used = true;
                    i += 1;
                }
            }
        }
    }
    obj.entry("agent").or_insert(json!("cli"));
    Ok(Value::Object(obj))
}

/// `gew serve`: engine + bridge without a window. Humans approve proposals on this terminal.
pub fn run_serve(db: &DatabaseService) -> Result<()> {
    let engine = Engine::new(db.clone(), default_engine_config(&db.path));
    let handle = server::start_server(Arc::clone(&engine), DEFAULT_AI_PORT, "headless")?;
    eprintln!("GEW headless bridge on http://127.0.0.1:{}", handle.port);
    eprintln!("  token file : {}", super::security::bridge_info_path(&db.path).display());
    eprintln!("  policy     : {:?}  (GEW_AGENT_POLICY)", engine.policy());
    eprintln!("  inbox      : {:?}", engine.path_policy().roots());
    eprintln!("Type: list | approve <id> | reject <id> | quit");

    // Surface proposals on the terminal.
    let rx = engine.subscribe();
    std::thread::spawn(move || {
        while let Ok(ev) = rx.recv() {
            if ev.kind == EventKind::Proposal {
                eprintln!("[proposal] {} — type `approve {}` or `reject {}`", ev.summary, ev.data["proposal_id"], ev.data["proposal_id"]);
            }
        }
    });

    let stdin_engine = Arc::clone(&engine);
    let stdin_thread = std::thread::spawn(move || {
        for line in std::io::stdin().lock().lines().map_while(|l| l.ok()) {
            let mut it = line.split_whitespace();
            match (it.next(), it.next().and_then(|n| n.parse::<u64>().ok())) {
                (Some("list"), _) => {
                    let p = stdin_engine.pending_proposals();
                    if p.is_empty() {
                        eprintln!("(no pending proposals)");
                    }
                    for x in p {
                        eprintln!("#{} {} {} {}", x.proposal_id, x.actor, x.action, x.arguments);
                    }
                }
                (Some("approve"), Some(id)) => eprintln!("{}", stdin_engine.approve(id)),
                (Some("reject"), Some(id)) => eprintln!("{}", stdin_engine.reject(id, "rejected at terminal")),
                (Some("quit"), _) => return true,
                _ => eprintln!("commands: list | approve <id> | reject <id> | quit"),
            }
        }
        false // stdin closed (daemon): keep serving
    });
    let quit = stdin_thread.join().unwrap_or(false);
    if !quit {
        loop {
            std::thread::park();
        }
    }
    server::stop_publishing(&engine);
    Ok(())
}

/// Checks whether the binary was invoked in a headless mode (`gew ai …`, `gew mcp`, `gew serve`).
pub fn try_handle_cli_args(db: &DatabaseService) -> Result<bool> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(first) = args.first().map(String::as_str) else {
        return Ok(false);
    };
    match first {
        "mcp" | "--mcp" => {
            run_mcp_stdio(db)?;
            Ok(true)
        }
        "serve" | "--serve" => {
            run_serve(db)?;
            Ok(true)
        }
        "ai" | "--ai" | "cli" | "--cli" => {
            let rest = &args[1..];
            let sub = rest.first().map(String::as_str).unwrap_or("schema");
            if sub == "init-agents" {
                let files = write_agent_config_files()?;
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({"status": "ok", "generated_files": files}))?
                );
                return Ok(true);
            }
            let body = if sub == "json" {
                let raw = rest
                    .get(1)
                    .context("Usage: gew ai json '<JSON_PAYLOAD>'")?;
                let mut v: Value = serde_json::from_str(raw).context("payload is not valid JSON")?;
                if let Some(o) = v.as_object_mut() {
                    o.entry("agent").or_insert(json!("cli"));
                }
                v
            } else {
                cli_args_to_request(rest)?
            };
            let link = Link::connect(db);
            if !link.is_remote() {
                eprintln!("[gew] no running GEW window: using an embedded engine (mode=embedded)");
            }
            let out = link.command(body, "cli");
            println!("{}", serde_json::to_string_pretty(&out)?);
            let _ = std::io::stdout().flush();
            // Scripts and CI must be able to tell failure from success without parsing JSON:
            // exit 2 = the command ran and reported an error; 1 = the CLI itself failed.
            if out.get("status").and_then(Value::as_str) == Some("error") {
                std::process::exit(2);
            }
            Ok(true)
        }
        _ => Ok(false),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn a(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn flags_become_a_request_the_normaliser_understands() {
        let r = cli_args_to_request(&a(&["analyze", "SiO2:70, Al2O3:10", "--wt", "--batch-kg", "2", "--dry-run"])).unwrap();
        assert_eq!(r["action"], json!("analyze"));
        assert_eq!(r["spec"], json!("SiO2:70, Al2O3:10"));
        assert_eq!(r["basis"], json!("wt%"));
        assert_eq!(r["batch_kg"], json!("2"));
        assert_eq!(r["dry_run"], json!(true));
        assert_eq!(r["agent"], json!("cli"));
        // and it parses end to end
        let p = super::super::command::parse_command(r, None).unwrap();
        assert!(matches!(p.command, super::super::command::Command::Analyze { .. }));
    }

    #[test]
    fn positional_meaning_depends_on_the_verb() {
        assert_eq!(cli_args_to_request(&a(&["sql", "SELECT 1"])).unwrap()["sql"], json!("SELECT 1"));
        assert_eq!(cli_args_to_request(&a(&["delete_glass", "G1"])).unwrap()["id"], json!("G1"));
        assert_eq!(cli_args_to_request(&a(&["get_job", "job-3"])).unwrap()["job_id"], json!("job-3"));
        assert_eq!(cli_args_to_request(&a(&["select_model", "builtin"])).unwrap()["model_id"], json!("builtin"));
    }

    #[test]
    fn bad_flags_are_reported() {
        assert!(cli_args_to_request(&a(&["analyze", "--nope"])).is_err());
        assert!(cli_args_to_request(&a(&["analyze", "--basis"])).is_err());
        assert!(cli_args_to_request(&a(&["analyze", "x", "y"])).is_err());
    }

    #[test]
    fn embedded_link_runs_commands_and_remote_link_forwards_to_a_running_bridge() {
        let dir = tempfile::tempdir().unwrap();
        let db = DatabaseService::new(dir.path().join("w.duckdb")).unwrap();

        // Nothing running: embedded.
        let link = Link::connect(&db);
        assert!(!link.is_remote());
        let out = link.command(json!({"action": "list_jobs"}), "t");
        assert_eq!(out["status"], json!("ok"));

        // Start a bridge for the same db: now the shim must forward to it.
        let engine = Engine::new(db.clone(), default_engine_config(&db.path));
        let handle = server::start_server(Arc::clone(&engine), 0, "headless").unwrap();
        let link = Link::connect(&db);
        assert!(link.is_remote());
        engine.note_external_change("x");
        let before = engine.rev();
        // A write through the remote link lands in THE running engine (one rev counter).
        let out = link.command(json!({"action": "history", "top_k": 5}), "t");
        assert_eq!(out["current_rev"], json!(before));
        assert!(handle.port > 0);

        // MCP over the remote link, including remembering nothing locally.
        let mut ctx = RpcCtx::default();
        let init = json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","clientInfo":{"name":"c"}}});
        let r = link.rpc(&mut ctx, init, "c").unwrap();
        assert_eq!(r["result"]["serverInfo"]["name"], json!("gew"));
        assert!(link.rpc(&mut ctx, json!({"jsonrpc":"2.0","method":"notifications/initialized"}), "c").is_none());
    }

    #[test]
    fn stale_discovery_file_falls_back_to_embedded() {
        let dir = tempfile::tempdir().unwrap();
        let db = DatabaseService::new(dir.path().join("w.duckdb")).unwrap();
        super::super::security::write_bridge_info(
            &db.path,
            &BridgeInfo {
                port: 9, // nothing listens here
                token: "stale".into(),
                pid: 1,
                started_at: "then".into(),
                mode: "gui".into(),
            },
        )
        .unwrap();
        assert!(!Link::connect(&db).is_remote());
    }
}
