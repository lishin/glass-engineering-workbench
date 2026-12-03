//! Model Context Protocol surface (JSON-RPC 2.0), transport-agnostic.
//!
//! Compared with the old hand-written stdio server (8 tools, hand-maintained schemas):
//!  * `tools/list` is generated from the typed command catalog, so EVERY verb is exposed and each
//!    tool's `inputSchema` lists exactly the fields it accepts (plus the control fields).
//!  * Tools carry MCP annotations (`readOnlyHint`, `destructiveHint`).
//!  * Results include `structuredContent` and set `isError` for failures.
//!  * Resources expose live state (`gew://state/active`, patents, models, history, guide);
//!    `server.rs` pushes `notifications/resources/updated` over SSE when the engine revision moves.
//!  * Prompts package the common workflows.

use super::command::{Tier, baseline_tier, catalog};
use super::engine::{Engine, PROTOCOL_VERSION};
use super::guide::{MCP_INSTRUCTIONS, agent_guide_markdown};
use serde_json::{Value, json};
use std::sync::Arc;

pub const SUPPORTED_MCP_VERSIONS: &[&str] = &["2025-06-18", "2025-03-26", "2024-11-05"];

pub const RESOURCES: &[(&str, &str, &str, &str)] = &[
    ("gew://state/active", "Active formula", "The formula currently shown in the GEW window with predictions, FTO scan, batch sheet and sensitivity Jacobian.", "application/json"),
    ("gew://state/status", "Engine status", "Revision, policy, pending approvals, running jobs, undo depth.", "application/json"),
    ("gew://patents", "Patents", "Built-in and custom patent claim records.", "application/json"),
    ("gew://models", "Models", "Built-in ensemble and trained models with CV metrics; which is active.", "application/json"),
    ("gew://sources", "Data sources", "Glass and patent data sources: loaded, active, verified or format-checked.", "application/json"),
    ("gew://presets", "Benchmark presets", "Commercial benchmark glass presets.", "application/json"),
    ("gew://history", "Recent events", "Who did what, at which revision.", "application/json"),
    ("gew://proposals", "Approval requests", "Pending and recently resolved approval requests.", "application/json"),
    ("gew://guide", "Agent guide", "How to use GEW safely and effectively.", "text/markdown"),
];

fn rpc_ok(id: &Value, result: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "result": result})
}

fn rpc_err(id: &Value, code: i64, message: &str) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}})
}

/// Control fields every tool accepts (kept in sync with `normalize::ENVELOPE_FIELDS`).
fn envelope_properties(action: &str) -> serde_json::Map<String, Value> {
    let mut m = serde_json::Map::new();
    m.insert("agent".into(), json!({"type": "string", "description": "Your name (audit log, GUI)."}));
    m.insert("dry_run".into(), json!({"type": "boolean", "description": "Describe what would happen without doing it."}));
    m.insert("expected_rev".into(), json!({"type": "integer", "minimum": 0, "description": "Fail with rev_conflict if the engine revision differs."}));
    m.insert("idempotency_key".into(), json!({"type": "string", "description": "Retry-safe key: repeating returns the first result."}));
    if !matches!(action, "train_model" | "select_model") {
        m.insert("model_id".into(), json!({"type": "string", "description": "Predict with this model instead of the active one."}));
    }
    if matches!(action, "train_model" | "inverse_design") {
        m.insert("background".into(), json!({"type": "boolean", "description": "Run as a job and return a job_id."}));
    }
    m
}

pub fn tools_list() -> Value {
    let tools: Vec<Value> = catalog()
        .values()
        .map(|t| {
            let tier = baseline_tier(&t.name);
            let mut schema = t.input_schema.clone();
            if let Some(props) = schema.get_mut("properties").and_then(Value::as_object_mut) {
                for (k, v) in envelope_properties(&t.name) {
                    props.entry(k).or_insert(v);
                }
            }
            let tier_note = match tier {
                Tier::Read => "Tier: read.",
                Tier::Propose => "Tier: propose (updates the window; add save_to_db=true to store).",
                Tier::Write => "Tier: write (audited, undoable).",
                Tier::Destructive => "Tier: destructive (needs human approval by default).",
            };
            json!({
                "name": format!("gew_{}", t.name),
                "title": t.name.replace('_', " "),
                "description": format!("{} {}", t.description, tier_note),
                "inputSchema": schema,
                "annotations": {
                    "readOnlyHint": tier == Tier::Read,
                    "destructiveHint": tier == Tier::Destructive,
                    "idempotentHint": tier == Tier::Read,
                    "openWorldHint": false,
                },
            })
        })
        .collect();
    json!({ "tools": tools })
}

fn resource_json(engine: &Arc<Engine>, uri: &str) -> Option<(String, &'static str)> {
    let call = |action: &str| -> Value { engine.handle(json!({"action": action, "agent": "mcp-resource"}), None, false) };
    let v = match uri {
        "gew://state/active" => match engine.latest_snapshot() {
            Some(s) => serde_json::to_value(s).ok()?,
            None => json!({"status": "empty", "message": "No active formula yet. Call gew_analyze."}),
        },
        "gew://state/status" => call("status"),
        "gew://patents" => call("list_patents"),
        "gew://models" => call("list_models"),
        "gew://sources" => call("list_sources"),
        "gew://presets" => call("presets"),
        "gew://history" => call("history"),
        "gew://proposals" => call("list_proposals"),
        "gew://guide" => {
            return Some((
                agent_guide_markdown(engine.policy(), engine.port()),
                "text/markdown",
            ));
        }
        _ => return None,
    };
    Some((v.to_string(), "application/json"))
}

fn prompts_list() -> Value {
    json!({"prompts": [
        {"name": "screen_formula", "description": "Predict properties, FTO risk and batch for a formula and say whether it is worth melting.",
         "arguments": [
            {"name": "spec", "description": "Composition, e.g. 'SiO2:67, Al2O3:16, B2O3:5, MgO:6, CaO:4, BaO:2'", "required": true},
            {"name": "basis", "description": "mol% or wt%", "required": true}]},
        {"name": "raise_modulus_fto_safe", "description": "Raise Young's modulus while keeping chosen brands at zero high-risk patents.",
         "arguments": [
            {"name": "delta_e", "description": "GPa increase (default 2)", "required": false},
            {"name": "brands", "description": "Brand groups to keep clear, e.g. 'C,N'", "required": false}]},
        {"name": "ingest_and_review_patent", "description": "Add a patent to the FTO database and summarise what it changes.",
         "arguments": [{"name": "source", "description": "Patent text or an inbox file name", "required": true}]},
    ]})
}

fn prompt_get(name: &str, args: &Value) -> Option<Value> {
    let a = |k: &str| args.get(k).and_then(Value::as_str).unwrap_or("").to_string();
    let text = match name {
        "screen_formula" => format!(
            "Use gew_analyze with spec={:?} and basis={:?} (do not save). Report: predicted E, strain point, CTE, liquidus; \
             the highest-risk patents and why; the reliability block (say plainly if in_domain is false or level is not ok); \
             and a go/no-go recommendation for a lab melt. FTO output is a risk indicator, not legal advice.",
            a("spec"), a("basis")
        ),
        "raise_modulus_fto_safe" => {
            let delta = if a("delta_e").is_empty() { "2".to_string() } else { a("delta_e") };
            let brands = if a("brands").is_empty() { "C,N".to_string() } else { a("brands") };
            format!(
                "Use gew_auto_tune on the active formula with delta_modulus={delta} and avoid_brands=[{brands}]. \
                 Compare before/after. Only call it a success if success_claim_allowed is true; otherwise explain \
                 which warning blocks the claim and what experiment would settle it. Offer gew_sweep on the oxide that moved most."
            )
        }
        "ingest_and_review_patent" => format!(
            "First call gew_ingest_patent with dry_run=true for source {:?} (use file_path if it is a file name in the inbox, raw_text otherwise). \
             If the target looks right, run it for real, then gew_analyze the active formula again and report any change in FTO verdicts.",
            a("source")
        ),
        _ => return None,
    };
    Some(json!({"description": name, "messages": [{"role": "user", "content": {"type": "text", "text": text}}]}))
}

/// Per-connection context (HTTP is stateless, stdio keeps it for the process lifetime).
#[derive(Debug, Clone, Default)]
pub struct RpcCtx {
    pub client_name: Option<String>,
}

/// Handle one JSON-RPC message. Returns `None` for notifications.
pub fn handle_rpc(engine: &Arc<Engine>, ctx: &mut RpcCtx, msg: Value) -> Option<Value> {
    let id = msg.get("id").cloned();
    let method = msg.get("method").and_then(Value::as_str).unwrap_or("").to_string();
    let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));

    // Notifications carry no id.
    let Some(id) = id else {
        return None;
    };

    let result = match method.as_str() {
        "initialize" => {
            let requested = params.get("protocolVersion").and_then(Value::as_str).unwrap_or("");
            let version = SUPPORTED_MCP_VERSIONS
                .iter()
                .find(|v| **v == requested)
                .copied()
                .unwrap_or(SUPPORTED_MCP_VERSIONS[0]);
            if let Some(n) = params
                .get("clientInfo")
                .and_then(|c| c.get("name"))
                .and_then(Value::as_str)
            {
                ctx.client_name = Some(n.to_string());
            }
            json!({
                "protocolVersion": version,
                "capabilities": {
                    "tools": {"listChanged": false},
                    "resources": {"subscribe": true, "listChanged": false},
                    "prompts": {"listChanged": false},
                },
                "serverInfo": {"name": "gew", "title": "Glass Engineering Workbench", "version": PROTOCOL_VERSION},
                "instructions": MCP_INSTRUCTIONS,
            })
        }
        "ping" => json!({}),
        "tools/list" => tools_list(),
        "tools/call" => {
            let name = params.get("name").and_then(Value::as_str).unwrap_or("");
            let action = name.strip_prefix("gew_").unwrap_or(name).to_string();
            let mut args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
            if !args.is_object() {
                return Some(rpc_err(&id, -32602, "arguments must be an object"));
            }
            if args.get("agent").is_none() {
                if let (Some(c), Some(o)) = (ctx.client_name.as_ref(), args.as_object_mut()) {
                    o.insert("agent".into(), json!(c));
                }
            }
            let out = engine.handle(args, Some(&action), false);
            let is_error = out.get("status").and_then(Value::as_str) == Some("error");
            json!({
                "content": [{"type": "text", "text": out.to_string()}],
                "structuredContent": out,
                "isError": is_error,
            })
        }
        "resources/list" => json!({
            "resources": RESOURCES.iter().map(|(uri, name, desc, mime)| json!({
                "uri": uri, "name": name, "description": desc, "mimeType": mime
            })).collect::<Vec<_>>()
        }),
        "resources/read" => {
            let uri = params.get("uri").and_then(Value::as_str).unwrap_or("");
            match resource_json(engine, uri) {
                Some((text, mime)) => json!({"contents": [{"uri": uri, "mimeType": mime, "text": text}]}),
                None => return Some(rpc_err(&id, -32002, &format!("Unknown resource {uri}"))),
            }
        }
        "resources/subscribe" | "resources/unsubscribe" => json!({}),
        "prompts/list" => prompts_list(),
        "prompts/get" => {
            let name = params.get("name").and_then(Value::as_str).unwrap_or("");
            let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
            match prompt_get(name, &args) {
                Some(p) => p,
                None => return Some(rpc_err(&id, -32602, &format!("Unknown prompt {name}"))),
            }
        }
        "logging/setLevel" => json!({}),
        other => return Some(rpc_err(&id, -32601, &format!("Method not found: {other}"))),
    };
    Some(rpc_ok(&id, result))
}

/// Map an engine event to the resources whose content it changed.
pub fn resources_for_event(kind: super::engine::EventKind) -> &'static [&'static str] {
    use super::engine::EventKind::*;
    match kind {
        Snapshot => &["gew://state/active", "gew://state/status", "gew://history"],
        Store | Undo | Redo | External => &[
            "gew://patents",
            "gew://models",
            "gew://presets",
            "gew://state/status",
            "gew://history",
        ],
        Proposal | ProposalResolved => &["gew://proposals", "gew://state/status"],
        Job => &["gew://state/status"],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tools_cover_every_verb_with_closed_schemas_and_annotations() {
        let v = tools_list();
        let tools = v["tools"].as_array().unwrap();
        assert!(tools.len() >= 22, "{} tools", tools.len());
        let find = |n: &str| tools.iter().find(|t| t["name"] == json!(n)).unwrap_or_else(|| panic!("{n}"));

        let analyze = find("gew_analyze");
        assert_eq!(analyze["inputSchema"]["additionalProperties"], json!(false));
        assert!(analyze["inputSchema"]["properties"]["dry_run"].is_object());
        assert!(analyze["inputSchema"]["required"].as_array().unwrap().contains(&json!("basis")));
        assert_eq!(analyze["annotations"]["readOnlyHint"], json!(false));

        assert_eq!(find("gew_sql")["annotations"]["readOnlyHint"], json!(true));
        assert_eq!(find("gew_delete_glass")["annotations"]["destructiveHint"], json!(true));
        // train/select keep their own model_id; they must not also advertise the control one twice
        assert!(find("gew_train_model")["inputSchema"]["properties"]["background"].is_object());
        // previously missing from MCP
        for n in ["gew_status", "gew_upsert_glass", "gew_delete_patent", "gew_list_patents", "gew_undo", "gew_get_job"] {
            find(n);
        }
    }

    #[test]
    fn every_tool_description_is_present() {
        for t in tools_list()["tools"].as_array().unwrap() {
            assert!(t["description"].as_str().unwrap().len() > 20, "{}", t["name"]);
        }
    }

    #[test]
    fn resources_are_known_and_listed() {
        assert!(RESOURCES.iter().any(|r| r.0 == "gew://guide"));
        assert!(resources_for_event(super::super::engine::EventKind::Snapshot).contains(&"gew://state/active"));
    }

    #[test]
    fn prompts_render() {
        let p = prompt_get("screen_formula", &json!({"spec": "SiO2:70", "basis": "wt%"})).unwrap();
        let t = p["messages"][0]["content"]["text"].as_str().unwrap();
        assert!(t.contains("SiO2:70") && t.contains("wt%"));
        assert!(prompt_get("raise_modulus_fto_safe", &json!({})).unwrap()["messages"][0]["content"]["text"]
            .as_str()
            .unwrap()
            .contains("C,N"));
        assert!(prompt_get("nope", &json!({})).is_none());
    }
}
