//! Loopback HTTP server for agents: `/api/command`, `/api/events` (SSE), `/mcp` (Streamable HTTP).
//!
//! Replaces the previous single-threaded accept loop. Every connection gets its own thread with
//! read timeouts (a stalled client can no longer freeze all agents), bodies are capped, and every
//! request except `/api/ping` must pass `security::authorize` (Host, Origin, Content-Type, token).
//! There are deliberately NO CORS headers and NO route that can approve proposals.

use super::engine::{Engine, Event};
use super::mcp::{RpcCtx, handle_rpc, resources_for_event};
use super::security::{AuthError, BridgeInfo, HttpHead, authorize, generate_token, remove_bridge_info, write_bridge_info};
use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

const MAX_HEAD: usize = 16 * 1024;
const MAX_BODY: usize = 2 * 1024 * 1024;
const MAX_CONNECTIONS: usize = 64;
const MAX_SSE: usize = 8;

#[derive(Debug, Clone)]
pub struct ServerHandle {
    pub port: u16,
    pub token: String,
}

/// Start the server. `preferred_port == 0` picks an ephemeral port (tests); otherwise the first
/// free port in `preferred..preferred+10` is used and published in `ai_bridge.json`.
pub fn start_server(engine: Arc<Engine>, preferred_port: u16, mode: &str) -> Result<ServerHandle> {
    let listener = if preferred_port == 0 {
        TcpListener::bind(("127.0.0.1", 0))?
    } else {
        let mut bound = None;
        for p in preferred_port..preferred_port.saturating_add(10) {
            if let Ok(l) = TcpListener::bind(("127.0.0.1", p)) {
                bound = Some(l);
                break;
            }
        }
        bound.with_context(|| format!("no free port in {preferred_port}..+10"))?
    };
    let port = listener.local_addr()?.port();
    let token = generate_token()?;
    engine.set_mode(mode);
    engine.set_port(port);
    write_bridge_info(
        &engine.db_path(),
        &BridgeInfo {
            port,
            token: token.clone(),
            pid: std::process::id(),
            started_at: chrono::Utc::now().to_rfc3339(),
            mode: mode.to_string(),
        },
    )?;

    let handle = ServerHandle {
        port,
        token: token.clone(),
    };
    let conns = Arc::new(AtomicUsize::new(0));
    let sse = Arc::new(AtomicUsize::new(0));
    std::thread::Builder::new()
        .name("gew-bridge-accept".into())
        .spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                if conns.load(Ordering::SeqCst) >= MAX_CONNECTIONS {
                    let _ = respond_json(&mut stream, 503, &json!({"status":"error","code":"overloaded","error":"too many connections"}));
                    continue;
                }
                conns.fetch_add(1, Ordering::SeqCst);
                let engine = Arc::clone(&engine);
                let token = token.clone();
                let sse = Arc::clone(&sse);
                let conns_for_thread = Arc::clone(&conns);
                let spawned = std::thread::Builder::new()
                    .name("gew-bridge-conn".into())
                    .spawn(move || {
                        let _ = handle_connection(stream, &engine, &token, port, &sse);
                        conns_for_thread.fetch_sub(1, Ordering::SeqCst);
                    });
                if spawned.is_err() {
                    // The OS refused a thread: the closure never ran, so release the slot here.
                    conns.fetch_sub(1, Ordering::SeqCst);
                }
            }
        })?;
    Ok(handle)
}

/// Best-effort cleanup (the GUI exits via `process::exit`, so a stale file is possible; clients
/// verify the pid and port with `/api/ping` before trusting it).
pub fn stop_publishing(engine: &Engine) {
    remove_bridge_info(&engine.db_path());
}

// ---------------------------------------------------------------------------
// HTTP plumbing
// ---------------------------------------------------------------------------

struct Request {
    head: HttpHead,
    query: String,
    body: Vec<u8>,
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        202 => "Accepted",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        409 => "Conflict",
        413 => "Payload Too Large",
        415 => "Unsupported Media Type",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "OK",
    }
}

fn respond_raw(stream: &mut TcpStream, status: u16, content_type: &str, body: &[u8]) -> std::io::Result<()> {
    let head = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n",
        reason(status),
        body.len()
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()?;
    let _ = stream.shutdown(Shutdown::Write);
    Ok(())
}

fn respond_json(stream: &mut TcpStream, status: u16, v: &Value) -> std::io::Result<()> {
    respond_raw(stream, status, "application/json; charset=utf-8", v.to_string().as_bytes())
}

fn read_request(stream: &mut TcpStream) -> Result<Request, (u16, String)> {
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .map_err(|e| (500, e.to_string()))?;
    let mut buf: Vec<u8> = Vec::with_capacity(2048);
    let mut chunk = [0u8; 2048];
    let head_end = loop {
        if let Some(pos) = find_subslice(&buf, b"\r\n\r\n") {
            break pos;
        }
        if buf.len() > MAX_HEAD {
            return Err((400, "request head too large".into()));
        }
        let n = stream.read(&mut chunk).map_err(|e| (400, format!("read: {e}")))?;
        if n == 0 {
            return Err((400, "connection closed before request completed".into()));
        }
        buf.extend_from_slice(&chunk[..n]);
    };
    let head_text = String::from_utf8_lossy(&buf[..head_end]).to_string();
    let mut lines = head_text.split("\r\n");
    let request_line = lines.next().unwrap_or("");
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let target = parts.next().unwrap_or("/").to_string();
    let (path, query) = match target.split_once('?') {
        Some((p, q)) => (p.to_string(), q.to_string()),
        None => (target, String::new()),
    };
    let headers: Vec<(String, String)> = lines
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string()))
        .collect();
    let head = HttpHead {
        method,
        path,
        headers,
    };
    let content_length: usize = head
        .header("content-length")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);

    // Reject by declared size BEFORE reading the body, but only after the caller is authorised
    // (the caller checks auth on `head` first); here we just refuse absurd sizes outright.
    if content_length > MAX_BODY {
        return Err((413, format!("body larger than {} bytes", MAX_BODY)));
    }
    let mut body: Vec<u8> = buf[head_end + 4..].to_vec();
    stream
        .set_read_timeout(Some(Duration::from_secs(30)))
        .map_err(|e| (500, e.to_string()))?;
    while body.len() < content_length {
        let n = stream.read(&mut chunk).map_err(|e| (400, format!("read body: {e}")))?;
        if n == 0 {
            return Err((400, "body shorter than Content-Length".into()));
        }
        body.extend_from_slice(&chunk[..n]);
    }
    body.truncate(content_length);
    Ok(Request { head, query, body })
}

fn find_subslice(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

fn query_param(q: &str, key: &str) -> Option<String> {
    q.split('&')
        .filter_map(|kv| kv.split_once('='))
        .find(|(k, _)| *k == key)
        .map(|(_, v)| v.to_string())
}

pub fn http_status_for(result: &Value) -> u16 {
    match result.get("status").and_then(Value::as_str) {
        Some("error") => match result.get("code").and_then(Value::as_str).unwrap_or("") {
            "unauthorized" => 401,
            "forbidden_by_policy" | "path_not_allowed" => 403,
            "rev_conflict" | "busy" => 409,
            "unknown_job" | "unknown_proposal" => 404,
            "execution_failed" => 500,
            _ => 400,
        },
        Some("pending_approval") | Some("accepted") => 202,
        _ => 200,
    }
}

fn auth_error_json(e: &AuthError) -> Value {
    json!({"status": "error", "code": "unauthorized", "error": e.message()})
}

fn handle_connection(
    mut stream: TcpStream,
    engine: &Arc<Engine>,
    token: &str,
    port: u16,
    sse_count: &Arc<AtomicUsize>,
) -> std::io::Result<()> {
    let req = match read_request(&mut stream) {
        Ok(r) => r,
        Err((status, msg)) => {
            return respond_json(&mut stream, status, &json!({"status":"error","code":"bad_request","error":msg}));
        }
    };
    let head = &req.head;
    let method = head.method.to_ascii_uppercase();
    let path = head.path.as_str();

    // /api/ping is the only unauthenticated route: it proves "a GEW bridge with this pid is
    // here" so shims can verify the discovery file before they ever send the token. It still
    // passes Host/Origin checks (authorize reports MissingToken only after those succeeded).
    if method == "GET" && path == "/api/ping" {
        return match authorize(head, token, port) {
            Ok(()) | Err(AuthError::MissingToken) | Err(AuthError::BadToken) => respond_json(
                &mut stream,
                200,
                &json!({"gew": true, "pid": std::process::id(), "protocol": super::engine::PROTOCOL_VERSION}),
            ),
            Err(e) => respond_json(&mut stream, e.http_status(), &auth_error_json(&e)),
        };
    }

    if let Err(e) = authorize(head, token, port) {
        return respond_json(&mut stream, e.http_status(), &auth_error_json(&e));
    }

    let agent_header = head.header("x-gew-agent").map(str::to_string);
    match (method.as_str(), path) {
        ("GET", "/api/status") => {
            let out = engine.handle(json!({"action": "status", "agent": agent_header}), None, false);
            respond_json(&mut stream, http_status_for(&out), &out)
        }
        ("GET", "/api/schema") => {
            let out = engine.handle(json!({"action": "schema"}), None, false);
            respond_json(&mut stream, 200, &out)
        }
        ("POST", "/api/command") => {
            let mut body: Value = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(e) => {
                    return respond_json(
                        &mut stream,
                        400,
                        &json!({"status":"error","code":"invalid_json","error":format!("body is not valid JSON: {e}")}),
                    );
                }
            };
            if let (Some(a), Some(o)) = (agent_header, body.as_object_mut()) {
                o.entry("agent").or_insert(json!(a));
            }
            let out = engine.handle(body, None, false);
            respond_json(&mut stream, http_status_for(&out), &out)
        }
        ("POST", "/mcp") => {
            let msg: Value = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(e) => {
                    return respond_json(
                        &mut stream,
                        400,
                        &json!({"jsonrpc":"2.0","id":null,"error":{"code":-32700,"message":format!("Parse error: {e}")}}),
                    );
                }
            };
            let mut ctx = RpcCtx {
                client_name: Some(agent_header.unwrap_or_else(|| "mcp-http".into())),
            };
            match msg {
                Value::Array(items) => {
                    let outs: Vec<Value> = items
                        .into_iter()
                        .filter_map(|m| handle_rpc(engine, &mut ctx, m))
                        .collect();
                    if outs.is_empty() {
                        respond_raw(&mut stream, 202, "application/json", b"")
                    } else {
                        respond_json(&mut stream, 200, &Value::Array(outs))
                    }
                }
                single => match handle_rpc(engine, &mut ctx, single) {
                    Some(out) => respond_json(&mut stream, 200, &out),
                    None => respond_raw(&mut stream, 202, "application/json", b""),
                },
            }
        }
        ("GET", "/api/events") | ("GET", "/mcp") => {
            if sse_count.load(Ordering::SeqCst) >= MAX_SSE {
                return respond_json(&mut stream, 503, &json!({"status":"error","code":"overloaded","error":"too many event streams"}));
            }
            sse_count.fetch_add(1, Ordering::SeqCst);
            let since = query_param(&req.query, "since")
                .or_else(|| head.header("last-event-id").map(str::to_string))
                .and_then(|s| s.parse::<u64>().ok());
            let r = serve_sse(&mut stream, engine, path == "/mcp", since);
            sse_count.fetch_sub(1, Ordering::SeqCst);
            r
        }
        ("DELETE", "/mcp") => respond_json(&mut stream, 200, &json!({"status": "ok"})),
        (_, "/api/command") | (_, "/mcp") | (_, "/api/events") | (_, "/api/status") | (_, "/api/schema") => {
            respond_json(&mut stream, 405, &json!({"status":"error","code":"method_not_allowed","error":"method not allowed"}))
        }
        _ => respond_json(&mut stream, 404, &json!({"status":"error","code":"not_found","error":"unknown route"})),
    }
}

fn sse_frame(ev: &Event, mcp: bool) -> String {
    if mcp {
        let mut out = String::new();
        for uri in resources_for_event(ev.kind) {
            let n = json!({"jsonrpc":"2.0","method":"notifications/resources/updated","params":{"uri":uri}});
            out.push_str(&format!("id: {}\ndata: {n}\n\n", ev.rev));
        }
        out
    } else {
        format!(
            "id: {}\nevent: gew\ndata: {}\n\n",
            ev.rev,
            serde_json::to_string(ev).unwrap_or_else(|_| "{}".into())
        )
    }
}

fn serve_sse(stream: &mut TcpStream, engine: &Arc<Engine>, mcp: bool, since: Option<u64>) -> std::io::Result<()> {
    stream.set_read_timeout(None)?;
    stream.set_write_timeout(Some(Duration::from_secs(10)))?;
    // Subscribe BEFORE replaying so no event is lost between the two.
    let rx = engine.subscribe();
    stream.write_all(
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n",
    )?;
    stream.write_all(b": gew event stream\n\n")?;
    let mut last = since.unwrap_or_else(|| engine.rev());
    if since.is_some() {
        for ev in engine.events_since(last) {
            last = last.max(ev.rev);
            stream.write_all(sse_frame(&ev, mcp).as_bytes())?;
        }
    }
    stream.flush()?;
    loop {
        match rx.recv_timeout(Duration::from_secs(15)) {
            Ok(ev) => {
                // Skip anything already replayed.
                if since.is_some() && ev.rev < last && ev.rev != 0 {
                    continue;
                }
                stream.write_all(sse_frame(&ev, mcp).as_bytes())?;
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                stream.write_all(b": keepalive\n\n")?;
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return Ok(()),
        }
        stream.flush()?;
    }
}

// ---------------------------------------------------------------------------
// Client (used by the CLI and the MCP stdio shim to reach a running window)
// ---------------------------------------------------------------------------

pub mod client {
    use super::*;

    fn connect(info: &BridgeInfo, timeout: Duration) -> Result<TcpStream> {
        let addr = ("127.0.0.1", info.port);
        let s = TcpStream::connect_timeout(
            &std::net::SocketAddr::from(([127, 0, 0, 1], addr.1)),
            Duration::from_millis(800),
        )?;
        s.set_read_timeout(Some(timeout))?;
        s.set_write_timeout(Some(Duration::from_secs(10)))?;
        Ok(s)
    }

    fn exchange(info: &BridgeInfo, request: String, timeout: Duration) -> Result<(u16, Vec<u8>)> {
        let mut s = connect(info, timeout)?;
        s.write_all(request.as_bytes())?;
        s.flush()?;
        let mut data = Vec::new();
        s.read_to_end(&mut data)?;
        let split = find_subslice(&data, b"\r\n\r\n").context("malformed response")?;
        let head = String::from_utf8_lossy(&data[..split]).to_string();
        let status: u16 = head
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .context("malformed status line")?;
        Ok((status, data[split + 4..].to_vec()))
    }

    /// True if a GEW bridge answering with the recorded pid listens on the recorded port.
    pub fn ping(info: &BridgeInfo) -> bool {
        let req = format!(
            "GET /api/ping HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
            info.port
        );
        match exchange(info, req, Duration::from_secs(2)) {
            Ok((200, body)) => serde_json::from_slice::<Value>(&body)
                .ok()
                .map(|v| v.get("gew") == Some(&json!(true)) && v.get("pid").and_then(Value::as_u64) == Some(info.pid as u64))
                .unwrap_or(false),
            _ => false,
        }
    }

    pub fn post_json(info: &BridgeInfo, path: &str, body: &Value, agent: &str) -> Result<(u16, Value)> {
        let payload = body.to_string();
        let req = format!(
            "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nAuthorization: Bearer {}\r\nX-GEW-Agent: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            info.port,
            info.token,
            agent.replace(['\r', '\n'], " "),
            payload.len()
        );
        // Commands can legitimately run for minutes (e.g. a synchronous training run).
        let (status, bytes) = exchange(info, req, Duration::from_secs(15 * 60))?;
        if bytes.is_empty() {
            return Ok((status, Value::Null));
        }
        let v: Value = serde_json::from_slice(&bytes)
            .with_context(|| format!("bridge returned non-JSON: {}", String::from_utf8_lossy(&bytes)))?;
        Ok((status, v))
    }

    /// Open the SSE stream and call `on_data` with each `data:` payload until the connection ends.
    pub fn stream_events(info: &BridgeInfo, path: &str, agent: &str, mut on_data: impl FnMut(&str)) -> Result<()> {
        let mut s = connect(info, Duration::from_secs(60))?;
        let req = format!(
            "GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAccept: text/event-stream\r\nAuthorization: Bearer {}\r\nX-GEW-Agent: {}\r\nConnection: close\r\n\r\n",
            info.port,
            info.token,
            agent.replace(['\r', '\n'], " ")
        );
        s.write_all(req.as_bytes())?;
        let mut pending = String::new();
        let mut chunk = [0u8; 4096];
        let mut header_done = false;
        loop {
            match s.read(&mut chunk) {
                Ok(0) => return Ok(()),
                Ok(n) => {
                    pending.push_str(&String::from_utf8_lossy(&chunk[..n]));
                    if !header_done {
                        if let Some(i) = pending.find("\r\n\r\n") {
                            let status_ok = pending.starts_with("HTTP/1.1 200");
                            pending = pending[i + 4..].to_string();
                            header_done = true;
                            if !status_ok {
                                bail!("event stream refused");
                            }
                        } else {
                            continue;
                        }
                    }
                    while let Some(i) = pending.find("\n\n") {
                        let frame = pending[..i].to_string();
                        pending = pending[i + 2..].to_string();
                        for line in frame.lines() {
                            if let Some(d) = line.strip_prefix("data:") {
                                on_data(d.trim());
                            }
                        }
                    }
                }
                Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => continue,
                Err(e) => return Err(e.into()),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::DatabaseService;
    use crate::services::engine::{AgentPolicy, EngineConfig};
    use crate::services::security::{PathPolicy, read_bridge_info};

    struct Rig {
        engine: Arc<Engine>,
        handle: ServerHandle,
        dir: tempfile::TempDir,
    }

    fn rig() -> Rig {
        let dir = tempfile::tempdir().unwrap();
        let db = DatabaseService::new(dir.path().join("w.duckdb")).unwrap();
        let engine = Engine::new(
            db,
            EngineConfig {
                policy: AgentPolicy::Standard,
                paths: PathPolicy::with_roots(vec![]),
                audit_path: None,
            },
        );
        let handle = start_server(Arc::clone(&engine), 0, "headless").unwrap();
        Rig { engine, handle, dir }
    }

    /// Minimal raw HTTP exchange: returns (status, lower-cased header block, body).
    fn raw(port: u16, request: &str) -> (u16, String, String) {
        let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        s.write_all(request.as_bytes()).unwrap();
        let mut data = Vec::new();
        let _ = s.read_to_end(&mut data);
        let text = String::from_utf8_lossy(&data).to_string();
        let (head, body) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
        let status = head.split_whitespace().nth(1).and_then(|s| s.parse().ok()).unwrap_or(0);
        (status, head.to_ascii_lowercase(), body.to_string())
    }

    fn post(r: &Rig, extra_headers: &str, body: &str, path: &str) -> (u16, String, String) {
        raw(
            r.handle.port,
            &format!(
                "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{extra_headers}Connection: close\r\n\r\n{body}",
                r.handle.port,
                body.len()
            ),
        )
    }

    fn auth(r: &Rig) -> String {
        format!("Authorization: Bearer {}\r\n", r.handle.token)
    }

    #[test]
    fn rejects_unauthenticated_and_browser_style_requests() {
        let r = rig();
        let body = r#"{"action":"schema"}"#;

        let (s, _, b) = post(&r, "", body, "/api/command");
        assert_eq!(s, 401, "{b}");
        let (s, _, _) = post(&r, "Authorization: Bearer nope\r\n", body, "/api/command");
        assert_eq!(s, 401);
        // a hostile web page: has an Origin header even with a stolen token
        let (s, h, _) = post(&r, &format!("{}Origin: https://evil.example\r\n", auth(&r)), body, "/api/command");
        assert_eq!(s, 403);
        assert!(!h.contains("access-control-allow-origin"));
        // text/plain "simple request" CSRF
        let (s, _, _) = raw(
            r.handle.port,
            &format!(
                "POST /api/command HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: text/plain\r\n{}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                r.handle.port,
                auth(&r),
                body.len()
            ),
        );
        assert_eq!(s, 415);
        // DNS rebinding
        let (s, _, _) = raw(
            r.handle.port,
            &format!(
                "POST /api/command HTTP/1.1\r\nHost: attacker.example:{}\r\nContent-Type: application/json\r\n{}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                r.handle.port,
                auth(&r),
                body.len()
            ),
        );
        assert_eq!(s, 403);
        // preflight is refused and never grants CORS
        let (s, h, _) = raw(
            r.handle.port,
            &format!(
                "OPTIONS /api/command HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nOrigin: https://evil.example\r\nAccess-Control-Request-Method: POST\r\nConnection: close\r\n\r\n",
                r.handle.port
            ),
        );
        assert_eq!(s, 403);
        assert!(!h.contains("access-control"));
    }

    #[test]
    fn authenticated_command_roundtrip_and_error_statuses() {
        let r = rig();
        let (s, h, b) = post(&r, &auth(&r), r#"{"action":"schema"}"#, "/api/command");
        assert_eq!(s, 200, "{b}");
        assert!(h.contains("content-type: application/json"));
        assert!(!h.contains("access-control"));
        let v: Value = serde_json::from_str(&b).unwrap();
        assert!(v["actions"].as_array().unwrap().len() >= 20);

        let (s, _, b) = post(&r, &auth(&r), r#"{"action":"analyze","spec":"SiO2:70"}"#, "/api/command");
        assert_eq!(s, 400);
        assert!(b.contains("basis_required"));
        let (s, _, _) = post(&r, &auth(&r), "{not json", "/api/command");
        assert_eq!(s, 400);
        let (s, _, b) = post(&r, &auth(&r), r#"{"action":"get_job","job_id":"job-404"}"#, "/api/command");
        assert_eq!(s, 404, "{b}");
        let (s, _, _) = raw(
            r.handle.port,
            &format!("GET /nope HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n{}Connection: close\r\n\r\n", r.handle.port, auth(&r)),
        );
        assert_eq!(s, 404);
    }

    #[test]
    fn ping_is_open_but_host_checked_and_discovery_file_matches() {
        let r = rig();
        let (s, _, b) = raw(
            r.handle.port,
            &format!("GET /api/ping HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n", r.handle.port),
        );
        assert_eq!(s, 200);
        assert_eq!(serde_json::from_str::<Value>(&b).unwrap()["pid"], json!(std::process::id()));
        let (s, _, _) = raw(
            r.handle.port,
            "GET /api/ping HTTP/1.1\r\nHost: attacker.example\r\nConnection: close\r\n\r\n",
        );
        assert_eq!(s, 403);

        let info = read_bridge_info(&r.dir.path().join("w.duckdb")).unwrap();
        assert_eq!(info.port, r.handle.port);
        assert_eq!(info.token, r.handle.token);
        assert_eq!(info.mode, "headless");
        assert!(client::ping(&info));
        let mut wrong = info.clone();
        wrong.pid += 1;
        assert!(!client::ping(&wrong), "a pid mismatch must not be trusted");
    }

    #[test]
    fn body_cap_and_slow_clients_do_not_block_others() {
        let r = rig();
        let (s, _, _) = raw(
            r.handle.port,
            &format!(
                "POST /api/command HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\n{}Content-Length: {}\r\nConnection: close\r\n\r\n",
                r.handle.port,
                auth(&r),
                MAX_BODY + 1
            ),
        );
        assert_eq!(s, 413);

        // A client that connects and says nothing must not stop other requests (old server: froze).
        let _idle = TcpStream::connect(("127.0.0.1", r.handle.port)).unwrap();
        let t = std::time::Instant::now();
        let (s, _, _) = post(&r, &auth(&r), r#"{"action":"list_jobs"}"#, "/api/command");
        assert_eq!(s, 200);
        assert!(t.elapsed() < Duration::from_secs(3));
    }

    #[test]
    fn mcp_over_http() {
        let r = rig();
        let init = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","clientInfo":{"name":"tester"}}}"#;
        let (s, _, b) = post(&r, &auth(&r), init, "/mcp");
        assert_eq!(s, 200, "{b}");
        let v: Value = serde_json::from_str(&b).unwrap();
        assert_eq!(v["result"]["protocolVersion"], json!("2025-06-18"));
        assert!(v["result"]["capabilities"]["resources"]["subscribe"].as_bool().unwrap());

        // notification -> 202 and no body
        let (s, _, b) = post(&r, &auth(&r), r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#, "/mcp");
        assert_eq!(s, 202);
        assert!(b.is_empty());

        let (_, _, b) = post(&r, &auth(&r), r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#, "/mcp");
        let v: Value = serde_json::from_str(&b).unwrap();
        assert!(v["result"]["tools"].as_array().unwrap().len() >= 22);

        // a tool call, engine-native so it needs no model data; failure is isError, not a JSON-RPC error
        let (_, _, b) = post(
            &r,
            &auth(&r),
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"gew_get_job","arguments":{"job_id":"job-1"}}}"#,
            "/mcp",
        );
        let v: Value = serde_json::from_str(&b).unwrap();
        assert_eq!(v["result"]["isError"], json!(true));
        assert_eq!(v["result"]["structuredContent"]["code"], json!("unknown_job"));

        let (_, _, b) = post(
            &r,
            &auth(&r),
            r#"{"jsonrpc":"2.0","id":4,"method":"resources/read","params":{"uri":"gew://guide"}}"#,
            "/mcp",
        );
        let v: Value = serde_json::from_str(&b).unwrap();
        assert!(v["result"]["contents"][0]["text"].as_str().unwrap().contains("Always state the unit"));

        let (_, _, b) = post(&r, &auth(&r), r#"{"jsonrpc":"2.0","id":5,"method":"nope"}"#, "/mcp");
        assert_eq!(serde_json::from_str::<Value>(&b).unwrap()["error"]["code"], json!(-32601));
    }

    #[test]
    fn event_stream_delivers_engine_events() {
        let r = rig();
        let (tx, rx) = std::sync::mpsc::channel::<String>();
        let info = read_bridge_info(&r.dir.path().join("w.duckdb")).unwrap();
        std::thread::spawn(move || {
            let _ = client::stream_events(&info, "/api/events", "tester", |d| {
                let _ = tx.send(d.to_string());
            });
        });
        // wait until the stream is subscribed
        let t = std::time::Instant::now();
        loop {
            r.engine.note_external_change("human saved a glass");
            if let Ok(d) = rx.recv_timeout(Duration::from_millis(200)) {
                let v: Value = serde_json::from_str(&d).unwrap();
                assert_eq!(v["kind"], json!("external"));
                assert_eq!(v["actor"], json!("human"));
                break;
            }
            assert!(t.elapsed() < Duration::from_secs(5), "no event received");
        }
    }

    #[test]
    fn client_post_json_roundtrip_with_auth() {
        let r = rig();
        let info = read_bridge_info(&r.dir.path().join("w.duckdb")).unwrap();
        let (s, v) = client::post_json(&info, "/api/command", &json!({"action":"list_jobs"}), "t").unwrap();
        assert_eq!(s, 200);
        assert_eq!(v["status"], json!("ok"));
        let mut bad = info.clone();
        bad.token = "wrong".into();
        let (s, v) = client::post_json(&bad, "/api/command", &json!({"action":"list_jobs"}), "t").unwrap();
        assert_eq!(s, 401);
        assert_eq!(v["code"], json!("unauthorized"));
    }
}
