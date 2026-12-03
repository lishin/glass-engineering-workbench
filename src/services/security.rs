//! Local AI-bridge security.
//!
//! Threat model: the bridge listens on loopback, but *any web page open in the user's browser*
//! can still send requests to `127.0.0.1` (CSRF / DNS rebinding). The previous bridge answered
//! every request with `Access-Control-Allow-Origin: *` and had no authentication, so a hostile
//! page could call `delete_*`, `train_model`, or ask `ingest_patent` to read a local file.
//!
//! Defences implemented here (all enforced in `server.rs` before any command is parsed):
//!  1. Bearer token (256-bit, generated per launch, stored in a user-private discovery file).
//!  2. No CORS headers at all, and any request carrying an `Origin` header is refused unless the
//!     origin is explicitly allow-listed via `GEW_ALLOW_ORIGINS`.
//!  3. `Host` must be a loopback name with the bridge port (defeats DNS rebinding).
//!  4. `POST` must be `application/json` (forces a CORS preflight for any browser client).
//!  5. File reads requested through the API are confined to an allow-listed set of directories.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub const TOKEN_BYTES: usize = 32;
pub const MAX_INGEST_FILE_BYTES: u64 = 5 * 1024 * 1024;
const ALLOWED_INGEST_EXTENSIONS: &[&str] = &["txt", "md", "json", "html", "htm", "csv"];
/// Data files that may be loaded as a glass or patent data source.
pub const MAX_DATA_FILE_BYTES: u64 = 1024 * 1024 * 1024;
const ALLOWED_DATA_EXTENSIONS: &[&str] = &["csv", "tsv", "json", "parquet"];

/// 256-bit random token, hex encoded (64 chars).
pub fn generate_token() -> Result<String> {
    let mut buf = [0u8; TOKEN_BYTES];
    getrandom::fill(&mut buf).map_err(|e| anyhow::anyhow!("OS randomness unavailable: {e}"))?;
    Ok(buf.iter().map(|b| format!("{b:02x}")).collect())
}

/// Constant-time byte comparison (length leak only).
pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

// ---------------------------------------------------------------------------
// Discovery file: how CLI / MCP shims find the running bridge and its token.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BridgeInfo {
    pub port: u16,
    pub token: String,
    pub pid: u32,
    pub started_at: String,
    /// "gui" when the desktop window owns the engine, "headless" for `gew serve`.
    pub mode: String,
}

pub fn bridge_info_path(db_path: &Path) -> PathBuf {
    db_path.with_file_name("ai_bridge.json")
}

/// Atomic write (tmp + rename). On Unix the file is created with mode 0600; on Windows the
/// default per-user ACL of `%LOCALAPPDATA%` applies.
pub fn write_bridge_info(db_path: &Path, info: &BridgeInfo) -> Result<()> {
    let path = bridge_info_path(db_path);
    let tmp = path.with_extension("json.tmp");
    let text = serde_json::to_string_pretty(info)?;
    write_private(&tmp, text.as_bytes())?;
    std::fs::rename(&tmp, &path).with_context(|| format!("rename {}", tmp.display()))?;
    Ok(())
}

#[cfg(unix)]
fn write_private(path: &Path, bytes: &[u8]) -> Result<()> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(path)?;
    f.write_all(bytes)?;
    Ok(())
}

#[cfg(not(unix))]
fn write_private(path: &Path, bytes: &[u8]) -> Result<()> {
    std::fs::write(path, bytes)?;
    Ok(())
}

pub fn read_bridge_info(db_path: &Path) -> Option<BridgeInfo> {
    let text = std::fs::read_to_string(bridge_info_path(db_path)).ok()?;
    serde_json::from_str(&text).ok()
}

pub fn remove_bridge_info(db_path: &Path) {
    let _ = std::fs::remove_file(bridge_info_path(db_path));
}

// ---------------------------------------------------------------------------
// HTTP request admission
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default)]
pub struct HttpHead {
    pub method: String,
    pub path: String,
    /// Header names are stored lower-cased.
    pub headers: Vec<(String, String)>,
}

impl HttpHead {
    pub fn header(&self, name: &str) -> Option<&str> {
        let n = name.to_ascii_lowercase();
        self.headers
            .iter()
            .find(|(k, _)| *k == n)
            .map(|(_, v)| v.as_str())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuthError {
    BadHost,
    ForbiddenOrigin,
    MissingToken,
    BadToken,
    UnsupportedContentType,
}

impl AuthError {
    pub fn http_status(&self) -> u16 {
        match self {
            Self::MissingToken | Self::BadToken => 401,
            Self::UnsupportedContentType => 415,
            Self::BadHost | Self::ForbiddenOrigin => 403,
        }
    }
    pub fn message(&self) -> &'static str {
        match self {
            Self::BadHost => "Host header must be a loopback address with the bridge port",
            Self::ForbiddenOrigin => "Browser-originated requests are not accepted by the GEW bridge",
            Self::MissingToken => {
                "Missing token. Send 'Authorization: Bearer <token>'; the token is in ai_bridge.json next to the database"
            }
            Self::BadToken => "Invalid token",
            Self::UnsupportedContentType => "POST bodies must use Content-Type: application/json",
        }
    }
}

fn extra_allowed_origins() -> Vec<String> {
    std::env::var("GEW_ALLOW_ORIGINS")
        .ok()
        .map(|v| {
            v.split(',')
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default()
}

/// Validate one request. Order matters: cheap structural checks first, token last.
pub fn authorize(head: &HttpHead, token: &str, port: u16) -> std::result::Result<(), AuthError> {
    authorize_with_origins(head, token, port, &extra_allowed_origins())
}

pub fn authorize_with_origins(
    head: &HttpHead,
    token: &str,
    port: u16,
    allowed_origins: &[String],
) -> std::result::Result<(), AuthError> {
    // 1. Host (DNS-rebinding defence).
    let host = head.header("host").unwrap_or("").trim().to_ascii_lowercase();
    let ok_hosts = [
        format!("127.0.0.1:{port}"),
        format!("localhost:{port}"),
        format!("[::1]:{port}"),
    ];
    if !ok_hosts.iter().any(|h| *h == host) {
        return Err(AuthError::BadHost);
    }

    // 2. Origin (CSRF defence). Non-browser clients do not send it.
    if let Some(origin) = head.header("origin") {
        let o = origin.trim().to_ascii_lowercase();
        if !allowed_origins.iter().any(|a| *a == o) {
            return Err(AuthError::ForbiddenOrigin);
        }
    }

    // 3. Content type for bodies (forces a preflight for browsers).
    if head.method.eq_ignore_ascii_case("POST") {
        let ct = head
            .header("content-type")
            .unwrap_or("")
            .to_ascii_lowercase();
        if !ct.starts_with("application/json") {
            return Err(AuthError::UnsupportedContentType);
        }
    }

    // 4. Token.
    let presented = head
        .header("authorization")
        .and_then(|v| {
            let v = v.trim();
            v.strip_prefix("Bearer ")
                .or_else(|| v.strip_prefix("bearer "))
        })
        .or_else(|| head.header("x-gew-token"))
        .map(str::trim);
    match presented {
        None | Some("") => Err(AuthError::MissingToken),
        Some(t) if ct_eq(t.as_bytes(), token.as_bytes()) => Ok(()),
        Some(_) => Err(AuthError::BadToken),
    }
}

// ---------------------------------------------------------------------------
// File-read confinement
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct PathPolicy {
    roots: Vec<PathBuf>,
}

impl PathPolicy {
    /// Roots: `<db dir>/inbox` (created on demand) plus any directories listed in
    /// `GEW_ALLOWED_DIRS` (platform path-list separator).
    pub fn for_db(db_path: &Path) -> Self {
        let mut roots = Vec::new();
        if let Some(dir) = db_path.parent() {
            let inbox = dir.join("inbox");
            let _ = std::fs::create_dir_all(&inbox);
            roots.push(inbox);
        }
        if let Some(v) = std::env::var_os("GEW_ALLOWED_DIRS") {
            roots.extend(std::env::split_paths(&v).filter(|p| !p.as_os_str().is_empty()));
        }
        Self::with_roots(roots)
    }

    pub fn with_roots(roots: Vec<PathBuf>) -> Self {
        let roots = roots
            .into_iter()
            .filter_map(|r| std::fs::canonicalize(&r).ok())
            .collect();
        Self { roots }
    }

    pub fn roots(&self) -> &[PathBuf] {
        &self.roots
    }

    /// Resolve `requested` (absolute, or relative to the first root) and prove it lies inside an
    /// allowed root *after* symlink resolution. Returns the canonical path to read.
    pub fn check_read(&self, requested: &str) -> Result<PathBuf> {
        if self.roots.is_empty() {
            bail!("file access is disabled: no allowed directory exists (set GEW_ALLOWED_DIRS)");
        }
        let req = Path::new(requested);
        let candidate = if req.is_absolute() {
            req.to_path_buf()
        } else {
            self.roots[0].join(req)
        };
        let canon = std::fs::canonicalize(&candidate)
            .with_context(|| format!("cannot open '{requested}'"))?;
        if !self.roots.iter().any(|r| canon.starts_with(r)) {
            bail!(
                "path '{requested}' is outside the allowed directories {:?}. \
                 Put the file in the inbox folder or set GEW_ALLOWED_DIRS.",
                self.roots
            );
        }
        let ext = canon
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        if !ALLOWED_INGEST_EXTENSIONS.contains(&ext.as_str()) {
            bail!(
                "file type '.{ext}' is not allowed (allowed: {})",
                ALLOWED_INGEST_EXTENSIONS.join(", ")
            );
        }
        let meta = std::fs::metadata(&canon)?;
        if !meta.is_file() {
            bail!("'{requested}' is not a regular file");
        }
        if meta.len() > MAX_INGEST_FILE_BYTES {
            bail!("file is larger than {} MB", MAX_INGEST_FILE_BYTES / 1024 / 1024);
        }
        Ok(canon)
    }

    /// Same confinement as [`check_read`](Self::check_read) for **data files** that are loaded as
    /// a data source (glass or patent database): csv, tsv, json, parquet, up to
    /// [`MAX_DATA_FILE_BYTES`]. The file is only read by the database engine, never executed.
    pub fn check_read_data(&self, requested: &str) -> Result<PathBuf> {
        if self.roots.is_empty() {
            bail!("file access is disabled: no allowed directory exists (set GEW_ALLOWED_DIRS)");
        }
        let req = Path::new(requested);
        let candidate = if req.is_absolute() {
            req.to_path_buf()
        } else {
            self.roots[0].join(req)
        };
        let canon = std::fs::canonicalize(&candidate)
            .with_context(|| format!("cannot open '{requested}'"))?;
        if !self.roots.iter().any(|r| canon.starts_with(r)) {
            bail!(
                "path '{requested}' is outside the allowed directories {:?}. \
                 Put the file in the inbox folder or set GEW_ALLOWED_DIRS.",
                self.roots
            );
        }
        let ext = canon
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        if !ALLOWED_DATA_EXTENSIONS.contains(&ext.as_str()) {
            bail!(
                "data file type '.{ext}' is not allowed (allowed: {})",
                ALLOWED_DATA_EXTENSIONS.join(", ")
            );
        }
        let meta = std::fs::metadata(&canon)?;
        if !meta.is_file() {
            bail!("'{requested}' is not a regular file");
        }
        if meta.len() > MAX_DATA_FILE_BYTES {
            bail!("data file is larger than {} MB", MAX_DATA_FILE_BYTES / 1024 / 1024);
        }
        Ok(canon)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn head(method: &str, headers: &[(&str, &str)]) -> HttpHead {
        HttpHead {
            method: method.into(),
            path: "/api/command".into(),
            headers: headers
                .iter()
                .map(|(k, v)| (k.to_ascii_lowercase(), v.to_string()))
                .collect(),
        }
    }

    const TOK: &str = "abc123";

    #[test]
    fn tokens_are_random_and_long() {
        let a = generate_token().unwrap();
        let b = generate_token().unwrap();
        assert_eq!(a.len(), 64);
        assert_ne!(a, b);
        assert!(a.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn ct_eq_behaves() {
        assert!(ct_eq(b"abc", b"abc"));
        assert!(!ct_eq(b"abc", b"abd"));
        assert!(!ct_eq(b"abc", b"abcd"));
    }

    #[test]
    fn accepts_valid_request() {
        let h = head(
            "POST",
            &[
                ("Host", "127.0.0.1:17890"),
                ("Content-Type", "application/json; charset=utf-8"),
                ("Authorization", "Bearer abc123"),
            ],
        );
        assert_eq!(authorize_with_origins(&h, TOK, 17890, &[]), Ok(()));
    }

    #[test]
    fn rejects_browser_origin_even_with_valid_token() {
        let h = head(
            "POST",
            &[
                ("Host", "127.0.0.1:17890"),
                ("Origin", "https://evil.example"),
                ("Content-Type", "application/json"),
                ("Authorization", "Bearer abc123"),
            ],
        );
        assert_eq!(
            authorize_with_origins(&h, TOK, 17890, &[]),
            Err(AuthError::ForbiddenOrigin)
        );
        // …unless explicitly allow-listed.
        assert_eq!(
            authorize_with_origins(&h, TOK, 17890, &["https://evil.example".into()]),
            Ok(())
        );
    }

    #[test]
    fn rejects_dns_rebinding_host() {
        let h = head(
            "GET",
            &[("Host", "attacker.example:17890"), ("X-GEW-Token", "abc123")],
        );
        assert_eq!(authorize_with_origins(&h, TOK, 17890, &[]), Err(AuthError::BadHost));
        let h = head("GET", &[("Host", "127.0.0.1:9999"), ("X-GEW-Token", "abc123")]);
        assert_eq!(authorize_with_origins(&h, TOK, 17890, &[]), Err(AuthError::BadHost));
    }

    #[test]
    fn rejects_text_plain_post_and_missing_or_bad_token() {
        let h = head(
            "POST",
            &[
                ("Host", "localhost:17890"),
                ("Content-Type", "text/plain"),
                ("Authorization", "Bearer abc123"),
            ],
        );
        assert_eq!(
            authorize_with_origins(&h, TOK, 17890, &[]),
            Err(AuthError::UnsupportedContentType)
        );
        let h = head("GET", &[("Host", "localhost:17890")]);
        assert_eq!(authorize_with_origins(&h, TOK, 17890, &[]), Err(AuthError::MissingToken));
        let h = head("GET", &[("Host", "localhost:17890"), ("Authorization", "Bearer nope")]);
        assert_eq!(authorize_with_origins(&h, TOK, 17890, &[]), Err(AuthError::BadToken));
        assert_eq!(AuthError::BadToken.http_status(), 401);
        assert_eq!(AuthError::ForbiddenOrigin.http_status(), 403);
    }

    #[test]
    fn path_policy_confines_reads() {
        let dir = tempfile::tempdir().unwrap();
        let inbox = dir.path().join("inbox");
        std::fs::create_dir_all(&inbox).unwrap();
        std::fs::write(inbox.join("p.txt"), "claim").unwrap();
        std::fs::write(inbox.join("bin.exe"), "x").unwrap();
        std::fs::write(dir.path().join("secret.txt"), "top secret").unwrap();

        let pol = PathPolicy::with_roots(vec![inbox.clone()]);
        // relative to inbox
        assert!(pol.check_read("p.txt").is_ok());
        // absolute inside
        assert!(pol.check_read(inbox.join("p.txt").to_str().unwrap()).is_ok());
        // traversal out
        assert!(pol.check_read("../secret.txt").is_err());
        // absolute outside
        assert!(pol.check_read(dir.path().join("secret.txt").to_str().unwrap()).is_err());
        // wrong extension
        assert!(pol.check_read("bin.exe").is_err());
        // missing
        assert!(pol.check_read("nope.txt").is_err());
    }

    #[cfg(unix)]
    #[test]
    fn path_policy_blocks_symlink_escape() {
        let dir = tempfile::tempdir().unwrap();
        let inbox = dir.path().join("inbox");
        std::fs::create_dir_all(&inbox).unwrap();
        std::fs::write(dir.path().join("secret.txt"), "top secret").unwrap();
        std::os::unix::fs::symlink(dir.path().join("secret.txt"), inbox.join("link.txt")).unwrap();
        let pol = PathPolicy::with_roots(vec![inbox]);
        assert!(pol.check_read("link.txt").is_err());
    }

    #[test]
    fn bridge_info_roundtrip_and_permissions() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("w.duckdb");
        let info = BridgeInfo {
            port: 17890,
            token: generate_token().unwrap(),
            pid: 42,
            started_at: "now".into(),
            mode: "gui".into(),
        };
        write_bridge_info(&db, &info).unwrap();
        assert_eq!(read_bridge_info(&db), Some(info));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(bridge_info_path(&db)).unwrap().permissions().mode();
            assert_eq!(mode & 0o077, 0, "token file must not be group/world accessible");
        }
        remove_bridge_info(&db);
        assert!(read_bridge_info(&db).is_none());
    }
}
