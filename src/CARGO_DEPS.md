# Cargo.toml 需要的變更（zip 內沒有 Cargo.toml，請自行合併）

```toml
[dependencies]
schemars  = "0.8"     # 指令 JSON Schema（MCP tools/list 由它產生）
getrandom = "0.2"     # token 亂數

[dev-dependencies]
tempfile = "3"        # 原本測試就用到；新測試也用
```
其餘（`anyhow`, `serde`, `serde_json`, `chrono`, `duckdb`, `csv`）沿用現有版本。
`duckdb` 在本次驗證使用 crate 1.10506.0（DuckDB 1.5.6）。

# 檔案佈局
`src/services/mod.rs` 需包含：
`ai_bridge, batch, cli, command, engine, guide, jobs, mcp, normalize, reliability, security, server, store`
（zip 內已附好）。
