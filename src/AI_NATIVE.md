# GEW — AI 原生控制層（協議 gew-ai/2）

## 一句話
GUI、MCP、HTTP、CLI 現在走**同一個 Engine**：同一套指令契約、同一個修訂號（rev）、同一個撤銷堆疊、同一份稽核日誌。AI 不再是旁門。

```
 GUI ─┐                     ┌─ policy / approval ── proposals（只有 GUI/終端機可核准）
 MCP ─┼─► Command (typed) ─►│─ undo / redo（before/after store image）
 HTTP ┤   schema 由型別產生   │─ dry_run / expected_rev / idempotency_key
 CLI ─┘                     │─ jobs（train_model 背景執行，可取消並回滾）
                            │─ reliability（in_domain、模型分歧、MAE）
                            └─ events(rev) ─► GUI（channel）、SSE、MCP resources/updated
                       legacy executor（原邏輯，逐步搬遷）─► DuckDB（單一 gate）
```

## 新增 / 變更的檔案
| 檔案 | 作用 |
|---|---|
| `services/command.rs` | 型別化 `Command`（23 個動詞，各自欄位）、`Tier`、`Envelope`、`schemars` 目錄；嚴格解析與可操作的錯誤 |
| `services/normalize.rs` | 別名表（只在邊緣）、單位解析、型別寬鬆轉換、did-you-mean |
| `services/engine.rs` (+`engine/tests.rs`) | 引擎：政策、核准、undo/redo、事件、稽核、jobs、rev |
| `services/store.rs` | StoreImage / Patch（undo 與 redo 同一機制） |
| `services/jobs.rs` | 背景工作；取消＝跑完後回滾 |
| `services/reliability.rs` | `in_domain`、子模型分歧、CV-MAE、`success_claim_allowed` |
| `services/security.rs` | token、Host/Origin/Content-Type 檢查、路徑白名單、`ai_bridge.json` |
| `services/server.rs` | 多執行緒 HTTP、SSE、`/mcp`（Streamable HTTP）、小型 client |
| `services/mcp.rs` | MCP：全部動詞自動成為 tools、annotations、resources、prompts |
| `services/cli.rs` | `gew ai …`、`gew mcp`（連到執行中的視窗）、`gew serve`（無視窗） |
| `services/guide.rs` | 由目錄產生 AGENTS.md，不會與行為脫節 |
| `services/ai_bridge.rs` | 保留舊執行器；刪除舊 HTTP/MCP/CLI；`AiBridgeSnapshot.rev`、毫秒時戳、原子寫檔、bootstrap 每進程一次、設定檔不再覆蓋使用者檔案 |
| `db/mod.rs` | 進程級 DuckDB gate（可重入）＋鎖衝突重試；`custom_patent_raw_source` |
| `main.rs` | 以 Engine 取代 `ai_shared`；事件驅動刷新；核准／駁回按鈕；GUI 直寫通知 engine |

## 行為變更（可能影響既有 agent 流程）
| # | 變更 | 想要舊行為時 |
|---|---|---|
| 1 | HTTP 需 `Authorization: Bearer <token>`（token 在資料庫旁的 `ai_bridge.json`，每次啟動重生）；POST 必須 `application/json`；不送任何 CORS 標頭，帶 `Origin` 的請求一律拒絕；Host 必須是 loopback:port | `GEW_ALLOW_ORIGINS=https://…`（僅限你信任的 origin） |
| 2 | 組成必須明示單位（`basis` 或 `spec_mol`/`spec_wt`），不再預設 mol% | — |
| 3 | `analyze`/`auto_tune` 預設 **不寫入資料庫**（舊預設 `save_to_db=true`） | 傳 `save_to_db:true` |
| 4 | `ingest_patent.file_path` 限於 `<資料庫目錄>/inbox`（及 `GEW_ALLOWED_DIRS`）、副檔名白名單、≤5 MB | `GEW_ALLOWED_DIRS` |
| 5 | 預設政策 `standard`：覆蓋既有玻璃與所有刪除變成**提案**，需在視窗核准 | `GEW_AGENT_POLICY=trusted`（仍稽核、可撤銷） |
| 6 | `train_model` 預設背景執行，回 `job_id` | `background:false` |
| 7 | 未知欄位＝錯誤（附 valid_fields 與 did_you_mean），不再靜默忽略 | — |
| 8 | 埠被占用時自動順延（最多 +9），實際埠寫在 `ai_bridge.json` | — |
| 9 | `AGENTS.md`/`CLAUDE.md`/`.mcp.json` 只在不存在或為 GEW 產生時才寫；`.mcp.json` 指向目前執行檔 | — |

## 環境變數
`GEW_AGENT_POLICY` = `readonly | propose | standard(預設) | trusted`　·　`GEW_ALLOWED_DIRS`（路徑清單）　·　`GEW_ALLOW_ORIGINS`（逗號分隔）

## 檔案
資料庫旁：`ai_bridge.json`（埠、token、pid；Unix 為 0600）、`ai_audit.jsonl`（每個指令一行，超過 5 MB 輪替）、`ai_bridge_state.json`（最後的公式）、`inbox/`。

## 驗證狀況（誠實版）
| 項目 | 狀況 |
|---|---|
| lib（db/domain/services）編譯與測試 | ✅ Rust 1.85、duckdb 1.5.6 實機：79 通過 |
| 併發 DuckDB（8 執行緒）、HTTP 認證／CSRF／DNS rebinding／慢速連線、SSE、MCP over HTTP、CLI→執行中橋接、undo/redo/核准/rev 衝突/冪等/jobs 取消回滾 | ✅ 有測試 |
| `main.rs`（GPUI） | ⚠️ **未編譯**：環境沒有 `gpui_kit`。改動是依原檔既有寫法（`cx.spawn`、`action_id`）逐行比對，第一次 `cargo build` 可能需要小修 |
| 真實模型資料下的端到端（`analyze`、`train_model`、FTO） | ⚠️ 環境沒有 `data/trained_models.json`，只用假後端驗證引擎；`cargo test -- --ignored` 可在你的專案跑真實 DuckDB 的 undo 測試 |
| 原有測試 `test_models_fto_and_patent_parser` | 需要真實資料檔；順手修了它缺少的 `parse_components` import |

## 已知限制
* 舊執行器仍是實作者（契約已型別化，逐動詞搬遷不影響外部）。
* 取消 job 不中斷運算，而是跑完後回滾。
* undo 以「列」為單位還原；若人在 GUI 同時改同一列，undo 會覆蓋該列。GUI 直寫目前只會通知 engine（rev 前進），不進撤銷堆疊。
* 還原被刪的專利只會帶回結構化內容與原文（若有），不含 GUI 另外存的衍生欄位。
* `reliability` 的門檻（分歧 8%/20%、in_domain 規則）是啟發式，已寫在輸出裡，不是統計保證。
