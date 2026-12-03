# AGENTS.md — Glass Engineering Workbench (GEW)

Read this file first. It is written for any AI coding or operating agent (Claude Code, Codex, Cursor, Gemini, local models, MCP clients). Follow it literally and the workbench works; every command below was checked against the source in this repository.

> If this file and the running program disagree, the program wins: call `{"action":"schema"}` (JSON Schema of every command) or read the MCP resource `gew://guide` (generated from the live command catalog).

## Quick start for simpler agents (read this first / 較基礎的 AI 先讀這節)

All commands below were run against the real program on Windows PowerShell 5.1 (2026-11-20). Copy one, change only the values. Do not invent fields; unknown fields are errors.

### Five habits (do these every time)
1. **Start with `status`** to see whether a window is running, which model is active and whether anything awaits approval.
2. **Always send the unit**: `--mol` or `--wt` (JSON: `"basis":"mol%"` or `"wt%"`). If the user did not say which, **ask**; never guess.
3. **Prefer the short CLI form** (`ai <action> "<composition>" --mol --no-sync`). It avoids JSON quoting problems. Use `ai json` only when a command has no short flag (see "Which form to use").
4. **Read, do not decide**: copy numbers and `warnings` from the result; do not round, "fix" or reinterpret them.
5. **Stop on `pending_approval` or `status:"error"`** and tell the user (see "If something goes wrong").

### Menu of ready-made tasks (user picks a number / 讓使用者選一個)
Set once per shell: `$exe = "target\release\glass_engineering_workbench.exe"` (after `cargo build --release`), or replace `& $exe` with `cargo run --release --quiet --`. `$sp = "SiO2:67, Al2O3:16, B2O3:5, MgO:6, CaO:4, BaO:2"`. `--no-sync` keeps the call read-only and leaves an open window untouched. Use it on read-type commands only.

| # | The user wants / 使用者想要 | Command | Read these fields | Tell the user |
|---|---|---|---|---|
| 1 | Check the system / 檢查系統狀態 | `& $exe ai status` | `active_model_id`, `pending_*`, `database` | model, revision, anything pending |
| 2 | Predict one formula + patent risk + batch sheet / 預測一個配方 | `& $exe ai analyze $sp --mol --no-sync --batch-kg 0.5` | `prediction`, `prediction.warnings`, `fto_top_patents`, `batch_summary`, `reliability` | predictions **as predictions**, every warning, the FTO wording from §4.2, `reliability.level` |
| 3 | Same, composition given in wt% / 配方是重量百分比 | `& $exe ai analyze "SiO2:70, Al2O3:10" --wt --no-sync` | as #2 | as #2 |
| 4 | Raise Young's modulus by 2 GPa without HIGH risk for company `C` / 提高楊氏模數 | `& $exe ai auto_tune $sp --mol --delta-e 2 --avoid C --no-sync` | `success_claim_allowed`, `oxide_changes_summary`, `avoid_brands_high_risk_after_tune` | claim success **only if** `success_claim_allowed` is `true`; otherwise say the target was not reached; remind: E is a weak model (§4.1) |
| 5 | Find formulas meeting limits / 找符合條件的配方 | `& $exe ai inverse_design --min-ts 650 --max-cte 40 --top 3 --no-sync` | `targets_met_count`, `no_candidate_meets_targets`, `meets_targets` per candidate | which candidates meet which target; never use a property with `cv_r2` < 0.5 as a constraint (§4.1) |
| 6 | See what one oxide does / 看某氧化物的影響 | `& $exe ai sweep $sp --mol --oxide Al2O3 --span 3` | `slope_per_1mol` | slope per +1 mol%, as a model trend (not a measurement) |
| 7 | Look something up in the database / 查資料庫 | `& $exe ai sql "SELECT COUNT(*) AS n FROM glasses"` | `rows`, `columns` | the rows; SQL is read-only; tables in §5.1 |
| 8 | List models / patents / presets | `& $exe ai list_models` · `ai list_patents` · `ai presets` | `cv_r2`, `cv_valid` for models | which model is active and how well validated |
| 9 | Store a **measured** glass / 記錄實測玻璃 | JSON form below (needs `ai json`) | `status`, `pending_approval` | what was stored; if approval is pending, ask the user to approve in the window |
| 10 | Add a patent text / 加入專利 | put the text file in the inbox folder, then `& $exe ai ingest_patent --file <name.txt> --dry-run` first; if it looks right, run it again without `--dry-run` (§7). Bounds/dates need the JSON form | `target`, `warnings` | every warning; claim ranges are **not** inferred |
| 11 | Train a new model / 訓練新模型 | `& $exe ai train_model` (background job) then `ai get_job --job <job_id>` and `ai list_models` | `cv_valid`, `cv_r2` | only select it with `select_model` if `cv_valid` is true and the user agrees |
| 12 | Undo my last stored change / 復原 | `& $exe ai undo` | `status` | what was reverted |
| 13 | See which databases are loaded / 看有哪些資料庫 | `& $exe ai list_sources` | `sources[*].status`, `.active`, `scan_scope` | which are `verified` and which only `format_checked`; which claim sets a scan covers |
| 14 | Make my own database / 製作自己的資料庫 | `& $exe ai source_template glass` (or `patent`) → fill the file in the inbox folder → `& $exe ai load_source my-db --file <file>` | `source.report`, `warnings` | the warnings; a loaded source is inactive and format-checked only |
| 15 | Load another database file / 載入其他資料庫 | `& $exe ai load_source sg-full --file sciglass_full.parquet --name "SciGlass full"` (`--basis mol%` or `wt%` when the file has no basis column; `--kind patent` for a .json patent file) | `source.rows`, `source.basis_note`, `warnings` | rows, how the basis was decided (never guess it), removed outliers |
| 16 | Switch a database on or off / 啟用或停用 | `& $exe ai set_source_active my-db --active true` | `source.active`, `scan_scope`, `notes` | what is active now; an agent needs approval (a person can approve in the window, or set `GEW_AGENT_POLICY=trusted` for your own CLI) |
| 17 | Use a neural network trained elsewhere / 匯入外部訓練的神經網路 | `& $exe ai source_template network` → fill it in → `& $exe ai import_network --file net.json --model my-net --dry-run` (then without `--dry-run`) → `& $exe ai select_model my-net` | `problems`, `warnings`, `import_report.reference_check` | it was **not validated by GEW** (`cv_valid:false`, reliability "unreliable"); properties the file lacks keep the built-in prediction; check it on the user's own measured glasses |
| 18 | Train on chosen databases / 用選定資料庫訓練 | `& $exe ai train_model --sources builtin-glasses,my-db` (then `ai get_job --job <id>`) | `data_sources_used`, `unverified_sources`, `warnings` | which sources were used; the R² of a model trained on loaded sources is not comparable with the built-in model's patent-grouped R² |

Example for #9. **In Windows PowerShell 5.1 two rules (both verified):** write a backslash before every double quote, and put **no spaces anywhere inside the payload** (a space makes PowerShell split the argument and the CLI fails with exit 1). So write the composition as `SiO2:67,Al2O3:16` and use `_` in notes. A plain `'{"a":1}'` fails with "key must be a string".
```powershell
& $exe ai json '{\"action\":\"upsert_glass\",\"dry_run\":true,\"id\":\"LAB-0001\",\"spec\":\"SiO2:67,Al2O3:16,B2O3:5,MgO:6,CaO:4,BaO:2\",\"basis\":\"mol%\",\"density\":2.45,\"notes\":\"melt_2026-11-20_measured\"}'
```
This is a **dry run** (it writes nothing): check `would_succeed:true` and an empty `problems`, then run it again without `\"dry_run\":true` to store. Put only values that were really measured; leave out a property you did not measure; never type a predicted value in. Where spaces are unavoidable (long notes, patent text), use bash, or the HTTP route in §2 where a real JSON body is sent.

### Which form to use
* **Short CLI** (`ai <action> "<composition>" --mol ...`): status, analyze, auto_tune, inverse_design, sweep, sql, list_*, undo, redo, train_model, get_job, ingest_patent (`--file`, `--patent-id`, `--brand`). Flags: `--mol --wt --no-sync --dry-run --batch-kg --b2o3-retention --oxide --span --min-e --min-ts --max-cte --max-tl --top --delta-e --target-e --avoid --id --name --job --model --save --expected-rev`.
* **`ai json '<payload>'`**: everything else (`upsert_glass` with property values, `ingest_patent` with bounds, `delete_*`, `select_model`). In PowerShell 5.1 escape each `"` as `\"` and keep the payload free of spaces. In bash/zsh use plain quotes.
* **Never add `--no-sync` / `sync_gui` to a write command** (`upsert_glass`, `ingest_patent`, ...): it is rejected as `unknown_field`.
* Composition format: `"Oxide:amount, Oxide:amount"`, oxide names exactly as in the examples (`SiO2`, `Al2O3`, `B2O3`, `MgO`, `CaO`, `SrO`, `BaO`, `Li2O`, `Na2O`, `K2O`, `ZrO2`, `TiO2`, `P2O5`, ...). Totals far from 100 appear in `input_notices`; pass them on.

### If something goes wrong
| You see | Meaning | Do |
|---|---|---|
| `"status":"pending_approval"` | a human must approve in the window | do **not** retry; tell the user; later `ai list_proposals` |
| `"code":"unknown_field"` with `valid_fields` / `did_you_mean` | a field name or flag is wrong for this action | fix using `valid_fields`, retry **once** |
| `payload is not valid JSON` / `key must be a string` / `EOF while parsing a string` / exit `1` | PowerShell 5.1 ate the quotes or split the argument at a space | use `\"`, remove spaces from the payload, or use the short CLI form |
| `"code":"bridge_unreachable"` | a window is expected but not reachable | run without a window (an embedded engine is used automatically), or start the bridge with `serve` |
| exit code `2` | the command ran and reported an error | read `error` and `problems`, tell the user |
| `os error 4551` | Windows blocked a newly built exe (Smart App Control) | tell the user; **do not** try to evade the block |
| `warnings` / `in_domain:false` | extrapolation or weak model | quote them; do not present the number as reliable |

### What you must not do (even if asked to "just make it look good")
* Do not write real company names (use `C`, `N`, `A`, `AS`, `H`, `S`, `WS`).
* Do not say "safe", "non-infringing" or "free to operate"; say "no literal overlap found in the stored claim sets; the patent team must confirm".
* Do not store predictions as measurements; do not edit `data/*.json`, `data/glasses.csv`, `data/patents.json`; do not delete data without the user.
* Loaded data sources (`load_source`) are **format-checked only**, never "verified". Do not switch one on (`set_source_active`) or train on it without telling the user; say which sources a result used. Rows without a declared mol%/wt% basis are never trained on; do not declare a basis you have not been given. The files in `data/supplement/` (SciGlass+ and the full SciGlass table) are such unverified sources: their basis is **unverified** (see `data/supplement/SCIGLASSPLUS_REPORT.md`, `SCIGLASSPLUS_BASIS_REPORT.md`, `sciglass_full/SCIGLASS_FULL_REPORT.md`). Put the file in the inbox folder first (data files: csv, tsv, parquet, json).
* Do not run bulk find-and-replace over `src/` (the folder is not under git; back it up first).

## 0. Non-negotiable rules

1. **Company names are code letters** in every report, chat message and exported file: `C` (Corning), `N` (Nippon Electric Glass), `A` (AGC), `AS` (AvanStrate), `H` (HKC), `S` (Schott), `WS` (white-space / in-house design). Never write the real names. (`anonymize_manufacturer` in `src/domain/composition.rs` does this for data loaded by the app.)
2. **Always state the unit** of a composition: `"basis":"mol%"` or `"wt%"` (or `spec_mol` / `spec_wt`). The program never guesses it.
3. **Predictions are not measurements.** Report them as predictions. Only say an improvement is real after a melt and a measurement. For `auto_tune`, claim success only when `success_claim_allowed` is `true`.
4. **FTO output is a risk indicator, not legal advice.** Never write "safe to use", "non-infringing" or "free to operate". Say "no literal overlap found in the 44 stored claim sets" and tell the user the patent team must confirm.
5. **Never edit or delete stored data to make a result look better.** Writes are audited; overwrites and deletes need human approval in the window.
6. **Never print or log the bearer token** (see §2).
7. Do not run `git`-style destructive operations on `data/*.json`; `data/trained_models.json` is generated by `training/train_glass_models.py`, and `data/glasses.csv` / `data/patents.json` / `data/excluded_records.csv` are generated by `training/build_canonical_data.py`. Do not edit them by hand.
8. **Never store a prediction as a property value.** `upsert_glass` property fields (`density`, `young_modulus`, `strain_point`, `cte`, `liquidus`) are for reported or measured values only; omit what was not measured. Implausible values (outside density 1–8, E 10–200, Ts 200–1000, CTE 0–200, liquidus 400–2000) are rejected.
9. **Glass names are neutral.** Built-in glasses are `<family>-<4-digit counter>` (`AF-0001`, `CG-0001`, …; generated into `data/glasses.csv` column `display_name`), reference formulas are `<family>-REF-<n>` (`AF-REF-1`). Never put a company, brand, product or production-line word in a glass name, note or source field. Old preset ids (`C-EXG`, `H-L2`, …) are renamed automatically at startup (`LEGACY_PRESET_RENAMES`).
10. **Where to add data:** see [`docs/ADDING_DATA.md`](docs/ADDING_DATA.md) (own glasses → `upsert_glass`/window; own patents → `inbox/` + `ingest_patent`; shipped data → `data/legacy/` + `training/build_canonical_data.py`).

## 1. What this project is

A Rust desktop app (GPUI window, embedded DuckDB) for glass-composition design:

| Capability | Where |
|---|---|
| Predict 10 properties from an oxide composition (GBDT + MLP + ridge ensemble, 29 features) | `src/domain/design.rs`, weights in `data/trained_models.json` |
| Scan patent claim sets (composition bounds, algebraic relations, property bounds) | `evaluate_fto_at` in `src/domain/design.rs`, claims in `data/patents.json` |
| One unified glass + patent-scope database (schema 4) | `src/db/unified.rs`, vocabulary in `src/domain/vocab.rs` |
| Inverse design / auto-tune under property and FTO constraints | `design.rs`, `src/services/ai_bridge.rs` |
| Batch (raw-material weighing) sheet with B₂O₃ retention | `src/services/batch.rs` |
| One command engine shared by GUI, HTTP, MCP and CLI (audit log, undo/redo, approval, jobs) | `src/services/engine.rs`, `command.rs` |
| Offline model training and honest validation | `training/train_glass_models.py` |

Layout: `src/domain` (maths, models, FTO) · `src/services` (engine, server, MCP, CLI, batch, reliability) · `src/db/mod.rs` (DuckDB) · `src/main.rs` (GUI) · `data/` (embedded datasets and models) · `training/` (Python, numpy + pandas only) · `docs/DATA_SOURCES.md`.

## 2. Connect to a running or headless GEW

Pick the first that works.

**A. MCP (preferred).** `.mcp.json` already registers server `gew-glass-workbench` (`cargo run --release --quiet -- mcp`). Tools are named `gew_<action>`. Streamable HTTP is also at `http://127.0.0.1:<port>/mcp`.

**B. CLI (works with or without the window).** If no window is running, the CLI uses an embedded engine on the same database.
```powershell
cargo run --release --quiet -- ai status
# JSON form: in Windows PowerShell 5.1 every double quote inside the payload must be written \" (verified):
cargo run --release --quiet -- ai json '{\"action\":\"status\"}'   # also: no spaces inside the payload
cargo run --release --quiet -- ai analyze "SiO2:67, Al2O3:16, B2O3:5, MgO:6, CaO:4, BaO:2" --mol
```
(After `cargo build --release` the same commands work as `target\release\glass_engineering_workbench.exe ai ...`.) Other modes: `serve` (headless HTTP+MCP bridge), `mcp` (stdio MCP), `ai init-agents` (regenerate agent files; only overwrites files that carry the GEW marker).

**C. HTTP.** Default port `17890` (if busy it moves up to +9; the real port is written in `ai_bridge.json`). The token is regenerated at every start.
```powershell
$db  = Join-Path $env:LOCALAPPDATA "GlassEngineeringWorkbench"      # or the folder of $env:GLASS_WORKBENCH_DB
$b   = Get-Content (Join-Path $db "ai_bridge.json") | ConvertFrom-Json   # fields include port and token
$h   = @{ Authorization = "Bearer $($b.token)" }
$body = '{"action":"status"}'   # Invoke-RestMethod sends this string as is, so plain quotes are fine here
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:$($b.port)/api/command" -Headers $h -ContentType "application/json" -Body $body
```
Requirements enforced by the server: `Authorization: Bearer <token>`, `Content-Type: application/json`, `Host` must be loopback, requests carrying an `Origin` header are rejected, unknown JSON fields are errors (the error lists `valid_fields` and a `did_you_mean`; fix and retry once).

Database location: `%LOCALAPPDATA%\GlassEngineeringWorkbench\workbench.duckdb` unless `GLASS_WORKBENCH_DB` is set.

## 3. Commands (all through one endpoint)

`tier`: read = no state change · propose = only pushes a formula into the window · write = changes stored data (audited, undoable) · destructive = deletes (needs human approval).

| action | tier | required fields | purpose |
|---|---|---|---|
| `status` | read | — | revision, active formula/model, pending approvals, policy |
| `schema` | read | — | JSON Schema of every command |
| `presets` | read | — | built-in benchmark compositions |
| `list_patents` | read | — | stored claim sets (built-in and ingested) |
| `list_models` | read | — | built-in and trained models with validation metrics |
| `sql` | read | `sql` | read-only SQL (`top_k` ≤ 1000); see §5.1 for tables and views |
| `analyze` | propose (write if `save_to_db`) | `spec`, `basis` | predict, FTO scan, batch sheet |
| `inverse_design` | propose | — | find formulas meeting targets (`min_modulus`, `min_strain_point`, `max_cte`, `max_liquidus`, `require_fto_clear`, `top_k`) |
| `auto_tune` | propose / write | — (`spec`+`basis` or the formula in the window) | raise E while keeping `avoid_brands` at zero HIGH-risk hits |
| `sweep` | read | — | one-oxide sensitivity, slope per +1 mol% |
| `ingest_patent` | write | `raw_text` or `file_path` (inside the inbox folder) | parse claims + examples; nothing is inferred (see §4.2); re-ingesting an existing id (ingested or built-in) needs approval and creates a new version |
| `upsert_glass` | write | `id`, `spec`, `basis` | add/update a glass, stored exactly as sent (`integer_only:true` to round); overwrite needs approval; built-in patent examples are read-only |
| `delete_glass`, `delete_patent` | destructive | `id` / `patent_id` | delete (human approves) |
| `train_model` | write | — | background job; returns `job_id` |
| `select_model` | write | `model_id` | switch active model (`builtin` or a trained id) |
| `undo`, `redo` | write | — | revert/re-apply stored-data changes |
| `history`, `get_job`, `list_jobs`, `cancel_job`, `list_proposals` | read/write | — / `job_id` | audit and job control |
| `list_sources` | read | — | glass (composition) and patent data sources: loaded, active, `verified` or `format_checked`, and what the FTO scan covers |
| `load_source` | write | `source_id`, `file_path` | read a .csv/.tsv/.parquet glass file or a .json patent file (inside the inbox folder) as a new **inactive** source; checks the format only; not undoable |
| `set_source_active` | write | `source_id`, `active` | glass sources: what `train_model` uses by default; patent sources and `builtin-patents`: which claim sets the scan covers; agents need approval |
| `remove_source` | destructive | `source_id` | delete a loaded source's stored copy (the file is untouched); shipped sources cannot be removed |
| `source_template` | write | `kind` | write an empty template (`glass` .csv, `patent` .json or `network` .json) for a database or network of your own into the inbox folder and explain its columns |
| `import_network` | write | `file_path` | import a neural network trained elsewhere (`gew_network_v1` JSON: per property one tanh hidden layer over the 29 features) as a new model; **not activated, not validated by GEW**; undoable; use `select_model` afterwards |

Common control fields on every call: `agent` (your name), `dry_run` (preview tier/approval without effect), `expected_rev` (reject if the human changed something meanwhile), `idempotency_key`, `background`, `model_id`.

Example: screen a formula, then read the fields that matter.
```json
{"action":"analyze","spec":"SiO2:67, Al2O3:16, B2O3:5, MgO:6, CaO:4, BaO:2","basis":"mol%","batch_kg":0.5,"b2o3_retention":0.95,"agent":"my-agent"}
```
Read: `snapshot.prediction` (values, `warnings`, per-property `breakdowns`), `fto_top_patents`, `batch_summary`, `reliability`.

Approval flow: an agent write that needs approval returns `status:"pending_approval"`. Do **not** retry; tell the user to approve in the window and poll `list_proposals`.

## 4. How to read results correctly

### 4.1 Predictions (`prediction`)
* Values are the raw ensemble output. There are **no hidden corrections or clamps**. Anything suspicious is in `prediction.warnings` (extrapolation beyond the training range, models disagreeing, anneal point below strain point, a model without cross-patent validation). Show these warnings to the user.
* Each entry of `breakdowns` has `cv_r2`, `cv_mae`, `cv_rmse`, `err_q90` (typical error band, same unit as the property), `cv_valid`, `train_min` / `train_max`.
* `cv_r2` is the **patent-grouped** cross-validation R²: how well the model predicts a glass from a patent it has not seen. `cv_valid:false` means no such validation was possible (single source patent); the value is only indicative.
* **A property whose `cv_r2` < 0.5 must not be used as a design constraint or quoted as a result.** Check `training/TRAINING_REPORT.md` for the current numbers. At the time of writing, only strain point, CTE and density are above that line; Young's modulus, specific modulus, liquidus temperature, liquidus viscosity and melting temperature are not, and anneal/softening points come from a single patent.
* `uncertainty` is the ± band of Young's modulus in GPa (90th-percentile grouped-CV error), the number the window prints after E.
* `tg` is a deprecated **alias of `strain_point_c`**. No model predicts the glass-transition temperature. Never present `tg` as a Tg. (In the database and in claim sets, `tg_C` is a real glass-transition value and is never mixed with `strain_point_C`.)
* `reliability.level` is `ok | caution | unreliable`. `unreliable` or `in_domain:false` means extrapolation: say so.

### 4.2 FTO scan
Per patent: `verdict` is one of
* `HighRiskLiteralMatch` — every composition/relation bound is satisfied and no reliable property bound is escaped;
* `CompositionInsidePropertyOutside` (WATCH) — composition inside, but a *reliable* property bound is escaped by more than the model error;
* `LowRiskSingleElementEscape` (BORDERLINE) — outside, but every miss is smaller than `NEAR_BOUNDARY_NORM` (0.5 units; 1 unit = 1 percentage point, or 5 % of a ratio bound). This threshold is an engineering default, not a legal standard;
* `ClearMultipleSafeHarbors` (CLEAR) — at least one bound is missed by more than that margin;
* `ExpiredPublicDomain` — the stored `expiry_date` is before today, or the status text says expired/ceased/lapsed. Check `notes`: when the date has passed but the status text still says "Active", the entry asks for confirmation by the patent team.
* `ScopeNotParsed` (SCOPE UNKNOWN) — the claim set has no composition bound or relation that could be evaluated (typically an ingested patent whose claim ranges were not parsed). It is **not** a clearance and **not** a hit: say the scope was not evaluated and the patent team must enter the claim ranges. Count: `scope_unknown_count`.

`ingest_patent` never invents anything: no claim ranges inferred from examples, no dates (empty until set), status `Unverified (AI ingested ...)`, unknown assignee `UNK`, example properties only as printed (no predicted fill), `tg` parsed as `tg_C` (never as strain point). Read the `warnings` array of its result and pass it on. An approved ingested version of a built-in patent replaces the built-in claim set in scans; the result's `notes` says so.

Also read `gap_to_claim_norm` (how far the composition must move to enter the claim), `unevaluated` (bounds that could not be checked: unparseable relations, properties without a reliable model such as Tg) and `notes`. Relation strings in `relational_constraints[].expr` are evaluated by a real parser (`+ - * /`, parentheses, oxide names, `RO`, `R2O`); a relation that cannot be parsed is reported, never skipped.

The data model is one claim set per patent (no per-claim split yet). Say that when summarising.

## 5. Data and models

| File | Content |
|---|---|
| `data/glasses.csv` | **the one glass source**: 2,202 patent examples (2,173 used by the built-in models + 29 added from the demo fixture with `in_model_training=false`), reported basis, mol% and wt% columns, canonical property keys, `brand_code` (code letters only), `patent_id`, `source_group`, flags `sum_flag` (42 rows out of 98–102), `duplicate_of` (241 exact duplicates), `quality_tier`, `fixture_id`. ~70 % one assignee |
| `data/patents.json` | **the one patent-scope source**: 44 claim sets, schema 3.0.0 (`oxide_bounds`, `relational_constraints`, `property_bounds`, `expiry_date`, `status`), code letters only |
| `data/excluded_records.csv` | 262 rows rejected by the original extraction (audit only) |
| `data/public_patent_glass_examples.csv` | 300-row demo subset; every row is linked from `glasses.fixture_id` |
| `data/legacy/` | pre-unification files, read only by `training/build_canonical_data.py`; the app never reads them |
| `data/trained_models.json` | **generated** ensembles (schema 3.1.0) + `feature_ranges` for extrapolation warnings |
| `src/data/sciglass_curated.parquet` | 58,499 SciGlass oxide records. Caveat: for many rows `strain_point_c` was filled as Tg − 38 °C and `tg` copied from the strain point; use measured values only |
| `training/TRAINING_REPORT.md`, `training/cv_metrics_report.csv` | generated validation report |

### 5.1 Unified database (schema 4)

| Table / view | Content |
|---|---|
| `glasses` | one row per glass: `glass_id`, `origin` (`patent_example`, `internal_reference`, `benchmark`, `lab`, `user_updated`, `ai_agent`, `patent_embodiment`), `patent_id`, `basis`, quality flags, `read_only` (built-in dataset) |
| `glass_components` | amounts as reported, in `glasses.basis` (no rescaling, no rounding) |
| `property_values` | `property` (canonical key, `src/domain/vocab.rs`), `value`, `unit`, `kind` = `reported` \| `measured` \| `predicted` \| `legacy_unverified`, `model_id`, `source` |
| `patents`, `claims`, `claim_oxide_bounds`, `claim_relations`, `claim_property_bounds`, `patent_events` | claim sets; `origin` = `builtin` \| `ingested`, `version`; one combined claim set per patent (`granularity='combined_claim_set'`) |
| `composition_properties` (view) | wide table, every oxide in mol%, best reported/measured value per property (measured first), `is_measured` |
| `patent_ranges` (view) | wide table of every bound (`<oxide>_min/_max` for all oxides, `R2O_total`, `RO_over_Al2O3`, `E/Ts/Tg/CTE/TL_min/_max`, relation and property summaries) |
| `v_glass_mol`, `v_glass_wt`, `v_glass_property_best` | long-format helper views |
| `experiments` | measurement records; each also writes a `measured` property value |
| `legacy_v3_*` | old tables kept after migration (not used) |

Only `reported` and `measured` values are data. `predicted` values are a record of what a model said; `legacy_unverified` are values from a pre-v4 database that could not be told apart from predictions (re-enter them with `upsert_glass` to confirm). Property keys: `youngs_modulus_GPa`, `strain_point_C`, `tg_C` (glass transition, not strain point), `cte_10e7_per_C`, `density_g_cm3`, `liquidus_temp_C`, ... The built-in rows are re-seeded automatically when the embedded `glasses.csv` / `patents.json` change (content hash in `metadata`). `status` → `database` shows counts and the migration report.

Rebuild the canonical files from `data/legacy/` (only needed when the legacy extracts change):
```powershell
uv run --no-project --with numpy --with pandas python training/build_canonical_data.py
```

Retrain (numpy + pandas only; ~2 minutes; reads `data/glasses.csv`, rows with `in_model_training=true`, CV groups = `source_group`):
```powershell
uv run --no-project --with numpy --with pandas python training/train_glass_models.py
```
It merges identical compositions, excludes rows reconstructed by difference (`--include-restored` keeps them), validates with **patent-grouped** folds and also prints the (inflated) random-fold R² so leakage is visible, exports train ranges, and fails loudly instead of inventing numbers. After retraining, rebuild (`cargo build --release`): the models are compiled into the binary. The program refuses to start if `trained_models.json` lacks any of the 10 required properties.

In-app `train_model` trains on reported and measured values only (`property_values.kind` in `reported`/`measured`, measured preferred; built-in patent examples included, rows with `sum_flag` out of range or restored by difference excluded; never predictions, `legacy_unverified` values or synthetic data). A property needs ≥ 30 rows, otherwise it is skipped and the built-in model is used. Validation is out-of-fold grouped by `patent_id` (else `source`), and `cv_valid=false` is stored when fewer than 3 groups exist.

## 6. Build, test, run

```powershell
cargo test --release --lib            # domain + services + db tests (no GPU needed)
cargo build --release                 # whole app incl. GUI (needs the GPUI dependencies)
cargo run --release                   # window + bridge on :17890
cargo run --release --quiet -- serve  # headless bridge
```
Always run the tests after touching `src/domain` or `src/services`. `src/main.rs` (GUI) only compiles in an environment that has `gpui_kit`.

## 7. Typical workflows

* **Screen a formula:** `analyze` → show `prediction` + `warnings`, FTO top hits with `gap_to_claim_norm`, `reliability`, batch sheet.
* **Raise modulus without patent hits:** `auto_tune` (`delta_modulus`, `avoid_brands:["C","N"]`) → only trust it when `success_claim_allowed` is true; note E is a weak model (see §4.1).
* **Understand a trade-off:** `sweep` one oxide, read `slope_per_1mol`.
* **Add a patent:** put the text in the inbox folder (or pass `raw_text`) → `ingest_patent` with `dry_run:true` first (its `target` shows whether the id already exists / replaces a built-in claim set) → then for real → relay `warnings`; pass `expiry_date`, `brand_code`, `oxide_bounds` explicitly when the text does not contain parseable ones.
* **Record a measurement:** `upsert_glass` with only the measured property fields (or the GUI experiment form); never copy predicted values into those fields.
* **Improve the model:** add measured values → `train_model` (job) → `list_models` (check `cv_valid` and `cv_r2`) → `select_model`; `undo` returns to the previous model.

## 8. Known limitations (say them when relevant)

* Training data is 58 patents, mostly one assignee; extrapolation is common. Heed `warnings`.
* No measured data from the company's own melts is in the database yet (`experiments` table is empty). Predictions are patent-derived.
* Claim sets are per patent, not per claim, and doctrine of equivalents is not modelled. The schema has a `claims` table ready for a per-claim split; the data does not have it yet.
* 26 of the 44 claim sets have example glasses in the database; examples from 31 other patents have no claim set.
* Claim sets ingested by a pre-v4 version may contain ranges that were inferred from examples (min − 1.5 … max + 1.5); they cannot be told apart and must be reviewed by the patent team.
* `data/glasses.csv` contains one internal reference row (`origin='internal_reference'`, brand `H`, now named `RF-0001`, label `REF-01`); whether it belongs in the shipped data is an open policy decision (`docs/DATA_SOURCES.md` says it was excluded; the file still has it), as is the `AF-REF-4` preset (formerly `H-L2`) that mirrors it.
* CLI exit codes: `0` ok, `2` the command ran and returned `status:"error"`, `1` the CLI itself failed. `analyze` etc. accept `--no-sync` / `"sync_gui":false` to avoid pushing the result into the open window.
* `in_domain` is false when any oxide or ratio is outside the training range (`prediction.out_of_range_features`), for every model, not only the built-in one.
* `NEAR_BOUNDARY_NORM`, the `MIN_USABLE_CV_R2` = 0.5 gate and the 30-row minimum are engineering defaults; the patent and R&D teams should set them.
* Cancelling a job does not interrupt the computation; its result is discarded afterwards.
