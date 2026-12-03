//! Agent-facing guide text. Generated from the live catalog so it cannot drift from behaviour.

use super::command::{Tier, baseline_tier, catalog};
use super::engine::{AgentPolicy, PROTOCOL_VERSION};

fn tier_label(t: Tier) -> &'static str {
    match t {
        Tier::Read => "read",
        Tier::Propose => "propose",
        Tier::Write => "write",
        Tier::Destructive => "destructive",
    }
}

/// Marker so `gew ai init-agents` never overwrites a file the user edited.
pub const GENERATED_MARKER: &str = "<!-- gew-generated v5 -->";

pub fn agent_guide_markdown(policy: AgentPolicy, port: u16) -> String {
    let mut actions = String::new();
    for t in catalog().values() {
        let req = if t.required.is_empty() {
            "—".to_string()
        } else {
            t.required.join(", ")
        };
        let first_line = t.description.lines().next().unwrap_or("");
        actions.push_str(&format!(
            "| `{}` | {} | {} | {} |\n",
            t.name,
            tier_label(baseline_tier(&t.name)),
            req,
            first_line.replace('|', "/")
        ));
    }
    format!(
        r#"{GENERATED_MARKER}
# GEW — Glass Engineering Workbench: agent guide (protocol {PROTOCOL_VERSION})

You operate the same engine the human uses. The window updates live when you push a formula.

## Connect
* **MCP (preferred)** — `gew mcp` (stdio) or Streamable HTTP `http://127.0.0.1:{port}/mcp`. Tools are named `gew_<action>`.
* **HTTP** — `POST http://127.0.0.1:{port}/api/command`, header `Authorization: Bearer <token>`, `Content-Type: application/json`.
  The token is in `ai_bridge.json` next to the database (regenerated on every launch; never share it).
* **CLI** — `gew ai json '{{"action":"status"}}'` (finds the running window automatically).

## Rules that matter
1. **Always state the unit.** `"basis":"mol%"|"wt%"` or use `spec_mol` / `spec_wt`. It is never guessed.
2. **Reading is free; writing is audited and undoable.** Each result carries `rev`. Pass `expected_rev` on any call to detect that the human changed something meanwhile (a mismatch returns `rev_conflict`).
3. **Preview first:** add `"dry_run":true` to any write to see its tier, whether approval is needed and the current value.
4. **Approval:** overwriting a glass and every delete become a *proposal* (`status:"pending_approval"`). A human approves in the window; poll `list_proposals`. Do not retry.
5. **Long jobs** (`train_model`) return `job_id`; poll `get_job`. `cancel_job` rolls the job's changes back.
6. **Mistakes:** `undo` / `redo` revert stored-data changes. `history` shows who did what.
7. **Trust the `reliability` block.** `in_domain:false` or `level:"unreliable"` means the model is extrapolating. For `auto_tune`, only claim success when `success_claim_allowed` is true, and say it is a prediction until a melt confirms it.
8. **Patent FTO output is a risk indicator, not legal advice.** Never present it as a legal opinion or write "safe to use". Read `gap_to_claim_norm`, `unevaluated` and `notes` of each hit; an entry whose `expiry_date` has passed but whose status text still says Active needs confirmation by the patent team.
9. Files for `ingest_patent` must be inside the inbox folder; otherwise pass `raw_text`.
10. Errors list `valid_fields` and a `did_you_mean`; fix and retry once.
11. **Company names are code letters** (`C`, `N`, `A`, `AS`, `H`, `S`, `WS`) in everything you write.
12. **Model quality is per property.** Each prediction carries `breakdowns[*].cv_r2` (patent-grouped cross-validation), `cv_valid`, `err_q90` (error band) and `train_min`/`train_max`. A property with `cv_valid:false` or `cv_r2 < 0.5` (listed in `reliability.weak_properties`) must not be used as a design constraint or quoted as a result. `prediction.warnings` lists extrapolation and inconsistencies: show them to the user. `tg` is only an alias of `strain_point_c`; no model predicts Tg. `uncertainty` is the ± band of Young's modulus in GPa.
13. **Never store a prediction as a property value.** The property fields of `upsert_glass` (`density`, `young_modulus`, `strain_point`, `cte`, `liquidus`) are for reported or measured values only; omit what was not measured. Predictions are kept separately (`property_values.kind='predicted'`) and are never training data. Compositions are stored exactly as sent unless you pass `integer_only:true`.
14. **Patent ingest invents nothing.** Unparsed claim ranges stay empty (FTO verdict `ScopeNotParsed` = SCOPE UNKNOWN, neither a hit nor a clearance), dates stay empty, an unknown assignee is `UNK`. Relay the `warnings` of `ingest_patent`; pass `expiry_date`, `brand_code`, `oxide_bounds` explicitly when you know them. Re-ingesting an existing patent id needs human approval.
15. **One database.** Glasses: `glasses`, `glass_components`, `property_values`; patent scope: `patents`, `claims`, `claim_oxide_bounds`, `claim_relations`, `claim_property_bounds`; wide views `composition_properties` and `patent_ranges`. Built-in patent examples are read-only. In the database `tg_C` is a real glass-transition value, never the strain point.

16. **Where to add data (full rules: `docs/ADDING_DATA.md`).** Your own glasses: `upsert_glass` (dry-run first: read `would_succeed` and `problems`) or the window. Your own patents: put the text in `<database folder>/inbox` and call `ingest_patent` (dry-run first), passing `oxide_bounds` (mol%), `relational_constraints`, `property_bounds`, `expiry_date`, `brand_code` explicitly when the text has no parseable ranges. Built-in data ships from `data/legacy/` through `training/build_canonical_data.py`; never hand-edit the generated `data/glasses.csv`, `data/patents.json` or `data/trained_models.json`.
17. **Names are neutral.** Glass names look like `AF-0001` (family code plus counter) and reference formulas like `AF-REF-1`; never put a company, brand, product or production-line name in a name, note or source field. Inputs are validated, not silently fixed: unknown basis, duplicate oxides, out-of-range `batch_kg` (0.05-100000) or `b2o3_retention` (0.5-1.0), and implausible property values are errors; an entered total away from 100 is reported in `input_notices`. `inverse_design` reports `targets_met_count` and `meets_targets` per candidate; with none met nothing is pushed to the window. Use `sync_gui:false` to analyse without changing the open window.
18. **Data sources (compositions and patents).** `list_sources` shows what is loaded. Only the shipped, validated sources are `verified` and active by default (`builtin-glasses`, `builtin-patents`). Everything a person loads with `load_source` is `format_checked`: the file was read and range-checked, its content is **not** verified, and it starts **inactive**. `set_source_active` switches a source on or off (glass sources decide what `train_model` uses; patent sources and `builtin-patents` decide which claim sets the FTO scan covers; an agent needs approval for it). Say which sources were used whenever you report a trained model or an FTO scan (`scan_scope`, `data_sources_used`, `unverified_sources`). Rows without a declared basis (mol%/wt%) are never trained on. `source_template` writes an empty template for a user-made database into the inbox folder. Source commands are audited but not undoable; `remove_source` needs approval and leaves the original file untouched. Files must be inside the inbox folder (csv, tsv, parquet, json). `import_network` adds a neural network trained elsewhere as a model (format `gew_network_v1`, see `source_template` kind=network): it is **not validated by GEW** (`cv_valid:false`, every prediction carries the 'no cross-patent validation' warning), is not activated until `select_model`, and properties the file lacks keep the built-in prediction. Say so when you report a result from such a model.

Current policy for agents: **{policy:?}** (`GEW_AGENT_POLICY` = readonly | propose | standard | trusted).

## Actions
| action | tier | required | what it does |
|---|---|---|---|
{actions}
Common control fields on every call: `agent`, `dry_run`, `expected_rev`, `idempotency_key`, `background`, `model_id` (predict with a specific model).

## Typical flows
* **Screen a formula:** `analyze` → read `prediction`, `fto_top_patents`, `batch_summary`, `reliability`.
* **Raise modulus without FTO risk:** `auto_tune` with `delta_modulus` and `avoid_brands` → check `success_claim_allowed`.
* **Understand a trade-off:** `sweep` on one oxide; slopes are per +1 mol%.
* **Add a patent:** put the text in the inbox (or pass `raw_text`) → `ingest_patent` (dry-run first).
* **Improve the model:** `train_model` (job) → `list_models` → `select_model`; `undo` returns to the previous model.
* **Use another database:** `source_template` (own data) or a file in the inbox → `load_source` (read the `warnings`) → `set_source_active` → `train_model` / `analyze`.
"#
    )
}

pub const MCP_INSTRUCTIONS: &str = "GEW glass workbench. Always give the unit (basis mol%/wt% or spec_mol/spec_wt). \
Read results' `reliability` block before trusting a prediction; for auto_tune only claim success when \
success_claim_allowed is true. Writes are audited and undoable (undo/redo); overwrites and deletes need human \
approval in the GEW window (poll list_proposals, do not retry). Use dry_run:true to preview. \
Read resource gew://guide for the full guide.";
