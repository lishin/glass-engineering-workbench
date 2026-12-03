//! Data-source page: which glass (composition) and patent databases are loaded and active, load a
//! file, make an empty template for a database of your own.
//!
//! Every change goes through the command engine (`load_source`, `set_source_active`,
//! `remove_source`, `source_template`), so it is audited and the AI bridge sees the same state.

use super::theme::*;
use super::{Page, Workbench};
use glass_engineering_workbench::db::SourceInfo;
use gpui_kit::component::input::Input;
use gpui_kit::*;
use serde_json::{Value, json};
use std::path::Path;

fn status_label(s: &SourceInfo) -> &'static str {
    match s.status.as_str() {
        "verified" => "已驗證",
        "user_ingested" => "自行入庫",
        _ => "僅格式檢查",
    }
}

/// Shipped sources are stored with English names (the CLI and AI agents read those); the window
/// shows them in the UI language through the phrase table.
fn display_name(s: &SourceInfo) -> String {
    match s.source_id.as_str() {
        "builtin-glasses" => "內建專利範例＋您自己的玻璃".to_string(),
        "builtin-patents" => "內建專利請求項".to_string(),
        "sciglass-curated" => "SciGlass 精選氧化物玻璃（內嵌子集）".to_string(),
        "ingested-patents" => "您入庫的專利（ingest_patent）".to_string(),
        _ => s.name.clone(),
    }
}

fn kind_label(kind: &str) -> &'static str {
    match kind {
        "patent" => "專利庫",
        "network" => "網路權重",
        _ => "成分庫",
    }
}

/// Report lines of one source (what the format check found).
fn report_lines(s: &SourceInfo) -> Vec<String> {
    let mut out = vec![format!(
        "格式：{} ｜ 基準：{} ｜ 檔案：{}",
        s.format,
        if s.basis.is_empty() { "—" } else { &s.basis },
        if s.file.is_empty() { "內建" } else { &s.file }
    )];
    if !s.basis_note.is_empty() {
        out.push(format!("基準說明：{}", s.basis_note));
    }
    if !s.note.is_empty() {
        out.push(format!("備註：{}", s.note));
    }
    let r = &s.report;
    if let Some(b) = r.get("basis_rows") {
        out.push(format!(
            "基準筆數：mol% {} ｜ wt% {} ｜ 未聲明 {}（未聲明者不會用於訓練）",
            b["mol%"], b["wt%"], b["unverified"]
        ));
    }
    if let Some(p) = r.get("properties").and_then(Value::as_object) {
        let parts: Vec<String> = p
            .iter()
            .filter(|(_, v)| v["present"].as_i64().unwrap_or(0) > 0)
            .map(|(k, v)| format!("{k}={}（剔除異常值 {}）", v["present"], v["implausible_removed"]))
            .collect();
        if !parts.is_empty() {
            out.push(format!("物性筆數：{}", parts.join("、")));
        }
    }
    if r.get("records_stored").is_some() {
        out.push(format!(
            "專利：存入 {} ｜ 拒收 {} ｜ 無範圍(SCOPE UNKNOWN) {}",
            r["records_stored"], r["records_rejected"], r["scope_unknown"]
        ));
        if let Some(rej) = r.get("rejected").and_then(Value::as_array) {
            for x in rej.iter().take(5).filter_map(Value::as_str) {
                out.push(format!("  拒收：{x}"));
            }
        }
    }
    if let Some(w) = r.get("warnings").and_then(Value::as_array) {
        for x in w.iter().filter_map(Value::as_str) {
            out.push(format!("⚠ {x}"));
        }
    }
    out
}

impl Workbench {
    pub fn refresh_sources(&mut self) {
        self.sources = self.db.list_sources(None).unwrap_or_default();
    }

    /// The scan list (built-in switch + ingested + active patent sources). Call whenever the
    /// catalog or the ingested claim sets change.
    pub fn refresh_scan_patents(&mut self) {
        self.db.apply_scan_scope();
        self.scan_patents = self.db.scan_patents().unwrap_or_default();
    }

    fn after_source_change(&mut self, cx: &mut Context<Self>) {
        self.refresh_sources();
        self.refresh_scan_patents();
        self.recompute_active(cx);
    }

    fn engine_message(out: &Value, ok_text: String, fail_prefix: &str) -> String {
        if out.get("status").and_then(Value::as_str) == Some("ok") {
            ok_text
        } else if out.get("status").and_then(Value::as_str) == Some("pending_approval") {
            "此操作需要核准：請在上方按「核准」".to_string()
        } else {
            format!("{fail_prefix}: {}", out.get("error").and_then(Value::as_str).unwrap_or("unknown"))
        }
    }

    pub fn toggle_source(&mut self, id: &str, active: bool, cx: &mut Context<Self>) {
        let out = self.engine.handle(
            json!({"action": "set_source_active", "source_id": id, "active": active}),
            None,
            true,
        );
        let notes = out
            .get("notes")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).collect::<Vec<_>>().join("；"))
            .unwrap_or_default();
        self.message = Self::engine_message(
            &out,
            format!("資料來源 {id} 已{}。{notes}", if active { "啟用" } else { "停用" }),
            "切換資料來源失敗",
        );
        self.after_source_change(cx);
        cx.notify();
    }

    pub fn remove_source_via_engine(&mut self, id: &str, cx: &mut Context<Self>) {
        let out = self.engine.handle(json!({"action": "remove_source", "source_id": id}), None, true);
        self.message = Self::engine_message(&out, format!("已移除資料來源 {id}（原始檔案未動，可重新載入）"), "移除失敗");
        if self.src_selected.as_deref() == Some(id) {
            self.src_selected = None;
        }
        self.after_source_change(cx);
        cx.notify();
    }

    /// The engine only reads inside the inbox folder. A full path typed here is copied there first
    /// (a person picked that file on purpose). Returns the path to give the engine and a note.
    fn stage_in_inbox(&self, file: &str) -> Result<(String, String), String> {
        let src_path = Path::new(file);
        if !src_path.is_absolute() {
            return Ok((file.to_string(), String::new()));
        }
        let Some(inbox) = self.db.path.parent().map(|p| p.join("inbox")) else {
            return Ok((file.to_string(), String::new()));
        };
        let inside = std::fs::canonicalize(src_path)
            .ok()
            .zip(std::fs::canonicalize(&inbox).ok())
            .is_some_and(|(p, i)| p.starts_with(i));
        if inside {
            return Ok((file.to_string(), String::new()));
        }
        let _ = std::fs::create_dir_all(&inbox);
        let fname = src_path.file_name().map(|f| f.to_string_lossy().to_string()).unwrap_or_default();
        let mut dest = inbox.join(&fname);
        let mut n = 2;
        while dest.exists() {
            dest = inbox.join(format!("{n}_{fname}"));
            n += 1;
        }
        std::fs::copy(src_path, &dest).map_err(|e| format!("無法複製檔案到 inbox: {e}"))?;
        Ok((dest.to_string_lossy().to_string(), "（已複製到 inbox 資料夾）".to_string()))
    }

    /// Import a neural network trained elsewhere (gew_network_v1). Not activated: the model list
    /// then offers it like any other model.
    pub fn import_network_from_ui(&mut self, cx: &mut Context<Self>) {
        let id = Self::value(&self.net_id_input, cx).trim().to_string();
        let file = Self::value(&self.net_file_input, cx).trim().to_string();
        if id.is_empty() || file.is_empty() {
            self.message = "請填入「模型代號」與「網路權重檔」（inbox 內的檔名，或完整路徑）".into();
            cx.notify();
            return;
        }
        let (file_for_engine, copied) = match self.stage_in_inbox(&file) {
            Ok(v) => v,
            Err(m) => {
                self.message = m;
                cx.notify();
                return;
            }
        };
        let out = self.engine.handle(
            json!({"action": "import_network", "file_path": file_for_engine, "model_id": id}),
            None,
            true,
        );
        let ok = out.get("status").and_then(Value::as_str) == Some("ok");
        self.message = Self::engine_message(
            &out,
            format!("已匯入網路 [{id}]{copied}。尚未啟用、未經 GEW 驗證：請在模型清單按「切換載入」使用，並用自己的實測玻璃檢查。"),
            "匯入網路失敗",
        );
        if ok {
            self.trained_models = self.db.trained_models().unwrap_or_default();
        }
        cx.notify();
    }

    pub fn make_template_from_ui(&mut self, kind: &str, cx: &mut Context<Self>) {
        let out = self.engine.handle(json!({"action": "source_template", "kind": kind}), None, true);
        let path = out.get("template_path").and_then(Value::as_str).unwrap_or("").to_string();
        self.message = Self::engine_message(
            &out,
            format!("已產生{}範本：{path}（填好後放在 inbox 資料夾，再按「載入」）", kind_label(kind)),
            "產生範本失敗",
        );
        cx.notify();
    }

    pub fn load_source_from_ui(&mut self, cx: &mut Context<Self>) {
        let id = Self::value(&self.src_id_input, cx).trim().to_string();
        let file = Self::value(&self.src_file_input, cx).trim().to_string();
        let name = Self::value(&self.src_name_input, cx).trim().to_string();
        if id.is_empty() || file.is_empty() {
            self.message = "請填入「來源代號」與「檔案」（inbox 內的檔名，或完整路徑）".into();
            cx.notify();
            return;
        }
        let (file_for_engine, copied) = match self.stage_in_inbox(&file) {
            Ok(v) => v,
            Err(m) => {
                self.message = m;
                cx.notify();
                return;
            }
        };
        let mut payload = serde_json::Map::new();
        payload.insert("action".into(), json!("load_source"));
        payload.insert("source_id".into(), json!(id));
        payload.insert("file_path".into(), json!(file_for_engine));
        if !name.is_empty() {
            payload.insert("name".into(), json!(name));
        }
        if self.src_kind != "auto" {
            payload.insert("kind".into(), json!(self.src_kind));
        }
        if self.src_basis != "none" {
            payload.insert("basis".into(), json!(self.src_basis));
        }
        let out = self.engine.handle(Value::Object(payload), None, true);
        let ok = out.get("status").and_then(Value::as_str) == Some("ok");
        let rows = out.pointer("/source/rows").and_then(Value::as_i64).unwrap_or(0);
        let warn = out
            .get("warnings")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).collect::<Vec<_>>().join("；"))
            .unwrap_or_default();
        self.message = Self::engine_message(
            &out,
            format!("已載入 {id}：{rows} 筆{copied}。僅做格式檢查，尚未啟用，請先看下方詳情。{warn}"),
            "載入失敗",
        );
        if ok {
            self.src_selected = Some(id);
        }
        self.after_source_change(cx);
        cx.notify();
    }

    pub fn render_sources_page(&self, cx: &mut Context<Self>) -> AnyElement {
        let active_glass: Vec<String> = self
            .sources
            .iter()
            .filter(|s| s.kind == "glass" && s.active)
            .map(|s| s.source_id.clone())
            .collect();
        let builtin_on = self.sources.iter().any(|s| s.source_id == "builtin-patents" && s.active);
        let extra: Vec<String> = self
            .sources
            .iter()
            .filter(|s| s.kind == "patent" && s.active && s.origin == "loaded")
            .map(|s| s.source_id.clone())
            .collect();

        let intro = card_div()
            .child(sub_heading_div("資料來源管理（成分資料庫・專利資料庫）"))
            .child(small_label_div(
                "預設只啟用已驗證的內建資料。自行載入的檔案只做格式檢查（欄位對應、數值範圍），內容是否正確需由您確認；沒有聲明基準（mol% / wt%）的成分資料不會用於訓練。",
            ))
            .child(small_label_div(format!(
                "訓練預設來源：{} ｜ 專利掃描：內建 {}、其他來源 {}、共掃描 {} 篇",
                if active_glass.is_empty() { "（無）".to_string() } else { active_glass.join(", ") },
                if builtin_on { "ON" } else { "OFF" },
                if extra.is_empty() { "（無）".to_string() } else { extra.join(", ") },
                self.scan_patents.len() + if builtin_on { glass_engineering_workbench::domain::design::fto_bundle().patents.len() } else { 0 }
            )));

        let mut table = div()
            .flex()
            .flex_col()
            .rounded_md()
            .overflow_hidden()
            .border_1()
            .border_color(rgb(LINE))
            .bg(rgb(SURFACE))
            .child(
                div()
                    .flex()
                    .bg(rgb(NAV_BG))
                    .px_3()
                    .py_1()
                    .border_b_1()
                    .border_color(rgb(LINE))
                    .text_xs()
                    .font_weight(FontWeight::SEMIBOLD)
                    .child(div().w(px(150.)).child(localize_ui_str("來源代號")))
                    .child(div().w(px(70.)).child(localize_ui_str("種類")))
                    .child(div().w(px(230.)).child(localize_ui_str("名稱")))
                    .child(div().w(px(150.)).child(localize_ui_str("狀態")))
                    .child(div().w(px(90.)).child(localize_ui_str("筆數")))
                    .child(div().w(px(70.)).child(localize_ui_str("啟用中")))
                    .child(div().flex_1().child(localize_ui_str("操作"))),
            );

        for s in &self.sources {
            let (bg, fg) = match s.status.as_str() {
                "verified" => (GREEN_BG, GREEN_INK),
                "user_ingested" => (BLUE_BG, BLUE_INK),
                _ => (AMBER_BG, AMBER_INK),
            };
            let sel = self.src_selected.as_deref() == Some(s.source_id.as_str());
            let id_toggle = s.source_id.clone();
            let id_detail = s.source_id.clone();
            let id_remove = s.source_id.clone();
            let next_active = !s.active;
            let removable = s.origin == "loaded";
            let toggleable = s.source_id != "ingested-patents";
            let mut actions = div().flex_1().flex().gap_1().items_center();
            if toggleable {
                actions = actions.child(self.action_id(
                    format!("src-toggle-{}", s.source_id),
                    if s.active { "停用" } else { "啟用" },
                    false,
                    cx.listener(move |this, _, _, cx| this.toggle_source(&id_toggle, next_active, cx)),
                ));
            }
            actions = actions.child(self.action_id(
                format!("src-detail-{}", s.source_id),
                "詳情",
                sel,
                cx.listener(move |this, _, _, cx| {
                    this.src_selected = Some(id_detail.clone());
                    cx.notify();
                }),
            ));
            if removable {
                actions = actions.child(self.action_id(
                    format!("src-remove-{}", s.source_id),
                    "移除",
                    false,
                    cx.listener(move |this, _, _, cx| this.remove_source_via_engine(&id_remove, cx)),
                ));
            }
            table = table.child(
                div()
                    .flex()
                    .items_center()
                    .px_3()
                    .py_2()
                    .bg(rgb(if sel { TEAL_SOFT } else if s.active { SURFACE } else { SURFACE_ALT }))
                    .border_b_1()
                    .border_color(rgb(LINE))
                    .text_xs()
                    .child(
                        div()
                            .w(px(150.))
                            .font_family("Consolas")
                            .font_weight(FontWeight::BOLD)
                            .child(s.source_id.clone()),
                    )
                    .child(div().w(px(70.)).child(localize_ui_str(kind_label(&s.kind))))
                    .child(div().w(px(230.)).child(localize_ui_str(&display_name(s))))
                    .child(div().w(px(150.)).flex().child(badge_div(status_label(s), bg, fg)))
                    .child(div().w(px(90.)).font_family("Consolas").child(format!("{}", s.rows)))
                    .child(
                        div()
                            .w(px(70.))
                            .font_weight(FontWeight::BOLD)
                            .text_color(rgb(if s.active { TEAL } else { MUTED }))
                            .child(if s.active { "● ON" } else { "○ OFF" }),
                    )
                    .child(actions),
            );
        }

        let mut detail = card_div().child(sub_heading_div("來源詳情（格式檢查結果）"));
        match self.src_selected.as_ref().and_then(|id| self.sources.iter().find(|s| &s.source_id == id)) {
            Some(s) => {
                detail = detail.child(small_label_div(format!("{} ｜ {}", s.source_id, display_name(s))));
                for line in report_lines(s) {
                    detail = detail.child(small_label_div(line));
                }
            }
            None => {
                detail = detail.child(small_label_div("按列表中的「詳情」查看欄位對應、剔除的異常值與警告。"));
            }
        }

        let kind_bar = div()
            .flex()
            .gap_1()
            .items_center()
            .child(small_label_div("種類："))
            .child(self.action_id(
                "src-kind-auto",
                "自動判斷",
                self.src_kind == "auto",
                cx.listener(|this, _, _, cx| {
                    this.src_kind = "auto".into();
                    cx.notify();
                }),
            ))
            .child(self.action_id(
                "src-kind-glass",
                "成分庫",
                self.src_kind == "glass",
                cx.listener(|this, _, _, cx| {
                    this.src_kind = "glass".into();
                    cx.notify();
                }),
            ))
            .child(self.action_id(
                "src-kind-patent",
                "專利庫",
                self.src_kind == "patent",
                cx.listener(|this, _, _, cx| {
                    this.src_kind = "patent".into();
                    cx.notify();
                }),
            ));
        let basis_bar = div()
            .flex()
            .gap_1()
            .items_center()
            .child(small_label_div("檔內沒有基準欄時，成分單位："))
            .child(self.action_id(
                "src-basis-none",
                "不聲明（不用於訓練）",
                self.src_basis == "none",
                cx.listener(|this, _, _, cx| {
                    this.src_basis = "none".into();
                    cx.notify();
                }),
            ))
            .child(self.action_id(
                "src-basis-mol",
                "mol%",
                self.src_basis == "mol%",
                cx.listener(|this, _, _, cx| {
                    this.src_basis = "mol%".into();
                    cx.notify();
                }),
            ))
            .child(self.action_id(
                "src-basis-wt",
                "wt%",
                self.src_basis == "wt%",
                cx.listener(|this, _, _, cx| {
                    this.src_basis = "wt%".into();
                    cx.notify();
                }),
            ));

        let load_card = card_div()
            .child(sub_heading_div("載入資料庫檔案 / 製作自己的資料庫"))
            .child(small_label_div(
                "成分庫：.csv / .tsv / .parquet（GEW 標準格式或完整 SciGlass 表）；專利庫：.json。載入後預設為停用，確認詳情後再啟用。",
            ))
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap_2()
                    .items_center()
                    .child(Input::new(&self.src_id_input).w(px(150.)))
                    .child(Input::new(&self.src_name_input).w(px(200.)))
                    .child(Input::new(&self.src_file_input).w(px(330.)))
                    .child(self.primary_button(
                        "btn-load-source",
                        "📂 載入",
                        cx.listener(|this, _, _, cx| this.load_source_from_ui(cx)),
                    )),
            )
            .child(small_label_div("欄位依序：來源代號（小寫英數與 - _）｜顯示名稱（可空）｜檔名（inbox 內）或完整路徑"))
            .child(kind_bar)
            .child(basis_bar)
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap_2()
                    .items_center()
                    .child(small_label_div("製作自己的資料庫："))
                    .child(self.action_id(
                        "btn-template-glass",
                        "產生成分庫範本 (.csv)",
                        false,
                        cx.listener(|this, _, _, cx| this.make_template_from_ui("glass", cx)),
                    ))
                    .child(self.action_id(
                        "btn-template-patent",
                        "產生專利庫範本 (.json)",
                        false,
                        cx.listener(|this, _, _, cx| this.make_template_from_ui("patent", cx)),
                    ))
                    .child(self.action_id(
                        "btn-train-from-sources",
                        "🧠 用啟用的成分庫訓練…",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.training_source = "active_sources".into();
                            this.page = Page::PatentsAndModels;
                            this.message = "已選擇「目前啟用的資料來源」作為訓練資料，請在此頁按「訓練新模型」".into();
                            cx.notify();
                        }),
                    )),
            );

        div()
            .flex()
            .flex_col()
            .gap_3()
            .child(section_title_div("資料來源"))
            .child(intro)
            .child(card_div().child(sub_heading_div("已登錄的資料來源")).child(table))
            .child(detail)
            .child(load_card)
            .into_any_element()
    }
}
