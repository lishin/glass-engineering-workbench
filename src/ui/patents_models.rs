use super::theme::*;
use super::{Page, Workbench};
use glass_engineering_workbench::domain::design::{BUILTIN_MODEL_ID, fto_bundle, model_bundle};
use glass_engineering_workbench::services::ai_bridge::write_agent_config_files;
use gpui_kit::component::input::Input;
use gpui_kit::*;

impl Workbench {
    pub fn render_patents_and_models(&self, cx: &mut Context<Self>) -> AnyElement {
        let mut model_list = div()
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
                    .child(div().w(px(155.)).child(localize_ui_str("模型代號 (Model ID)")))
                    .child(div().w(px(220.)).child(localize_ui_str("模型名稱與來源")))
                    .child(div().w(px(220.)).child(localize_ui_str("樣本數與驗證精度 (CV R²)")))
                    .child(div().flex_1().child(localize_ui_str("操作"))),
            );

        let is_builtin = self.active_model_id == BUILTIN_MODEL_ID;
        model_list = model_list.child(
            div()
                .flex()
                .items_center()
                .px_3()
                .py_2()
                .bg(rgb(if is_builtin { TEAL_SOFT } else { SURFACE }))
                .border_b_1()
                .border_color(rgb(LINE))
                .text_xs()
                .child(
                    div()
                        .w(px(155.))
                        .font_family("Consolas")
                        .font_weight(FontWeight::BOLD)
                        .child(BUILTIN_MODEL_ID),
                )
                .child(div().w(px(220.)).child(localize_ui_str("內建預訓練集成 (GBDT + MLP + Ridge)")))
                .child(
                    div()
                        .w(px(220.))
                        .font_family("Consolas")
                        .child({
                            let b = model_bundle();
                            let r2 = |k: &str| b.models.get(k).map_or(0.0, |m| m.cv_r2_ensemble);
                            format!(
                                "n={} | R²(E)={:.2}, R²(Ts)={:.2}",
                                b.dataset_rows,
                                r2("youngs_modulus_GPa"),
                                r2("strain_point_C")
                            )
                        }),
                )
                .child(div().flex_1().child(self.action_id(
                    "select-builtin-model",
                    if is_builtin { "● 目前使用中" } else { "切換載入" },
                    is_builtin,
                    cx.listener(|this, _, _, cx| this.switch_active_model(BUILTIN_MODEL_ID, cx)),
                ))),
        );

        for cm in &self.trained_models {
            let mid = cm.model_id.clone();
            let mid_del = cm.model_id.clone();
            let is_cur = self.active_model_id == mid;
            model_list = model_list.child(
                div()
                    .flex()
                    .items_center()
                    .px_3()
                    .py_2()
                    .bg(rgb(if is_cur { TEAL_SOFT } else { SURFACE_ALT }))
                    .border_b_1()
                    .border_color(rgb(LINE))
                    .text_xs()
                    .child(
                        div()
                            .w(px(155.))
                            .font_family("Consolas")
                            .font_weight(FontWeight::BOLD)
                            .text_color(rgb(TEAL))
                            .child(cm.model_id.clone()),
                    )
                    .child(div().w(px(220.)).child(cm.name.clone()))
                    .child(div().w(px(220.)).font_family("Consolas").child(
                        if cm.training_source == "imported_network" {
                            // GEW did not train it and cannot validate it: no R² to show.
                            localize_ui_str("外部匯入網路 | 未經 GEW 驗證")
                        } else {
                            format!(
                                "n={} | R²(E)={:.3}, R²(Ts)={:.3}",
                                cm.sample_count, cm.cv_r2_e, cm.cv_r2_ts
                            )
                        },
                    ))
                    .child(
                        div()
                            .flex_1()
                            .flex()
                            .gap_2()
                            .child(self.action_id(
                                format!("sel-model-{mid}"),
                                if is_cur { "● 目前使用中" } else { "切換載入" },
                                is_cur,
                                cx.listener(move |this, _, _, cx| {
                                    this.switch_active_model(&mid, cx)
                                }),
                            ))
                            .child(self.action_id(
                                format!("del-model-{mid_del}"),
                                "刪除",
                                false,
                                cx.listener(move |this, _, _, cx| {
                                    let _ = this.db.delete_trained_model(&mid_del);
                                    this.engine.note_external_change("GUI 刪除模型");
                                    this.active_model_id = this.db.get_active_model_id();
                                    this.trained_models =
                                        this.db.trained_models().unwrap_or_default();
                                    this.recompute_active(cx);
                                    cx.notify();
                                }),
                            )),
                    ),
            );
        }

        let cur_src = self.training_source.as_str();
        let train_source_bar = div()
            .flex()
            .flex_wrap()
            .gap_1()
            .items_center()
            .child(small_label_div("訓練資料來源："))
            .child(self.action_id(
                "train-src-patent",
                "專利與實驗室配方庫",
                cur_src == "patents_and_lab",
                cx.listener(|this, _, window, cx| {
                    this.training_source = "patents_and_lab".into();
                    this.model_id_input
                        .update(cx, |s, cx| s.set_value("custom_patent_v1", window, cx));
                    this.model_name_input.update(cx, |s, cx| {
                        s.set_value("自訓專利與實驗室配方模型", window, cx)
                    });
                    cx.notify();
                }),
            ))
            .child(self.action_id(
                "train-src-sciglass-sub",
                "SciGlass 無鹼基板庫",
                cur_src == "sciglass_display",
                cx.listener(|this, _, window, cx| {
                    this.training_source = "sciglass_display".into();
                    this.model_id_input
                        .update(cx, |s, cx| s.set_value("sciglass_substrate_v1", window, cx));
                    this.model_name_input.update(cx, |s, cx| {
                        s.set_value("SciGlass 無鹼鋁硼矽基板模型", window, cx)
                    });
                    cx.notify();
                }),
            ))
            .child(self.action_id(
                "train-src-sciglass-all",
                "SciGlass 全庫 (58,499筆)",
                cur_src == "sciglass_all",
                cx.listener(|this, _, window, cx| {
                    this.training_source = "sciglass_all".into();
                    this.model_id_input
                        .update(cx, |s, cx| s.set_value("sciglass_full_v1", window, cx));
                    this.model_name_input.update(cx, |s, cx| {
                        s.set_value("SciGlass 全氧化物通用模型", window, cx)
                    });
                    cx.notify();
                }),
            ))
            .child(self.action_id(
                "train-src-combined",
                "SciGlass + 專利聯合訓練",
                cur_src == "combined",
                cx.listener(|this, _, window, cx| {
                    this.training_source = "combined".into();
                    this.model_id_input
                        .update(cx, |s, cx| s.set_value("sciglass_patent_v1", window, cx));
                    this.model_name_input.update(cx, |s, cx| {
                        s.set_value("SciGlass + 專利與實驗室聯合模型", window, cx)
                    });
                    cx.notify();
                }),
            ))
            .child(self.action_id(
                "train-src-active",
                "目前啟用的資料來源",
                cur_src == "active_sources",
                cx.listener(|this, _, window, cx| {
                    this.training_source = "active_sources".into();
                    this.model_id_input
                        .update(cx, |s, cx| s.set_value("custom_sources_v1", window, cx));
                    this.model_name_input.update(cx, |s, cx| {
                        s.set_value("自訓模型（啟用的資料來源）", window, cx)
                    });
                    cx.notify();
                }),
            ));

        let model_card = card_div()
            .child(sub_heading_div("預測模型管理與資料自訓中心"))
            .child(train_source_bar)
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap_2()
                    .items_center()
                    .child(Input::new(&self.model_id_input).w(px(170.)))
                    .child(Input::new(&self.model_name_input).w(px(280.)))
                    .child(self.primary_button(
                        "btn-train-new-model",
                        "🧠 訓練新模型並載入",
                        cx.listener(|this, _, _, cx| this.train_new_model_from_ui(cx)),
                    )),
            )
            .child(small_label_div(
                "匯入外部訓練好的神經網路（gew_network_v1 .json）：匯入後不會自動啟用，也沒有經過 GEW 驗證，請在模型清單按「切換載入」並用自己的實測玻璃檢查。",
            ))
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap_2()
                    .items_center()
                    .child(Input::new(&self.net_id_input).w(px(150.)))
                    .child(Input::new(&self.net_file_input).w(px(330.)))
                    .child(self.primary_button(
                        "btn-import-network",
                        "📥 匯入網路",
                        cx.listener(|this, _, _, cx| this.import_network_from_ui(cx)),
                    ))
                    .child(self.action_id(
                        "btn-template-network",
                        "產生網路權重範本 (.json)",
                        false,
                        cx.listener(|this, _, _, cx| this.make_template_from_ui("network", cx)),
                    )),
            )
            .child(model_list);

        let mut pat_table = div()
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
                    .child(div().w(px(130.)).child(localize_ui_str("專利號 (Patent ID)")))
                    .child(div().w(px(65.)).child(localize_ui_str("廠牌")))
                    .child(div().w(px(65.)).child(localize_ui_str("基準")))
                    .child(div().flex_1().child(localize_ui_str("解析之 Patent Claims 範圍")))
                    .child(div().w(px(80.)).child(localize_ui_str("管理"))),
            );

        for cp in &self.custom_patents {
            let pid_del = cp.patent_id.clone();
            let mut bounds_vec: Vec<String> = cp
                .oxide_bounds
                .iter()
                .map(|(k, [lo, hi])| format!("{k}:{lo:.0}-{hi:.0}"))
                .collect();
            bounds_vec.sort();
            for rc in &cp.relational_constraints {
                bounds_vec.push(format!("{}:{:.2}-{:.2}", rc.name, rc.min, rc.max));
            }
            pat_table = pat_table.child(
                div()
                    .flex()
                    .items_center()
                    .px_3()
                    .py_1()
                    .border_b_1()
                    .border_color(rgb(LINE))
                    .text_xs()
                    .child(
                        div()
                            .w(px(130.))
                            .font_family("Consolas")
                            .font_weight(FontWeight::BOLD)
                            .child(cp.patent_id.clone()),
                    )
                    .child(
                        div()
                            .w(px(65.))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgb(TEAL))
                            .child(localize_ui_str(&format!("{} 廠", cp.manufacturer_group))),
                    )
                    .child(div().w(px(65.)).child(cp.basis.clone()))
                    .child(
                        div()
                            .flex_1()
                            .font_family("Consolas")
                            .child(bounds_vec.join(", ")),
                    )
                    .child(div().w(px(80.)).child(self.action_id(
                        format!("del-pat-{pid_del}"),
                        "刪除",
                        false,
                        cx.listener(move |this, _, _, cx| {
                            this.delete_patent_via_engine(&pid_del, cx);
                        }),
                    ))),
            );
        }

        let patent_card = card_div()
            .child(sub_heading_div(format!(
                "專利文字 / 請求項擷取與入庫（內建 {} 篇 + 自訂 {} 篇）",
                fto_bundle().patents.len(),
                self.custom_patents.len()
            )))
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap_2()
                    .items_center()
                    .child(Input::new(&self.patent_id_input).w(px(135.)))
                    .child(Input::new(&self.patent_brand_input).w(px(65.)))
                    .child(Input::new(&self.patent_file_input).w(px(210.)))
                    .child(self.primary_button(
                        "btn-ingest-patent",
                        "📥 解析專利並入庫",
                        cx.listener(|this, _, _, cx| this.ingest_patent_from_ui(cx)),
                    ))
                    .child(self.action_id(
                        "btn-view-fixed-patent-table",
                        "檢視 patent_ranges",
                        false,
                        cx.listener(|this, _, window, cx| {
                            this.sql.update(cx, |s, cx| {
                                s.set_value(
                                    "SELECT patent_id, brand_code, basis, SiO2_min, SiO2_max, Al2O3_min, Al2O3_max, B2O3_min, B2O3_max, MgO_min, MgO_max, CaO_min, CaO_max, RO_over_Al2O3_min, RO_over_Al2O3_max, relational_summary FROM patent_ranges",
                                    window,
                                    cx,
                                )
                            });
                            this.page = Page::DataAndCompare;
                            this.run_sql(cx);
                        }),
                    ))
                    .child(self.action_id(
                        "btn-view-fixed-comp-table",
                        "檢視 composition_properties",
                        false,
                        cx.listener(|this, _, window, cx| {
                            this.sql.update(cx, |s, cx| {
                                s.set_value(
                                    "SELECT glass_id, name, source_type, glass_family, SiO2, Al2O3, B2O3, MgO, CaO, SrO, BaO, Li2O, Na2O, K2O, ZrO2, young_modulus, strain_point_c, cte, density, liquidus, is_measured FROM composition_properties",
                                    window,
                                    cx,
                                )
                            });
                            this.page = Page::DataAndCompare;
                            this.run_sql(cx);
                        }),
                    ))
                    .child(self.action_id(
                        "btn-gen-agent-docs",
                        "🔄 更新 AGENTS.md / .mcp.json",
                        false,
                        cx.listener(|this, _, _, cx| {
                            if let Ok(files) = write_agent_config_files() {
                                this.message = format!("已更新 AI 設定檔: {}", files.join(", "));
                                cx.notify();
                            }
                        }),
                    )),
            )
            .child(Input::new(&self.patent_text_input).w_full())
            .child(small_label_div(
                "支援貼上請求項範圍與實施例行，或由 AI 透過 MCP / HTTP 呼叫 ingest_patent 自動寫入。",
            ))
            .child(pat_table);

        div()
            .flex()
            .flex_col()
            .gap_3()
            .child(section_title_div("專利與模型管理中心"))
            .child(model_card)
            .child(patent_card)
            .into_any_element()
    }
}
