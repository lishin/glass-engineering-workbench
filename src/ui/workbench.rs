use super::theme::*;
use super::{FtoFilter, Workbench, WorkbenchSubTab};
use glass_engineering_workbench::domain::{
    composition::{Basis, COMMERCIAL_PRESETS, PRIMARY_OXIDES, parse_components_raw},
    design::{BUILTIN_MODEL_ID, FtoVerdict, fto_bundle, in_domain},
};
use glass_engineering_workbench::services::batch::{
    check_raw_material_eligibility, validate_batch_sources,
};
use gpui_kit::component::input::Input;
use gpui_kit::*;

impl Workbench {
    pub fn render_workbench(&self, cx: &mut Context<Self>) -> AnyElement {
        let mut preset_row = div().flex().flex_wrap().gap_1().items_center();
        let current_id = Self::value(&self.comp_id, cx);
        for (idx, preset) in COMMERCIAL_PRESETS.iter().enumerate() {
            let is_active = current_id == preset.code;
            preset_row = preset_row.child(self.action_id(
                format!("wb-preset-{}", preset.code),
                preset.code.to_string(),
                is_active,
                cx.listener(move |this, _, window, cx| this.load_preset(idx, window, cx)),
            ));
        }

        let mut model_row = div()
            .flex()
            .flex_wrap()
            .gap_1()
            .items_center()
            .child(small_label_div("模型："))
            .child(self.action_id(
                "wb-model-builtin",
                "內建集成 (v3.1)",
                self.active_model_id == BUILTIN_MODEL_ID,
                cx.listener(|this, _, _, cx| this.switch_active_model(BUILTIN_MODEL_ID, cx)),
            ));
        for cm in &self.trained_models {
            let mid = cm.model_id.clone();
            let is_cur = self.active_model_id == mid;
            model_row = model_row.child(self.action_id(
                format!("wb-model-{mid}"),
                format!("{} (R²={:.2})", cm.model_id, cm.cv_r2_e),
                is_cur,
                cx.listener(move |this, _, _, cx| this.switch_active_model(&mid, cx)),
            ));
        }

        let step_val = self.oxide_step;
        let mut oxide_adjust_row = div().flex().flex_wrap().gap_1().items_center();
        for &ox in PRIMARY_OXIDES.iter().take(7) {
            let ox_minus = ox.to_string();
            let ox_plus = ox.to_string();
            let cur_val = match self.input_basis {
                Basis::Wt => &self.active_wt,
                Basis::Mol => &self.active_mol,
            }
            .iter()
            .find(|c| c.oxide == ox)
            .map_or(0.0, |c| c.amount);

            oxide_adjust_row = oxide_adjust_row.child(
                div()
                    .flex()
                    .items_center()
                    .gap_1()
                    .px_2()
                    .py_1()
                    .rounded_sm()
                    .bg(rgb(SURFACE_ALT))
                    .border_1()
                    .border_color(rgb(LINE))
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .child(format!("{ox} {cur_val:.0}%")),
                    )
                    .child(
                        div()
                            .id(format!("ox-dec-{ox}"))
                            .px_1()
                            .rounded_sm()
                            .bg(rgb(SURFACE))
                            .border_1()
                            .border_color(rgb(LINE))
                            .text_xs()
                            .text_color(rgb(TEAL))
                            .cursor_pointer()
                            .on_click(cx.listener(move |this, _, window, cx| {
                                this.tweak_oxide(&ox_minus, -step_val, window, cx)
                            }))
                            .child("-"),
                    )
                    .child(
                        div()
                            .id(format!("ox-inc-{ox}"))
                            .px_1()
                            .rounded_sm()
                            .bg(rgb(SURFACE))
                            .border_1()
                            .border_color(rgb(LINE))
                            .text_xs()
                            .text_color(rgb(TEAL))
                            .cursor_pointer()
                            .on_click(cx.listener(move |this, _, window, cx| {
                                this.tweak_oxide(&ox_plus, step_val, window, cx)
                            }))
                            .child("+"),
                    ),
            );
        }

        let raw_sum_text = match parse_components_raw(&Self::value(&self.comp_parts, cx)) {
            Ok(parts) => {
                let s: f64 = parts.iter().map(|r| r.amount).sum();
                format!(
                    "基準：{} · 總和：{s:.1}%（即時重算）",
                    self.input_basis.label()
                )
            }
            Err(e) => format!("格式提示: {e}"),
        };

        let editor_card = card_div()
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .justify_between()
                    .gap_2()
                    .items_center()
                    .child(preset_row)
                    .child(
                        div()
                            .flex()
                            .gap_1()
                            .child(self.action_id(
                                "basis-mol",
                                "mol% 莫耳",
                                self.input_basis == Basis::Mol,
                                cx.listener(|this, _, window, cx| {
                                    this.toggle_input_basis(Basis::Mol, window, cx)
                                }),
                            ))
                            .child(self.action_id(
                                "basis-wt",
                                "wt% 重量",
                                self.input_basis == Basis::Wt,
                                cx.listener(|this, _, window, cx| {
                                    this.toggle_input_basis(Basis::Wt, window, cx)
                                }),
                            )),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap_2()
                    .items_center()
                    .child(Input::new(&self.comp_id).w(px(120.)))
                    .child(Input::new(&self.comp_name).w(px(210.)))
                    .child(self.action_id(
                        "btn-round-int",
                        "化為整數",
                        false,
                        cx.listener(|this, _, window, cx| {
                            this.round_active_to_integers(window, cx)
                        }),
                    ))
                    .child(self.primary_button(
                        "btn-auto-tune-wb",
                        "✨ AI 微調 +2 GPa",
                        cx.listener(|this, _, window, cx| {
                            this.run_auto_tune_in_gui(2.0, window, cx)
                        }),
                    ))
                    .child(self.action_id(
                        "btn-save-comp",
                        "💾 儲存至資料庫",
                        false,
                        cx.listener(|this, _, _, cx| this.save_active_composition(cx)),
                    ))
                    .child(self.action_id(
                        "btn-export-report",
                        "📄 匯出報告 (.md)",
                        false,
                        cx.listener(|this, _, _, cx| this.export_active_report(cx)),
                    )),
            )
            .child(Input::new(&self.comp_parts).w_full())
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .justify_between()
                    .gap_2()
                    .items_center()
                    .child(small_label_div(raw_sum_text))
                    .child(model_row),
            )
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .justify_between()
                    .gap_2()
                    .items_center()
                    .child(oxide_adjust_row)
                    .child(
                        div()
                            .flex()
                            .gap_1()
                            .items_center()
                            .child(self.action_id(
                                "step-05",
                                "±0.5%",
                                (self.oxide_step - 0.5).abs() < 1e-4,
                                cx.listener(|this, _, _, cx| {
                                    this.oxide_step = 0.5;
                                    cx.notify();
                                }),
                            ))
                            .child(self.action_id(
                                "step-10",
                                "±1.0%",
                                (self.oxide_step - 1.0).abs() < 1e-4,
                                cx.listener(|this, _, _, cx| {
                                    this.oxide_step = 1.0;
                                    cx.notify();
                                }),
                            )),
                    ),
            );

        let fto_risk_total = self
            .active_fto
            .as_ref()
            .map_or(0, |f| f.high_risk_count + f.watch_count);
        let pat_total = self
            .active_fto
            .as_ref()
            .map_or(
                if glass_engineering_workbench::domain::design::builtin_patent_scan() {
                    fto_bundle().patents.len()
                } else {
                    0
                } + self.scan_patents.len(),
                |f| f.results.len(),
            );

        let tab_bar = div()
            .flex()
            .gap_2()
            .items_center()
            .child(self.action_id(
                "wb-subtab-prop",
                "10項物性預測與結構指標",
                self.wb_tab == WorkbenchSubTab::Properties,
                cx.listener(|this, _, _, cx| {
                    this.wb_tab = WorkbenchSubTab::Properties;
                    cx.notify();
                }),
            ))
            .child(self.action_id(
                "wb-subtab-fto",
                format!("{pat_total}篇專利 FTO 掃描 (風險/觀察: {fto_risk_total})"),
                self.wb_tab == WorkbenchSubTab::FtoScan,
                cx.listener(|this, _, _, cx| {
                    this.wb_tab = WorkbenchSubTab::FtoScan;
                    cx.notify();
                }),
            ))
            .child(self.action_id(
                "wb-subtab-batch",
                "原料配料單 (Batch)",
                self.wb_tab == WorkbenchSubTab::BatchRecipe,
                cx.listener(|this, _, _, cx| {
                    this.wb_tab = WorkbenchSubTab::BatchRecipe;
                    cx.notify();
                }),
            ));

        let detail_view = match self.wb_tab {
            WorkbenchSubTab::Properties => self.render_wb_properties(),
            WorkbenchSubTab::FtoScan => self.render_wb_fto(cx),
            WorkbenchSubTab::BatchRecipe => self.render_wb_batch(cx),
        };

        div()
            .flex()
            .flex_col()
            .gap_3()
            .child(editor_card)
            .child(tab_bar)
            .child(detail_view)
            .into_any_element()
    }

    fn render_wb_properties(&self) -> Div {
        let Some(r) = &self.active_prediction else {
            return div().child(label_div("請輸入有效玻璃配方"));
        };
        let in_dom = in_domain(r);
        let f = &r.features;

        let cv_for = |key: &str| -> (f64, bool) {
            r.breakdowns
                .iter()
                .find(|b| b.property_key == key)
                .map_or((0.0, false), |b| (b.cv_r2, b.cv_valid))
        };

        let mut kpi_grid = div().flex().flex_wrap().gap_2();
        let kpis = [
            (
                "楊氏模數 (Young's E)",
                format!("{:.2} ± {:.2} GPa", r.young_modulus, r.uncertainty),
                format!("比模數 E/ρ = {:.2} GPa·cm³/g", r.specific_modulus),
                cv_for("youngs_modulus_GPa"),
            ),
            (
                "應變點 (Strain Pt)",
                format!("{:.1} °C", r.strain_point_c),
                format!("退火 {:.1}°C · 軟化 {:.1}°C", r.anneal_point_c, r.softening_point_c),
                cv_for("strain_point_C"),
            ),
            (
                "熱膨脹係數 (CTE)",
                format!("{:.2} ×10^-7/°C", r.cte),
                format!("密度 ρ = {:.3} g/cm³", r.density),
                cv_for("cte_10e7_per_C"),
            ),
            (
                "液相線溫度 (T_L)",
                format!("{:.0} °C", r.liquidus),
                format!(
                    "黏度 {:.0} kP · T(200P)={:.0}°C",
                    r.liquidus_viscosity_kp, r.melting_temp_t200p_c
                ),
                cv_for("liquidus_temp_C"),
            ),
        ];
        for (title, main_val, sub_val, (r2, valid)) in kpis {
            let reliable = valid && r2 >= 0.5;
            kpi_grid = kpi_grid.child(
                div()
                    .w(px(230.))
                    .p_3()
                    .rounded_md()
                    .border_1()
                    .border_color(rgb(LINE))
                    .bg(rgb(SURFACE))
                    .flex()
                    .flex_col()
                    .gap_1()
                    .child(
                        div()
                            .flex()
                            .justify_between()
                            .items_center()
                            .child(small_label_div(title))
                            .child(badge_div(
                                if reliable {
                                    format!("R²={r2:.2}")
                                } else {
                                    "⚠ 弱模型".to_string()
                                },
                                if reliable { GREEN_BG } else { AMBER_BG },
                                if reliable { GREEN_INK } else { AMBER_INK },
                            )),
                    )
                    .child(
                        div()
                            .text_lg()
                            .font_weight(FontWeight::BOLD)
                            .text_color(rgb(TEAL))
                            .child(main_val),
                    )
                    .child(small_label_div(sub_val)),
            );
        }

        let structure_bar = div()
            .p_2()
            .rounded_md()
            .bg(rgb(SURFACE))
            .border_1()
            .border_color(rgb(LINE))
            .flex()
            .flex_wrap()
            .justify_between()
            .gap_2()
            .items_center()
            .child(
                div()
                    .text_xs()
                    .font_family("Consolas")
                    .child(format!(
                        "Σ[RO]={:.2}% | RO/Al2O3={:.3} | MgO/RO={:.3} | Al2O3/B2O3={:.2} | Σ[R2O]={:.2}%",
                        f.ro_total_mol,
                        f.ro_over_al2o3_mol,
                        f.mgo_over_ro_mol,
                        f.al2o3_over_b2o3_mol,
                        f.r2o_total_mol
                    )),
            )
            .child(if in_dom {
                badge_div("IN-DOMAIN 訓練域內", GREEN_BG, GREEN_INK)
            } else {
                badge_div("OUT-OF-DOMAIN 外推區", AMBER_BG, AMBER_INK)
            });

        let mut container = div()
            .flex()
            .flex_col()
            .gap_2()
            .child(kpi_grid)
            .child(structure_bar);

        if !r.warnings.is_empty() {
            let mut warn_box = div()
                .p_2()
                .rounded_md()
                .bg(rgb(AMBER_BG))
                .border_1()
                .border_color(rgb(LINE))
                .flex()
                .flex_col()
                .gap_1();
            for w in group_warnings(&r.warnings).iter().take(6) {
                warn_box = warn_box.child(
                    div()
                        .text_xs()
                        .text_color(rgb(AMBER_INK))
                        .child(format!("⚠ {}", localize_warning(w))),
                );
            }
            container = container.child(warn_box);
        }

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
                    .child(div().w(px(175.)).child(localize_ui_str("物理性質 (Property)")))
                    .child(div().w(px(120.)).child(localize_ui_str("集成預測值")))
                    .child(div().w(px(190.)).child(localize_ui_str("子模型 (GBDT / MLP / Ridge)")))
                    .child(div().w(px(155.)).child(localize_ui_str("CV 驗證精度")))
                    .child(div().flex_1().child(localize_ui_str("前三大影響特徵"))),
            );

        for (i, b) in r.breakdowns.iter().enumerate() {
            let usable = b.cv_valid && b.cv_r2 >= 0.5;
            let cv_text = if b.cv_valid {
                format!("R²={:.2} MAE={:.2}", b.cv_r2, b.cv_mae)
            } else {
                format!("單專利 MAE={:.2}", b.cv_mae)
            };
            table = table.child(
                div()
                    .flex()
                    .items_center()
                    .px_3()
                    .py_1()
                    .bg(rgb(if i % 2 == 0 { SURFACE } else { SURFACE_ALT }))
                    .border_b_1()
                    .border_color(rgb(LINE))
                    .text_xs()
                    .child(
                        div()
                            .w(px(175.))
                            .font_weight(FontWeight::SEMIBOLD)
                            .child(b.label_zh.clone()),
                    )
                    .child(
                        div()
                            .w(px(120.))
                            .text_color(rgb(TEAL))
                            .font_weight(FontWeight::SEMIBOLD)
                            .child(format!("{:.2} {}", b.ensemble_val, b.unit)),
                    )
                    .child(
                        div()
                            .w(px(190.))
                            .font_family("Consolas")
                            .child(format!("{:.1} / {:.1} / {:.1}", b.gbdt_val, b.mlp_val, b.ridge_val)),
                    )
                    .child(
                        div()
                            .w(px(155.))
                            .font_family("Consolas")
                            .text_color(rgb(if usable { GREEN_INK } else { AMBER_INK }))
                            .child(localize_ui_str(&cv_text)),
                    )
                    .child(
                        div()
                            .flex_1()
                            .text_color(rgb(MUTED))
                            .child(b.top_features.clone()),
                    ),
            );
        }

        container.child(table)
    }

    fn render_wb_fto(&self, cx: &mut Context<Self>) -> Div {
        let Some(fto) = &self.active_fto else {
            return div().child(label_div("尚未執行 FTO 專利掃描"));
        };

        let filter_row = div()
            .flex()
            .flex_wrap()
            .gap_1()
            .items_center()
            .child(small_label_div("篩選："))
            .child(self.action_id(
                "fto-flt-all",
                format!("全部 ({})", fto.results.len()),
                self.fto_filter == FtoFilter::All,
                cx.listener(|this, _, _, cx| {
                    this.fto_filter = FtoFilter::All;
                    cx.notify();
                }),
            ))
            .child(self.action_id(
                "fto-flt-risk",
                format!(
                    "風險/邊界 ({})",
                    fto.high_risk_count + fto.watch_count + fto.borderline_count
                ),
                self.fto_filter == FtoFilter::RiskAndBorderline,
                cx.listener(|this, _, _, cx| {
                    this.fto_filter = FtoFilter::RiskAndBorderline;
                    cx.notify();
                }),
            ))
            .child(self.action_id(
                "fto-flt-c",
                "C 廠",
                self.fto_filter == FtoFilter::BrandC,
                cx.listener(|this, _, _, cx| {
                    this.fto_filter = FtoFilter::BrandC;
                    cx.notify();
                }),
            ))
            .child(self.action_id(
                "fto-flt-n",
                "N 廠",
                self.fto_filter == FtoFilter::BrandN,
                cx.listener(|this, _, _, cx| {
                    this.fto_filter = FtoFilter::BrandN;
                    cx.notify();
                }),
            ))
            .child(self.action_id(
                "fto-flt-a",
                "A 廠",
                self.fto_filter == FtoFilter::BrandA,
                cx.listener(|this, _, _, cx| {
                    this.fto_filter = FtoFilter::BrandA;
                    cx.notify();
                }),
            ))
            .child(self.action_id(
                "fto-flt-as",
                "AS 廠",
                self.fto_filter == FtoFilter::BrandAS,
                cx.listener(|this, _, _, cx| {
                    this.fto_filter = FtoFilter::BrandAS;
                    cx.notify();
                }),
            ));

        let summary_badges = div()
            .flex()
            .flex_wrap()
            .gap_2()
            .items_center()
            .child(badge_div(format!("高風險: {}", fto.high_risk_count), RED_BG, RED_INK))
            .child(badge_div(format!("觀察: {}", fto.watch_count), AMBER_BG, AMBER_INK))
            .child(badge_div(format!("邊界: {}", fto.borderline_count), AMBER_BG, AMBER_INK))
            .child(badge_div(format!("多重規避: {}", fto.clear_count), GREEN_BG, GREEN_INK))
            .child(chip_div(format!("屆期: {}", fto.expired_count)))
            .child(chip_div(format!("範圍未解析: {}", fto.scope_unknown_count)));

        let mut list = div()
            .flex()
            .flex_col()
            .rounded_md()
            .overflow_hidden()
            .border_1()
            .border_color(rgb(LINE))
            .bg(rgb(SURFACE));

        for (i, item) in fto
            .results
            .iter()
            .filter(|r| match self.fto_filter {
                FtoFilter::All => true,
                FtoFilter::RiskAndBorderline => matches!(
                    r.verdict,
                    FtoVerdict::HighRiskLiteralMatch
                        | FtoVerdict::CompositionInsidePropertyOutside
                        | FtoVerdict::ScopeNotParsed
                        | FtoVerdict::LowRiskSingleElementEscape
                ),
                FtoFilter::BrandC => r.manufacturer_group == "C",
                FtoFilter::BrandN => r.manufacturer_group == "N",
                FtoFilter::BrandA => r.manufacturer_group == "A",
                FtoFilter::BrandAS => r.manufacturer_group == "AS",
            })
            .take(30)
            .enumerate()
        {
            let (badge_bg, badge_fg) = match item.verdict {
                FtoVerdict::HighRiskLiteralMatch => (RED_BG, RED_INK),
                FtoVerdict::CompositionInsidePropertyOutside
                | FtoVerdict::ScopeNotParsed
                | FtoVerdict::LowRiskSingleElementEscape => (AMBER_BG, AMBER_INK),
                FtoVerdict::ClearMultipleSafeHarbors => (GREEN_BG, GREEN_INK),
                FtoVerdict::ExpiredPublicDomain => (SURFACE_ALT, MUTED),
            };
            let sh_text = if item.safe_harbors.is_empty() {
                if item.property_escapes.is_empty() {
                    "⚠ 所有氧化物與比例皆落入請求項範圍".to_string()
                } else {
                    format!("物性規避: {}", item.property_escapes.join(" · "))
                }
            } else {
                format!(
                    "安全規避: {}",
                    item.safe_harbors
                        .iter()
                        .take(4)
                        .cloned()
                        .collect::<Vec<_>>()
                        .join(" · ")
                )
            };

            list = list.child(
                div()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .px_3()
                    .py_2()
                    .bg(rgb(if i % 2 == 0 { SURFACE } else { SURFACE_ALT }))
                    .border_b_1()
                    .border_color(rgb(LINE))
                    .child(
                        div()
                            .flex()
                            .justify_between()
                            .items_center()
                            .child(
                                div()
                                    .flex()
                                    .gap_2()
                                    .items_center()
                                    .child(badge_div(item.verdict.short_badge(), badge_bg, badge_fg))
                                    .child(
                                        div()
                                            .text_sm()
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .child(localize_ui_str(&format!(
                                                "{} [{} 廠] — {}",
                                                item.patent_id,
                                                item.manufacturer_group,
                                                item.family_group
                                            ))),
                                    ),
                            )
                            .child(small_label_div(format!(
                                "{} · 到期: {} · gap={}",
                                item.basis,
                                item.expiry_date,
                                item
                                    .gap_to_claim_norm
                                    .map_or_else(|| "—".to_string(), |g| format!("{g:.2}"))
                            ))),
                    )
                    .child(
                        div()
                            .text_xs()
                            .font_family("Consolas")
                            .text_color(rgb(INK))
                            .child(localize_ui_str(&sh_text)),
                    ),
            );
        }

        div()
            .flex()
            .flex_col()
            .gap_2()
            .child(summary_badges)
            .child(filter_row)
            .child(list)
    }

    fn render_source_row(
        &self,
        cx: &mut Context<Self>,
        title: &str,
        oxide: &'static str,
        current: &str,
        options: &[(&'static str, &'static str, bool)],
    ) -> Div {
        let mut row = div()
            .flex()
            .flex_wrap()
            .gap_1()
            .items_center()
            .child(div().w(px(95.)).child(small_label_div(title)));
        for &(code, label, enabled) in options {
            let lbl = if enabled {
                label.to_string()
            } else {
                format!("⛔ {label}")
            };
            row = row.child(self.action_id(
                format!("src-{oxide}-{code}"),
                lbl,
                current == code,
                cx.listener(move |this, _, _, cx| {
                    if enabled {
                        this.batch_cfg.apply_source_override(oxide, code);
                        this.recompute_active(cx);
                    }
                }),
            ));
        }
        row
    }

    fn render_wb_batch(&self, cx: &mut Context<Self>) -> Div {
        let total_raw: f64 = self.active_batch.iter().map(|b| b.mass).sum();
        let total_loi: f64 = self.active_batch.iter().map(|b| b.loi).sum();
        let mass_kg = self.batch_cfg.glass_mass_kg;
        let ret = self.batch_cfg.b2o3_retention;

        let controls_card = card_div()
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .justify_between()
                    .gap_2()
                    .items_center()
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .gap_1()
                            .items_center()
                            .child(small_label_div("目標玻璃液規模："))
                            .child(self.action_id(
                                "batch-scale-05",
                                "0.5 kg",
                                (mass_kg - 0.5).abs() < 1e-4,
                                cx.listener(|this, _, _, cx| {
                                    this.batch_cfg.glass_mass_kg = 0.5;
                                    this.recompute_active(cx);
                                }),
                            ))
                            .child(self.action_id(
                                "batch-scale-1",
                                "1.0 kg",
                                (mass_kg - 1.0).abs() < 1e-4,
                                cx.listener(|this, _, _, cx| {
                                    this.batch_cfg.glass_mass_kg = 1.0;
                                    this.recompute_active(cx);
                                }),
                            ))
                            .child(self.action_id(
                                "batch-scale-100",
                                "100 kg",
                                (mass_kg - 100.0).abs() < 1e-4,
                                cx.listener(|this, _, _, cx| {
                                    this.batch_cfg.glass_mass_kg = 100.0;
                                    this.recompute_active(cx);
                                }),
                            ))
                            .child(self.action_id(
                                "batch-scale-1000",
                                "1000 kg",
                                (mass_kg - 1000.0).abs() < 1e-4,
                                cx.listener(|this, _, _, cx| {
                                    this.batch_cfg.glass_mass_kg = 1000.0;
                                    this.recompute_active(cx);
                                }),
                            )),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .gap_1()
                            .items_center()
                            .child(small_label_div("B2O3 留存率："))
                            .child(self.action_id(
                                "b2o3-ret-100",
                                "100%",
                                (ret - 1.00).abs() < 1e-4,
                                cx.listener(|this, _, _, cx| {
                                    this.batch_cfg.b2o3_retention = 1.00;
                                    this.recompute_active(cx);
                                }),
                            ))
                            .child(self.action_id(
                                "b2o3-ret-95",
                                "95%",
                                (ret - 0.95).abs() < 1e-4,
                                cx.listener(|this, _, _, cx| {
                                    this.batch_cfg.b2o3_retention = 0.95;
                                    this.recompute_active(cx);
                                }),
                            ))
                            .child(self.action_id(
                                "b2o3-ret-92",
                                "92%",
                                (ret - 0.92).abs() < 1e-4,
                                cx.listener(|this, _, _, cx| {
                                    this.batch_cfg.b2o3_retention = 0.92;
                                    this.recompute_active(cx);
                                }),
                            )),
                    ),
            );

        let cur_al = if self.batch_cfg.use_hydrated_alumina {
            "Al(OH)3"
        } else {
            self.batch_cfg.al_source.as_str()
        };
        let (borax_ok, _) = check_raw_material_eligibility(&self.active_mol, "Na2B4O7");
        let (alpo4_ok, _) = check_raw_material_eligibility(&self.active_mol, "AlPO4");
        let (kaolin_ok, _) = check_raw_material_eligibility(&self.active_mol, "Kaolin");
        let (dolomite_ok, _) = check_raw_material_eligibility(&self.active_mol, "CaMg(CO3)2");
        let (spod_ok, _) = check_raw_material_eligibility(&self.active_mol, "LiAlSi2O6");
        let compat_warnings = validate_batch_sources(&self.active_mol, &self.batch_cfg);

        let mut raw_mat_box = card_div().child(sub_heading_div("原料來源與複合原料切換"));
        for warn_msg in &compat_warnings {
            raw_mat_box = raw_mat_box.child(badge_div(warn_msg.clone(), RED_BG, RED_INK));
        }

        raw_mat_box = raw_mat_box
            .child(self.render_source_row(
                cx,
                "硼源 (B2O3)",
                "B2O3",
                self.batch_cfg.b_source.as_str(),
                &[
                    ("H3BO3", "H3BO3", true),
                    ("B2O3", "B2O3", true),
                    ("Na2B4O7", "硼砂 Na2B4O7", borax_ok),
                ],
            ))
            .child(self.render_source_row(
                cx,
                "鋁源 (Al2O3)",
                "Al2O3",
                cur_al,
                &[
                    ("Al2O3", "Al2O3", true),
                    ("Al(OH)3", "Al(OH)3", true),
                    ("Kaolin", "高嶺土", kaolin_ok),
                    ("AlPO4", "AlPO4", alpo4_ok),
                ],
            ))
            .child(self.render_source_row(
                cx,
                "鎂/鈣源",
                "MgO",
                self.batch_cfg.mg_source.as_str(),
                &[
                    ("MgCO3", "MgCO3", true),
                    ("MgO", "MgO", true),
                    ("Mg(OH)2", "Mg(OH)2", true),
                    ("CaMg(CO3)2", "白雲石", dolomite_ok),
                ],
            ))
            .child(self.render_source_row(
                cx,
                "鈣源 (CaO)",
                "CaO",
                self.batch_cfg.ca_source.as_str(),
                &[
                    ("CaCO3", "CaCO3", true),
                    ("CaO", "CaO", true),
                    ("Ca(OH)2", "Ca(OH)2", true),
                ],
            ))
            .child(self.render_source_row(
                cx,
                "鍶/鋇源",
                "SrO",
                self.batch_cfg.sr_source.as_str(),
                &[
                    ("SrCO3", "SrCO3", true),
                    ("Sr(NO3)2", "Sr(NO3)2", true),
                    ("SrO", "SrO", true),
                ],
            ))
            .child(self.render_source_row(
                cx,
                "鋇源 (BaO)",
                "BaO",
                self.batch_cfg.ba_source.as_str(),
                &[
                    ("BaCO3", "BaCO3", true),
                    ("Ba(NO3)2", "Ba(NO3)2", true),
                    ("BaSO4", "BaSO4", true),
                    ("BaO", "BaO", true),
                ],
            ))
            .child(self.render_source_row(
                cx,
                "鹼金 (Li/Na)",
                "Li2O",
                self.batch_cfg.li_source.as_str(),
                &[
                    ("Li2CO3", "Li2CO3", true),
                    ("LiNO3", "LiNO3", true),
                    ("LiAlSi2O6", "鋰輝石", spod_ok),
                ],
            ))
            .child(self.render_source_row(
                cx,
                "鈉/澄清劑",
                "Na2O",
                self.batch_cfg.na_source.as_str(),
                &[
                    ("Na2CO3", "Na2CO3", true),
                    ("NaNO3", "NaNO3", true),
                    ("Na2SO4", "Na2SO4", true),
                ],
            ));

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
                    .child(div().w(px(230.)).child(localize_ui_str("工業原料名稱")))
                    .child(div().w(px(125.)).child(localize_ui_str("天平稱重 (g)")))
                    .child(div().w(px(125.)).child(localize_ui_str("投料重量 (kg)")))
                    .child(div().w(px(125.)).child(localize_ui_str("折合氧化物 (kg)")))
                    .child(div().flex_1().child(localize_ui_str("氣體灼減 LOI (kg)"))),
            );

        for (i, line) in self.active_batch.iter().enumerate() {
            table = table.child(
                div()
                    .flex()
                    .px_3()
                    .py_1()
                    .bg(rgb(if i % 2 == 0 { SURFACE } else { SURFACE_ALT }))
                    .border_b_1()
                    .border_color(rgb(LINE))
                    .text_xs()
                    .child(
                        div()
                            .w(px(230.))
                            .font_weight(FontWeight::SEMIBOLD)
                            .child(line.raw_material.clone()),
                    )
                    .child(
                        div()
                            .w(px(125.))
                            .font_family("Consolas")
                            .text_color(rgb(BLUE_INK))
                            .font_weight(FontWeight::SEMIBOLD)
                            .child(format!("{:.1} g", line.mass * 1000.0)),
                    )
                    .child(
                        div()
                            .w(px(125.))
                            .font_family("Consolas")
                            .text_color(rgb(TEAL))
                            .child(format!("{:.4} kg", line.mass)),
                    )
                    .child(
                        div()
                            .w(px(125.))
                            .font_family("Consolas")
                            .child(format!("{:.4} kg", line.oxide_mass)),
                    )
                    .child(
                        div()
                            .flex_1()
                            .font_family("Consolas")
                            .text_color(rgb(MUTED))
                            .child(format!("{:.4} kg", line.loi)),
                    ),
            );
        }

        div()
            .flex()
            .flex_col()
            .gap_2()
            .child(controls_card)
            .child(raw_mat_box)
            .child(
                div()
                    .p_2()
                    .rounded_md()
                    .bg(rgb(TEAL_SOFT))
                    .text_sm()
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(rgb(TEAL))
                    .child(localize_ui_str(&format!(
                        "{mass_kg:.2} kg 成品玻璃配料單 · 總生料：{:.1} g ({total_raw:.4} kg) · 氣體逸散：{total_loi:.4} kg",
                        total_raw * 1000.0
                    ))),
            )
            .child(table)
    }
}
