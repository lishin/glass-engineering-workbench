use super::theme::*;
use super::{JobResult, Workbench};
use glass_engineering_workbench::db::QueryPage;
use glass_engineering_workbench::domain::{
    composition::{Basis, COMMERCIAL_PRESETS, Composition, convert},
    design::{FtoSummaryReport, Prediction, evaluate_fto_with_custom, predict_with_model},
};
use gpui_kit::component::input::Input;
use gpui_kit::*;
use std::path::PathBuf;

impl Workbench {
    pub fn render_data_and_compare(&self, cx: &mut Context<Self>) -> AnyElement {
        let mut pool: Vec<Composition> = Vec::new();
        if let Some(active) = &self.selected_glass {
            pool.push(active.clone());
        }
        for preset in COMMERCIAL_PRESETS {
            if !pool.iter().any(|c| c.id == preset.code) {
                if let Some(saved) = self.compositions.iter().find(|c| c.id == preset.code) {
                    pool.push(saved.clone());
                } else {
                    let mol = preset.to_components();
                    let pred = predict_with_model(&mol, Basis::Mol, self.current_custom_model());
                    pool.push(Composition {
                        id: preset.code.to_string(),
                        name: preset.label.to_string(),
                        source: "內建參考配方".to_string(),
                        source_kind: "benchmark".into(),
                        basis: Basis::Mol,
                        components: mol,
                        density: Some(pred.density),
                        young_modulus: Some(pred.young_modulus),
                        strain_point: Some(pred.strain_point_c),
                        cte: Some(pred.cte),
                        liquidus: Some(pred.liquidus),
                        notes: preset.application.to_string(),
                        patent_id: None,
                    });
                }
            }
        }
        for c in &self.compositions {
            if !pool.iter().any(|p| p.id == c.id) {
                pool.push(c.clone());
            }
        }

        let db_editor = card_div()
            .child(sub_heading_div(
                "實驗與基準配方寫入（僅儲存手動輸入之實測物性，寫入經 Engine 稽核且可撤銷）",
            ))
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap_2()
                    .items_end()
                    .child(
                        div()
                            .w(px(110.))
                            .child(small_label_div("配方代號"))
                            .child(Input::new(&self.comp_id)),
                    )
                    .child(
                        div()
                            .w(px(95.))
                            .child(small_label_div("實測 E (GPa)"))
                            .child(Input::new(&self.db_prop_e)),
                    )
                    .child(
                        div()
                            .w(px(95.))
                            .child(small_label_div("實測 Ts (°C)"))
                            .child(Input::new(&self.db_prop_ts)),
                    )
                    .child(
                        div()
                            .w(px(95.))
                            .child(small_label_div("實測 CTE"))
                            .child(Input::new(&self.db_prop_cte)),
                    )
                    .child(
                        div()
                            .w(px(95.))
                            .child(small_label_div("實測 ρ (g/cm³)"))
                            .child(Input::new(&self.db_prop_rho)),
                    )
                    .child(
                        div()
                            .w(px(95.))
                            .child(small_label_div("實測 T_L (°C)"))
                            .child(Input::new(&self.db_prop_tl)),
                    )
                    .child(self.primary_button(
                        "btn-db-upsert",
                        "💾 儲存/更新此配方",
                        cx.listener(|this, _, _, cx| this.save_active_composition(cx)),
                    )),
            )
            .child(Input::new(&self.comp_parts).w_full());

        let mut selector_row = div()
            .flex()
            .flex_wrap()
            .gap_1()
            .items_center()
            .child(small_label_div("並排比較配方（最多 4 組）："));
        for item in pool.iter().take(12) {
            let id = item.id.clone();
            let selected = self.compare_ids.contains(&id);
            selector_row = selector_row.child(self.action_id(
                format!("cmp-toggle-{id}"),
                format!("{} {}", if selected { "☑" } else { "☐" }, item.id),
                selected,
                cx.listener(move |this, _, _, cx| {
                    if let Some(pos) = this.compare_ids.iter().position(|x| x == &id) {
                        if this.compare_ids.len() > 1 {
                            this.compare_ids.remove(pos);
                        }
                    } else {
                        this.compare_ids.push(id.clone());
                        if this.compare_ids.len() > 4 {
                            this.compare_ids.remove(0);
                        }
                    }
                    cx.notify();
                }),
            ));
        }

        let picked: Vec<Composition> = self
            .compare_ids
            .iter()
            .filter_map(|id| pool.iter().find(|c| &c.id == id).cloned())
            .collect();

        let mut header = div()
            .flex()
            .bg(rgb(NAV_BG))
            .px_3()
            .py_1()
            .border_b_1()
            .border_color(rgb(LINE))
            .text_xs()
            .font_weight(FontWeight::SEMIBOLD)
            .child(div().w(px(165.)).child(localize_ui_str("比較項目 (Oxide / Property)")));
        for c in &picked {
            header = header.child(
                div()
                    .w(px(145.))
                    .text_color(rgb(TEAL))
                    .child(format!("{} (mol%)", c.id)),
            );
        }

        let mut cmp_table = div()
            .flex()
            .flex_col()
            .rounded_md()
            .overflow_hidden()
            .border_1()
            .border_color(rgb(LINE))
            .bg(rgb(SURFACE))
            .child(header);

        for (i, &oxide) in [
            "SiO2", "Al2O3", "B2O3", "MgO", "CaO", "SrO", "BaO", "ZnO", "Li2O", "Na2O", "K2O",
            "ZrO2",
        ]
        .iter()
        .enumerate()
        {
            let mut row = div()
                .flex()
                .px_3()
                .py_1()
                .bg(rgb(if i % 2 == 0 { SURFACE } else { SURFACE_ALT }))
                .border_b_1()
                .border_color(rgb(LINE))
                .text_xs()
                .font_family("Consolas")
                .child(
                    div()
                        .w(px(165.))
                        .font_weight(FontWeight::SEMIBOLD)
                        .child(format!("{oxide} (mol%)")),
                );
            for c in &picked {
                let mol = convert(&c.components, c.basis, Basis::Mol)
                    .unwrap_or_else(|_| c.components.clone());
                let v = mol
                    .iter()
                    .find(|p| p.oxide == oxide)
                    .map_or(0.0, |p| p.amount);
                let cell_txt = if (v - v.round()).abs() < 0.01 {
                    format!("{:.0}%", v.round())
                } else {
                    format!("{v:.1}%")
                };
                row = row.child(div().w(px(145.)).child(cell_txt));
            }
            cmp_table = cmp_table.child(row);
        }

        let custom_mod = self.current_custom_model();
        let preds: Vec<(Prediction, FtoSummaryReport)> = picked
            .iter()
            .map(|c| {
                let p = predict_with_model(&c.components, c.basis, custom_mod);
                let f = evaluate_fto_with_custom(&c.components, c.basis, &p, &self.scan_patents);
                (p, f)
            })
            .collect();

        let prop_rows: &[(&str, fn(&Prediction, &FtoSummaryReport) -> String)] = &[
            ("楊氏模數 E (GPa)", |p, _| format!("{:.2} GPa", p.young_modulus)),
            ("應變點 T_strain (°C)", |p, _| format!("{:.1} °C", p.strain_point_c)),
            ("熱膨脹 CTE (×10^-7/°C)", |p, _| format!("{:.2}", p.cte)),
            ("密度 ρ (g/cm³)", |p, _| format!("{:.3} g/cm³", p.density)),
            ("液相線 T_L (°C)", |p, _| format!("{:.0} °C", p.liquidus)),
            ("RO / Al2O3 (mol比)", |p, _| {
                format!("{:.3}", p.features.ro_over_al2o3_mol)
            }),
            ("FTO 高風險/觀察/邊界", |_, f| {
                format!(
                    "{} / {} / {}",
                    f.high_risk_count, f.watch_count, f.borderline_count
                )
            }),
        ];

        for (label, fmt_fn) in prop_rows {
            let mut row = div()
                .flex()
                .px_3()
                .py_1()
                .bg(rgb(TEAL_SOFT))
                .border_b_1()
                .border_color(rgb(LINE))
                .text_xs()
                .font_family("Consolas")
                .child(
                    div()
                        .w(px(165.))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(rgb(INK))
                        .child(localize_ui_str(label)),
                );
            for (p, f) in &preds {
                row = row.child(
                    div()
                        .w(px(145.))
                        .text_color(rgb(TEAL))
                        .font_weight(FontWeight::SEMIBOLD)
                        .child(fmt_fn(p, f)),
                );
            }
            cmp_table = cmp_table.child(row);
        }

        let sql_templates: &[(&str, &str)] = &[
            (
                "patent_ranges (專利範圍)",
                "SELECT patent_id, brand_code, basis, SiO2_min, SiO2_max, Al2O3_min, Al2O3_max, B2O3_min, B2O3_max, MgO_min, MgO_max, CaO_min, CaO_max, RO_over_Al2O3_min, RO_over_Al2O3_max, relational_summary FROM patent_ranges",
            ),
            (
                "composition_properties (成分性質)",
                "SELECT glass_id, name, source_type, glass_family, SiO2, Al2O3, B2O3, MgO, CaO, SrO, BaO, Li2O, Na2O, K2O, ZrO2, young_modulus, strain_point_c, cte, density, liquidus, is_measured FROM composition_properties",
            ),
            (
                "SciGlass 無鹼高模數",
                "SELECT id, SiO2, Al2O3, B2O3, MgO, CaO, SrO, BaO, young_modulus, strain_point_c, cte, density, liquidus FROM sciglass WHERE SiO2 >= 50 AND Al2O3 >= 10 AND young_modulus >= 80 ORDER BY young_modulus DESC LIMIT 25",
            ),
            (
                "SciGlass 鋰鋁矽 (LAS)",
                "SELECT id, SiO2, Al2O3, B2O3, Li2O, Na2O, K2O, MgO, ZrO2, young_modulus, strain_point_c, cte, density FROM sciglass WHERE Li2O >= 3 AND Al2O3 >= 8 AND young_modulus IS NOT NULL ORDER BY young_modulus DESC LIMIT 25",
            ),
            (
                "trained_models",
                "SELECT model_id, name, sample_count, cv_r2_e, cv_r2_ts, cv_r2_cte, created_at FROM trained_models ORDER BY created_at DESC",
            ),
        ];

        let mut tpl_row = div().flex().flex_wrap().gap_1().items_center();
        for (idx, &(lbl, q)) in sql_templates.iter().enumerate() {
            let q_str = q.to_string();
            tpl_row = tpl_row.child(self.action_id(
                format!("sql-tpl-{idx}"),
                lbl,
                false,
                cx.listener(move |this, _, window, cx| {
                    this.sql
                        .update(cx, |s, cx| s.set_value(q_str.clone(), window, cx));
                    this.run_sql(cx);
                }),
            ));
        }

        let sql_card = card_div()
            .child(sub_heading_div("DuckDB 互動式 SQL 查詢與 CSV 匯出"))
            .child(tpl_row)
            .child(Input::new(&self.sql).w_full())
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap_2()
                    .items_center()
                    .child(self.primary_button(
                        "btn-run-sql",
                        "▶ 執行 SQL 查詢",
                        cx.listener(|this, _, _, cx| this.run_sql(cx)),
                    ))
                    .child(Input::new(&self.export_path).w(px(200.)))
                    .child(self.action_id(
                        "btn-export-sql",
                        "匯出 CSV",
                        false,
                        cx.listener(|this, _, _, cx| {
                            let raw_path = Self::value(&this.export_path, cx);
                            let mut path = PathBuf::from(&raw_path);
                            if path.exists() {
                                let ts = chrono::Utc::now().timestamp() % 100_000;
                                path = PathBuf::from(format!("export_{ts}_{raw_path}"));
                            }
                            let sql = Self::value(&this.sql, cx);
                            this.run_job(cx, move |db| {
                                db.export_query(&sql, &path)?;
                                Ok(JobResult::Done(format!("已匯出至 {}", path.display())))
                            });
                        }),
                    )),
            );

        let mut body = div()
            .flex()
            .flex_col()
            .gap_3()
            .child(section_title_div("數據庫與配方並排比較"))
            .child(db_editor)
            .child(selector_row)
            .child(cmp_table)
            .child(sql_card);

        if let Some(result) = &self.sql_result {
            body = body.child(self.grid_view(result, cx));
        } else if let Some(grid) = &self.grid {
            body = body.child(self.grid_view(grid, cx));
        }

        body.into_any_element()
    }

    pub fn grid_view(&self, result: &QueryPage, cx: &mut Context<Self>) -> impl IntoElement {
        let mut header = div()
            .flex()
            .bg(rgb(NAV_BG))
            .border_b_1()
            .border_color(rgb(LINE));
        for col in result.columns.iter().take(40) {
            let sort_col = col.clone();
            header = header.child(
                div()
                    .id(format!("column-{col}"))
                    .w(px(118.))
                    .flex_shrink_0()
                    .px_2()
                    .py_1()
                    .text_xs()
                    .text_color(rgb(INK))
                    .font_weight(FontWeight::SEMIBOLD)
                    .cursor_pointer()
                    .on_click(cx.listener(move |this, _, _, cx| {
                        let descending = this
                            .sort
                            .as_ref()
                            .is_some_and(|(c, d)| c == &sort_col && !*d);
                        this.sort = Some((sort_col.clone(), descending));
                        this.grid_page = 0;
                        this.load_grid(cx);
                    }))
                    .child(col.clone()),
            );
        }
        let mut table = div()
            .flex()
            .flex_col()
            .rounded_md()
            .overflow_hidden()
            .border_1()
            .border_color(rgb(LINE))
            .bg(rgb(SURFACE))
            .child(header);
        for (index, row) in result.rows.iter().take(35).enumerate() {
            let selected = row.clone();
            let mut line = div()
                .id(format!("row-{index}"))
                .flex()
                .bg(rgb(if index % 2 == 0 { SURFACE } else { SURFACE_ALT }))
                .border_b_1()
                .border_color(rgb(LINE))
                .cursor_pointer()
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.selected_row = Some(selected.clone());
                    cx.notify();
                }));
            for cell in row.iter().take(40) {
                line = line.child(
                    div()
                        .w(px(118.))
                        .flex_shrink_0()
                        .px_2()
                        .py_1()
                        .text_xs()
                        .text_color(rgb(INK))
                        .overflow_hidden()
                        .child(cell.clone()),
                );
            }
            table = table.child(line);
        }
        div()
            .id("grid-scroll")
            .w_full()
            .overflow_x_scroll()
            .child(table)
    }
}
