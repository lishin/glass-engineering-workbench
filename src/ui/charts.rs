use super::theme::*;
use super::{ChartMode, Workbench};
use glass_engineering_workbench::domain::{composition::Basis, design::extract_metric};
use gpui_kit::*;

impl Workbench {
    pub fn render_chart(&self, cx: &mut Context<Self>) -> AnyElement {
        let mode_bar = div()
            .flex()
            .flex_wrap()
            .gap_2()
            .items_center()
            .child(self.action_id(
                "viz-mode-1d",
                "1D 氧化物敏感度曲線",
                self.chart_mode == ChartMode::Sensitivity1D,
                cx.listener(|this, _, _, cx| {
                    this.chart_mode = ChartMode::Sensitivity1D;
                    this.recompute_active(cx);
                }),
            ))
            .child(self.action_id(
                "viz-mode-2d",
                "2D 基準與候選散佈圖",
                self.chart_mode == ChartMode::Scatter2D,
                cx.listener(|this, _, _, cx| {
                    this.chart_mode = ChartMode::Scatter2D;
                    cx.notify();
                }),
            ))
            .child(self.action_id(
                "viz-mode-ds",
                "資料庫欄位散佈圖",
                self.chart_mode == ChartMode::DatasetPlot,
                cx.listener(|this, _, _, cx| {
                    this.chart_mode = ChartMode::DatasetPlot;
                    if this.grid.is_none() {
                        this.bootstrap(cx);
                    }
                    cx.notify();
                }),
            ));

        let content = match self.chart_mode {
            ChartMode::Sensitivity1D => self.render_chart_1d_sensitivity(cx),
            ChartMode::Scatter2D => self.render_chart_2d_scatter(cx),
            ChartMode::DatasetPlot => self.render_chart_dataset(cx),
        };

        div()
            .flex()
            .flex_col()
            .gap_3()
            .child(section_title_div("互動式玻璃物性與配方空間視覺化探索"))
            .child(mode_bar)
            .child(content)
            .into_any_element()
    }

    fn render_chart_1d_sensitivity(&self, cx: &mut Context<Self>) -> Div {
        let sweep_oxides = ["Al2O3", "B2O3", "MgO", "CaO", "SrO", "BaO", "ZnO", "Na2O"];
        let mut ox_row = div()
            .flex()
            .flex_wrap()
            .gap_1()
            .items_center()
            .child(small_label_div("X 軸氧化物 (±4 mol%)："));
        for &ox in &sweep_oxides {
            let ox_str = ox.to_string();
            ox_row = ox_row.child(self.action_id(
                format!("sweep-ox-{ox}"),
                ox,
                self.sweep_oxide == ox,
                cx.listener(move |this, _, _, cx| {
                    this.sweep_oxide = ox_str.clone();
                    this.recompute_active(cx);
                }),
            ));
        }

        let prop_options: &[(&str, &str)] = &[
            ("young_modulus", "楊氏模數 E"),
            ("strain_point_c", "應變點 Ts"),
            ("cte", "CTE"),
            ("density", "密度 ρ"),
            ("liquidus", "液相線 T_L"),
            ("specific_modulus", "比模數 E/ρ"),
        ];
        let mut prop_row = div()
            .flex()
            .flex_wrap()
            .gap_1()
            .items_center()
            .child(small_label_div("Y 軸性質："));
        for &(key, label) in prop_options {
            let k_str = key.to_string();
            prop_row = prop_row.child(self.action_id(
                format!("sweep-prop-{key}"),
                label,
                self.sweep_prop == key,
                cx.listener(move |this, _, _, cx| {
                    this.sweep_prop = k_str.clone();
                    cx.notify();
                }),
            ));
        }

        let points: Vec<(f64, f64, f64)> = self
            .sweep_points
            .iter()
            .filter_map(|sp| {
                let y = extract_metric(&[], Basis::Mol, &sp.prediction, &self.sweep_prop)?;
                Some((sp.oxide_mol, y, sp.delta_mol))
            })
            .collect();

        if points.is_empty() {
            return div().child(label_div("請先載入有效玻璃配方"));
        }

        let xmin = points.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
        let xmax = points.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
        let ymin = points.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
        let ymax = points.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
        let y_mid = 0.5 * (ymin + ymax);
        let slope_per_mol = if (xmax - xmin).abs() > 1e-4 {
            (points.last().unwrap().1 - points.first().unwrap().1) / (xmax - xmin)
        } else {
            0.0
        };

        let mut plot = div()
            .relative()
            .w(px(640.))
            .h(px(260.))
            .rounded_md()
            .bg(rgb(SURFACE))
            .border_1()
            .border_color(rgb(LINE));

        for &(y_frac, y_val) in &[(0.08_f32, ymax), (0.50_f32, y_mid), (0.90_f32, ymin)] {
            let top_px = y_frac * 240.0;
            plot = plot
                .child(
                    div()
                        .absolute()
                        .left(px(58.))
                        .top(px(top_px))
                        .w(px(562.))
                        .h(px(1.))
                        .bg(rgb(LINE)),
                )
                .child(
                    div()
                        .absolute()
                        .left(px(4.))
                        .top(px(top_px - 7.0))
                        .text_xs()
                        .font_family("Consolas")
                        .text_color(rgb(MUTED))
                        .child(format!("{y_val:.2}")),
                );
        }

        for pair in points.windows(2) {
            let (x0, y0, _) = pair[0];
            let (x1, y1, _) = pair[1];
            for step in 1..=3 {
                let t = (step as f64) / 4.0;
                let vx = x0 + t * (x1 - x0);
                let vy = y0 + t * (y1 - y0);
                let left = 60.0 + ((vx - xmin) / (xmax - xmin).max(1e-6) * 550.0) as f32;
                let top = 220.0 - ((vy - ymin) / (ymax - ymin).max(1e-6) * 200.0) as f32;
                plot = plot.child(
                    div()
                        .absolute()
                        .left(px(left))
                        .top(px(top))
                        .w(px(4.))
                        .h(px(4.))
                        .rounded_full()
                        .bg(rgb(0x88c7c9)),
                );
            }
        }

        for (vx, vy, delta) in &points {
            let is_center = delta.abs() < 0.05;
            let left = 60.0 + ((*vx - xmin) / (xmax - xmin).max(1e-6) * 550.0) as f32;
            let top = 220.0 - ((*vy - ymin) / (ymax - ymin).max(1e-6) * 200.0) as f32;
            let sz = if is_center { 11.0 } else { 7.0 };
            let offset = sz / 2.0;
            plot = plot.child(
                div()
                    .absolute()
                    .left(px(left - offset))
                    .top(px(top - offset))
                    .w(px(sz))
                    .h(px(sz))
                    .rounded_full()
                    .bg(rgb(if is_center { RED_INK } else { TEAL })),
            );
            if is_center {
                plot = plot.child(
                    div()
                        .absolute()
                        .left(px((left + 8.0).min(520.0)))
                        .top(px((top - 16.0).max(6.0)))
                        .px_2()
                        .rounded_sm()
                        .bg(rgb(RED_BG))
                        .text_color(rgb(RED_INK))
                        .text_xs()
                        .font_weight(FontWeight::SEMIBOLD)
                        .child(localize_ui_str(&format!("★ 目前 ({vx:.1}%, {vy:.2})"))),
                );
            }
        }

        let mut jac_table = div()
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
                    .child(div().w(px(85.)).child(localize_ui_str("氧化物")))
                    .child(div().w(px(90.)).child(localize_ui_str("目前 mol%")))
                    .child(div().w(px(105.)).child("ΔE / +1mol%"))
                    .child(div().w(px(105.)).child("ΔTs / +1mol%"))
                    .child(div().w(px(115.)).child("ΔCTE / +1mol%"))
                    .child(div().w(px(100.)).child("ΔT_L / +1mol%"))
                    .child(div().flex_1().child(localize_ui_str("切換曲線"))),
            );

        for (i, row) in self.active_jacobian.iter().enumerate() {
            let ox_key = row.oxide.clone();
            jac_table = jac_table.child(
                div()
                    .flex()
                    .items_center()
                    .px_3()
                    .py_1()
                    .bg(rgb(if i % 2 == 0 { SURFACE } else { SURFACE_ALT }))
                    .border_b_1()
                    .border_color(rgb(LINE))
                    .text_xs()
                    .font_family("Consolas")
                    .child(
                        div()
                            .w(px(85.))
                            .font_weight(FontWeight::BOLD)
                            .child(row.oxide.clone()),
                    )
                    .child(div().w(px(90.)).child(format!("{:.1}%", row.base_mol)))
                    .child(
                        div()
                            .w(px(105.))
                            .text_color(rgb(if row.d_modulus >= 0.0 { TEAL } else { RED_INK }))
                            .child(format!("{:+.2} GPa", row.d_modulus)),
                    )
                    .child(
                        div()
                            .w(px(105.))
                            .text_color(rgb(if row.d_strain >= 0.0 { TEAL } else { RED_INK }))
                            .child(format!("{:+.1} °C", row.d_strain)),
                    )
                    .child(div().w(px(115.)).child(format!(
                        "{:+.2} (Δρ {:+.3})",
                        row.d_cte, row.d_density
                    )))
                    .child(div().w(px(100.)).child(format!("{:+.0} °C", row.d_liquidus)))
                    .child(div().flex_1().child(self.action_id(
                        format!("jac-sel-{}", row.oxide),
                        "繪製此軸",
                        self.sweep_oxide == row.oxide,
                        cx.listener(move |this, _, _, cx| {
                            this.sweep_oxide = ox_key.clone();
                            this.recompute_active(cx);
                        }),
                    ))),
            );
        }

        div()
            .flex()
            .flex_col()
            .gap_2()
            .child(card_div().child(ox_row).child(prop_row))
            .child(sub_heading_div(format!(
                "{} (mol%) 對 {} 敏感度 · 平均斜率：{:+.3} / +1 mol%",
                self.sweep_oxide, self.sweep_prop, slope_per_mol
            )))
            .child(plot)
            .child(sub_heading_div("全氧化物邊際斜率矩陣（以 SiO2 補償）"))
            .child(jac_table)
    }

    fn render_chart_2d_scatter(&self, cx: &mut Context<Self>) -> Div {
        let pair_presets: &[(&str, &str, &str)] = &[
            ("Al2O3 vs E", "Al2O3", "young_modulus"),
            ("RO/Al2O3 vs Ts", "ro/al2o3", "strain_point_c"),
            ("CTE vs E", "cte", "young_modulus"),
            ("密度 ρ vs 比模數", "density", "specific_modulus"),
            ("液相線 T_L vs Ts", "liquidus", "strain_point_c"),
        ];

        let mut preset_pair_row = div().flex().flex_wrap().gap_1().items_center();
        for (idx, &(lbl, xk, yk)) in pair_presets.iter().enumerate() {
            let xs = xk.to_string();
            let ys = yk.to_string();
            let active = self.scatter_x == xk && self.scatter_y == yk;
            preset_pair_row = preset_pair_row.child(self.action_id(
                format!("pair-preset-{idx}"),
                lbl,
                active,
                cx.listener(move |this, _, _, cx| {
                    this.scatter_x = xs.clone();
                    this.scatter_y = ys.clone();
                    cx.notify();
                }),
            ));
        }

        let pts = self.build_2d_scatter_points();
        let xmin = pts.iter().map(|p| p.x).fold(f64::INFINITY, f64::min);
        let xmax = pts.iter().map(|p| p.x).fold(f64::NEG_INFINITY, f64::max);
        let ymin = pts.iter().map(|p| p.y).fold(f64::INFINITY, f64::min);
        let ymax = pts.iter().map(|p| p.y).fold(f64::NEG_INFINITY, f64::max);
        let y_mid = 0.5 * (ymin + ymax);
        let x_mid = 0.5 * (xmin + xmax);

        let legend = div()
            .flex()
            .flex_wrap()
            .gap_2()
            .items_center()
            .child(badge_div("★ 目前配方", RED_BG, RED_INK))
            .child(badge_div("◆ 各廠基準 (C/N/A/AS/H)", BLUE_BG, BLUE_INK))
            .child(badge_div("● 逆向設計 PASS 候選", GREEN_BG, GREEN_INK));

        let mut plot = div()
            .relative()
            .w(px(640.))
            .h(px(300.))
            .rounded_md()
            .bg(rgb(SURFACE))
            .border_1()
            .border_color(rgb(LINE));

        for &(y_frac, y_val) in &[(0.08_f32, ymax), (0.50_f32, y_mid), (0.88_f32, ymin)] {
            let top_px = y_frac * 280.0;
            plot = plot
                .child(
                    div()
                        .absolute()
                        .left(px(58.))
                        .top(px(top_px))
                        .w(px(562.))
                        .h(px(1.))
                        .bg(rgb(LINE)),
                )
                .child(
                    div()
                        .absolute()
                        .left(px(4.))
                        .top(px(top_px - 7.0))
                        .text_xs()
                        .font_family("Consolas")
                        .text_color(rgb(MUTED))
                        .child(format!("{y_val:.2}")),
                );
        }

        for &(left_px, x_val) in &[(60.0_f32, xmin), (330.0_f32, x_mid), (585.0_f32, xmax)] {
            plot = plot.child(
                div()
                    .absolute()
                    .left(px(left_px))
                    .top(px(276.))
                    .text_xs()
                    .font_family("Consolas")
                    .text_color(rgb(MUTED))
                    .child(format!("{x_val:.2}")),
            );
        }

        for (idx, pt) in pts.iter().enumerate() {
            let left = 60.0 + ((pt.x - xmin) / (xmax - xmin).max(1e-6) * 545.0) as f32;
            let top = 252.0 - ((pt.y - ymin) / (ymax - ymin).max(1e-6) * 225.0) as f32;
            let (color, sz) = match pt.group {
                "ACTIVE" => (RED_INK, 12.0_f32),
                "BENCHMARK" => (BLUE_INK, 9.0_f32),
                "PASS_CAND" => (TEAL, 7.0_f32),
                _ => (0x94a3b8, 6.0_f32),
            };
            let picked = pt.comp.clone();
            plot = plot.child(
                div()
                    .id(format!("scatter-pt-{idx}-{}", pt.id))
                    .absolute()
                    .left(px(left - sz / 2.0))
                    .top(px(top - sz / 2.0))
                    .w(px(sz))
                    .h(px(sz))
                    .rounded_full()
                    .bg(rgb(color))
                    .cursor_pointer()
                    .on_click(cx.listener(move |this, _, window, cx| {
                        this.load_composition_into_workbench(&picked, window, cx);
                        cx.notify();
                    })),
            );
            if pt.group == "ACTIVE" || pt.group == "BENCHMARK" {
                plot = plot.child(
                    div()
                        .absolute()
                        .left(px((left + 7.0).min(565.0)))
                        .top(px((top - 8.0).max(4.0)))
                        .text_xs()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(rgb(color))
                        .child(pt.label.clone()),
                );
            }
        }

        div()
            .flex()
            .flex_col()
            .gap_2()
            .child(card_div().child(preset_pair_row).child(legend))
            .child(plot)
    }

    fn render_chart_dataset(&self, cx: &mut Context<Self>) -> Div {
        let cols = [
            "SiO2",
            "Al2O3",
            "B2O3",
            "MgO",
            "CaO",
            "density",
            "young_modulus",
            "strain_point_c",
            "cte",
        ];
        let cur_x = Self::value(&self.chart_x, cx);
        let cur_y = Self::value(&self.chart_y, cx);

        let mut x_bar = div()
            .flex()
            .flex_wrap()
            .gap_1()
            .items_center()
            .child(small_label_div("X 欄位："));
        for &c in &cols {
            let cs = c.to_string();
            x_bar = x_bar.child(self.action_id(
                format!("ds-x-{c}"),
                c,
                cur_x.eq_ignore_ascii_case(c),
                cx.listener(move |this, _, window, cx| {
                    this.chart_x
                        .update(cx, |s, cx| s.set_value(cs.clone(), window, cx));
                    cx.notify();
                }),
            ));
        }

        let mut y_bar = div()
            .flex()
            .flex_wrap()
            .gap_1()
            .items_center()
            .child(small_label_div("Y 欄位："));
        for &c in &cols {
            let cs = c.to_string();
            y_bar = y_bar.child(self.action_id(
                format!("ds-y-{c}"),
                c,
                cur_y.eq_ignore_ascii_case(c),
                cx.listener(move |this, _, window, cx| {
                    this.chart_y
                        .update(cx, |s, cx| s.set_value(cs.clone(), window, cx));
                    cx.notify();
                }),
            ));
        }

        let mut body = div()
            .flex()
            .flex_col()
            .gap_2()
            .child(card_div().child(x_bar).child(y_bar));

        if let Some(grid) = &self.grid {
            let x = Self::value(&self.chart_x, cx);
            let y = Self::value(&self.chart_y, cx);
            if let (Some(xi), Some(yi)) = (
                grid.columns.iter().position(|c| c.eq_ignore_ascii_case(&x)),
                grid.columns.iter().position(|c| c.eq_ignore_ascii_case(&y)),
            ) {
                let points: Vec<(f64, f64)> = grid
                    .rows
                    .iter()
                    .filter_map(|r| {
                        Some((
                            r.get(xi)?.parse::<f64>().ok()?,
                            r.get(yi)?.parse::<f64>().ok()?,
                        ))
                    })
                    .collect();
                if !points.is_empty() {
                    let xmin = points.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
                    let xmax = points.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
                    let ymin = points.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
                    let ymax = points.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
                    let mut plot = div()
                        .relative()
                        .w(px(640.))
                        .h(px(260.))
                        .rounded_md()
                        .bg(rgb(SURFACE))
                        .border_1()
                        .border_color(rgb(LINE));
                    for (vx, vy) in &points {
                        let left = 45.0 + ((*vx - xmin) / (xmax - xmin).max(1e-9) * 575.0) as f32;
                        let top = 235.0 - ((*vy - ymin) / (ymax - ymin).max(1e-9) * 215.0) as f32;
                        plot = plot.child(
                            div()
                                .absolute()
                                .left(px(left))
                                .top(px(top))
                                .w(px(6.))
                                .h(px(6.))
                                .rounded_full()
                                .bg(rgb(TEAL)),
                        );
                    }
                    body = body.child(plot);
                }
            }
        } else {
            body = body.child(self.primary_button(
                "btn-init-ds-chart",
                "載入資料表",
                cx.listener(|this, _, _, cx| this.bootstrap(cx)),
            ));
        }
        body
    }
}
