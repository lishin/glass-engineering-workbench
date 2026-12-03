use super::theme::*;
use super::{Page, Workbench, candidate_passes_target, candidate_to_composition};
use glass_engineering_workbench::domain::composition::format_components;
use gpui_kit::component::input::Input;
use gpui_kit::*;

impl Workbench {
    pub fn render_design(&self, cx: &mut Context<Self>) -> AnyElement {
        let scenario_row = div()
            .flex()
            .flex_wrap()
            .gap_1()
            .items_center()
            .child(small_label_div("目標範本："))
            .child(self.action_id(
                "target-preset-asi",
                "a-Si 無鹼 (E≥73, Ts≥665, CTE≤34)",
                false,
                cx.listener(|this, _, window, cx| {
                    this.target_e_input
                        .update(cx, |s, cx| s.set_value("73.0", window, cx));
                    this.target_ts_input
                        .update(cx, |s, cx| s.set_value("665", window, cx));
                    this.target_cte_input
                        .update(cx, |s, cx| s.set_value("34.0", window, cx));
                    this.target_tl_input
                        .update(cx, |s, cx| s.set_value("1200", window, cx));
                    this.run_inverse_design(cx);
                }),
            ))
            .child(self.action_id(
                "target-preset-ltps",
                "LTPS 高應變 (E≥78, Ts≥705, CTE≤38)",
                false,
                cx.listener(|this, _, window, cx| {
                    this.target_e_input
                        .update(cx, |s, cx| s.set_value("78.0", window, cx));
                    this.target_ts_input
                        .update(cx, |s, cx| s.set_value("705", window, cx));
                    this.target_cte_input
                        .update(cx, |s, cx| s.set_value("38.0", window, cx));
                    this.target_tl_input
                        .update(cx, |s, cx| s.set_value("1230", window, cx));
                    this.run_inverse_design(cx);
                }),
            ))
            .child(self.action_id(
                "target-preset-hm",
                "高模數次世代 (E≥80, Ts≥715, CTE≤36)",
                false,
                cx.listener(|this, _, window, cx| {
                    this.target_e_input
                        .update(cx, |s, cx| s.set_value("80.0", window, cx));
                    this.target_ts_input
                        .update(cx, |s, cx| s.set_value("715", window, cx));
                    this.target_cte_input
                        .update(cx, |s, cx| s.set_value("36.0", window, cx));
                    this.target_tl_input
                        .update(cx, |s, cx| s.set_value("1240", window, cx));
                    this.run_inverse_design(cx);
                }),
            ));

        let target_controls = card_div()
            .child(scenario_row)
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap_2()
                    .items_end()
                    .child(
                        div()
                            .w(px(130.))
                            .child(small_label_div("最低模數 E (GPa)"))
                            .child(Input::new(&self.target_e_input)),
                    )
                    .child(
                        div()
                            .w(px(130.))
                            .child(small_label_div("最低應變點 Ts (°C)"))
                            .child(Input::new(&self.target_ts_input)),
                    )
                    .child(
                        div()
                            .w(px(130.))
                            .child(small_label_div("最高 CTE (×10^-7)"))
                            .child(Input::new(&self.target_cte_input)),
                    )
                    .child(
                        div()
                            .w(px(130.))
                            .child(small_label_div("最高液相線 T_L (°C)"))
                            .child(Input::new(&self.target_tl_input)),
                    )
                    .child(self.action_id(
                        "toggle-fto-req",
                        if self.target.require_fto_clear {
                            "☑ FTO 零高風險"
                        } else {
                            "☐ 不限 FTO"
                        },
                        self.target.require_fto_clear,
                        cx.listener(|this, _, _, cx| {
                            this.target.require_fto_clear = !this.target.require_fto_clear;
                            this.run_inverse_design(cx);
                        }),
                    ))
                    .child(self.primary_button(
                        "btn-run-inverse",
                        "🚀 篩選最佳整數候選配方",
                        cx.listener(|this, _, _, cx| this.run_inverse_design(cx)),
                    )),
            );

        let mut list = div()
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
                    .child(div().w(px(72.)).child(localize_ui_str("代號")))
                    .child(div().w(px(230.)).child(localize_ui_str("整數組成 (mol%)")))
                    .child(div().w(px(220.)).child(localize_ui_str("預測物性 (E / Ts / CTE / ρ)")))
                    .child(div().w(px(90.)).child(localize_ui_str("達標狀態")))
                    .child(div().flex_1().child(localize_ui_str("操作"))),
            );

        for (i, c) in self.candidates.iter().take(35).enumerate() {
            let picked = candidate_to_composition(c);
            let pass = candidate_passes_target(c, &self.target);

            list = list.child(
                div()
                    .id(format!("cand-row-{}", c.name))
                    .flex()
                    .items_center()
                    .px_3()
                    .py_2()
                    .bg(rgb(if i % 2 == 0 { SURFACE } else { SURFACE_ALT }))
                    .border_b_1()
                    .border_color(rgb(LINE))
                    .text_xs()
                    .child(
                        div()
                            .w(px(72.))
                            .font_weight(FontWeight::BOLD)
                            .text_color(rgb(TEAL))
                            .child(c.name.clone()),
                    )
                    .child(
                        div()
                            .w(px(230.))
                            .font_family("Consolas")
                            .child(format_components(&c.components)),
                    )
                    .child(
                        div()
                            .w(px(220.))
                            .font_family("Consolas")
                            .child(format!(
                                "E={:.1} | Ts={:.0}°C | CTE={:.1} | ρ={:.2}",
                                c.prediction.young_modulus,
                                c.prediction.strain_point_c,
                                c.prediction.cte,
                                c.prediction.density
                            )),
                    )
                    .child(div().w(px(90.)).child(if pass {
                        badge_div("PASS 達標", GREEN_BG, GREEN_INK)
                    } else {
                        badge_div("NEAR 接近", AMBER_BG, AMBER_INK)
                    }))
                    .child(
                        div().flex_1().flex().gap_2().child(self.action_id(
                            format!("load-cand-{}", c.name),
                            "載入至工作台",
                            false,
                            cx.listener(move |this, _, window, cx| {
                                this.load_composition_into_workbench(&picked, window, cx);
                                this.page = Page::Workbench;
                                cx.notify();
                            }),
                        )),
                    ),
            );
        }

        div()
            .flex()
            .flex_col()
            .gap_3()
            .child(section_title_div("多目標逆向設計與 FTO 安全區搜尋"))
            .child(target_controls)
            .child(list)
            .into_any_element()
    }
}
