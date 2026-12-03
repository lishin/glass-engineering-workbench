use super::theme::*;
use super::{InspectorTab, Workbench};
use glass_engineering_workbench::domain::composition::classify_glass_family;
use gpui_kit::*;

impl Workbench {
    pub fn render_inspector(&self, cx: &mut Context<Self>) -> AnyElement {
        let pending = self.engine.pending_proposals();
        let pending_count = pending.len();

        let tab_bar = div()
            .flex()
            .gap_1()
            .p_1()
            .rounded_md()
            .bg(rgb(NAV_BG))
            .border_1()
            .border_color(rgb(LINE))
            .child(self.action_id(
                "insp-tab-summary",
                "配方摘要",
                self.inspector_tab == InspectorTab::Summary,
                cx.listener(|this, _, _, cx| {
                    this.inspector_tab = InspectorTab::Summary;
                    cx.notify();
                }),
            ))
            .child(self.action_id(
                "insp-tab-ai",
                if pending_count > 0 {
                    format!("AI 協作 ({pending_count})")
                } else {
                    "AI 協作".to_string()
                },
                self.inspector_tab == InspectorTab::AiHub,
                cx.listener(|this, _, _, cx| {
                    this.inspector_tab = InspectorTab::AiHub;
                    cx.notify();
                }),
            ));

        let mut inspector = div()
            .id("inspector-scroll")
            .w(px(276.))
            .flex_shrink_0()
            .h_full()
            .border_l_1()
            .border_color(rgb(LINE))
            .bg(rgb(SURFACE_ALT))
            .p_3()
            .overflow_y_scroll()
            .flex()
            .flex_col()
            .gap_2()
            .child(tab_bar);

        match self.inspector_tab {
            InspectorTab::Summary => {
                inspector = self.render_inspector_summary(inspector);
            }
            InspectorTab::AiHub => {
                inspector = self.render_inspector_ai_hub(inspector, cx);
            }
        }

        inspector.into_any_element()
    }

    fn render_inspector_summary(&self, mut inspector: Stateful<Div>) -> Stateful<Div> {
        inspector = inspector.child(sub_heading_div(self.ui(
            "活動配方即時摘要",
            "活动配方实时摘要",
            "Active Glass Summary",
        )));

        if let Some(glass) = &self.selected_glass {
            inspector = inspector
                .child(
                    div()
                        .text_sm()
                        .font_weight(FontWeight::BOLD)
                        .text_color(rgb(TEAL))
                        .child(format!("{} · {}", glass.id, glass.name)),
                )
                .child(chip_div(classify_glass_family(&self.active_mol)));

            let mut comp_box = div()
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
                        .px_2()
                        .py_1()
                        .border_b_1()
                        .border_color(rgb(LINE))
                        .text_xs()
                        .font_weight(FontWeight::SEMIBOLD)
                        .child(div().w(px(62.)).child(localize_ui_str("氧化物")))
                        .child(div().w(px(76.)).child("mol%"))
                        .child(div().flex_1().child("wt%")),
                );

            for mol_c in &self.active_mol {
                let wt_amt = self
                    .active_wt
                    .iter()
                    .find(|w| w.oxide == mol_c.oxide)
                    .map_or(0.0, |w| w.amount);
                let mol_txt = if (mol_c.amount - mol_c.amount.round()).abs() < 0.01 {
                    format!("{:.0}%", mol_c.amount.round())
                } else {
                    format!("{:.1}%", mol_c.amount)
                };
                comp_box = comp_box.child(
                    div()
                        .flex()
                        .px_2()
                        .py_1()
                        .border_b_1()
                        .border_color(rgb(LINE))
                        .text_xs()
                        .font_family("Consolas")
                        .child(
                            div()
                                .w(px(62.))
                                .font_weight(FontWeight::SEMIBOLD)
                                .child(mol_c.oxide.clone()),
                        )
                        .child(
                            div()
                                .w(px(76.))
                                .text_color(rgb(TEAL))
                                .font_weight(FontWeight::SEMIBOLD)
                                .child(mol_txt),
                        )
                        .child(div().flex_1().child(format!("{wt_amt:.1}%"))),
                );
            }
            inspector = inspector.child(comp_box);

            if let Some(p) = &self.active_prediction {
                let fto_risk = self
                    .active_fto
                    .as_ref()
                    .map_or(0, |f| f.high_risk_count + f.watch_count);
                inspector = inspector
                    .child(
                        div()
                            .p_2()
                            .rounded_md()
                            .bg(rgb(SURFACE))
                            .border_1()
                            .border_color(rgb(LINE))
                            .flex()
                            .flex_col()
                            .gap_1()
                            .text_xs()
                            .font_family("Consolas")
                            .child(format!("Model  : {}", self.active_model_id))
                            .child(format!("E      : {:.2} ± {:.2} GPa", p.young_modulus, p.uncertainty))
                            .child(format!("Ts     : {:.1} °C", p.strain_point_c))
                            .child(format!("CTE    : {:.2} ×10⁻⁷", p.cte))
                            .child(format!("ρ      : {:.3} g/cm³", p.density))
                            .child(format!("TL     : {:.0} °C", p.liquidus))
                            .child(format!("RO/Al  : {:.3}", p.features.ro_over_al2o3_mol)),
                    )
                    .child(if fto_risk == 0 {
                        badge_div("✓ FTO 零高風險 (Safe)", GREEN_BG, GREEN_INK)
                    } else {
                        badge_div(format!("⚠ FTO 風險/觀察: {fto_risk} 篇"), RED_BG, RED_INK)
                    });
            }
        }

        if let Some(row) = &self.selected_row {
            let mut row_box = div()
                .p_2()
                .rounded_md()
                .border_1()
                .border_color(rgb(LINE))
                .bg(rgb(SURFACE))
                .flex()
                .flex_col()
                .gap_1()
                .child(sub_heading_div("選取之資料列"));
            for (i, value) in row.iter().take(12).enumerate() {
                let col_name = self
                    .sql_result
                    .as_ref()
                    .or(self.grid.as_ref())
                    .and_then(|g| g.columns.get(i))
                    .map_or("Col", String::as_str);
                row_box = row_box.child(
                    div()
                        .text_xs()
                        .font_family("Consolas")
                        .child(format!("{col_name}: {value}")),
                );
            }
            inspector = inspector.child(row_box);
        }

        inspector
    }

    fn render_inspector_ai_hub(
        &self,
        mut inspector: Stateful<Div>,
        cx: &mut Context<Self>,
    ) -> Stateful<Div> {
        let rev = self.engine.rev();
        let (undo_d, redo_d) = self.engine.undo_redo_depth();
        let policy = format!("{:?}", self.engine.policy());
        let port = self.engine.port();
        let proposals = self.engine.pending_proposals();
        let jobs = self.engine.jobs_snapshot();
        let events = self.engine.recent_events(12);

        inspector = inspector.child(
            card_div()
                .child(sub_heading_div("Engine 控制核心"))
                .child(
                    div()
                        .text_xs()
                        .font_family("Consolas")
                        .text_color(rgb(INK))
                        .flex()
                        .flex_col()
                        .gap_1()
                        .child(format!("Rev     : #{rev}"))
                        .child(format!("Policy  : {policy}"))
                        .child(format!("HTTP/MCP: 127.0.0.1:{port}"))
                        .child(format!("Undo/Redo: {undo_d} / {redo_d}")),
                ),
        );

        // Pending Proposals Queue
        let mut prop_card = card_div().child(sub_heading_div(format!(
            "待核准 AI 提案 ({})",
            proposals.len()
        )));
        if proposals.is_empty() {
            prop_card = prop_card.child(small_label_div("目前無待核准的 AI 寫入或刪除提案"));
        } else {
            for p in proposals {
                let pid_ok = p.proposal_id;
                let pid_no = p.proposal_id;
                prop_card = prop_card.child(
                    div()
                        .p_2()
                        .rounded_sm()
                        .bg(rgb(AMBER_BG))
                        .border_1()
                        .border_color(rgb(LINE))
                        .flex()
                        .flex_col()
                        .gap_1()
                        .child(
                            div()
                                .text_xs()
                                .font_weight(FontWeight::BOLD)
                                .text_color(rgb(AMBER_INK))
                                .child(format!("#{} {} ({})", p.proposal_id, p.action, p.actor)),
                        )
                        .child(
                            div()
                                .text_xs()
                                .text_color(rgb(INK))
                                .child(p.summary.clone()),
                        )
                        .child(
                            div()
                                .flex()
                                .gap_1()
                                .child(self.action_id(
                                    format!("hub-approve-{pid_ok}"),
                                    "✓ 核准",
                                    true,
                                    cx.listener(move |this, _, _, cx| {
                                        this.approve_proposal_by_id(pid_ok, cx);
                                    }),
                                ))
                                .child(self.action_id(
                                    format!("hub-reject-{pid_no}"),
                                    "✗ 駁回",
                                    false,
                                    cx.listener(move |this, _, _, cx| {
                                        this.reject_proposal_by_id(pid_no, cx);
                                    }),
                                )),
                        ),
                );
            }
        }
        inspector = inspector.child(prop_card);

        // Background Jobs
        let active_jobs: Vec<_> = jobs.into_iter().take(5).collect();
        if !active_jobs.is_empty() {
            let mut job_card = card_div().child(sub_heading_div("背景工作 (Jobs)"));
            for j in active_jobs {
                let jid = j.job_id.clone();
                let is_running = !j.state.is_final();
                job_card = job_card.child(
                    div()
                        .p_2()
                        .rounded_sm()
                        .bg(rgb(SURFACE_ALT))
                        .border_1()
                        .border_color(rgb(LINE))
                        .flex()
                        .flex_col()
                        .gap_1()
                        .child(
                            div()
                                .text_xs()
                                .font_family("Consolas")
                                .child(format!("{} · {:?}", j.action, j.state)),
                        )
                        .children(is_running.then(|| {
                            self.action_id(
                                format!("hub-cancel-job-{jid}"),
                                "取消並回滾",
                                false,
                                cx.listener(move |this, _, _, cx| {
                                    this.cancel_job_via_ui(&jid, cx);
                                }),
                            )
                        })),
                );
            }
            inspector = inspector.child(job_card);
        }

        // Live Audit Event Stream
        let mut ev_card = card_div().child(sub_heading_div("即時協作稽核流 (Audit)"));
        if events.is_empty() {
            ev_card = ev_card.child(small_label_div("尚無操作紀錄"));
        } else {
            for ev in events {
                ev_card = ev_card.child(
                    div()
                        .py_1()
                        .border_b_1()
                        .border_color(rgb(LINE))
                        .flex()
                        .flex_col()
                        .child(
                            div()
                                .text_xs()
                                .font_family("Consolas")
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(rgb(TEAL))
                                .child(format!("r{} · {} · {}", ev.rev, ev.actor, ev.action)),
                        )
                        .child(
                            div()
                                .text_xs()
                                .text_color(rgb(MUTED))
                                .child(ev.summary),
                        ),
                );
            }
        }
        inspector = inspector.child(ev_card);

        inspector
    }
}
