pub mod charts;
pub mod data_compare;
pub mod design;
pub mod inspector;
pub mod patents_models;
pub mod sources;
pub mod theme;
pub mod workbench;

use self::theme::*;
use glass_engineering_workbench::{
    db::{DatabaseService, Dataset, QueryPage, SourceInfo},
    domain::{
        composition::{
            Basis, COMMERCIAL_PRESETS, Component, Composition, adjust_oxide, anonymize_text,
            convert, format_components, parse_components, round_components_to_integers,
        },
        design::{
            BUILTIN_MODEL_ID, Candidate, CustomTrainedModel, FtoSummaryReport, OxideSensitivityRow,
            PatentClaimRecord, Prediction, SensitivityPoint, Target, compute_oxide_jacobian,
            evaluate_fto_with_custom, extract_metric, generate_candidates_with_context,
            predict_with_model, sweep_oxide_sensitivity, train_custom_model_with_source,
        },
        experiment::Experiment,
    },
    i18n::{Language, tr, translations},
    services::{
        ai_bridge::{build_snapshot_from_parts, load_bridge_snapshot},
        batch::{BatchConfig, BatchLine, calculate_batch_configured},
        engine::{Engine, Event, EventKind},
    },
};
use gpui_kit::component::input::InputState;
use gpui_kit::*;
use serde_json::{Value, json};
use std::{collections::HashMap, sync::Arc};

pub fn candidate_passes_target(c: &Candidate, target: &Target) -> bool {
    let p = &c.prediction;
    p.young_modulus >= target.min_modulus
        && p.strain_point_c >= target.min_strain_point
        && p.cte <= target.max_cte
        && p.liquidus <= target.max_liquidus
        && (!target.require_fto_clear || c.fto_high_risk_count == 0)
}

pub fn candidate_to_composition(c: &Candidate) -> Composition {
    Composition {
        id: c.name.clone(),
        name: format!("{} (逆向優化候選)", c.name),
        source: "Inverse Design Engine".into(),
        source_kind: "synthetic".into(),
        basis: Basis::Mol,
        components: c.components.clone(),
        density: Some(c.prediction.density),
        young_modulus: Some(c.prediction.young_modulus),
        strain_point: Some(c.prediction.strain_point_c),
        cte: Some(c.prediction.cte),
        liquidus: Some(c.prediction.liquidus),
        notes: c.key_safe_harbor.clone(),
        patent_id: None,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Page {
    Workbench,
    Design,
    Visualization,
    PatentsAndModels,
    DataAndCompare,
    DataSources,
}

impl Page {
    pub const ALL: [Self; 6] = [
        Self::Workbench,
        Self::Design,
        Self::Visualization,
        Self::PatentsAndModels,
        Self::DataAndCompare,
        Self::DataSources,
    ];

    pub fn id_str(self) -> &'static str {
        match self {
            Self::Workbench => "workbench",
            Self::Design => "design",
            Self::Visualization => "visualization",
            Self::PatentsAndModels => "patents-models",
            Self::DataAndCompare => "data-compare",
            Self::DataSources => "data-sources",
        }
    }

    pub fn label(self, lang: Language) -> &'static str {
        match (self, lang) {
            (Self::Workbench, Language::ZhTw) => "1. 配方與預測",
            (Self::Workbench, Language::ZhCn) => "1. 配方与预测",
            (Self::Workbench, Language::Ja) => "1. 配合と予測",
            (Self::Workbench, _) => "1. Formula & Predict",

            (Self::Design, Language::ZhTw) => "2. 逆向設計",
            (Self::Design, Language::ZhCn) => "2. 逆向设计",
            (Self::Design, Language::Ja) => "2. 逆設計",
            (Self::Design, _) => "2. Inverse Design",

            (Self::Visualization, Language::ZhTw) => "3. 視覺化探索",
            (Self::Visualization, Language::ZhCn) => "3. 可视化探索",
            (Self::Visualization, Language::Ja) => "3. 可視化",
            (Self::Visualization, _) => "3. Visualization",

            (Self::PatentsAndModels, Language::ZhTw) => "4. 專利與模型",
            (Self::PatentsAndModels, Language::ZhCn) => "4. 专利与模型",
            (Self::PatentsAndModels, Language::Ja) => "4. 特許とモデル",
            (Self::PatentsAndModels, _) => "4. Patents & Models",

            (Self::DataAndCompare, Language::ZhTw) => "5. 數據與比較",
            (Self::DataAndCompare, Language::ZhCn) => "5. 数据与比较",
            (Self::DataAndCompare, Language::Ja) => "5. データと比較",
            (Self::DataAndCompare, _) => "5. Data & Compare",

            (Self::DataSources, Language::ZhTw) => "6. 資料來源",
            (Self::DataSources, Language::ZhCn) => "6. 数据来源",
            (Self::DataSources, Language::Ja) => "6. データソース",
            (Self::DataSources, _) => "6. Data Sources",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum WorkbenchSubTab {
    Properties,
    FtoScan,
    BatchRecipe,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum FtoFilter {
    All,
    RiskAndBorderline,
    BrandC,
    BrandN,
    BrandA,
    BrandAS,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ChartMode {
    Sensitivity1D,
    Scatter2D,
    DatasetPlot,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum InspectorTab {
    Summary,
    AiHub,
}

#[derive(Clone)]
pub struct ScatterPoint2D {
    pub id: String,
    pub label: String,
    pub group: &'static str,
    pub x: f64,
    pub y: f64,
    pub comp: Composition,
}

#[allow(dead_code)]
pub enum JobResult {
    Bootstrapped {
        datasets: Vec<Dataset>,
        compositions: Vec<Composition>,
        custom_patents: Vec<PatentClaimRecord>,
        trained_models: Vec<CustomTrainedModel>,
        active_model_id: String,
        grid: Option<QueryPage>,
        selected_dataset: Option<Dataset>,
    },
    Imported(Dataset),
    Datasets(Vec<Dataset>),
    Grid(QueryPage),
    Sql(QueryPage),
    Compositions(Vec<Composition>),
    SavedQueries(Vec<(String, String)>),
    Experiments(Vec<Experiment>),
    Done(String),
}

#[allow(dead_code)]
pub struct Workbench {
    pub db: DatabaseService,
    pub engine: Arc<Engine>,
    pub engine_rx: std::sync::mpsc::Receiver<Event>,
    pub pending_ai_pull: bool,
    pub pending_store_refresh: bool,
    pub last_ai_updated_at: String,
    pub last_synced_spec: String,
    pub last_synced_id: String,
    pub last_synced_name: String,

    pub language: Language,
    pub words: HashMap<String, String>,
    pub page: Page,
    pub wb_tab: WorkbenchSubTab,
    pub fto_filter: FtoFilter,
    pub chart_mode: ChartMode,
    pub inspector_tab: InspectorTab,
    pub input_basis: Basis,
    pub oxide_step: f64,
    pub batch_cfg: BatchConfig,
    pub busy: bool,
    pub message: String,

    pub active_model_id: String,
    pub training_source: String,
    pub trained_models: Vec<CustomTrainedModel>,
    pub custom_patents: Vec<PatentClaimRecord>,
    /// Claim sets the FTO scan uses besides the built-in ones (ingested + active patent sources).
    pub scan_patents: Vec<PatentClaimRecord>,
    pub sources: Vec<SourceInfo>,
    pub src_selected: Option<String>,
    /// `auto`, `glass` or `patent`.
    pub src_kind: String,
    /// `none`, `mol%` or `wt%`.
    pub src_basis: String,
    pub src_id_input: Entity<InputState>,
    pub src_name_input: Entity<InputState>,
    pub src_file_input: Entity<InputState>,
    /// Import of a neural network trained elsewhere (Patents & Models page).
    pub net_id_input: Entity<InputState>,
    pub net_file_input: Entity<InputState>,

    pub active_wt: Vec<Component>,
    pub active_mol: Vec<Component>,
    pub active_prediction: Option<Prediction>,
    pub active_fto: Option<FtoSummaryReport>,
    pub active_batch: Vec<BatchLine>,
    pub active_jacobian: Vec<OxideSensitivityRow>,

    pub sweep_oxide: String,
    pub sweep_prop: String,
    pub sweep_points: Vec<SensitivityPoint>,
    pub scatter_x: String,
    pub scatter_y: String,

    pub target: Target,
    pub target_e_input: Entity<InputState>,
    pub target_ts_input: Entity<InputState>,
    pub target_cte_input: Entity<InputState>,
    pub target_tl_input: Entity<InputState>,

    pub patent_id_input: Entity<InputState>,
    pub patent_brand_input: Entity<InputState>,
    pub patent_file_input: Entity<InputState>,
    pub patent_text_input: Entity<InputState>,
    pub model_id_input: Entity<InputState>,
    pub model_name_input: Entity<InputState>,

    pub db_prop_e: Entity<InputState>,
    pub db_prop_ts: Entity<InputState>,
    pub db_prop_cte: Entity<InputState>,
    pub db_prop_rho: Entity<InputState>,
    pub db_prop_tl: Entity<InputState>,

    pub datasets: Vec<Dataset>,
    pub selected_dataset: Option<Dataset>,
    pub grid: Option<QueryPage>,
    pub grid_page: usize,
    pub compositions: Vec<Composition>,
    pub selected_glass: Option<Composition>,
    pub compare_ids: Vec<String>,
    pub sql_result: Option<QueryPage>,
    pub saved_queries: Vec<(String, String)>,
    pub experiments: Vec<Experiment>,
    pub candidates: Vec<Candidate>,

    pub import_path: Entity<InputState>,
    pub sql: Entity<InputState>,
    pub export_path: Entity<InputState>,
    pub query_name: Entity<InputState>,
    pub comp_id: Entity<InputState>,
    pub comp_name: Entity<InputState>,
    pub comp_parts: Entity<InputState>,
    pub filter_column: Entity<InputState>,
    pub filter_operator: Entity<InputState>,
    pub filter_value: Entity<InputState>,
    pub chart_x: Entity<InputState>,
    pub chart_y: Entity<InputState>,
    pub exp_glass: Entity<InputState>,
    pub exp_property: Entity<InputState>,
    pub exp_value: Entity<InputState>,
    pub exp_unit: Entity<InputState>,
    pub exp_method: Entity<InputState>,

    pub selected_row: Option<Vec<String>>,
    pub root_focus: FocusHandle,
    pub sort: Option<(String, bool)>,
}

impl Workbench {
    pub fn new(
        window: &mut Window,
        cx: &mut Context<Self>,
        db: DatabaseService,
        engine: Arc<Engine>,
    ) -> Self {
        let mut input = |value: &str, cx: &mut Context<Self>| {
            cx.new(|cx| InputState::new(window, cx).default_value(value))
        };
        let language = std::fs::read_to_string(db.path.with_extension("language"))
            .ok()
            .and_then(|s| Language::from_code(s.trim()))
            .unwrap_or(Language::ZhTw);
        set_active_ui_lang(language);

        let default_preset = &COMMERCIAL_PRESETS[0];
        let default_mol_str = default_preset.spec;

        let active_model_id = db.get_active_model_id();
        let trained_models = db.trained_models().unwrap_or_default();
        let custom_patents = db.custom_patents().unwrap_or_default();
        db.apply_scan_scope();
        let scan_patents = db.scan_patents().unwrap_or_default();
        let sources = db.list_sources(None).unwrap_or_default();
        let active_custom = trained_models
            .iter()
            .find(|m| m.model_id == active_model_id);

        let target = Target::default();
        let candidates =
            generate_candidates_with_context(&target, 120, active_custom, &scan_patents);

        // GEW_START_PAGE=<page id> (workbench, design, visualization, patents-models,
        // data-compare, data-sources) opens that page first.
        let start_page = std::env::var("GEW_START_PAGE")
            .ok()
            .and_then(|v| Page::ALL.into_iter().find(|p| p.id_str() == v.trim()))
            .unwrap_or(Page::Workbench);
        let mut app = Self {
            db,
            engine_rx: engine.subscribe(),
            engine,
            pending_ai_pull: false,
            pending_store_refresh: false,
            last_ai_updated_at: String::new(),
            last_synced_spec: String::new(),
            last_synced_id: String::new(),
            last_synced_name: String::new(),

            language,
            words: translations(language),
            page: start_page,
            wb_tab: WorkbenchSubTab::Properties,
            fto_filter: FtoFilter::All,
            chart_mode: ChartMode::Sensitivity1D,
            inspector_tab: InspectorTab::Summary,
            input_basis: Basis::Mol,
            oxide_step: 1.0,
            batch_cfg: BatchConfig {
                glass_mass_kg: 0.5,
                b2o3_retention: 0.95,
                ..BatchConfig::default()
            },
            busy: false,
            message: "Ready".into(),

            active_model_id,
            training_source: "patents_and_lab".into(),
            trained_models,
            custom_patents,
            scan_patents,
            sources,
            src_selected: None,
            src_kind: "auto".into(),
            src_basis: "none".into(),
            src_id_input: input("my-glasses", cx),
            src_name_input: input("", cx),
            src_file_input: input("", cx),
            net_id_input: input("my-network", cx),
            net_file_input: input("", cx),

            active_wt: Vec::new(),
            active_mol: Vec::new(),
            active_prediction: None,
            active_fto: None,
            active_batch: Vec::new(),
            active_jacobian: Vec::new(),

            sweep_oxide: "Al2O3".into(),
            sweep_prop: "young_modulus".into(),
            sweep_points: Vec::new(),
            scatter_x: "Al2O3".into(),
            scatter_y: "young_modulus".into(),

            target_e_input: input(&format!("{:.1}", target.min_modulus), cx),
            target_ts_input: input(&format!("{:.0}", target.min_strain_point), cx),
            target_cte_input: input(&format!("{:.1}", target.max_cte), cx),
            target_tl_input: input(&format!("{:.0}", target.max_liquidus), cx),
            target,

            patent_id_input: input("US12999888B2", cx),
            patent_brand_input: input("C", cx),
            patent_file_input: input("", cx),
            patent_text_input: input(
                "Claim 1 (mol%): SiO2: 64-72, Al2O3: 13-18, B2O3: 1-6, MgO: 4-9, CaO: 3-8, RO/Al2O3: 0.70-1.05 | Ex1: SiO2:67, Al2O3:16, B2O3:4, MgO:6, CaO:5, SrO:2, E:81.5, Ts:722, CTE:33.4, density:2.48, TL:1205",
                cx,
            ),
            model_id_input: input("custom_glass_v1", cx),
            model_name_input: input("自訓玻璃物性模型 v1", cx),

            db_prop_e: input("", cx),
            db_prop_ts: input("", cx),
            db_prop_cte: input("", cx),
            db_prop_rho: input("", cx),
            db_prop_tl: input("", cx),

            datasets: Vec::new(),
            selected_dataset: None,
            grid: None,
            grid_page: 0,
            compositions: Vec::new(),
            selected_glass: None,
            compare_ids: vec!["AF-REF-1".into(), "AF-REF-2".into(), "LP-REF-1".into()],
            sql_result: None,
            saved_queries: Vec::new(),
            experiments: Vec::new(),
            candidates,

            import_path: input("", cx),
            sql: input(
                "SELECT glass_id, patent_id, SiO2, Al2O3, B2O3, MgO, CaO, young_modulus, strain_point_c, cte, density FROM composition_properties WHERE Al2O3 > 14 AND young_modulus IS NOT NULL ORDER BY young_modulus DESC LIMIT 15",
                cx,
            ),
            export_path: input("glass_query_export.csv", cx),
            query_name: input("高模數配方排行", cx),
            comp_id: input(default_preset.code, cx),
            comp_name: input(default_preset.label, cx),
            comp_parts: input(default_mol_str, cx),
            filter_column: input("Al2O3", cx),
            filter_operator: input(">", cx),
            filter_value: input("14", cx),
            chart_x: input("Al2O3", cx),
            chart_y: input("young_modulus", cx),
            exp_glass: input(default_preset.code, cx),
            exp_property: input("young_modulus", cx),
            exp_value: input("74.0", cx),
            exp_unit: input("GPa", cx),
            exp_method: input("Ultrasonic Pulse-Echo", cx),

            selected_row: None,
            root_focus: cx.focus_handle(),
            sort: None,
        };

        app.recompute_active(cx);
        app
    }

    pub fn t(&self, key: &str) -> String {
        tr(&self.words, key).into()
    }

    pub fn ui(&self, zh_tw: &str, zh_cn: &str, en: &str) -> String {
        match self.language {
            Language::ZhTw => zh_tw.to_string(),
            Language::ZhCn => zh_cn.to_string(),
            Language::En => en.to_string(),
            // Japanese has no hand-written pair: run the zh-TW text through the phrase table.
            Language::Ja => localize_ui_str(zh_tw),
        }
    }

    pub fn value(input: &Entity<InputState>, cx: &Context<Self>) -> String {
        input.read(cx).value().to_string()
    }

    pub fn current_custom_model(&self) -> Option<&CustomTrainedModel> {
        if self.active_model_id == BUILTIN_MODEL_ID {
            None
        } else {
            self.trained_models
                .iter()
                .find(|m| m.model_id == self.active_model_id)
        }
    }

    pub fn action_id(
        &self,
        id: impl Into<SharedString>,
        label: impl Into<SharedString>,
        active: bool,
        click: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
    ) -> impl IntoElement {
        let id_s: SharedString = id.into();
        let raw_lbl: SharedString = label.into();
        let lbl_s: SharedString = localize_ui_str(raw_lbl.as_ref()).into();
        div()
            .id(id_s)
            .px_2()
            .py_1()
            .rounded_sm()
            .border_1()
            .border_color(rgb(if active { TEAL } else { LINE_STRONG }))
            .bg(rgb(if active { TEAL } else { SURFACE }))
            .text_color(rgb(if active { SURFACE } else { TEAL }))
            .text_xs()
            .font_weight(if active {
                FontWeight::SEMIBOLD
            } else {
                FontWeight::NORMAL
            })
            .cursor_pointer()
            .on_click(click)
            .child(lbl_s)
    }

    pub fn primary_button(
        &self,
        id: impl Into<SharedString>,
        label: impl Into<SharedString>,
        click: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
    ) -> impl IntoElement {
        self.action_id(id, label, true, click)
    }

    pub fn recompute_active(&mut self, cx: &mut Context<Self>) {
        let id = Self::value(&self.comp_id, cx);
        let name = Self::value(&self.comp_name, cx);
        let spec = Self::value(&self.comp_parts, cx);

        self.last_synced_id = id.clone();
        self.last_synced_name = name.clone();
        self.last_synced_spec = spec.clone();

        match parse_components(&spec) {
            Ok(norm_parts) => {
                let (wt_parts, mol_parts) = match self.input_basis {
                    Basis::Wt => {
                        let mol = convert(&norm_parts, Basis::Wt, Basis::Mol)
                            .unwrap_or_else(|_| norm_parts.clone());
                        (norm_parts, mol)
                    }
                    Basis::Mol => {
                        let wt = convert(&norm_parts, Basis::Mol, Basis::Wt)
                            .unwrap_or_else(|_| norm_parts.clone());
                        (wt, norm_parts)
                    }
                };

                let custom_mod = self.current_custom_model().cloned();
                let pred = predict_with_model(&mol_parts, Basis::Mol, custom_mod.as_ref());
                let fto = evaluate_fto_with_custom(
                    &mol_parts,
                    Basis::Mol,
                    &pred,
                    &self.scan_patents,
                );
                let batch =
                    calculate_batch_configured(&wt_parts, &self.batch_cfg).unwrap_or_default();
                let sweep =
                    sweep_oxide_sensitivity(&mol_parts, Basis::Mol, &self.sweep_oxide, 4.0, 17);
                let jacobian = compute_oxide_jacobian(&mol_parts, Basis::Mol);

                let active_comp = Composition {
                    id: if id.trim().is_empty() {
                        "ACTIVE-01".into()
                    } else {
                        anonymize_text(id.trim())
                    },
                    name: if name.trim().is_empty() {
                        "Active Formula".into()
                    } else {
                        anonymize_text(name.trim())
                    },
                    source: "Workbench Active".into(),
                    source_kind: "active".into(),
                    basis: self.input_basis,
                    components: match self.input_basis {
                        Basis::Wt => wt_parts.clone(),
                        Basis::Mol => mol_parts.clone(),
                    },
                    density: Some(pred.density),
                    young_modulus: Some(pred.young_modulus),
                    strain_point: Some(pred.strain_point_c),
                    cte: Some(pred.cte),
                    liquidus: Some(pred.liquidus),
                    notes: format!(
                        "Model={} · E={:.1} GPa · Ts={:.0}°C · CTE={:.1} · FTO Risk={}",
                        self.active_model_id,
                        pred.young_modulus,
                        pred.strain_point_c,
                        pred.cte,
                        fto.high_risk_count + fto.watch_count
                    ),
                    patent_id: None,
                };

                if let Ok((snap, _)) = build_snapshot_from_parts(
                    &active_comp.id,
                    &active_comp.name,
                    &mol_parts,
                    Basis::Mol,
                    self.batch_cfg,
                    "GUI-Workbench",
                    "Updated in GUI",
                    custom_mod.as_ref(),
                    &self.scan_patents,
                ) {
                    self.last_ai_updated_at = snap.updated_at.clone();
                    self.engine.publish_snapshot(snap);
                }

                self.message = format!(
                    "[{}] ({}) E={:.2} GPa | Ts={:.1}°C | CTE={:.2} | 專利 {}: 高風險={} 觀察={} 邊界={}",
                    active_comp.id,
                    self.active_model_id,
                    pred.young_modulus,
                    pred.strain_point_c,
                    pred.cte,
                    fto.results.len(),
                    fto.high_risk_count,
                    fto.watch_count,
                    fto.borderline_count
                );

                self.active_wt = wt_parts;
                self.active_mol = mol_parts;
                self.active_prediction = Some(pred);
                self.active_fto = Some(fto);
                self.active_batch = batch;
                self.active_jacobian = jacobian;
                self.sweep_points = sweep;
                self.selected_glass = Some(active_comp);
            }
            Err(e) => {
                self.message = format!("配方格式提示: {e}");
            }
        }
        cx.notify();
    }

    pub fn start_engine_listener(&mut self, cx: &mut Context<Self>) {
        cx.spawn(move |this: WeakEntity<Self>, cx: &mut AsyncApp| {
            let mut cx = cx.clone();
            async move {
                loop {
                    cx.background_executor()
                        .timer(std::time::Duration::from_millis(120))
                        .await;
                    let alive = this
                        .update(&mut cx, |state, cx| state.drain_engine_events(cx))
                        .is_ok();
                    if !alive {
                        break;
                    }
                }
            }
        })
        .detach();
    }

    fn drain_engine_events(&mut self, cx: &mut Context<Self>) {
        let mut wake = false;
        while let Ok(ev) = self.engine_rx.try_recv() {
            match ev.kind {
                EventKind::Snapshot if ev.actor != "human" => {
                    self.pending_ai_pull = true;
                    wake = true;
                }
                EventKind::Store | EventKind::Undo | EventKind::Redo => {
                    self.pending_store_refresh = true;
                    wake = true;
                }
                EventKind::Proposal | EventKind::ProposalResolved | EventKind::Job => wake = true,
                _ => {}
            }
        }
        if self.pending_store_refresh && !self.busy {
            self.pending_store_refresh = false;
            self.bootstrap(cx);
        }
        if wake {
            cx.notify();
        }
    }

    pub fn approve_proposal_by_id(&mut self, proposal_id: u64, cx: &mut Context<Self>) {
        let engine = Arc::clone(&self.engine);
        let task = cx
            .background_executor()
            .spawn(async move { engine.approve(proposal_id) });
        cx.spawn(move |this: WeakEntity<Self>, cx: &mut AsyncApp| {
            let mut cx = cx.clone();
            async move {
                let out = task.await;
                let _ = this.update(&mut cx, |state, cx| {
                    let st = out.get("status").and_then(|v| v.as_str()).unwrap_or("?");
                    state.message = format!("AI 提案 #{proposal_id} 已核准並執行 → {st}");
                    cx.notify();
                });
            }
        })
        .detach();
    }

    pub fn reject_proposal_by_id(&mut self, proposal_id: u64, cx: &mut Context<Self>) {
        self.engine.reject(proposal_id, "rejected in GUI");
        self.message = format!("已駁回 AI 提案 #{proposal_id}");
        cx.notify();
    }

    pub fn undo_via_engine(&mut self, cx: &mut Context<Self>) {
        let out = self.engine.handle(json!({"action": "undo"}), None, true);
        self.message = match out.get("status").and_then(|v| v.as_str()) {
            Some("ok") => format!("↩ 已撤銷上一步變更 (rev #{})", self.engine.rev()),
            _ => out
                .get("error")
                .and_then(|v| v.as_str())
                .unwrap_or("無可撤銷的操作")
                .to_string(),
        };
        self.bootstrap(cx);
    }

    pub fn redo_via_engine(&mut self, cx: &mut Context<Self>) {
        let out = self.engine.handle(json!({"action": "redo"}), None, true);
        self.message = match out.get("status").and_then(|v| v.as_str()) {
            Some("ok") => format!("↪ 已重做變更 (rev #{})", self.engine.rev()),
            _ => out
                .get("error")
                .and_then(|v| v.as_str())
                .unwrap_or("無可重做的操作")
                .to_string(),
        };
        self.bootstrap(cx);
    }

    pub fn cancel_job_via_ui(&mut self, job_id: &str, cx: &mut Context<Self>) {
        let out = self.engine.handle(
            json!({"action": "cancel_job", "job_id": job_id}),
            None,
            true,
        );
        self.message = format!(
            "Job {job_id}: {}",
            out.get("status").and_then(Value::as_str).unwrap_or("updated")
        );
        cx.notify();
    }

    pub fn pull_from_ai_bridge(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.active_model_id = self.db.get_active_model_id();
        self.trained_models = self.db.trained_models().unwrap_or_default();
        self.custom_patents = self.db.custom_patents().unwrap_or_default();

        let snap_opt = self
            .engine
            .latest_snapshot()
            .or_else(|| load_bridge_snapshot(&self.db.path));

        if let Some(snap) = snap_opt {
            self.last_ai_updated_at = snap.updated_at.clone();
            self.batch_cfg = snap.batch_config;
            let parts_for_input = match self.input_basis {
                Basis::Wt => &snap.wt_components,
                Basis::Mol => &snap.mol_components,
            };
            let formatted = format_components(parts_for_input);
            self.last_synced_id = snap.id.clone();
            self.last_synced_name = snap.name.clone();
            self.last_synced_spec = formatted.clone();

            self.comp_id
                .update(cx, |s, cx| s.set_value(snap.id.clone(), window, cx));
            self.comp_name
                .update(cx, |s, cx| s.set_value(snap.name.clone(), window, cx));
            self.comp_parts
                .update(cx, |s, cx| s.set_value(formatted, window, cx));
            self.exp_glass
                .update(cx, |s, cx| s.set_value(snap.id.clone(), window, cx));
            self.recompute_active(cx);
            self.message = format!(
                "🤖 已同步 AI ({}) 配方 [{}]：{}",
                snap.source_agent, snap.id, snap.action_summary
            );
        }
        cx.notify();
    }

    pub fn export_active_report(&mut self, cx: &mut Context<Self>) {
        self.recompute_active(cx);
        let (Some(glass), Some(p), Some(fto)) = (
            &self.selected_glass,
            &self.active_prediction,
            &self.active_fto,
        ) else {
            return;
        };

        let safe_code: String = glass
            .id
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let filename = format!("GEW_Report_{safe_code}.md");
        let mut md = String::new();
        md.push_str(&format!(
            "# 玻璃配方工程分析報告 — {} ({})\n\n- **預測模型**：`{}`\n\n",
            glass.id, glass.name, self.active_model_id
        ));
        md.push_str("## 一、雙軌氧化物組成對照表 (mol% ⇄ wt%)\n\n");
        md.push_str("| 氧化物 | mol% | wt% |\n| :--- | :---: | :---: |\n");
        for mol_c in &self.active_mol {
            let wt_v = self
                .active_wt
                .iter()
                .find(|w| w.oxide == mol_c.oxide)
                .map_or(0.0, |w| w.amount);
            md.push_str(&format!(
                "| **{}** | {:.2}% | {:.2}% |\n",
                mol_c.oxide, mol_c.amount, wt_v
            ));
        }

        md.push_str("\n## 二、ML 模型預測物性\n\n");
        md.push_str(&format!(
            "- **楊氏模數 (E)**：{:.2} ± {:.2} GPa  |  **比模數**：{:.2} GPa·cm³/g\n",
            p.young_modulus, p.uncertainty, p.specific_modulus
        ));
        md.push_str(&format!(
            "- **應變點 (Ts)**：{:.1} °C  |  **退火點**：{:.1} °C  |  **軟化點**：{:.1} °C\n",
            p.strain_point_c, p.anneal_point_c, p.softening_point_c
        ));
        md.push_str(&format!(
            "- **熱膨脹係數 (CTE)**：{:.2} ×10⁻⁷/°C  |  **密度 (ρ)**：{:.3} g/cm³\n",
            p.cte, p.density
        ));
        md.push_str(&format!(
            "- **液相線溫度 (T_L)**：{:.0} °C  |  **熔融 T(200P)**：{:.0} °C\n",
            p.liquidus, p.melting_temp_t200p_c
        ));

        md.push_str(&format!(
            "\n## 三、{} 篇專利 FTO 風險指標（非法律意見）\n\n",
            fto.results.len()
        ));
        md.push_str(&format!(
            "- HIGH RISK: {} | WATCH: {} | BORDERLINE: {} | CLEAR: {} | EXPIRED: {} | SCOPE UNKNOWN: {}\n\n",
            fto.high_risk_count,
            fto.watch_count,
            fto.borderline_count,
            fto.clear_count,
            fto.expired_count,
            fto.scope_unknown_count
        ));
        for item in fto.results.iter().take(15) {
            let sh = if item.safe_harbors.is_empty() {
                "無氧化物規避項".to_string()
            } else {
                item.safe_harbors.join(" · ")
            };
            md.push_str(&format!(
                "- **[{}]** `{}` ({} 廠) — {} | {}\n",
                item.verdict.short_badge(),
                item.patent_id,
                item.manufacturer_group,
                item.family_group,
                sh
            ));
        }

        md.push_str(&format!(
            "\n## 四、原料配料單（{:.2} kg，B2O3 留存率：{:.0}%）\n\n",
            self.batch_cfg.glass_mass_kg,
            self.batch_cfg.b2o3_retention * 100.0
        ));
        md.push_str("| 原料名稱 | 天平稱重 (g) | 投料 (kg) | 折合氧化物 (kg) | LOI (kg) |\n| :--- | :---: | :---: | :---: | :---: |\n");
        for b in &self.active_batch {
            md.push_str(&format!(
                "| {} | {:.1} g | {:.4} | {:.4} | {:.4} |\n",
                b.raw_material,
                b.mass * 1000.0,
                b.mass,
                b.oxide_mass,
                b.loi
            ));
        }

        self.message = match std::fs::write(&filename, md) {
            Ok(()) => format!("已匯出報告：{filename}"),
            Err(e) => format!("匯出報告失敗: {e}"),
        };
        cx.notify();
    }

    pub fn load_composition_into_workbench(
        &mut self,
        comp: &Composition,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let converted = convert(&comp.components, comp.basis, self.input_basis)
            .unwrap_or_else(|_| comp.components.clone());
        let formatted = format_components(&converted);
        let clean_id = anonymize_text(&comp.id);
        let clean_name = anonymize_text(&comp.name);
        self.comp_id
            .update(cx, |s, cx| s.set_value(clean_id.clone(), window, cx));
        self.comp_name
            .update(cx, |s, cx| s.set_value(clean_name, window, cx));
        self.comp_parts
            .update(cx, |s, cx| s.set_value(formatted, window, cx));
        self.exp_glass
            .update(cx, |s, cx| s.set_value(clean_id, window, cx));
        self.recompute_active(cx);

        let fmt = |v: Option<f64>, d: usize| v.map(|x| format!("{x:.d$}")).unwrap_or_default();
        self.db_prop_e
            .update(cx, |s, cx| s.set_value(fmt(comp.young_modulus, 1), window, cx));
        self.db_prop_ts
            .update(cx, |s, cx| s.set_value(fmt(comp.strain_point, 0), window, cx));
        self.db_prop_cte
            .update(cx, |s, cx| s.set_value(fmt(comp.cte, 1), window, cx));
        self.db_prop_rho
            .update(cx, |s, cx| s.set_value(fmt(comp.density, 3), window, cx));
        self.db_prop_tl
            .update(cx, |s, cx| s.set_value(fmt(comp.liquidus, 0), window, cx));
    }

    pub fn load_preset(&mut self, idx: usize, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(preset) = COMMERCIAL_PRESETS.get(idx) {
            if let Some(saved) = self.compositions.iter().find(|c| c.id == preset.code).cloned() {
                self.load_composition_into_workbench(&saved, window, cx);
                return;
            }
            let base_parts = preset.to_components();
            let parts = convert(&base_parts, preset.basis, self.input_basis).unwrap_or(base_parts);
            let formatted = format_components(&parts);
            self.comp_id
                .update(cx, |s, cx| s.set_value(preset.code, window, cx));
            self.comp_name
                .update(cx, |s, cx| s.set_value(preset.label, window, cx));
            self.comp_parts
                .update(cx, |s, cx| s.set_value(formatted, window, cx));
            self.exp_glass
                .update(cx, |s, cx| s.set_value(preset.code, window, cx));
            self.recompute_active(cx);
        }
    }

    pub fn toggle_input_basis(
        &mut self,
        new_basis: Basis,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.input_basis == new_basis {
            return;
        }
        let spec = Self::value(&self.comp_parts, cx);
        if let Ok(parts) = parse_components(&spec) {
            if let Ok(converted) = convert(&parts, self.input_basis, new_basis) {
                let formatted = format_components(&converted);
                self.comp_parts
                    .update(cx, |s, cx| s.set_value(formatted, window, cx));
            }
        }
        self.input_basis = new_basis;
        self.recompute_active(cx);
    }

    pub fn round_active_to_integers(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let spec = Self::value(&self.comp_parts, cx);
        if let Ok(parts) = parse_components(&spec) {
            if let Ok(rounded) = round_components_to_integers(&parts) {
                let formatted = format_components(&rounded);
                self.comp_parts
                    .update(cx, |s, cx| s.set_value(formatted, window, cx));
                self.recompute_active(cx);
            }
        }
    }

    pub fn tweak_oxide(
        &mut self,
        oxide: &str,
        delta: f64,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let spec = Self::value(&self.comp_parts, cx);
        if let Ok(parts) = parse_components(&spec) {
            if let Ok(adjusted) = adjust_oxide(&parts, oxide, delta) {
                let formatted = format_components(&adjusted);
                self.comp_parts
                    .update(cx, |s, cx| s.set_value(formatted, window, cx));
                self.recompute_active(cx);
            }
        }
    }

    /// Routed through the unified Engine so reliability checks & audit trail apply identically to AI agents.
    pub fn run_auto_tune_in_gui(
        &mut self,
        delta_e: f64,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let spec = format_components(&self.active_mol);
        let out = self.engine.handle(
            json!({
                "action": "auto_tune",
                "spec": spec,
                "basis": "mol%",
                "delta_modulus": delta_e,
                "max_cte": 35.5,
                "max_liquidus": 1240.0,
                "avoid_brands": ["C", "N"],
                "integer_only": true,
                "save_to_db": false
            }),
            None,
            true,
        );
        if out.get("status").and_then(Value::as_str) == Some("ok") {
            let allowed = out
                .get("success_claim_allowed")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            if let Some(snap) = self.engine.latest_snapshot() {
                let formatted = format_components(&snap.mol_components);
                self.input_basis = Basis::Mol;
                self.comp_id
                    .update(cx, |s, cx| s.set_value(snap.id.clone(), window, cx));
                self.comp_name
                    .update(cx, |s, cx| s.set_value(snap.name.clone(), window, cx));
                self.comp_parts
                    .update(cx, |s, cx| s.set_value(formatted, window, cx));
                self.recompute_active(cx);
            }
            let summary = out
                .get("oxide_changes_summary")
                .and_then(Value::as_str)
                .unwrap_or("");
            self.message = if allowed {
                format!("✨ AI 微調完成（已驗證）：{summary}")
            } else {
                format!("✨ AI 微調完成（⚠ 模型信心不足，僅供參考）：{summary}")
            };
        } else {
            self.message = format!(
                "微調失敗: {}",
                out.get("error").and_then(Value::as_str).unwrap_or("unknown")
            );
        }
        cx.notify();
    }

    /// Routed through the unified Engine (audited & undoable).
    pub fn ingest_patent_from_ui(&mut self, cx: &mut Context<Self>) {
        let pid = Self::value(&self.patent_id_input, cx);
        let brand = Self::value(&self.patent_brand_input, cx);
        let fpath = Self::value(&self.patent_file_input, cx);
        let raw = Self::value(&self.patent_text_input, cx);

        let mut payload = serde_json::Map::new();
        payload.insert("action".into(), json!("ingest_patent"));
        if !pid.trim().is_empty() {
            payload.insert("patent_id".into(), json!(pid.trim()));
        }
        if !brand.trim().is_empty() {
            payload.insert("brand_code".into(), json!(brand.trim()));
        }
        if !fpath.trim().is_empty() {
            payload.insert("file_path".into(), json!(fpath.trim()));
        }
        if !raw.trim().is_empty() {
            payload.insert("raw_text".into(), json!(raw));
        }

        let out = self.engine.handle(Value::Object(payload), None, true);
        self.custom_patents = self.db.custom_patents().unwrap_or_default();
        self.refresh_scan_patents();
        self.compositions = self.db.compositions().unwrap_or_default();
        self.recompute_active(cx);

        if out.get("status").and_then(Value::as_str) == Some("ok") {
            let sum = out.get("summary").and_then(Value::as_str).unwrap_or("專利已入庫");
            self.message = sum.to_string();
        } else {
            self.message = format!(
                "專利入庫失敗: {}",
                out.get("error").and_then(Value::as_str).unwrap_or("unknown")
            );
        }
        cx.notify();
    }

    /// Routed through the unified Engine (audited & undoable).
    pub fn delete_patent_via_engine(&mut self, patent_id: &str, cx: &mut Context<Self>) {
        let out = self.engine.handle(
            json!({"action": "delete_patent", "patent_id": patent_id}),
            None,
            true,
        );
        self.custom_patents = self.db.custom_patents().unwrap_or_default();
        self.refresh_scan_patents();
        self.recompute_active(cx);
        self.message = if out.get("status").and_then(Value::as_str) == Some("ok") {
            format!("已刪除專利 {patent_id}（可 Undo 還原）")
        } else {
            format!(
                "刪除失敗: {}",
                out.get("error").and_then(Value::as_str).unwrap_or("unknown")
            )
        };
        cx.notify();
    }

    pub fn train_new_model_from_ui(&mut self, cx: &mut Context<Self>) {
        let mid = Self::value(&self.model_id_input, cx);
        let mname = Self::value(&self.model_name_input, cx);
        let model_id = if mid.trim().is_empty() {
            format!("custom_v{}", self.trained_models.len() + 1)
        } else {
            mid.trim().to_string()
        };
        let model_name = if mname.trim().is_empty() {
            format!("自訓玻璃物性模型 ({model_id})")
        } else {
            mname.trim().to_string()
        };

        let mut src_tag = self.training_source.clone();
        let mut unverified_note = String::new();
        let records = if src_tag == "active_sources" {
            // The glass sources switched on in the data-source page.
            let ids = self.db.active_glass_source_ids().unwrap_or_default();
            if ids.is_empty() {
                Err(anyhow::anyhow!("沒有啟用的成分來源，請先到「資料來源」頁啟用"))
            } else {
                src_tag = format!("sources:{}", ids.join("+"));
                let unverified: Vec<String> = ids
                    .iter()
                    .filter(|id| self.db.source(id).ok().flatten().is_none_or(|s| s.status != "verified"))
                    .cloned()
                    .collect();
                if !unverified.is_empty() {
                    unverified_note = format!("（含未驗證來源：{}）", unverified.join(", "));
                }
                self.db.training_from_sources(&ids).map(|(r, _)| r)
            }
        } else {
            self.db.collect_training_compositions_with_source(&src_tag)
        };
        match records.and_then(|records| {
            train_custom_model_with_source(
                &model_id,
                &model_name,
                &format!("Trained from GUI (source={src_tag}){unverified_note}"),
                &src_tag,
                &records,
            )
        }) {
            Ok(trained) => {
                let _ = self.db.save_trained_model(&trained);
                let _ = self.engine.handle(
                    json!({"action": "select_model", "model_id": trained.model_id}),
                    None,
                    true,
                );
                self.active_model_id = trained.model_id.clone();
                self.trained_models = self.db.trained_models().unwrap_or_default();
                self.recompute_active(cx);
                self.message = format!(
                    "🧠 新模型 [{}] 訓練完成！n={} | CV R²(E)={:.3}, Ts={:.3}, CTE={:.3}{}",
                    trained.model_id,
                    trained.sample_count,
                    trained.cv_r2_e,
                    trained.cv_r2_ts,
                    trained.cv_r2_cte,
                    unverified_note
                );
            }
            Err(e) => {
                self.message = format!("訓練模型失敗: {e}");
            }
        }
        cx.notify();
    }

    /// Routed through the unified Engine (audited & undoable).
    pub fn switch_active_model(&mut self, model_id: &str, cx: &mut Context<Self>) {
        let out = self.engine.handle(
            json!({"action": "select_model", "model_id": model_id}),
            None,
            true,
        );
        if out.get("status").and_then(Value::as_str) == Some("ok") {
            self.active_model_id = model_id.to_string();
            self.recompute_active(cx);
            self.run_inverse_design(cx);
            self.message = format!("已切換模型：[{model_id}]");
        } else {
            self.message = format!(
                "切換模型失敗: {}",
                out.get("error").and_then(Value::as_str).unwrap_or("unknown")
            );
        }
        cx.notify();
    }

    pub fn bootstrap(&mut self, cx: &mut Context<Self>) {
        self.run_job(cx, |db| {
            db.bootstrap_workbench()?;
            let datasets = db.datasets()?;
            let compositions = db.compositions()?;
            let custom_patents = db.custom_patents().unwrap_or_default();
            let trained_models = db.trained_models().unwrap_or_default();
            let active_model_id = db.get_active_model_id();
            let selected_dataset = datasets.first().cloned();
            let grid = if let Some(ds) = &selected_dataset {
                db.preview(&ds.table_name, 0, 120, None, None).ok()
            } else {
                None
            };
            Ok(JobResult::Bootstrapped {
                datasets,
                compositions,
                custom_patents,
                trained_models,
                active_model_id,
                grid,
                selected_dataset,
            })
        });
    }

    pub fn run_job(
        &mut self,
        cx: &mut Context<Self>,
        job: impl FnOnce(DatabaseService) -> Result<JobResult, anyhow::Error> + Send + 'static,
    ) {
        if self.busy {
            return;
        }
        self.busy = true;
        cx.notify();
        let db = self.db.clone();
        let task = cx
            .background_executor()
            .spawn(async move { job(db).map_err(|e| e.to_string()) });
        cx.spawn(move |this: WeakEntity<Self>, cx: &mut AsyncApp| {
            let mut cx = cx.clone();
            async move {
                let result = task.await;
                let _ = this.update(&mut cx, |state, cx| {
                    state.busy = false;
                    match result {
                        Ok(JobResult::Bootstrapped {
                            datasets,
                            compositions,
                            custom_patents,
                            trained_models,
                            active_model_id,
                            grid,
                            selected_dataset,
                        }) => {
                            state.datasets = datasets;
                            state.compositions = compositions;
                            state.custom_patents = custom_patents;
                            state.refresh_scan_patents();
                            state.refresh_sources();
                            state.trained_models = trained_models;
                            state.active_model_id = active_model_id;
                            if state.selected_dataset.is_none() {
                                state.selected_dataset = selected_dataset;
                            }
                            if state.grid.is_none() {
                                state.grid = grid;
                            }
                            state.recompute_active(cx);
                        }
                        Ok(JobResult::Imported(ds)) => {
                            state.message = format!("已匯入資料集 {} ({} 筆)", ds.name, ds.rows);
                            state.selected_dataset = Some(ds);
                            state.refresh_datasets(cx);
                        }
                        Ok(JobResult::Datasets(v)) => {
                            if state.selected_dataset.is_none() {
                                state.selected_dataset = v.first().cloned();
                            }
                            state.datasets = v;
                            if state.selected_dataset.is_some() && state.grid.is_none() {
                                state.load_grid(cx);
                            }
                        }
                        Ok(JobResult::Grid(v)) => {
                            state.grid = Some(v);
                        }
                        Ok(JobResult::Sql(v)) => {
                            state.message = format!(
                                "SQL 查詢完成：{} 筆 ({:.1} ms)",
                                v.rows.len(),
                                v.elapsed_ms
                            );
                            state.sql_result = Some(v);
                        }
                        Ok(JobResult::Compositions(v)) => {
                            state.compositions = v;
                        }
                        Ok(JobResult::SavedQueries(v)) => {
                            state.saved_queries = v;
                        }
                        Ok(JobResult::Experiments(v)) => {
                            state.experiments = v;
                        }
                        Ok(JobResult::Done(s)) => {
                            state.message = s;
                        }
                        Err(e) => {
                            state.message = format!("Error: {e}");
                        }
                    }
                    cx.notify();
                });
            }
        })
        .detach();
    }

    pub fn refresh_datasets(&mut self, cx: &mut Context<Self>) {
        self.run_job(cx, |db| Ok(JobResult::Datasets(db.datasets()?)));
    }

    pub fn load_grid(&mut self, cx: &mut Context<Self>) {
        let Some(ds) = self.selected_dataset.clone() else {
            return;
        };
        let page = self.grid_page;
        let col = Self::value(&self.filter_column, cx);
        let op = Self::value(&self.filter_operator, cx);
        let val = Self::value(&self.filter_value, cx);
        let filter = if col.trim().is_empty() || val.trim().is_empty() {
            None
        } else {
            val.trim().parse::<f64>().ok().map(|n| (col, op, n))
        };
        let sort = self.sort.clone();
        self.run_job(cx, move |db| {
            Ok(JobResult::Grid(
                db.preview(
                    &ds.table_name,
                    page,
                    80,
                    filter
                        .as_ref()
                        .map(|(c, o, n)| (c.as_str(), o.as_str(), *n)),
                    sort.as_ref().map(|(c, d)| (c.as_str(), *d)),
                )?,
            ))
        });
    }

    pub fn run_sql(&mut self, cx: &mut Context<Self>) {
        let sql = Self::value(&self.sql, cx);
        self.sql_result = None;
        self.selected_row = None;
        self.run_job(cx, move |db| Ok(JobResult::Sql(db.query(&sql, 60)?)));
    }

    /// Routed through the unified Engine (`upsert_glass`), so GUI saves are audited & undoable.
    pub fn save_active_composition(&mut self, cx: &mut Context<Self>) {
        self.recompute_active(cx);
        let Some(comp) = self.selected_glass.clone() else {
            return;
        };
        let spec = format_components(&comp.components);
        let basis_str = match comp.basis {
            Basis::Mol => "mol%",
            Basis::Wt => "wt%",
        };

        let mut payload = serde_json::Map::new();
        payload.insert("action".into(), json!("upsert_glass"));
        payload.insert("id".into(), json!(comp.id));
        payload.insert("name".into(), json!(comp.name));
        payload.insert("spec".into(), json!(spec));
        payload.insert("basis".into(), json!(basis_str));

        if let Ok(v) = Self::value(&self.db_prop_e, cx).trim().parse::<f64>() {
            payload.insert("young_modulus".into(), json!(v));
        }
        if let Ok(v) = Self::value(&self.db_prop_ts, cx).trim().parse::<f64>() {
            payload.insert("strain_point".into(), json!(v));
        }
        if let Ok(v) = Self::value(&self.db_prop_cte, cx).trim().parse::<f64>() {
            payload.insert("cte".into(), json!(v));
        }
        if let Ok(v) = Self::value(&self.db_prop_rho, cx).trim().parse::<f64>() {
            payload.insert("density".into(), json!(v));
        }
        if let Ok(v) = Self::value(&self.db_prop_tl, cx).trim().parse::<f64>() {
            payload.insert("liquidus".into(), json!(v));
        }

        if !self.compare_ids.contains(&comp.id) {
            self.compare_ids.push(comp.id.clone());
            if self.compare_ids.len() > 4 {
                self.compare_ids.remove(0);
            }
        }

        let out = self.engine.handle(Value::Object(payload), None, true);
        self.compositions = self.db.compositions().unwrap_or_default();
        self.message = if out.get("status").and_then(Value::as_str) == Some("ok") {
            format!(
                "💾 已透過 Engine 儲存 [{}]（僅存實測值，可 Undo）",
                comp.id
            )
        } else {
            format!(
                "⚠ 未儲存：{}",
                out.get("error").and_then(Value::as_str).unwrap_or("unknown")
            )
        };
        cx.notify();
    }

    pub fn refresh_compositions(&mut self, cx: &mut Context<Self>) {
        self.run_job(cx, |db| Ok(JobResult::Compositions(db.compositions()?)));
    }

    pub fn run_inverse_design(&mut self, cx: &mut Context<Self>) {
        if let Ok(v) = Self::value(&self.target_e_input, cx).trim().parse::<f64>() {
            self.target.min_modulus = v;
        }
        if let Ok(v) = Self::value(&self.target_ts_input, cx).trim().parse::<f64>() {
            self.target.min_strain_point = v;
        }
        if let Ok(v) = Self::value(&self.target_cte_input, cx).trim().parse::<f64>() {
            self.target.max_cte = v;
        }
        if let Ok(v) = Self::value(&self.target_tl_input, cx).trim().parse::<f64>() {
            self.target.max_liquidus = v;
        }

        let custom_mod = self.current_custom_model().cloned();
        self.candidates = generate_candidates_with_context(
            &self.target,
            120,
            custom_mod.as_ref(),
            &self.scan_patents,
        );
        let pass_count = self
            .candidates
            .iter()
            .filter(|c| candidate_passes_target(c, &self.target))
            .count();
        self.message = format!(
            "逆向設計完成（{}）：{} 組候選（{} 組達標且 FTO 零高風險）",
            self.active_model_id,
            self.candidates.len(),
            pass_count
        );
        cx.notify();
    }

    pub fn build_2d_scatter_points(&self) -> Vec<ScatterPoint2D> {
        let mut pts = Vec::new();
        let x_key = &self.scatter_x;
        let y_key = &self.scatter_y;
        let custom_mod = self.current_custom_model();

        if let (Some(pred), Some(active)) = (&self.active_prediction, &self.selected_glass) {
            if let (Some(vx), Some(vy)) = (
                extract_metric(&self.active_mol, Basis::Mol, pred, x_key),
                extract_metric(&self.active_mol, Basis::Mol, pred, y_key),
            ) {
                pts.push(ScatterPoint2D {
                    id: active.id.clone(),
                    label: format!("★ {}", active.id),
                    group: "ACTIVE",
                    x: vx,
                    y: vy,
                    comp: active.clone(),
                });
            }
        }

        for preset in COMMERCIAL_PRESETS {
            let mol = preset.to_components();
            let pred = predict_with_model(&mol, Basis::Mol, custom_mod);
            if let (Some(vx), Some(vy)) = (
                extract_metric(&mol, Basis::Mol, &pred, x_key),
                extract_metric(&mol, Basis::Mol, &pred, y_key),
            ) {
                pts.push(ScatterPoint2D {
                    id: preset.code.to_string(),
                    label: preset.code.to_string(),
                    group: "BENCHMARK",
                    x: vx,
                    y: vy,
                    comp: Composition {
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
                    },
                });
            }
        }

        for c in self.compositions.iter().take(15) {
            if COMMERCIAL_PRESETS.iter().any(|p| p.code == c.id) {
                continue;
            }
            let pred = predict_with_model(&c.components, c.basis, custom_mod);
            if let (Some(vx), Some(vy)) = (
                extract_metric(&c.components, c.basis, &pred, x_key),
                extract_metric(&c.components, c.basis, &pred, y_key),
            ) {
                pts.push(ScatterPoint2D {
                    id: c.id.clone(),
                    label: c.id.clone(),
                    group: "USER",
                    x: vx,
                    y: vy,
                    comp: c.clone(),
                });
            }
        }

        for cand in self.candidates.iter().take(35) {
            if let (Some(vx), Some(vy)) = (
                extract_metric(&cand.components, Basis::Mol, &cand.prediction, x_key),
                extract_metric(&cand.components, Basis::Mol, &cand.prediction, y_key),
            ) {
                pts.push(ScatterPoint2D {
                    id: cand.name.clone(),
                    label: cand.name.clone(),
                    group: if candidate_passes_target(cand, &self.target) {
                        "PASS_CAND"
                    } else {
                        "USER"
                    },
                    x: vx,
                    y: vy,
                    comp: candidate_to_composition(cand),
                });
            }
        }

        pts
    }

    fn workspace(&self, cx: &mut Context<Self>) -> AnyElement {
        match self.page {
            Page::Workbench => self.render_workbench(cx),
            Page::Design => self.render_design(cx),
            Page::Visualization => self.render_chart(cx),
            Page::PatentsAndModels => self.render_patents_and_models(cx),
            Page::DataAndCompare => self.render_data_and_compare(cx),
            Page::DataSources => self.render_sources_page(cx),
        }
    }
}

impl Render for Workbench {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if self.pending_ai_pull {
            self.pending_ai_pull = false;
            self.pull_from_ai_bridge(window, cx);
        }
        let pending_proposals = self.engine.pending_proposals();
        let pending_first = pending_proposals.first().cloned();
        let (undo_depth, redo_depth) = self.engine.undo_redo_depth();
        let rev = self.engine.rev();
        let port = self.engine.port();

        let cur_spec = Self::value(&self.comp_parts, cx);
        let cur_id = Self::value(&self.comp_id, cx);
        let cur_name = Self::value(&self.comp_name, cx);
        if cur_spec != self.last_synced_spec
            || cur_id != self.last_synced_id
            || cur_name != self.last_synced_name
        {
            self.recompute_active(cx);
        }

        let mut nav = div()
            .w(px(184.))
            .flex_shrink_0()
            .h_full()
            .bg(rgb(NAV_BG))
            .border_r_1()
            .border_color(rgb(LINE))
            .flex()
            .flex_col()
            .justify_between()
            .p_2();

        let mut nav_top = div().flex().flex_col().gap_1();
        for page in Page::ALL {
            let active = self.page == page;
            nav_top = nav_top.child(
                div()
                    .id(format!("nav-{}", page.id_str()))
                    .px_3()
                    .py_2()
                    .rounded_md()
                    .bg(rgb(if active { TEAL_SOFT } else { NAV_BG }))
                    .text_color(rgb(if active { TEAL } else { INK }))
                    .font_weight(if active {
                        FontWeight::SEMIBOLD
                    } else {
                        FontWeight::NORMAL
                    })
                    .text_sm()
                    .cursor_pointer()
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.page = page;
                        if page == Page::DataAndCompare {
                            if this.datasets.is_empty() {
                                this.bootstrap(cx);
                            }
                            this.refresh_compositions(cx);
                        }
                        if page == Page::DataSources {
                            this.refresh_sources();
                        }
                        if page == Page::PatentsAndModels {
                            this.custom_patents = this.db.custom_patents().unwrap_or_default();
                            this.refresh_scan_patents();
                            this.trained_models = this.db.trained_models().unwrap_or_default();
                            this.active_model_id = this.db.get_active_model_id();
                        }
                        cx.notify();
                    }))
                    .child(page.label(self.language)),
            );
        }

        let nav_footer = div()
            .p_2()
            .rounded_md()
            .bg(rgb(SURFACE))
            .border_1()
            .border_color(rgb(LINE))
            .flex()
            .flex_col()
            .gap_1()
            .child(small_label_div("廠牌代稱: C / N / A / AS / H / WS"))
            .child(small_label_div(format!("AI Bridge: :{port} (r{rev})")));

        nav = nav.child(nav_top).child(nav_footer);

        let mut lang_bar = div().flex().gap_1().items_center();
        for lang in Language::ALL {
            let is_cur = self.language == lang;
            lang_bar = lang_bar.child(self.action_id(
                format!("lang-{}", lang.code()),
                lang.label(),
                is_cur,
                cx.listener(move |this, _, _, cx| {
                    this.language = lang;
                    set_active_ui_lang(lang);
                    this.words = translations(lang);
                    let _ = std::fs::write(this.db.path.with_extension("language"), lang.code());
                    cx.notify();
                }),
            ));
        }

        div()
            .id("workbench-root-container")
            .size_full()
            .bg(rgb(SURFACE))
            .text_color(rgb(INK))
            .flex()
            .flex_col()
            .font_family("Microsoft JhengHei UI")
            .track_focus(&self.root_focus)
            .child(
                div()
                    .h(px(48.))
                    .flex_shrink_0()
                    .flex()
                    .items_center()
                    .justify_between()
                    .px_4()
                    .bg(rgb(SURFACE))
                    .border_b_1()
                    .border_color(rgb(LINE))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_3()
                            .child(
                                div()
                                    .text_color(rgb(TEAL))
                                    .font_weight(FontWeight::BOLD)
                                    .child("◆ GEW v4.0"),
                            )
                            .child(
                                div()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .child(self.t("app.title")),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .gap_2()
                            .items_center()
                            .children(pending_first.as_ref().map(|p| {
                                let pid = p.proposal_id;
                                self.action_id(
                                    "btn-top-ai-approve",
                                    format!("✓ 核准 #{} ({})", p.proposal_id, p.action),
                                    true,
                                    cx.listener(move |this, _, _, cx| {
                                        this.approve_proposal_by_id(pid, cx);
                                    }),
                                )
                            }))
                            .children(pending_first.as_ref().map(|p| {
                                let pid = p.proposal_id;
                                self.action_id(
                                    "btn-top-ai-reject",
                                    "✗ 駁回",
                                    false,
                                    cx.listener(move |this, _, _, cx| {
                                        this.reject_proposal_by_id(pid, cx);
                                    }),
                                )
                            }))
                            .child(self.action_id(
                                "btn-top-undo",
                                format!("↩ 撤銷 ({undo_depth})"),
                                false,
                                cx.listener(|this, _, _, cx| this.undo_via_engine(cx)),
                            ))
                            .child(self.action_id(
                                "btn-top-redo",
                                format!("↪ 重做 ({redo_depth})"),
                                false,
                                cx.listener(|this, _, _, cx| this.redo_via_engine(cx)),
                            ))
                            .child(self.action_id(
                                "btn-top-ai-sync",
                                "🤖 同步 AI",
                                false,
                                cx.listener(|this, _, window, cx| {
                                    this.pull_from_ai_bridge(window, cx);
                                }),
                            ))
                            .child(lang_bar),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_1()
                    .min_h_0()
                    .child(nav)
                    .child(
                        div()
                            .id("workspace-scroll")
                            .flex_1()
                            .min_w_0()
                            .bg(rgb(CANVAS))
                            .p_4()
                            .overflow_y_scroll()
                            .child(self.workspace(cx)),
                    )
                    .child(self.render_inspector(cx)),
            )
            .child(
                div()
                    .h(px(28.))
                    .flex_shrink_0()
                    .flex()
                    .items_center()
                    .justify_between()
                    .px_3()
                    .bg(rgb(NAV_BG))
                    .border_t_1()
                    .border_color(rgb(LINE))
                    .text_xs()
                    .text_color(rgb(MUTED))
                    .child(localize_ui_str(&self.message))
                    .child(if self.busy {
                        format!("● WORKING · rev #{rev}")
                    } else {
                        format!("● READY (:{port}) · rev #{rev}")
                    }),
            )
    }
}
