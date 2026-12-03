use crate::domain::composition::{
    Basis, Component, Composition, OXIDES, adjust_oxide, anonymize_manufacturer,
    anonymize_text, canonical_oxide_name, convert, format_components, normalize,
    round_components_to_integers,
};
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::OnceLock;

const TRAINED_MODELS_JSON: &str = include_str!("../../data/trained_models.json");
/// Canonical patent claim sets (one combined claim set per patent). Built by
/// `training/build_canonical_data.py`; mirrored into the DuckDB `patents`/`claim_*` tables.
pub const FTO_PATENTS_JSON: &str = include_str!("../../data/patents.json");

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TreeNodeModel {
    pub f: i32,
    pub t: f64,
    pub v: f64,
    pub l: i32,
    pub r: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GbdtModel {
    pub base_score: f64,
    pub learning_rate: f64,
    pub n_estimators: usize,
    pub max_depth: usize,
    pub trees: Vec<Vec<TreeNodeModel>>,
}

/// One hidden tanh layer over the 29 features (inputs standardised with `x_mean`/`x_std`, output
/// de-standardised with `y_mean`/`y_std`). `w1` is laid out `[input][hidden]`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MlpModel {
    pub x_mean: Vec<f64>,
    pub x_std: Vec<f64>,
    pub y_mean: f64,
    pub y_std: f64,
    pub w1: Vec<Vec<f64>>,
    pub b1: Vec<f64>,
    pub w2: Vec<f64>,
    pub b2: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RidgeModel {
    pub intercept: f64,
    pub weights: Vec<f64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct FeatureImportanceItem {
    pub feature: String,
    pub importance: f64,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Deserialize)]
pub struct PropertyEnsembleModel {
    pub label_zh: String,
    pub label_en: String,
    pub unit: String,
    pub n_samples: usize,
    pub cv_r2_ensemble: f64,
    pub cv_r2_gbdt: f64,
    pub cv_r2_mlp: f64,
    pub cv_r2_ridge: f64,
    pub cv_mae: f64,
    pub cv_rmse: f64,
    /// False when the training data came from fewer than 3 patents, so no patent-grouped
    /// validation was possible; the R² then is NOT a generalisation estimate.
    #[serde(default = "default_true")]
    pub cv_valid: bool,
    #[serde(default)]
    pub cv_scheme: String,
    /// 90th percentile of the patent-grouped out-of-fold absolute error (same unit as the property).
    #[serde(default)]
    pub cv_abs_err_q90: Option<f64>,
    #[serde(default)]
    pub train_min: Option<f64>,
    #[serde(default)]
    pub train_max: Option<f64>,
    pub ensemble_weights: [f64; 3],
    pub feature_importances: Vec<FeatureImportanceItem>,
    pub ridge: RidgeModel,
    pub mlp: MlpModel,
    pub gbdt: GbdtModel,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TrainedModelBundle {
    pub schema_version: String,
    pub generated_at: String,
    pub description: String,
    pub dataset_rows: usize,
    pub oxide_features_mol: Vec<String>,
    pub engineered_features: Vec<String>,
    pub all_features: Vec<String>,
    /// Observed [min, max] of every feature in the training rows (used for extrapolation warnings).
    #[serde(default)]
    pub feature_ranges: HashMap<String, [f64; 2]>,
    pub models: HashMap<String, PropertyEnsembleModel>,
}

/// Properties every embedded bundle must provide. A missing one is a packaging error, not a
/// reason to quietly substitute a constant.
pub const REQUIRED_MODEL_KEYS: [&str; 10] = [
    "strain_point_C",
    "anneal_point_C",
    "softening_point_C",
    "youngs_modulus_GPa",
    "specific_modulus_GPa_cm3_g",
    "cte_10e7_per_C",
    "density_g_cm3",
    "liquidus_temp_C",
    "liquidus_viscosity_log10_P",
    "melting_temp_T200P_C",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RelationalConstraint {
    pub name: String,
    pub expr: String,
    #[serde(default)]
    pub basis: Option<String>,
    pub min: f64,
    pub max: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PropertyBound {
    #[serde(default)]
    pub min: Option<f64>,
    #[serde(default)]
    pub max: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PatentClaimRecord {
    pub patent_id: String,
    pub family_group: String,
    pub title: String,
    pub assignee: String,
    pub manufacturer_group: String,
    #[serde(default)]
    pub filing_date: String,
    #[serde(default)]
    pub grant_date: String,
    pub expiry_date: String,
    pub status: String,
    #[serde(default)]
    pub application_domain: String,
    pub basis: String,
    pub oxide_bounds: HashMap<String, [f64; 2]>,
    #[serde(default)]
    pub relational_constraints: Vec<RelationalConstraint>,
    #[serde(default)]
    pub property_bounds: HashMap<String, PropertyBound>,
    #[serde(default)]
    pub itc_337_status: String,
    #[serde(default)]
    pub url: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct FtoDatabaseBundle {
    pub version: String,
    pub patents_count: usize,
    pub patents: Vec<PatentClaimRecord>,
}

/// Custom user/AI-trained 29-feature regularized linear + ensemble residual model for a single property.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CustomPropertyModel {
    pub property_key: String,
    pub label_zh: String,
    pub unit: String,
    pub n_samples: usize,
    /// Patent-grouped out-of-fold R². `None` when too few source groups made validation impossible.
    pub cv_r2: f64,
    pub cv_mae: f64,
    pub cv_rmse: f64,
    /// Stored models written by older versions had in-sample (clamped) R²: they deserialize as false.
    #[serde(default)]
    pub cv_valid: bool,
    #[serde(default)]
    pub err_q90: Option<f64>,
    #[serde(default)]
    pub train_min: Option<f64>,
    #[serde(default)]
    pub train_max: Option<f64>,
    pub intercept: f64,
    pub weights: Vec<f64>,
    #[serde(default)]
    pub gbdt: Option<GbdtModel>,
    pub blend_custom: f64,
    pub top_features: String,
    /// An imported neural network (see `network_import`). Stored with the model; older stored
    /// models have none.
    #[serde(default)]
    pub mlp: Option<MlpModel>,
    /// True for an imported network: the prediction IS the network's value (no blending with the
    /// built-in ensemble). Properties the file did not provide keep the built-in prediction.
    #[serde(default)]
    pub network_only: bool,
}

/// Complete user/AI-trained model bundle stored in DuckDB `trained_models` and selectable at runtime.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CustomTrainedModel {
    pub model_id: String,
    pub name: String,
    pub description: String,
    #[serde(default = "default_training_source")]
    pub training_source: String,
    pub created_at: String,
    pub sample_count: usize,
    pub cv_r2_e: f64,
    pub cv_r2_ts: f64,
    pub cv_r2_cte: f64,
    pub properties: HashMap<String, CustomPropertyModel>,
}

fn default_training_source() -> String {
    "patents_and_lab".into()
}

pub const BUILTIN_MODEL_ID: &str = "builtin_ensemble_v3";

static MODEL_BUNDLE: OnceLock<TrainedModelBundle> = OnceLock::new();
static FTO_BUNDLE: OnceLock<FtoDatabaseBundle> = OnceLock::new();

pub fn model_bundle() -> &'static TrainedModelBundle {
    MODEL_BUNDLE.get_or_init(|| {
        let bundle: TrainedModelBundle = serde_json::from_str(TRAINED_MODELS_JSON)
            .expect("Failed to parse embedded data/trained_models.json");
        let missing: Vec<&str> = REQUIRED_MODEL_KEYS
            .iter()
            .copied()
            .filter(|k| !bundle.models.contains_key(*k))
            .collect();
        assert!(
            missing.is_empty(),
            "data/trained_models.json lacks required property models: {missing:?}. Re-run training/train_glass_models.py."
        );
        bundle
    })
}

pub fn fto_bundle() -> &'static FtoDatabaseBundle {
    FTO_BUNDLE.get_or_init(|| {
        let mut bundle: FtoDatabaseBundle = serde_json::from_str(FTO_PATENTS_JSON)
            .expect("Failed to parse embedded data/patents.json");
        for pat in &mut bundle.patents {
            pat.manufacturer_group = anonymize_manufacturer(&pat.manufacturer_group);
            pat.assignee = anonymize_manufacturer(&pat.assignee);
            pat.family_group = anonymize_text(&pat.family_group);
            pat.title = anonymize_text(&pat.title);
            pat.itc_337_status = anonymize_text(&pat.itc_337_status);
        }
        bundle
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineeredFeatures {
    pub ro_total_mol: f64,
    pub r2o_total_mol: f64,
    pub network_former_sum_mol: f64,
    pub ro_over_al2o3_mol: f64,
    pub mgo_over_ro_mol: f64,
    pub cao_over_ro_mol: f64,
    pub sro_plus_bao_mol: f64,
    pub al2o3_over_b2o3_mol: f64,
    pub excess_modifier_mol: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelBreakdown {
    pub property_key: String,
    pub label_zh: String,
    pub unit: String,
    pub ensemble_val: f64,
    pub gbdt_val: f64,
    pub mlp_val: f64,
    pub ridge_val: f64,
    pub cv_r2: f64,
    pub cv_mae: f64,
    pub cv_rmse: f64,
    pub top_features: String,
    /// False when `cv_r2` was not measured on unseen patents (single-source data or in-sample fit).
    #[serde(default = "default_true")]
    pub cv_valid: bool,
    /// Typical (90th percentile) absolute error from patent-grouped CV, in the property's unit.
    #[serde(default)]
    pub err_q90: Option<f64>,
    /// Observed training range of the target; predictions outside it are extrapolation.
    #[serde(default)]
    pub train_min: Option<f64>,
    #[serde(default)]
    pub train_max: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Prediction {
    pub density: f64,
    pub young_modulus: f64,
    /// DEPRECATED ALIAS of `strain_point_c`. No model predicts the glass transition temperature
    /// (training data has only ~10 Tg values), so this is NOT a real Tg. Kept for API compatibility.
    pub tg: f64,
    pub cte: f64,
    pub liquidus: f64,
    pub uncertainty: f64,
    pub strain_point_c: f64,
    pub anneal_point_c: f64,
    pub softening_point_c: f64,
    pub specific_modulus: f64,
    pub liquidus_viscosity_log10_p: f64,
    pub liquidus_viscosity_kp: f64,
    pub melting_temp_t200p_c: f64,
    pub features: EngineeredFeatures,
    pub breakdowns: Vec<ModelBreakdown>,
    /// Extrapolation / consistency notices. The prediction values are never rewritten to hide these.
    #[serde(default)]
    pub warnings: Vec<String>,
    /// Input oxides/ratios outside the range seen in training (checked for every model, built-in or
    /// trained). Any entry makes `in_domain()` false: the numbers are extrapolation, not interpolation.
    #[serde(default)]
    pub out_of_range_features: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FtoVerdict {
    HighRiskLiteralMatch,
    CompositionInsidePropertyOutside,
    LowRiskSingleElementEscape,
    ClearMultipleSafeHarbors,
    ExpiredPublicDomain,
    /// The stored claim set has no composition bound or relation that could be evaluated
    /// (e.g. an ingested patent whose claim text was not parsed). Nothing is inferred.
    ScopeNotParsed,
}

impl FtoVerdict {
    pub fn label_zh(&self) -> &'static str {
        match self {
            Self::HighRiskLiteralMatch => "HIGH RISK (完全落入請求項範圍)",
            Self::ScopeNotParsed => "SCOPE UNKNOWN (請求項組成範圍未解析，未評估，請專利人員補入)",
            Self::CompositionInsidePropertyOutside => "WATCH (組成落入 / 物性或製程差異)",
            Self::LowRiskSingleElementEscape => "BORDERLINE (離請求項範圍過近，差距小於近邊界門檻)",
            Self::ClearMultipleSafeHarbors => "CLEAR (已離開請求項範圍且距邊界足夠)",
            Self::ExpiredPublicDomain => "EXPIRED (到期日已過或狀態已終止，請專利人員確認)",
        }
    }

    pub fn short_badge(&self) -> &'static str {
        match self {
            Self::HighRiskLiteralMatch => "HIGH RISK",
            Self::CompositionInsidePropertyOutside => "WATCH",
            Self::ScopeNotParsed => "SCOPE UNKNOWN",
            Self::LowRiskSingleElementEscape => "BORDERLINE",
            Self::ClearMultipleSafeHarbors => "CLEAR",
            Self::ExpiredPublicDomain => "EXPIRED",
        }
    }

    pub fn priority(&self) -> u8 {
        match self {
            Self::HighRiskLiteralMatch => 1,
            Self::CompositionInsidePropertyOutside => 2,
            Self::ScopeNotParsed => 3,
            Self::LowRiskSingleElementEscape => 4,
            Self::ClearMultipleSafeHarbors => 5,
            Self::ExpiredPublicDomain => 6,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PatentFtoResult {
    pub patent_id: String,
    pub manufacturer_group: String,
    pub assignee: String,
    pub family_group: String,
    pub status: String,
    pub expiry_date: String,
    pub basis: String,
    pub verdict: FtoVerdict,
    pub safe_harbors: Vec<String>,
    pub property_escapes: Vec<String>,
    pub matched_count: usize,
    pub itc_337_status: String,
    /// Number of composition/relation bounds the candidate violates (0 = inside the claim box).
    #[serde(default)]
    pub violated_count: usize,
    /// Largest normalised miss among the violated bounds: how far the composition must move to
    /// enter the claim (1 unit = 1 percentage point, or 5% of a ratio bound). `None` = inside.
    #[serde(default)]
    pub gap_to_claim_norm: Option<f64>,
    /// Bounds that could not be checked (unparseable relation, property without a reliable model).
    #[serde(default)]
    pub unevaluated: Vec<String>,
    /// Review notes, e.g. expiry date contradicting the status text.
    #[serde(default)]
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FtoSummaryReport {
    pub high_risk_count: usize,
    pub watch_count: usize,
    pub borderline_count: usize,
    pub clear_count: usize,
    pub expired_count: usize,
    /// Claim sets without any evaluable composition bound (verdict `ScopeNotParsed`).
    #[serde(default)]
    pub scope_unknown_count: usize,
    pub results: Vec<PatentFtoResult>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Target {
    pub min_modulus: f64,
    pub max_cte: f64,
    pub max_liquidus: f64,
    pub min_strain_point: f64,
    pub require_fto_clear: bool,
}

impl Default for Target {
    fn default() -> Self {
        Self {
            min_modulus: 78.0,
            max_cte: 38.0,
            max_liquidus: 1230.0,
            min_strain_point: 705.0,
            require_fto_clear: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Candidate {
    pub name: String,
    pub score: f64,
    pub components: Vec<Component>,
    pub prediction: Prediction,
    pub fto_high_risk_count: usize,
    pub fto_borderline_count: usize,
    pub key_safe_harbor: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SensitivityPoint {
    pub delta_mol: f64,
    pub oxide_mol: f64,
    pub prediction: Prediction,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OxideSensitivityRow {
    pub oxide: String,
    pub base_mol: f64,
    pub d_modulus: f64,
    pub d_strain: f64,
    pub d_cte: f64,
    pub d_density: f64,
    pub d_liquidus: f64,
}

pub const FEATURE_NAMES_29: [&str; 29] = [
    "SiO2",
    "Al2O3",
    "B2O3",
    "MgO",
    "CaO",
    "SrO",
    "BaO",
    "ZnO",
    "Li2O",
    "Na2O",
    "K2O",
    "P2O5",
    "TiO2",
    "ZrO2",
    "SnO2",
    "Fe2O3",
    "Sb2O3",
    "As2O3",
    "La2O3",
    "Y2O3",
    "RO_total",
    "R2O_total",
    "NetworkFormer",
    "RO/Al2O3",
    "MgO/RO",
    "CaO/RO",
    "SrO+BaO",
    "Al2O3/B2O3",
    "ExcessMod",
];

pub fn build_29_feature_vector(
    mol_parts: &[Component],
) -> ([f64; 29], EngineeredFeatures, HashMap<String, f64>) {
    let mut mol_map = HashMap::<String, f64>::new();
    for item in mol_parts {
        *mol_map.entry(item.oxide.clone()).or_insert(0.0) += item.amount;
    }
    let get = |ox: &str| *mol_map.get(ox).unwrap_or(&0.0);

    let sio2 = get("SiO2");
    let al2o3 = get("Al2O3");
    let b2o3 = get("B2O3");
    let mgo = get("MgO");
    let cao = get("CaO");
    let sro = get("SrO");
    let bao = get("BaO");
    let zno = get("ZnO");
    let li2o = get("Li2O");
    let na2o = get("Na2O");
    let k2o = get("K2O");
    let p2o5 = get("P2O5");
    let tio2 = get("TiO2");
    let zro2 = get("ZrO2");
    let sno2 = get("SnO2");
    let fe2o3 = get("Fe2O3");
    let sb2o3 = get("Sb2O3");
    let as2o3 = get("As2O3");
    let la2o3 = get("La2O3");
    let y2o3 = get("Y2O3");

    let ro_total = mgo + cao + sro + bao;
    let r2o_total = li2o + na2o + k2o;
    let network_former_sum = sio2 + al2o3 + b2o3 + p2o5;
    let ro_over_al2o3 = if al2o3 > 0.1 { ro_total / al2o3 } else { 0.0 };
    let mgo_over_ro = if ro_total > 0.1 { mgo / ro_total } else { 0.0 };
    let cao_over_ro = if ro_total > 0.1 { cao / ro_total } else { 0.0 };
    let sro_plus_bao = sro + bao;
    let al2o3_over_b2o3 = if b2o3 > 0.1 { al2o3 / b2o3 } else { 25.0 };
    let excess_modifier = ro_total + r2o_total - al2o3;

    let vec29 = [
        sio2,
        al2o3,
        b2o3,
        mgo,
        cao,
        sro,
        bao,
        zno,
        li2o,
        na2o,
        k2o,
        p2o5,
        tio2,
        zro2,
        sno2,
        fe2o3,
        sb2o3,
        as2o3,
        la2o3,
        y2o3,
        ro_total,
        r2o_total,
        network_former_sum,
        ro_over_al2o3,
        mgo_over_ro,
        cao_over_ro,
        sro_plus_bao,
        al2o3_over_b2o3,
        excess_modifier,
    ];

    let eng = EngineeredFeatures {
        ro_total_mol: ro_total,
        r2o_total_mol: r2o_total,
        network_former_sum_mol: network_former_sum,
        ro_over_al2o3_mol: ro_over_al2o3,
        mgo_over_ro_mol: mgo_over_ro,
        cao_over_ro_mol: cao_over_ro,
        sro_plus_bao_mol: sro_plus_bao,
        al2o3_over_b2o3_mol: al2o3_over_b2o3,
        excess_modifier_mol: excess_modifier,
    };

    (vec29, eng, mol_map)
}

fn eval_gbdt(gbdt: &GbdtModel, x: &[f64; 29]) -> f64 {
    let mut pred = gbdt.base_score;
    for tree in &gbdt.trees {
        let mut idx: i32 = 0;
        while idx >= 0 && (idx as usize) < tree.len() {
            let node = &tree[idx as usize];
            if node.f < 0 {
                pred += gbdt.learning_rate * node.v;
                break;
            }
            let f_idx = node.f as usize;
            if x[f_idx] <= node.t {
                idx = node.l;
            } else {
                idx = node.r;
            }
        }
    }
    pred
}

fn eval_mlp(mlp: &MlpModel, x: &[f64; 29]) -> f64 {
    let mut xs = [0.0; 29];
    for i in 0..29 {
        let mean = mlp.x_mean.get(i).copied().unwrap_or(0.0);
        let std = mlp.x_std.get(i).copied().unwrap_or(1.0).max(1e-6);
        xs[i] = (x[i] - mean) / std;
    }
    let hidden_dim = mlp.b1.len();
    let mut h = vec![0.0; hidden_dim];
    for j in 0..hidden_dim {
        let mut z = mlp.b1[j];
        for i in 0..29 {
            if let Some(row) = mlp.w1.get(i) {
                if let Some(&w) = row.get(j) {
                    z += xs[i] * w;
                }
            }
        }
        h[j] = z.tanh();
    }
    let mut out_norm = mlp.b2;
    for j in 0..hidden_dim {
        out_norm += h[j] * mlp.w2.get(j).copied().unwrap_or(0.0);
    }
    out_norm * mlp.y_std + mlp.y_mean
}

fn eval_ridge(ridge: &RidgeModel, x: &[f64; 29]) -> f64 {
    let mut y = ridge.intercept;
    for (i, &w) in ridge.weights.iter().enumerate() {
        if i < 29 {
            y += x[i] * w;
        }
    }
    y
}

pub fn predict_with_basis(parts: &[Component], basis: Basis) -> Prediction {
    predict_with_model(parts, basis, None)
}

/// Predicts 10 glass properties using either the built-in ensemble (`custom_model == None`)
/// or a user/AI-trained `CustomTrainedModel` (`custom_model == Some(...)`).
pub fn predict_with_model(
    parts: &[Component],
    basis: Basis,
    custom_model: Option<&CustomTrainedModel>,
) -> Prediction {
    let mol_parts = match basis {
        Basis::Mol => normalize(parts).unwrap_or_else(|_| parts.to_vec()),
        Basis::Wt => convert(parts, Basis::Wt, Basis::Mol).unwrap_or_else(|_| parts.to_vec()),
    };

    let (x29, features, _) = build_29_feature_vector(&mol_parts);
    let bundle = model_bundle();

    let ordered_keys = [
        "strain_point_C",
        "anneal_point_C",
        "softening_point_C",
        "youngs_modulus_GPa",
        "specific_modulus_GPa_cm3_g",
        "cte_10e7_per_C",
        "density_g_cm3",
        "liquidus_temp_C",
        "liquidus_viscosity_log10_P",
        "melting_temp_T200P_C",
    ];

    let mut pred_map = HashMap::<String, f64>::new();
    let mut breakdowns = Vec::with_capacity(ordered_keys.len());

    for &key in &ordered_keys {
        if let Some(m) = bundle.models.get(key) {
            let mut g_val = eval_gbdt(&m.gbdt, &x29);
            let mut m_val = eval_mlp(&m.mlp, &x29);
            let mut r_val = eval_ridge(&m.ridge, &x29);
            let [wg, wm, wr] = m.ensemble_weights;
            let mut ens = wg * g_val + wm * m_val + wr * r_val;
            let mut cv_r2 = m.cv_r2_ensemble;
            let mut cv_mae = m.cv_mae;
            let mut cv_rmse = m.cv_rmse;
            let mut cv_valid = m.cv_valid;
            let mut err_q90 = m.cv_abs_err_q90;
            let mut train_min = m.train_min;
            let mut train_max = m.train_max;
            let mut top_feats = m
                .feature_importances
                .iter()
                .take(3)
                .map(|fi| {
                    format!(
                        "{}({:.0}%)",
                        fi.feature.replace("_mol", ""),
                        fi.importance * 100.0
                    )
                })
                .collect::<Vec<_>>()
                .join(", ");

            if let Some(cm) = custom_model {
                if let Some(cp) = cm.properties.get(key) {
                  if let Some(net) = cp.mlp.as_ref().filter(|_| cp.network_only) {
                    // Imported network: its value is the prediction. It was not trained or
                    // validated here, so `cv_valid` stays false and the warning says so.
                    let v = eval_mlp(net, &x29);
                    if v.is_finite() {
                        ens = v;
                        m_val = v;
                        cv_r2 = cp.cv_r2;
                        cv_valid = cp.cv_valid;
                        // A band the provider did not declare (0 / None) must not read as "exactly
                        // known": the ± shown next to E then stays the built-in model's band.
                        if cp.cv_mae > 0.0 {
                            cv_mae = cp.cv_mae;
                        }
                        if cp.cv_rmse > 0.0 {
                            cv_rmse = cp.cv_rmse;
                        }
                        err_q90 = cp.err_q90.or(err_q90);
                        train_min = cp.train_min.or(train_min);
                        train_max = cp.train_max.or(train_max);
                        top_feats = format!("[network:{}] {}", cm.model_id, cp.top_features);
                    }
                  } else {
                    let mut ridge_custom = cp.intercept;
                    for (i, &w) in cp.weights.iter().take(29).enumerate() {
                        ridge_custom += x29[i] * w;
                    }
                    let xgb_custom = cp
                        .gbdt
                        .as_ref()
                        .map(|g| eval_gbdt(g, &x29))
                        .unwrap_or(ridge_custom);
                    let custom_val = if cp.gbdt.is_some() {
                        0.82 * xgb_custom + 0.18 * ridge_custom
                    } else {
                        ridge_custom
                    };
                    if custom_val.is_finite() {
                        if cp.gbdt.is_some() {
                            g_val = xgb_custom;
                        }
                        r_val = ridge_custom;
                        let alpha = cp.blend_custom.clamp(0.25, 0.92);
                        ens = alpha * custom_val + (1.0 - alpha) * ens;
                        cv_r2 = cp.cv_r2;
                        cv_mae = cp.cv_mae;
                        cv_rmse = cp.cv_rmse;
                        cv_valid = cp.cv_valid;
                        err_q90 = cp.err_q90;
                        train_min = cp.train_min;
                        train_max = cp.train_max;
                        top_feats = format!("[custom:{}] {}", cm.model_id, cp.top_features);
                    }
                  }
                }
            }

            pred_map.insert(key.to_string(), ens);

            breakdowns.push(ModelBreakdown {
                property_key: key.to_string(),
                label_zh: m.label_zh.clone(),
                unit: m.unit.clone(),
                ensemble_val: ens,
                gbdt_val: g_val,
                mlp_val: m_val,
                ridge_val: r_val,
                cv_r2,
                cv_mae,
                cv_rmse,
                top_features: top_feats,
                cv_valid,
                err_q90,
                train_min,
                train_max,
            });
        }
    }

    // What the ensemble predicts is what is reported: no hand-tuned alkali/ZrO2 corrections, no
    // forced anneal/softening offsets, no clamping and no silent default constants. Anything
    // suspicious is listed in `warnings` instead of being rewritten.
    let mut warnings: Vec<String> = Vec::new();
    let value_of = |k: &str| pred_map.get(k).copied().unwrap_or(f64::NAN);

    let strain_point_c = value_of("strain_point_C");
    let anneal_point_c = value_of("anneal_point_C");
    let softening_point_c = value_of("softening_point_C");
    let young_modulus = value_of("youngs_modulus_GPa");
    let density = value_of("density_g_cm3");
    // E/rho is an exact definition, so it is derived rather than predicted separately.
    let specific_modulus = if density > 0.1 {
        young_modulus / density
    } else {
        value_of("specific_modulus_GPa_cm3_g")
    };
    let cte = value_of("cte_10e7_per_C");
    let liquidus = value_of("liquidus_temp_C");
    let liquidus_viscosity_log10_p = value_of("liquidus_viscosity_log10_P");
    let liquidus_viscosity_kp = 10.0_f64.powf(liquidus_viscosity_log10_p) / 1000.0;
    let melting_temp_t200p_c = value_of("melting_temp_T200P_C");

    for b in &mut breakdowns {
        if b.property_key == "specific_modulus_GPa_cm3_g" {
            b.ensemble_val = specific_modulus;
        }
    }

    // --- warnings -----------------------------------------------------------------------------
    for b in &breakdowns {
        if !b.ensemble_val.is_finite() {
            warnings.push(format!("{}: prediction is not finite.", b.property_key));
            continue;
        }
        if !b.cv_valid {
            warnings.push(format!(
                "{}: no cross-patent validation exists for this model (single source patent or in-sample fit); \
                 treat the value as indicative only.",
                b.property_key
            ));
        } else if b.cv_r2 < MIN_USABLE_CV_R2 {
            warnings.push(format!(
                "{}: patent-grouped CV R²={:.2} (<{:.1}); the model barely beats the dataset mean for unseen patents, \
                 do not use it as a design constraint.",
                b.property_key, b.cv_r2, MIN_USABLE_CV_R2
            ));
        }
        if let (Some(lo), Some(hi)) = (b.train_min, b.train_max) {
            if b.ensemble_val < lo || b.ensemble_val > hi {
                warnings.push(format!(
                    "{}: predicted {:.2} is outside the training range [{:.2}, {:.2}] (extrapolation).",
                    b.property_key, b.ensemble_val, lo, hi
                ));
            }
        }
    }
    // Feature-range check runs for every model: the built-in ranges describe the patent data any
    // model is ultimately fitted on, and skipping it for trained models hid pure-SiO2 extrapolation.
    let mut out_of_range_features: Vec<String> = Vec::new();
    if !bundle.feature_ranges.is_empty() {
        for (i, name) in bundle.all_features.iter().enumerate().take(20) {
            if let Some([lo, hi]) = bundle.feature_ranges.get(name) {
                let v = x29[i];
                if v > *hi + 0.25 || (*lo > 0.0 && v < *lo - 0.25) {
                    let label = name.trim_end_matches("_mol").to_string();
                    warnings.push(format!(
                        "{label}={v:.2} mol% is outside the training range [{lo:.2}, {hi:.2}] (extrapolation)."
                    ));
                    out_of_range_features.push(label);
                }
            }
        }
    }
    if anneal_point_c.is_finite() && strain_point_c.is_finite() && anneal_point_c < strain_point_c {
        warnings.push(format!(
            "anneal point ({anneal_point_c:.0} °C) is predicted below the strain point ({strain_point_c:.0} °C): \
             physically inconsistent, the two models disagree."
        ));
    }
    if softening_point_c.is_finite() && anneal_point_c.is_finite() && softening_point_c < anneal_point_c {
        warnings.push(format!(
            "softening point ({softening_point_c:.0} °C) is predicted below the anneal point ({anneal_point_c:.0} °C): \
             physically inconsistent."
        ));
    }

    // `uncertainty` is shown as "± GPa" next to the Young's modulus, so it is that model's 90th
    // percentile patent-grouped absolute error. It falls back to the CV RMSE for custom models.
    let uncertainty = breakdowns
        .iter()
        .find(|b| b.property_key == "youngs_modulus_GPa")
        .map(|b| b.err_q90.unwrap_or(b.cv_rmse))
        .unwrap_or(0.0);

    Prediction {
        density,
        young_modulus,
        tg: strain_point_c,
        cte,
        liquidus,
        uncertainty,
        strain_point_c,
        anneal_point_c,
        softening_point_c,
        specific_modulus,
        liquidus_viscosity_log10_p,
        liquidus_viscosity_kp,
        melting_temp_t200p_c,
        features,
        breakdowns,
        warnings,
        out_of_range_features,
    }
}

/// Below this patent-grouped R² a property model is not used as a hard design constraint.
pub const MIN_USABLE_CV_R2: f64 = 0.5;

/// Solves a 29x29 regularized linear system `(A + lambda * I) x = b` via Gaussian elimination.
fn solve_linear_29(mut a: [[f64; 29]; 29], mut b: [f64; 29]) -> [f64; 29] {
    for k in 0..29 {
        let mut max_row = k;
        let mut max_val = a[k][k].abs();
        for i in (k + 1)..29 {
            if a[i][k].abs() > max_val {
                max_val = a[i][k].abs();
                max_row = i;
            }
        }
        if max_val < 1e-12 {
            continue;
        }
        if max_row != k {
            a.swap(k, max_row);
            b.swap(k, max_row);
        }
        let pivot = a[k][k];
        for i in (k + 1)..29 {
            let factor = a[i][k] / pivot;
            b[i] -= factor * b[k];
            for j in k..29 {
                a[i][j] -= factor * a[k][j];
            }
        }
    }
    let mut x = [0.0; 29];
    for i in (0..29).rev() {
        let mut sum = b[i];
        for j in (i + 1)..29 {
            sum -= a[i][j] * x[j];
        }
        if a[i][i].abs() > 1e-12 {
            x[i] = sum / a[i][i];
        }
    }
    x
}

/// Trains a new multi-property ML model (`CustomTrainedModel`) from a slice of `Composition` records
/// (combining user/AI updated compositions, ingested patent embodiments, and benchmark priors).

/// Pure-Rust XGBoost (2nd-order Gradient Boosted Decision Trees) trainer on the 29-feature space.
/// Builds `n_estimators` binary regression trees using exact XGBoost gain splitting:
/// `Gain = 0.5 * (G_L^2 / (H_L + lambda) + G_R^2 / (H_R + lambda) - (G_L + G_R)^2 / (H_L + H_R + lambda)) - gamma`
fn fit_xgboost_gbdt(
    rows: &[(&[f64; 29], f64, f64)],
    base_score: f64,
) -> (GbdtModel, [f64; 29]) {
    let n = rows.len();
    let n_estimators = 30usize;
    let max_depth = 4usize;
    let learning_rate = 0.15;
    let lambda = 2.0;
    let gamma = 1e-4;

    let mut preds = vec![base_score; n];
    let mut trees = Vec::with_capacity(n_estimators);
    let mut gain_imp = [0.0; 29];

    for _round in 0..n_estimators {
        let mut grads = vec![0.0; n];
        let mut hess = vec![0.0; n];
        for i in 0..n {
            let w = rows[i].1;
            let y = rows[i].2;
            grads[i] = w * (preds[i] - y);
            hess[i] = w;
        }

        let mut nodes = Vec::<TreeNodeModel>::new();
        let all_idx: Vec<usize> = (0..n).collect();

        fn build_node(
            indices: &[usize],
            depth: usize,
            max_depth: usize,
            rows: &[(&[f64; 29], f64, f64)],
            grads: &[f64],
            hess: &[f64],
            lambda: f64,
            gamma: f64,
            nodes: &mut Vec<TreeNodeModel>,
            gain_imp: &mut [f64; 29],
        ) -> usize {
            let g_sum: f64 = indices.iter().map(|&i| grads[i]).sum();
            let h_sum: f64 = indices.iter().map(|&i| hess[i]).sum();
            let leaf_val = -g_sum / (h_sum + lambda);

            if depth >= max_depth || indices.len() < 4 || h_sum < 1.0 {
                let idx = nodes.len();
                nodes.push(TreeNodeModel {
                    f: -1,
                    t: 0.0,
                    v: if leaf_val.is_finite() { leaf_val } else { 0.0 },
                    l: -1,
                    r: -1,
                });
                return idx;
            }

            let base_score_gain = (g_sum * g_sum) / (h_sum + lambda);
            let mut best_gain = 0.0;
            let mut best_feat = 0usize;
            let mut best_thresh = 0.0;

            for f in 0..29 {
                let mut f_min = f64::INFINITY;
                let mut f_max = f64::NEG_INFINITY;
                for &i in indices {
                    let v = rows[i].0[f];
                    if v < f_min { f_min = v; }
                    if v > f_max { f_max = v; }
                }
                if (f_max - f_min) <= 1e-5 {
                    continue;
                }
                // Evaluate 9 quantile/uniform candidate split thresholds
                for b in 1..=9 {
                    let thresh = f_min + (f_max - f_min) * (b as f64) / 10.0;
                    let mut g_l = 0.0;
                    let mut h_l = 0.0;
                    let mut cnt_l = 0usize;
                    for &i in indices {
                        if rows[i].0[f] <= thresh {
                            g_l += grads[i];
                            h_l += hess[i];
                            cnt_l += 1;
                        }
                    }
                    let cnt_r = indices.len() - cnt_l;
                    if cnt_l == 0 || cnt_r == 0 {
                        continue;
                    }
                    let g_r = g_sum - g_l;
                    let h_r = h_sum - h_l;
                    let gain = 0.5
                        * ((g_l * g_l) / (h_l + lambda)
                            + (g_r * g_r) / (h_r + lambda)
                            - base_score_gain)
                        - gamma;
                    if gain > best_gain {
                        best_gain = gain;
                        best_feat = f;
                        best_thresh = thresh;
                    }
                }
            }

            if best_gain <= 0.0 {
                let idx = nodes.len();
                nodes.push(TreeNodeModel {
                    f: -1,
                    t: 0.0,
                    v: if leaf_val.is_finite() { leaf_val } else { 0.0 },
                    l: -1,
                    r: -1,
                });
                return idx;
            }

            gain_imp[best_feat] += best_gain;
            let mut left_idx = Vec::with_capacity(indices.len());
            let mut right_idx = Vec::with_capacity(indices.len());
            for &i in indices {
                if rows[i].0[best_feat] <= best_thresh {
                    left_idx.push(i);
                } else {
                    right_idx.push(i);
                }
            }

            let cur_node_idx = nodes.len();
            nodes.push(TreeNodeModel {
                f: best_feat as i32,
                t: best_thresh,
                v: 0.0,
                l: 0,
                r: 0,
            });
            let l_child = build_node(
                &left_idx,
                depth + 1,
                max_depth,
                rows,
                grads,
                hess,
                lambda,
                gamma,
                nodes,
                gain_imp,
            );
            let r_child = build_node(
                &right_idx,
                depth + 1,
                max_depth,
                rows,
                grads,
                hess,
                lambda,
                gamma,
                nodes,
                gain_imp,
            );
            nodes[cur_node_idx].l = l_child as i32;
            nodes[cur_node_idx].r = r_child as i32;
            cur_node_idx
        }

        build_node(
            &all_idx,
            0,
            max_depth,
            rows,
            &grads,
            &hess,
            lambda,
            gamma,
            &mut nodes,
            &mut gain_imp,
        );

        // Update training predictions with the newly built tree
        for i in 0..n {
            let x = rows[i].0;
            let mut idx = 0usize;
            while idx < nodes.len() {
                let nd = &nodes[idx];
                if nd.f < 0 {
                    preds[i] += learning_rate * nd.v;
                    break;
                }
                let f = nd.f as usize;
                idx = if x[f] <= nd.t {
                    nd.l as usize
                } else {
                    nd.r as usize
                };
            }
        }
        trees.push(nodes);
    }

    (
        GbdtModel {
            base_score,
            learning_rate,
            n_estimators,
            max_depth,
            trees,
        },
        gain_imp,
    )
}

pub fn train_custom_model(
    model_id: &str,
    name: &str,
    description: &str,
    records: &[Composition],
) -> Result<CustomTrainedModel> {
    train_custom_model_with_source(model_id, name, description, "patents_and_lab", records)
}

pub fn train_custom_model_with_source(
    model_id: &str,
    name: &str,
    description: &str,
    training_source: &str,
    records: &[Composition],
) -> Result<CustomTrainedModel> {
    if records.is_empty() {
        bail!("No training compositions available to train model");
    }

    struct SampleRow {
        x: [f64; 29],
        weight: f64,
        /// Rows from one source (patent, lab batch…) are near-copies of each other; validation
        /// never splits a group across folds.
        group: String,
        e: Option<f64>,
        ts: Option<f64>,
        cte: Option<f64>,
        rho: Option<f64>,
        tl: Option<f64>,
    }

    let mut samples = Vec::with_capacity(records.len());
    for comp in records {
        let Ok(mol) = (match comp.basis {
            Basis::Mol => normalize(&comp.components),
            Basis::Wt => convert(&comp.components, Basis::Wt, Basis::Mol),
        }) else {
            continue;
        };
        let (x29, _, _) = build_29_feature_vector(&mol);
        if x29.iter().any(|v| !v.is_finite()) {
            continue;
        }
        // Property fields of a Composition only ever hold reported/measured values (predictions
        // live in `property_values` with kind='predicted' and never reach this function).
        let weight = match comp.source_kind.as_str() {
            "user_updated" | "patent_embodiment" | "patent_example" | "internal_reference" | "lab" => 14.0,
            "sciglass" => 3.5,
            "benchmark" | "ai_agent" => 2.5,
            _ => 0.6,
        };
        // Validation groups: the source patent when known, otherwise the source text.
        let group = match comp.patent_id.as_deref().filter(|p| !p.trim().is_empty()) {
            Some(p) => p.trim().to_ascii_uppercase(),
            None => {
                let s = comp.source.trim().to_ascii_lowercase();
                if s.is_empty() { comp.id.clone() } else { s }
            }
        };
        samples.push(SampleRow {
            x: x29,
            weight,
            group,
            e: comp.young_modulus.filter(|v| v.is_finite() && *v > 20.0 && *v < 160.0),
            ts: comp.strain_point.filter(|v| v.is_finite() && *v > 250.0 && *v < 1100.0),
            cte: comp.cte.filter(|v| v.is_finite() && *v > 5.0 && *v < 180.0),
            rho: comp.density.filter(|v| v.is_finite() && *v > 1.8 && *v < 6.5),
            tl: comp.liquidus.filter(|v| v.is_finite() && *v > 650.0 && *v < 1750.0),
        });
    }

    if samples.len() < 5 {
        bail!("Need at least 5 valid compositions to train a custom model");
    }

    type OptExtractor = fn(&SampleRow) -> Option<f64>;
    let targets: &[(&str, &str, &str, OptExtractor)] = &[
        ("youngs_modulus_GPa", "楊氏模數 (E)", "GPa", |s| s.e),
        ("strain_point_C", "應變點 (T_strain)", "°C", |s| s.ts),
        ("cte_10e7_per_C", "熱膨脹係數 (CTE)", "×10^-7/°C", |s| s.cte),
        ("density_g_cm3", "密度 (Density)", "g/cm³", |s| s.rho),
        ("liquidus_temp_C", "液相線溫度 (T_L)", "°C", |s| s.tl),
    ];

    let mut prop_models = HashMap::new();
    let mut skipped: Vec<String> = Vec::new();
    let n_total = samples.len();

    for &(pkey, label_zh, unit, extractor) in targets {
        // Only measured values are used as labels. No model-generated "background prior" rows.
        let rows: Vec<(&SampleRow, f64)> = samples
            .iter()
            .filter_map(|s| extractor(s).map(|y| (s, y)))
            .collect();
        if rows.len() < MIN_CUSTOM_ROWS {
            skipped.push(format!(
                "{pkey}: {} measured values (< {MIN_CUSTOM_ROWS}); model not trained, the built-in model is used for it",
                rows.len()
            ));
            continue;
        }
        let fit_rows: Vec<(&[f64; 29], f64, f64)> =
            rows.iter().map(|(s, y)| (&s.x, s.weight, *y)).collect();

        // --- out-of-fold validation, grouped by source ---
        let mut distinct: Vec<&str> = rows.iter().map(|(s, _)| s.group.as_str()).collect();
        distinct.sort_unstable();
        distinct.dedup();
        let grouped = distinct.len() >= 3;
        let k = 5usize;
        let fold_of: Vec<usize> = assign_folds(
            &rows.iter().map(|(s, _)| s.group.as_str()).collect::<Vec<_>>(),
            k,
            grouped,
        );
        // Validation cost is bounded: very large sets are validated on a deterministic subsample.
        let stride = (rows.len() / CV_MAX_ROWS).max(1);
        let mut oof: Vec<(f64, f64)> = Vec::new(); // (truth, prediction)
        for fold in 0..k {
            let train: Vec<(&[f64; 29], f64, f64)> = fit_rows
                .iter()
                .enumerate()
                .filter(|(i, _)| fold_of[*i] != fold && i % stride == 0)
                .map(|(_, r)| *r)
                .collect();
            let valid_idx: Vec<usize> = (0..rows.len())
                .filter(|i| fold_of[*i] == fold && i % stride == 0)
                .collect();
            if train.len() < 10 || valid_idx.is_empty() {
                continue;
            }
            let Some(fit) = fit_ridge_gbdt(&train) else { continue };
            for i in valid_idx {
                oof.push((fit_rows[i].2, blend_predict(&fit, fit_rows[i].0)));
            }
        }
        let (r2, mae, rmse, err_q90) = oof_metrics(&oof);

        // --- final model on all measured rows ---
        let Some(fit) = fit_ridge_gbdt(&fit_rows) else {
            skipped.push(format!("{pkey}: fit failed (degenerate data)"));
            continue;
        };
        let (y_min, y_max) = fit_rows
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), r| (lo.min(r.2), hi.max(r.2)));

        let mut feat_ranks: Vec<(usize, f64)> = (0..29)
            .map(|j| (j, fit.gain_imp[j] + 0.1 * fit.beta_std[j].abs()))
            .collect();
        feat_ranks.sort_by(|a, b| b.1.total_cmp(&a.1));
        let rank_sum: f64 = feat_ranks.iter().map(|r| r.1).sum::<f64>().max(1e-6);
        let top_features = feat_ranks
            .iter()
            .take(3)
            .map(|&(idx, mag)| format!("{}({:.0}%)", FEATURE_NAMES_29[idx], mag / rank_sum * 100.0))
            .collect::<Vec<_>>()
            .join(", ");

        prop_models.insert(
            pkey.to_string(),
            CustomPropertyModel {
                property_key: pkey.to_string(),
                label_zh: label_zh.to_string(),
                unit: unit.to_string(),
                n_samples: rows.len(),
                cv_r2: r2,
                cv_mae: mae,
                cv_rmse: rmse,
                cv_valid: grouped && !oof.is_empty(),
                err_q90: Some(err_q90),
                train_min: Some(y_min),
                train_max: Some(y_max),
                intercept: fit.intercept,
                weights: fit.weights.clone(),
                gbdt: Some(fit.gbdt),
                blend_custom: 0.88,
                top_features,
                mlp: None,
                network_only: false,
            },
        );
    }

    if prop_models.is_empty() {
        bail!(
            "No property has enough measured values to train (need >= {MIN_CUSTOM_ROWS} per property). {}",
            skipped.join("; ")
        );
    }

    // 0.0 means "not trained / not available"; per-property `cv_valid` says whether a value is real.
    let cv_of = |k: &str| prop_models.get(k).map_or(0.0, |m| m.cv_r2);
    let (cv_r2_e, cv_r2_ts, cv_r2_cte) = (
        cv_of("youngs_modulus_GPa"),
        cv_of("strain_point_C"),
        cv_of("cte_10e7_per_C"),
    );
    let description = if skipped.is_empty() {
        description.to_string()
    } else {
        format!("{description} [not trained: {}]", skipped.join("; "))
    };

    Ok(CustomTrainedModel {
        model_id: model_id.to_string(),
        name: name.to_string(),
        description,
        training_source: training_source.to_string(),
        created_at: chrono::Utc::now().format("%Y-%m-%d %H:%M UTC").to_string(),
        sample_count: n_total,
        cv_r2_e,
        cv_r2_ts,
        cv_r2_cte,
        properties: prop_models,
    })
}

/// Minimum number of measured values before a custom property model is trained.
pub const MIN_CUSTOM_ROWS: usize = 30;
/// Upper bound on rows used for out-of-fold validation (keeps in-app training responsive).
const CV_MAX_ROWS: usize = 4000;

struct RidgeGbdtFit {
    intercept: f64,
    weights: Vec<f64>,
    beta_std: [f64; 29],
    gbdt: GbdtModel,
    gain_imp: [f64; 29],
}

/// Weighted ridge + GBDT on the 29-feature space (rows are `(x, weight, y)`).
fn fit_ridge_gbdt(rows: &[(&[f64; 29], f64, f64)]) -> Option<RidgeGbdtFit> {
    let total_w: f64 = rows.iter().map(|r| r.1).sum::<f64>().max(1e-6);
    let mut x_mean = [0.0; 29];
    for (x, w, _) in rows {
        for j in 0..29 {
            x_mean[j] += *w * x[j] / total_w;
        }
    }
    let mut x_std = [0.0; 29];
    for (x, w, _) in rows {
        for j in 0..29 {
            let d = x[j] - x_mean[j];
            x_std[j] += *w * d * d / total_w;
        }
    }
    for j in 0..29 {
        x_std[j] = x_std[j].sqrt().max(1e-3);
    }
    let y_mean: f64 = rows.iter().map(|(_, w, y)| *w * *y).sum::<f64>() / total_w;
    let mut xtx = [[0.0; 29]; 29];
    let mut xty = [0.0; 29];
    for j in 0..29 {
        xtx[j][j] = 3.5;
    }
    for (x, w, y) in rows {
        let y_c = *y - y_mean;
        for i in 0..29 {
            let xi = (x[i] - x_mean[i]) / x_std[i];
            xty[i] += *w * xi * y_c;
            for j in 0..29 {
                let xj = (x[j] - x_mean[j]) / x_std[j];
                xtx[i][j] += *w * xi * xj;
            }
        }
    }
    let beta_std = solve_linear_29(xtx, xty);
    let mut weights = vec![0.0; 29];
    let mut intercept = y_mean;
    for j in 0..29 {
        let wj = beta_std[j] / x_std[j];
        weights[j] = if wj.is_finite() { wj } else { 0.0 };
        intercept -= weights[j] * x_mean[j];
    }
    if !intercept.is_finite() {
        return None;
    }
    let (gbdt, gain_imp) = fit_xgboost_gbdt(rows, y_mean);
    Some(RidgeGbdtFit {
        intercept,
        weights,
        beta_std,
        gbdt,
        gain_imp,
    })
}

fn blend_predict(fit: &RidgeGbdtFit, x: &[f64; 29]) -> f64 {
    let mut ridge = fit.intercept;
    for j in 0..29 {
        ridge += x[j] * fit.weights[j];
    }
    0.82 * eval_gbdt(&fit.gbdt, x) + 0.18 * ridge
}

/// Fold index per row. Grouped: whole groups go to one fold (largest groups first, least-loaded
/// fold). Otherwise rows are spread by a fixed-seed shuffle.
fn assign_folds(groups: &[&str], k: usize, grouped: bool) -> Vec<usize> {
    let n = groups.len();
    if grouped {
        let mut sizes: HashMap<&str, usize> = HashMap::new();
        for g in groups {
            *sizes.entry(g).or_insert(0) += 1;
        }
        let mut order: Vec<(&str, usize)> = sizes.into_iter().collect();
        order.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
        let mut load = vec![0usize; k];
        let mut fold_of_group: HashMap<&str, usize> = HashMap::new();
        for (g, size) in order {
            let f = (0..k).min_by_key(|f| load[*f]).unwrap_or(0);
            load[f] += size;
            fold_of_group.insert(g, f);
        }
        groups.iter().map(|g| fold_of_group[g]).collect()
    } else {
        let mut idx: Vec<usize> = (0..n).collect();
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        for i in (1..n).rev() {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            idx.swap(i, (state >> 33) as usize % (i + 1));
        }
        let mut out = vec![0usize; n];
        for (pos, i) in idx.into_iter().enumerate() {
            out[i] = pos % k;
        }
        out
    }
}

/// (R², MAE, RMSE, 90th percentile absolute error) of `(truth, prediction)` pairs.
fn oof_metrics(pairs: &[(f64, f64)]) -> (f64, f64, f64, f64) {
    if pairs.len() < 2 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let n = pairs.len() as f64;
    let mean = pairs.iter().map(|p| p.0).sum::<f64>() / n;
    let ss_res: f64 = pairs.iter().map(|p| (p.0 - p.1).powi(2)).sum();
    let ss_tot: f64 = pairs.iter().map(|p| (p.0 - mean).powi(2)).sum();
    let mae = pairs.iter().map(|p| (p.0 - p.1).abs()).sum::<f64>() / n;
    let mut abs: Vec<f64> = pairs.iter().map(|p| (p.0 - p.1).abs()).collect();
    abs.sort_by(|a, b| a.total_cmp(b));
    let q90 = abs[((abs.len() as f64 - 1.0) * 0.9).round() as usize];
    let r2 = if ss_tot > 1e-12 { 1.0 - ss_res / ss_tot } else { 0.0 };
    (r2, mae, (ss_res / n).sqrt(), q90)
}

/// Rough applicability check for the silicate display-glass training space.
pub fn in_domain(pred: &Prediction) -> bool {
    let f = &pred.features;
    f.network_former_sum_mol >= 35.0 && f.r2o_total_mol <= 45.0 && pred.out_of_range_features.is_empty()
}

pub fn model_summary_lines() -> Vec<String> {
    let b = model_bundle();
    let mut lines = vec![format!(
        "Embedded model bundle v{} · {} training rows · {} features",
        b.schema_version,
        b.dataset_rows,
        b.all_features.len()
    )];
    let mut keys: Vec<&String> = b.models.keys().collect();
    keys.sort();
    for k in keys {
        let m = &b.models[k];
        lines.push(format!(
            "{} ({}): CV R² {:.3} · MAE {:.2} {} · n={}",
            m.label_en, k, m.cv_r2_ensemble, m.cv_mae, m.unit, m.n_samples
        ));
    }
    lines
}

pub fn predict_demo(parts: &[Component]) -> Prediction {
    predict_with_basis(parts, Basis::Mol)
}

pub fn extract_metric(parts: &[Component], basis: Basis, pred: &Prediction, key: &str) -> Option<f64> {
    let k = key.trim();
    match k.to_ascii_lowercase().as_str() {
        "young_modulus" | "youngs_modulus_gpa" | "e" => return Some(pred.young_modulus),
        "specific_modulus" | "e/rho" => return Some(pred.specific_modulus),
        "strain_point_c" | "strain_point" | "t_strain" | "tg" => return Some(pred.strain_point_c),
        "anneal_point_c" | "anneal_point" | "t_anneal" => return Some(pred.anneal_point_c),
        "softening_point_c" | "softening_point" => return Some(pred.softening_point_c),
        "cte" | "cte_10e7_per_c" => return Some(pred.cte),
        "density" | "density_g_cm3" | "rho" => return Some(pred.density),
        "liquidus" | "liquidus_temp_c" | "t_l" => return Some(pred.liquidus),
        "liquidus_viscosity_kp" | "eta_l" => return Some(pred.liquidus_viscosity_kp),
        "liquidus_viscosity_log10_p" | "log10_eta_l" => {
            return Some(pred.liquidus_viscosity_log10_p)
        }
        "melting_temp_t200p_c" | "t200p" => return Some(pred.melting_temp_t200p_c),
        "ro_total" | "ro" => return Some(pred.features.ro_total_mol),
        "r2o_total" | "r2o" => return Some(pred.features.r2o_total_mol),
        "ro/al2o3" | "ro_over_al2o3" => return Some(pred.features.ro_over_al2o3_mol),
        "mgo/ro" | "mgo_over_ro" => return Some(pred.features.mgo_over_ro_mol),
        "al2o3/b2o3" | "al2o3_over_b2o3" => return Some(pred.features.al2o3_over_b2o3_mol),
        _ => {}
    }
    let mol_parts = match basis {
        Basis::Mol => normalize(parts).ok()?,
        Basis::Wt => convert(parts, Basis::Wt, Basis::Mol).ok()?,
    };
    let canon = canonical_oxide_name(k);
    Some(
        mol_parts
            .iter()
            .find(|c| c.oxide.eq_ignore_ascii_case(&canon))
            .map_or(0.0, |c| c.amount),
    )
}

pub fn sweep_oxide_sensitivity(
    base_parts: &[Component],
    basis: Basis,
    oxide: &str,
    half_span: f64,
    steps: usize,
) -> Vec<SensitivityPoint> {
    sweep_oxide_sensitivity_with_model(base_parts, basis, oxide, half_span, steps, None)
}

pub fn sweep_oxide_sensitivity_with_model(
    base_parts: &[Component],
    basis: Basis,
    oxide: &str,
    half_span: f64,
    steps: usize,
    custom_model: Option<&CustomTrainedModel>,
) -> Vec<SensitivityPoint> {
    let Ok(mol_base) = (match basis {
        Basis::Mol => normalize(base_parts),
        Basis::Wt => convert(base_parts, Basis::Wt, Basis::Mol),
    }) else {
        return Vec::new();
    };
    let canon = canonical_oxide_name(oxide);
    let n = steps.max(3);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let frac = (i as f64) / ((n - 1) as f64);
        let delta = -half_span + frac * (2.0 * half_span);
        if let Ok(swept) = adjust_oxide(&mol_base, &canon, delta) {
            let ox_val = swept
                .iter()
                .find(|c| c.oxide == canon)
                .map_or(0.0, |c| c.amount);
            let pred = predict_with_model(&swept, Basis::Mol, custom_model);
            out.push(SensitivityPoint {
                delta_mol: delta,
                oxide_mol: ox_val,
                prediction: pred,
            });
        }
    }
    out
}

pub fn compute_oxide_jacobian(
    base_parts: &[Component],
    basis: Basis,
) -> Vec<OxideSensitivityRow> {
    compute_oxide_jacobian_with_model(base_parts, basis, None)
}

pub fn compute_oxide_jacobian_with_model(
    base_parts: &[Component],
    basis: Basis,
    custom_model: Option<&CustomTrainedModel>,
) -> Vec<OxideSensitivityRow> {
    let Ok(mol_base) = (match basis {
        Basis::Mol => normalize(base_parts),
        Basis::Wt => convert(base_parts, Basis::Wt, Basis::Mol),
    }) else {
        return Vec::new();
    };
    let base_pred = predict_with_model(&mol_base, Basis::Mol, custom_model);
    let oxides = [
        "Al2O3", "B2O3", "MgO", "CaO", "SrO", "BaO", "ZnO", "Li2O", "Na2O", "K2O", "ZrO2", "TiO2",
        "P2O5",
    ];
    let mut rows = Vec::with_capacity(oxides.len());
    for &ox in &oxides {
        let base_mol = mol_base
            .iter()
            .find(|c| c.oxide == ox)
            .map_or(0.0, |c| c.amount);
        if let Ok(plus_parts) = adjust_oxide(&mol_base, ox, 1.0) {
            let p_plus = predict_with_model(&plus_parts, Basis::Mol, custom_model);
            rows.push(OxideSensitivityRow {
                oxide: ox.to_string(),
                base_mol,
                d_modulus: p_plus.young_modulus - base_pred.young_modulus,
                d_strain: p_plus.strain_point_c - base_pred.strain_point_c,
                d_cte: p_plus.cte - base_pred.cte,
                d_density: p_plus.density - base_pred.density,
                d_liquidus: p_plus.liquidus - base_pred.liquidus,
            });
        }
    }
    rows
}

/// Engineering default for "close to the claim": a patent is BORDERLINE while every violated
/// bound is missed by less than this many normalised units (1 unit = 1 percentage point for an
/// oxide bound; 5% of the bound for a ratio/expression bound). It is NOT a legal standard and is
/// meant to be replaced by a value the patent team defines.
pub const NEAR_BOUNDARY_NORM: f64 = 0.5;

/// Calendar date as (year, month, day); tuples compare chronologically.
pub type YmD = (i32, u32, u32);

pub fn parse_ymd(s: &str) -> Option<YmD> {
    let mut it = s.trim().splitn(3, '-');
    let y = it.next()?.parse::<i32>().ok()?;
    let m = it.next()?.parse::<u32>().ok()?;
    let d = it
        .next()?
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect::<String>()
        .parse::<u32>()
        .ok()?;
    ((1..=12).contains(&m) && (1..=31).contains(&d)).then_some((y, m, d))
}

fn today_utc() -> YmD {
    use chrono::Datelike;
    let d = chrono::Utc::now().date_naive();
    (d.year(), d.month(), d.day())
}

// ---------------------------------------------------------------------------------------------
// Expression evaluator for claim relations such as "(MgO + CaO + SrO + BaO) / Al2O3".
// ---------------------------------------------------------------------------------------------
#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Num(f64),
    Id(String),
    Plus,
    Minus,
    Star,
    Slash,
    LParen,
    RParen,
}

fn tokenize(s: &str) -> Result<Vec<Tok>, String> {
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0;
    let mut out = Vec::new();
    while i < chars.len() {
        let c = chars[i];
        match c {
            ' ' | '\t' => i += 1,
            '+' => {
                out.push(Tok::Plus);
                i += 1;
            }
            '-' => {
                out.push(Tok::Minus);
                i += 1;
            }
            '*' | '×' => {
                out.push(Tok::Star);
                i += 1;
            }
            '/' | '÷' => {
                out.push(Tok::Slash);
                i += 1;
            }
            '(' => {
                out.push(Tok::LParen);
                i += 1;
            }
            ')' => {
                out.push(Tok::RParen);
                i += 1;
            }
            c if c.is_ascii_digit() || c == '.' => {
                let st = i;
                while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '.') {
                    i += 1;
                }
                let t: String = chars[st..i].iter().collect();
                out.push(Tok::Num(t.parse::<f64>().map_err(|_| format!("bad number '{t}'"))?));
            }
            c if c.is_ascii_alphabetic() || c == '_' => {
                let st = i;
                while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                    i += 1;
                }
                out.push(Tok::Id(chars[st..i].iter().collect()));
            }
            other => return Err(format!("unexpected character '{other}'")),
        }
    }
    Ok(out)
}

struct ExprParser<'a> {
    toks: Vec<Tok>,
    pos: usize,
    vars: &'a dyn Fn(&str) -> Option<f64>,
}

impl ExprParser<'_> {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn expr(&mut self) -> Result<f64, String> {
        let mut acc = self.term()?;
        while let Some(t) = self.peek() {
            match t {
                Tok::Plus => {
                    self.pos += 1;
                    acc += self.term()?;
                }
                Tok::Minus => {
                    self.pos += 1;
                    acc -= self.term()?;
                }
                _ => break,
            }
        }
        Ok(acc)
    }

    fn term(&mut self) -> Result<f64, String> {
        let mut acc = self.factor()?;
        while let Some(t) = self.peek() {
            match t {
                Tok::Star => {
                    self.pos += 1;
                    acc *= self.factor()?;
                }
                Tok::Slash => {
                    self.pos += 1;
                    let den = self.factor()?;
                    // Same guard the hard-coded relations always used: a zero denominator reads as 1e-6.
                    acc /= if den.abs() < 1e-6 { 1e-6 } else { den };
                }
                _ => break,
            }
        }
        Ok(acc)
    }

    fn factor(&mut self) -> Result<f64, String> {
        let tok = self.toks.get(self.pos).cloned().ok_or("expression ends unexpectedly")?;
        self.pos += 1;
        match tok {
            Tok::Num(v) => Ok(v),
            Tok::Minus => Ok(-self.factor()?),
            Tok::Id(name) => (self.vars)(&name).ok_or_else(|| format!("unknown component '{name}'")),
            Tok::LParen => {
                let v = self.expr()?;
                match self.toks.get(self.pos) {
                    Some(Tok::RParen) => {
                        self.pos += 1;
                        Ok(v)
                    }
                    _ => Err("missing ')'".into()),
                }
            }
            other => Err(format!("unexpected token {other:?}")),
        }
    }
}

/// Evaluates `expr` (+ - * / parentheses, numbers, component names) with `vars` supplying values.
pub fn eval_expr(expr: &str, vars: &dyn Fn(&str) -> Option<f64>) -> Result<f64, String> {
    let toks = tokenize(expr)?;
    if toks.is_empty() {
        return Err("empty expression".into());
    }
    let mut p = ExprParser { toks, pos: 0, vars };
    let v = p.expr()?;
    if p.pos != p.toks.len() {
        return Err(format!("trailing input after position {}", p.pos));
    }
    if v.is_finite() { Ok(v) } else { Err("result is not finite".into()) }
}

/// Predicted value of a patent property bound plus a typical error band, if a usable model exists.
/// `Err` carries the reason a bound cannot be checked (reported, never silently skipped).
fn property_with_error(pk: &str, pred: &Prediction) -> Result<(f64, f64), String> {
    let (val, bkey, is_kp) = match pk {
        "strain_point_C" | "Ts" => (pred.strain_point_c, "strain_point_C", false),
        "anneal_point_C" => (pred.anneal_point_c, "anneal_point_C", false),
        "softening_point_C" => (pred.softening_point_c, "softening_point_C", false),
        "youngs_modulus_GPa" | "young_modulus" | "E" => (pred.young_modulus, "youngs_modulus_GPa", false),
        "specific_modulus_GPa_cm3_g" => (pred.specific_modulus, "specific_modulus_GPa_cm3_g", false),
        "cte_10e7_per_C" | "cte" | "CTE" => (pred.cte, "cte_10e7_per_C", false),
        "density_g_cm3" | "density" => (pred.density, "density_g_cm3", false),
        "liquidus_temp_C" | "liquidus" | "TL" => (pred.liquidus, "liquidus_temp_C", false),
        "liquidus_viscosity_kP" => (pred.liquidus_viscosity_kp, "liquidus_viscosity_log10_P", true),
        "melting_temp_T200P_C" => (pred.melting_temp_t200p_c, "melting_temp_T200P_C", false),
        "tg" | "tg_C" | "Tg" => {
            return Err(format!(
                "{pk}: no glass-transition model exists (the 'tg' field is only an alias of the strain point)"
            ));
        }
        other => return Err(format!("{other}: no model for this property")),
    };
    let Some(b) = pred.breakdowns.iter().find(|b| b.property_key == bkey) else {
        return Err(format!("{pk}: model output missing"));
    };
    if !b.cv_valid {
        return Err(format!("{pk}: model has no cross-patent validation"));
    }
    if b.cv_r2 < MIN_USABLE_CV_R2 {
        return Err(format!(
            "{pk}: model is not reliable (patent-grouped CV R²={:.2} < {:.1})",
            b.cv_r2, MIN_USABLE_CV_R2
        ));
    }
    if !val.is_finite() {
        return Err(format!("{pk}: prediction is not finite"));
    }
    let err = b.err_q90.unwrap_or(b.cv_rmse * 1.645);
    let err = if is_kp { val * (10f64.powf(err) - 1.0) } else { err };
    Ok((val, err))
}

pub fn evaluate_fto(parts: &[Component], basis: Basis, pred: &Prediction) -> FtoSummaryReport {
    evaluate_fto_with_custom(parts, basis, pred, &[])
}

/// Evaluates FTO across all built-in patents PLUS any user/AI-ingested `custom_patents` in DuckDB.
pub fn evaluate_fto_with_custom(
    parts: &[Component],
    basis: Basis,
    pred: &Prediction,
    custom_patents: &[PatentClaimRecord],
) -> FtoSummaryReport {
    evaluate_fto_at(parts, basis, pred, custom_patents, today_utc())
}

/// Same as [`evaluate_fto_with_custom`] with an explicit "today" (used by tests).
///
/// Verdict rules (all per patent, not per claim - the data model has one claim set per patent):
/// * expired: `expiry_date` is before `today`, or the status text says expired/ceased/lapsed;
/// * HIGH RISK: every composition/relation bound is satisfied and no reliable property bound is
///   escaped; WATCH: composition inside, but a reliable property bound is escaped by more than the
///   model's typical error;
/// * BORDERLINE: at least one bound is violated, but every violation is smaller than
///   [`NEAR_BOUNDARY_NORM`];
/// * CLEAR: some bound is violated by at least that margin (entering the claim would require
///   moving the composition at least that far).
pub fn evaluate_fto_at(
    parts: &[Component],
    basis: Basis,
    pred: &Prediction,
    custom_patents: &[PatentClaimRecord],
    today: YmD,
) -> FtoSummaryReport {
    evaluate_fto_scoped(parts, basis, pred, custom_patents, today, builtin_patent_scan())
}

static BUILTIN_PATENT_SCAN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Whether the FTO scan includes the built-in claim sets (`data/patents.json`). The default is
/// `true`; the data-source catalog (`builtin-patents` source) switches it off when the user
/// deactivates that source. Extra scanned claim sets travel in `custom_patents`.
pub fn builtin_patent_scan() -> bool {
    BUILTIN_PATENT_SCAN.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn set_builtin_patent_scan(enabled: bool) {
    BUILTIN_PATENT_SCAN.store(enabled, std::sync::atomic::Ordering::Relaxed);
}

/// [`evaluate_fto_at`] with an explicit choice of whether the built-in claim sets are scanned
/// (used by tests so they never depend on the process-wide switch).
pub fn evaluate_fto_scoped(
    parts: &[Component],
    basis: Basis,
    pred: &Prediction,
    custom_patents: &[PatentClaimRecord],
    today: YmD,
    include_builtin: bool,
) -> FtoSummaryReport {
    let mol_parts = match basis {
        Basis::Mol => normalize(parts).unwrap_or_else(|_| parts.to_vec()),
        Basis::Wt => convert(parts, Basis::Wt, Basis::Mol).unwrap_or_else(|_| parts.to_vec()),
    };
    let wt_parts =
        convert(&mol_parts, Basis::Mol, Basis::Wt).unwrap_or_else(|_| mol_parts.clone());

    let mut mol_map = HashMap::<String, f64>::new();
    for c in &mol_parts {
        *mol_map.entry(c.oxide.clone()).or_insert(0.0) += c.amount;
    }
    let mut wt_map = HashMap::<String, f64>::new();
    for c in &wt_parts {
        *wt_map.entry(c.oxide.clone()).or_insert(0.0) += c.amount;
    }

    let bundle = fto_bundle();
    let mut all_patents: Vec<&PatentClaimRecord> =
        Vec::with_capacity(bundle.patents.len() + custom_patents.len());
    for cp in custom_patents {
        all_patents.push(cp);
    }
    if include_builtin {
        for bp in &bundle.patents {
            if !custom_patents.iter().any(|c| c.patent_id.eq_ignore_ascii_case(&bp.patent_id)) {
                all_patents.push(bp);
            }
        }
    }

    let mut results = Vec::with_capacity(all_patents.len());
    let mut high_risk_count = 0;
    let mut watch_count = 0;
    let mut borderline_count = 0;
    let mut clear_count = 0;
    let mut expired_count = 0;
    let mut scope_unknown_count = 0;

    for pat in all_patents {
        let replaces_builtin = include_builtin
            && custom_patents.iter().any(|c| std::ptr::eq(c, pat))
            && bundle.patents.iter().any(|b| b.patent_id.eq_ignore_ascii_case(&pat.patent_id));
        let comp = if pat.basis != "wt%" { &mol_map } else { &wt_map };
        let get_ox = |k: &str| *comp.get(k).unwrap_or(&0.0);

        let mut safe_harbors = Vec::new();
        let mut unevaluated = Vec::new();
        let mut notes = Vec::new();
        if replaces_builtin {
            notes.push(format!(
                "an ingested version of {} (approved by a human) replaces the built-in claim set in this scan",
                pat.patent_id
            ));
        }
        let mut matched_count = 0usize;
        // Normalised miss of every violated bound; the patent is "entered" only when all are fixed,
        // so the distance to the claim is the largest of them.
        let mut violations: Vec<f64> = Vec::new();

        let mut ox_keys: Vec<&String> = pat.oxide_bounds.keys().collect();
        ox_keys.sort();
        for ox in ox_keys {
            let [lo, hi] = pat.oxide_bounds[ox];
            let val = match ox.as_str() {
                "R2O_total" => get_ox("Li2O") + get_ox("Na2O") + get_ox("K2O"),
                "RO_total" => get_ox("MgO") + get_ox("CaO") + get_ox("SrO") + get_ox("BaO"),
                other => get_ox(other),
            };
            if val >= lo - 1e-5 && val <= hi + 1e-5 {
                matched_count += 1;
            } else if val < lo {
                violations.push(lo - val);
                safe_harbors.push(format!("{}={:.2}% < {}% ({})", ox, val, lo, pat.basis));
            } else {
                violations.push(val - hi);
                safe_harbors.push(format!("{}={:.2}% > {}% ({})", ox, val, hi, pat.basis));
            }
        }

        for rc in &pat.relational_constraints {
            let rc_basis = rc.basis.as_deref().unwrap_or(&pat.basis);
            let rc_comp = if rc_basis != "wt%" { &mol_map } else { &wt_map };
            let g = |k: &str| *rc_comp.get(k).unwrap_or(&0.0);
            let lookup = |name: &str| -> Option<f64> {
                match name {
                    "RO" | "RO_total" => Some(g("MgO") + g("CaO") + g("SrO") + g("BaO")),
                    "R2O" | "R2O_total" => Some(g("Li2O") + g("Na2O") + g("K2O")),
                    other => {
                        let canon = canonical_oxide_name(other);
                        OXIDES.iter().any(|(n, _)| *n == canon).then(|| g(&canon))
                    }
                }
            };
            match eval_expr(&rc.expr, &lookup) {
                Ok(val) => {
                    if val >= rc.min - 1e-5 && val <= rc.max + 1e-5 {
                        matched_count += 1;
                    } else {
                        let (bound, miss, sign) = if val < rc.min {
                            (rc.min, rc.min - val, "<")
                        } else {
                            (rc.max, val - rc.max, ">")
                        };
                        // Ratio bounds are scaled so that 0.5 units is 2.5% of the bound.
                        violations.push(miss / (0.05 * bound.abs().max(1.0)));
                        safe_harbors.push(format!("{}={:.3} {} {}", rc.name, val, sign, bound));
                    }
                }
                Err(e) => unevaluated.push(format!("{} [{}]: {}", rc.name, rc.expr, e)),
            }
        }
        // oxide bounds above are in percentage points (scale 1); keep both on one axis
        let max_violation_norm = violations
            .iter()
            .copied()
            .fold(None, |acc: Option<f64>, v| Some(acc.map_or(v, |a| a.max(v))));

        let mut property_escapes = Vec::new();
        let mut pkeys: Vec<&String> = pat.property_bounds.keys().collect();
        pkeys.sort();
        for pk in pkeys {
            let pb = &pat.property_bounds[pk];
            match property_with_error(pk, pred) {
                Err(reason) => unevaluated.push(reason),
                Ok((v, err)) => {
                    if let Some(min_v) = pb.min {
                        if v < min_v - err {
                            property_escapes.push(format!("{}={:.1} < {} (model error ±{:.1})", pk, v, min_v, err));
                        } else if v < min_v {
                            notes.push(format!(
                                "{pk}: predicted {v:.1} is below {min_v} but within the model error ±{err:.1}: not counted as an escape"
                            ));
                        }
                    }
                    if let Some(max_v) = pb.max {
                        if v > max_v + err {
                            property_escapes.push(format!("{}={:.1} > {} (model error ±{:.1})", pk, v, max_v, err));
                        } else if v > max_v {
                            notes.push(format!(
                                "{pk}: predicted {v:.1} is above {max_v} but within the model error ±{err:.1}: not counted as an escape"
                            ));
                        }
                    }
                }
            }
        }

        let st_lower = pat.status.to_lowercase();
        let expiry = parse_ymd(&pat.expiry_date);
        let expired_by_date = expiry.is_some_and(|e| e < today);
        let expired_by_text = ["expired", "ceased", "lapsed", "withdrawn", "abandoned"]
            .iter()
            .any(|w| st_lower.contains(w));
        let is_expired = expired_by_date || expired_by_text;
        if expired_by_date && !expired_by_text {
            notes.push(format!(
                "expiry_date {} is already past but the status text reads '{}': verify the legal status with the patent team \
                 (term adjustment, maintenance fees, terminal disclaimer).",
                pat.expiry_date, pat.status
            ));
        }
        if expiry.is_none() && !expired_by_text {
            notes.push(format!("expiry_date '{}' could not be parsed; expiry not checked.", pat.expiry_date));
        }

        let near = max_violation_norm.is_some_and(|v| v < NEAR_BOUNDARY_NORM);
        // No composition bound was evaluated at all: "no violation" would be meaningless.
        let scope_unknown = matched_count == 0 && violations.is_empty();
        if scope_unknown {
            notes.push(
                "the stored claim set has no evaluable composition bound or relation: literal scope NOT evaluated. \
                 The patent team must enter the claim ranges (nothing was inferred)."
                    .into(),
            );
        }
        let verdict = if is_expired {
            expired_count += 1;
            FtoVerdict::ExpiredPublicDomain
        } else if scope_unknown {
            scope_unknown_count += 1;
            FtoVerdict::ScopeNotParsed
        } else if violations.is_empty() {
            if !property_escapes.is_empty() {
                watch_count += 1;
                FtoVerdict::CompositionInsidePropertyOutside
            } else {
                high_risk_count += 1;
                FtoVerdict::HighRiskLiteralMatch
            }
        } else if near {
            // An unevaluated bound can only make the real distance larger, never smaller, so it
            // does not block CLEAR; it is still listed in `unevaluated` for the reviewer.
            borderline_count += 1;
            FtoVerdict::LowRiskSingleElementEscape
        } else {
            clear_count += 1;
            FtoVerdict::ClearMultipleSafeHarbors
        };

        results.push(PatentFtoResult {
            patent_id: pat.patent_id.clone(),
            manufacturer_group: pat.manufacturer_group.clone(),
            assignee: pat.assignee.clone(),
            family_group: pat.family_group.clone(),
            status: pat.status.clone(),
            expiry_date: pat.expiry_date.clone(),
            basis: pat.basis.clone(),
            verdict,
            safe_harbors,
            property_escapes,
            matched_count,
            itc_337_status: pat.itc_337_status.clone(),
            violated_count: violations.len(),
            gap_to_claim_norm: max_violation_norm,
            unevaluated,
            notes,
        });
    }

    results.sort_by_key(|r| r.verdict.priority());

    FtoSummaryReport {
        high_risk_count,
        watch_count,
        borderline_count,
        clear_count,
        expired_count,
        scope_unknown_count,
        results,
    }
}

pub fn generate_candidates(target: &Target, count: usize) -> Vec<Candidate> {
    generate_candidates_with_context(target, count, None, &[])
}

pub fn generate_candidates_with_context(
    target: &Target,
    count: usize,
    custom_model: Option<&CustomTrainedModel>,
    custom_patents: &[PatentClaimRecord],
) -> Vec<Candidate> {
    let mut pool = Vec::new();

    // Clean integer / half-integer design grid spanning TFT a-Si and LTPS/OLED alkali-free display spaces
    let al_grid = [11.0, 12.0, 14.0, 15.0, 17.0];
    let b_grid = [2.0, 4.0, 6.0, 9.0, 11.0];
    let mg_grid = [1.0, 3.0, 5.0, 7.0];
    let ca_grid = [4.0, 6.0, 8.0];
    let sr_grid = [1.0, 2.0];
    let ba_grid = [0.0, 1.0, 2.0];

    let mut idx = 1usize;
    for &al in &al_grid {
        for &b in &b_grid {
            for &mg in &mg_grid {
                for &ca in &ca_grid {
                    for &sr in &sr_grid {
                        for &ba in &ba_grid {
                            let rem = 100.0 - (al + b + mg + ca + sr + ba);
                            if !(58.0..=73.0).contains(&rem) {
                                continue;
                            }
                            let mut raw = vec![
                                Component {
                                    oxide: "SiO2".into(),
                                    amount: rem,
                                },
                                Component {
                                    oxide: "Al2O3".into(),
                                    amount: al,
                                },
                                Component {
                                    oxide: "B2O3".into(),
                                    amount: b,
                                },
                                Component {
                                    oxide: "MgO".into(),
                                    amount: mg,
                                },
                                Component {
                                    oxide: "CaO".into(),
                                    amount: ca,
                                },
                                Component {
                                    oxide: "SrO".into(),
                                    amount: sr,
                                },
                            ];
                            if ba > 0.0 {
                                raw.push(Component {
                                    oxide: "BaO".into(),
                                    amount: ba,
                                });
                            }
                            let Ok(components) = normalize(&raw) else {
                                continue;
                            };
                            let prediction =
                                predict_with_model(&components, Basis::Mol, custom_model);
                            let fto = evaluate_fto_with_custom(
                                &components,
                                Basis::Mol,
                                &prediction,
                                custom_patents,
                            );

                            let mod_pen =
                                (target.min_modulus - prediction.young_modulus).max(0.0) * 4.5;
                            let cte_pen = (prediction.cte - target.max_cte).max(0.0) * 3.5;
                            let liq_pen =
                                (prediction.liquidus - target.max_liquidus).max(0.0) * 0.25;
                            let ts_pen = (target.min_strain_point - prediction.strain_point_c)
                                .max(0.0)
                                * 0.6;
                            let fto_pen = if target.require_fto_clear {
                                (fto.high_risk_count as f64) * 35.0
                                    + (fto.watch_count as f64) * 18.0
                                    + (fto.borderline_count as f64) * 6.0
                            } else {
                                0.0
                            };

                            let reward =
                                (prediction.young_modulus - target.min_modulus).max(0.0) * 0.8
                                    + (prediction.strain_point_c - target.min_strain_point)
                                        .max(0.0)
                                        * 0.15
                                    + (prediction.liquidus_viscosity_log10_p - 5.0).max(0.0) * 5.0;

                            let score =
                                100.0 + reward - mod_pen - cte_pen - liq_pen - ts_pen - fto_pen;

                            let key_safe_harbor =
                                if fto.high_risk_count == 0 && fto.watch_count == 0 {
                                    format!(
                                        "FTO Clear (RO/Al={:.2}, MgO={:.0}%, BaO={:.0}%)",
                                        prediction.features.ro_over_al2o3_mol, mg, ba
                                    )
                                } else {
                                    format!(
                                        "需注意 {} 篇高風險 / {} 篇觀察專利",
                                        fto.high_risk_count, fto.watch_count
                                    )
                                };

                            pool.push(Candidate {
                                name: format!("Cand-{idx:03}"),
                                score,
                                components,
                                prediction,
                                fto_high_risk_count: fto.high_risk_count + fto.watch_count,
                                fto_borderline_count: fto.borderline_count,
                                key_safe_harbor,
                            });
                            idx += 1;
                        }
                    }
                }
            }
        }
    }

    pool.sort_by(|a, b| b.score.total_cmp(&a.score));
    pool.truncate(count);
    for (rank, cand) in pool.iter_mut().enumerate() {
        cand.name = format!("Opt-{:02}", rank + 1);
    }
    pool
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutoTuneOutcome {
    pub base_spec_mol: String,
    pub tuned_spec_mol: String,
    pub tuned_components_mol: Vec<Component>,
    pub base_prediction: Prediction,
    pub tuned_prediction: Prediction,
    pub base_fto_high_risk: usize,
    pub tuned_fto_high_risk: usize,
    pub avoided_brands_high_risk: usize,
    pub oxide_changes_summary: String,
}

/// One-shot foolproof optimizer for Scenario 2 ("raise E by +ΔGPa while keeping C/N FTO High-Risk = 0 and controlling CTE").
/// Works even if the starting glass in the GUI already violates a C or N patent!
pub fn auto_tune_formula(
    base_parts: &[Component],
    basis: Basis,
    delta_modulus: f64,
    target_modulus: Option<f64>,
    max_cte: Option<f64>,
    max_liquidus: Option<f64>,
    min_strain_point: Option<f64>,
    avoid_brands: &[String],
    integer_only: bool,
    custom_model: Option<&CustomTrainedModel>,
    custom_patents: &[PatentClaimRecord],
) -> Result<AutoTuneOutcome> {
    let base_mol = match basis {
        Basis::Mol => normalize(base_parts)?,
        Basis::Wt => convert(base_parts, Basis::Wt, Basis::Mol)?,
    };
    let base_pred = predict_with_model(&base_mol, Basis::Mol, custom_model);
    let base_fto = evaluate_fto_with_custom(&base_mol, Basis::Mol, &base_pred, custom_patents);

    let goal_e = target_modulus.unwrap_or(base_pred.young_modulus + delta_modulus);
    let limit_cte = max_cte.unwrap_or((base_pred.cte + 3.0).max(36.0));
    let limit_tl = max_liquidus.unwrap_or(1250.0);
    let limit_ts = min_strain_point.unwrap_or(base_pred.strain_point_c - 10.0);

    let get_base = |ox: &str| -> f64 {
        base_mol
            .iter()
            .find(|c| c.oxide == ox)
            .map_or(0.0, |c| c.amount)
    };
    let b_al = get_base("Al2O3").round();
    let b_b = get_base("B2O3").round();
    let b_mg = get_base("MgO").round();
    let b_ca = get_base("CaO").round();
    let b_sr = get_base("SrO").round();
    let b_ba = get_base("BaO").round();

    let count_brand_risk = |fto: &FtoSummaryReport| -> usize {
        fto.results
            .iter()
            .filter(|r| {
                let brand_match = avoid_brands.is_empty()
                    || avoid_brands
                        .iter()
                        .any(|b| b.eq_ignore_ascii_case("ALL") || b.eq_ignore_ascii_case(&r.manufacturer_group));
                brand_match
                    && matches!(
                        r.verdict,
                        FtoVerdict::HighRiskLiteralMatch
                            | FtoVerdict::CompositionInsidePropertyOutside
                    )
            })
            .count()
    };

    let mut best_parts = base_mol.clone();
    let mut best_pred = base_pred.clone();
    let mut best_fto = base_fto.clone();
    let mut best_brand_risk = count_brand_risk(&base_fto);
    let mut best_loss = f64::INFINITY;

    // Search perturbation grid around base composition (using MgO + Al2O3 + B2O3 + CaO + BaO, avoiding ZnO CTE spike)
    for d_al in [-1.0, 0.0, 1.0, 2.0, 3.0, 4.0] {
        for d_mg in [-1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0] {
            for d_b in [-4.0, -3.0, -2.0, -1.0, 0.0, 1.0] {
                for d_ca in [-2.0, -1.0, 0.0, 1.0] {
                    for d_ba in [0.0, 1.0, 2.0] {
                        let al = (b_al + d_al).clamp(8.0, 19.0);
                        let mg = (b_mg + d_mg).clamp(0.0, 10.0);
                        let b = (b_b + d_b).clamp(0.0, 14.0);
                        let ca = (b_ca + d_ca).clamp(2.0, 12.0);
                        let sr = b_sr.clamp(0.0, 5.0);
                        let ba = (b_ba + d_ba).clamp(0.0, 4.0);
                        let sio2 = 100.0 - (al + mg + b + ca + sr + ba);
                        if !(56.0..=74.0).contains(&sio2) {
                            continue;
                        }
                        let mut cand = vec![
                            Component { oxide: "SiO2".into(), amount: sio2 },
                            Component { oxide: "Al2O3".into(), amount: al },
                            Component { oxide: "B2O3".into(), amount: b },
                            Component { oxide: "MgO".into(), amount: mg },
                            Component { oxide: "CaO".into(), amount: ca },
                            Component { oxide: "SrO".into(), amount: sr },
                            Component { oxide: "BaO".into(), amount: ba },
                        ];
                        cand.retain(|c| c.amount > 0.01);
                        let Ok(norm_cand) = (if integer_only {
                            round_components_to_integers(&cand)
                        } else {
                            normalize(&cand)
                        }) else {
                            continue;
                        };
                        let p = predict_with_model(&norm_cand, Basis::Mol, custom_model);
                        let f = evaluate_fto_with_custom(&norm_cand, Basis::Mol, &p, custom_patents);
                        let br_risk = count_brand_risk(&f);

                        let e_shortfall = (goal_e - p.young_modulus).max(0.0);
                        let e_overshoot = (p.young_modulus - goal_e).max(0.0);
                        let cte_excess = (p.cte - limit_cte).max(0.0);
                        let tl_excess = (p.liquidus - limit_tl).max(0.0);
                        let ts_short = (limit_ts - p.strain_point_c).max(0.0);
                        let l1_dist = d_al.abs() + d_mg.abs() + d_b.abs() + d_ca.abs() + d_ba.abs();

                        let loss = (br_risk as f64) * 500.0
                            + (f.high_risk_count as f64) * 80.0
                            + e_shortfall * 25.0
                            + e_overshoot * 3.0
                            + cte_excess * 15.0
                            + tl_excess * 0.5
                            + ts_short * 2.0
                            + l1_dist * 0.25;

                        if loss < best_loss {
                            best_loss = loss;
                            best_parts = norm_cand;
                            best_pred = p;
                            best_fto = f;
                            best_brand_risk = br_risk;
                        }
                    }
                }
            }
        }
    }

    let mut diff_notes = Vec::new();
    for ox in ["SiO2", "Al2O3", "B2O3", "MgO", "CaO", "SrO", "BaO"] {
        let old_v = get_base(ox);
        let new_v = best_parts
            .iter()
            .find(|c| c.oxide == ox)
            .map_or(0.0, |c| c.amount);
        if (new_v - old_v).abs() >= 0.2 {
            diff_notes.push(format!("{ox}: {old_v:.1}% -> {new_v:.1}% ({:+.1}%)", new_v - old_v));
        }
    }

    Ok(AutoTuneOutcome {
        base_spec_mol: format_components(&base_mol),
        tuned_spec_mol: format_components(&best_parts),
        tuned_components_mol: best_parts,
        base_prediction: base_pred,
        tuned_prediction: best_pred,
        base_fto_high_risk: base_fto.high_risk_count,
        tuned_fto_high_risk: best_fto.high_risk_count,
        avoided_brands_high_risk: best_brand_risk,
        oxide_changes_summary: if diff_notes.is_empty() {
            "No change needed".into()
        } else {
            diff_notes.join(", ")
        },
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParsedPatentIngestion {
    pub patent_claim: PatentClaimRecord,
    pub embodiments: Vec<Composition>,
    pub summary: String,
    /// What could not be parsed (never filled in by guessing).
    #[serde(default)]
    pub warnings: Vec<String>,
}

/// Parses raw patent text (copied from Google Patents or read from a local `.txt`/`.md`/`.html` file)
/// to extract:
/// 1. Patent ID, anonymized Brand Code (`C/N/A/AS/S/H`), Basis (`mol%` or `wt%`),
/// 2. Claim 1 oxide bounds (`SiO2: 60-72`, `Al2O3: 10~18`, etc.) and relational ratios (`RO/Al2O3: 0.5-1.1`),
/// 3. Embodiment compositions & measured properties (`Ex1: SiO2:67, Al2O3:15... E=81.2, Ts=720, CTE=33.5`).
pub fn parse_patent_text(
    raw_text: &str,
    override_id: Option<&str>,
    override_brand: Option<&str>,
    override_title: Option<&str>,
) -> ParsedPatentIngestion {
    let cleaned = raw_text.replace('～', "~").replace('－', "-").replace('–', "-").replace('—', "-");

    // 1. Detect Patent ID
    let mut detected_id = override_id.unwrap_or("").trim().to_string();
    if detected_id.is_empty() {
        for token in cleaned.split(|c: char| !c.is_ascii_alphanumeric() && c != '-') {
            let t = token.trim();
            if (t.starts_with("US") || t.starts_with("WO") || t.starts_with("CN") || t.starts_with("JP") || t.starts_with("EP") || t.starts_with("TW"))
                && t.len() >= 8
                && t.chars().any(|c| c.is_ascii_digit())
            {
                detected_id = t.to_string();
                break;
            }
        }
    }
    if detected_id.is_empty() {
        detected_id = format!("PAT-{}", chrono::Utc::now().timestamp() % 100_000);
    }

    // 2. Detect Brand Code
    let brand_code = if let Some(b) = override_brand.filter(|s| !s.trim().is_empty()) {
        anonymize_manufacturer(b)
    } else {
        let m = anonymize_manufacturer(&cleaned);
        if ["C", "N", "A", "AS", "S", "H", "CN-B", "CN-R", "CN-U"].contains(&m.as_str()) {
            m
        } else {
            // Never guess an assignee: an unknown brand stays unknown until someone sets it.
            "UNK".to_string()
        }
    };

    // 3. Detect Basis (mol% vs wt%)
    let lower = cleaned.to_ascii_lowercase();
    let basis_str = if lower.contains("wt%") || lower.contains("weight percent") || cleaned.contains("重量%") || cleaned.contains("質量%") {
        if lower.contains("mol%") || cleaned.contains("莫耳%") {
            "mol%"
        } else {
            "wt%"
        }
    } else {
        "mol%"
    };
    let basis_enum = if basis_str == "wt%" { Basis::Wt } else { Basis::Mol };

    // 4. Parse Claim Oxide Bounds & Embodiment Lines
    let mut oxide_bounds = HashMap::<String, [f64; 2]>::new();
    let mut relational_constraints = Vec::<RelationalConstraint>::new();
    let mut property_bounds = HashMap::<String, PropertyBound>::new();
    let mut embodiments = Vec::<Composition>::new();

    for (line_idx, raw_line) in cleaned.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let line_lower = line.to_ascii_lowercase();

        // Check if this line is an Embodiment / Example composition line (e.g. "Ex1: SiO2:67, Al2O3:15..." or has >= 3 single-value oxides)
        let is_example_prefix = line_lower.starts_with("ex")
            || line_lower.starts_with("sample")
            || line.starts_with("實施例")
            || line.starts_with("例")
            || line_lower.starts_with("embodiment")
            || line_lower.starts_with("table");

        let mut single_oxides = Vec::<Component>::new();
        let mut prop_e = None;
        let mut prop_ts = None;
        let mut prop_cte = None;
        let mut prop_rho = None;
        let mut prop_tl = None;
        let mut prop_tg: Option<f64> = None;
        let mut ex_name = String::new();

        for part in line.split([',', ';', '|', '\t']) {
            let p = part.trim();
            if let Some((mut k, mut v)) = p.split_once(':').or_else(|| p.split_once('=')) {
                k = k.trim();
                v = v.trim();
                // If token had a leading label like "Claim 1 (mol%): SiO2: 63-70" or "Ex1: SiO2:66",
                // extract the label as ex_name and re-split the remainder so SiO2 is never dropped!
                if !OXIDES.iter().any(|(ox, _)| ox.eq_ignore_ascii_case(k))
                    && !k.contains('/')
                    && !k.contains('+')
                    && (v.contains(':') || v.contains('='))
                {
                    if ex_name.is_empty() && !k.to_ascii_lowercase().starts_with("claim") {
                        ex_name = k.to_string();
                    }
                    if let Some((k2, v2)) = v.split_once(':').or_else(|| v.split_once('=')) {
                        k = k2.trim();
                        v = v2.trim();
                    }
                }
                let kt = k;
                let vt = v.trim_end_matches('%').trim();
                let kl = kt.to_ascii_lowercase();

                if kl == "id" || kl == "name" || kl == "ex" || kl == "example" {
                    ex_name = vt.to_string();
                    continue;
                }

                // Check if value is a range `lo - hi` or `lo ~ hi` or `lo to hi`
                if let Some((lo_s, hi_s)) = vt
                    .split_once('-')
                    .or_else(|| vt.split_once('~'))
                    .or_else(|| vt.split_once(".."))
                    .or_else(|| vt.split_once(" to "))
                {
                    if let (Ok(lo), Ok(hi)) = (
                        lo_s.trim().trim_start_matches('[').parse::<f64>(),
                        hi_s.trim().trim_end_matches(|c: char| !c.is_ascii_digit() && c != '.').parse::<f64>(),
                    ) {
                        if lo >= 0.0 && hi >= lo {
                            let canon = canonical_oxide_name(kt);
                            if OXIDES.iter().any(|(ox, _)| *ox == canon) {
                                oxide_bounds.insert(canon, [lo, hi]);
                                continue;
                            } else if kl.contains("ro/al2o3") || kl.contains("ro_over_al2o3") {
                                relational_constraints.push(RelationalConstraint {
                                    name: "RO_over_Al2O3".into(),
                                    expr: "(MgO+CaO+SrO+BaO)/Al2O3".into(),
                                    basis: Some(basis_str.into()),
                                    min: lo,
                                    max: hi,
                                });
                                continue;
                            } else if kl.contains("mgo/ro") || kl.contains("mgo_over_ro") {
                                relational_constraints.push(RelationalConstraint {
                                    name: "MgO_over_RO".into(),
                                    expr: "MgO/(MgO+CaO+SrO+BaO)".into(),
                                    basis: Some(basis_str.into()),
                                    min: lo,
                                    max: hi,
                                });
                                continue;
                            } else if kl == "e" || kl.contains("modulus") {
                                property_bounds.insert(
                                    "youngs_modulus_GPa".into(),
                                    PropertyBound { min: Some(lo), max: Some(hi) },
                                );
                                continue;
                            } else if kl == "ts" || kl.contains("strain") {
                                property_bounds.insert(
                                    "strain_point_C".into(),
                                    PropertyBound { min: Some(lo), max: Some(hi) },
                                );
                                continue;
                            } else if kl == "tg" {
                                // Tg is the glass-transition temperature, not the strain point.
                                property_bounds.insert(
                                    "tg_C".into(),
                                    PropertyBound { min: Some(lo), max: Some(hi) },
                                );
                                continue;
                            } else if kl == "cte" {
                                property_bounds.insert(
                                    "cte_10e7_per_C".into(),
                                    PropertyBound { min: Some(lo), max: Some(hi) },
                                );
                                continue;
                            }
                        }
                    }
                }

                // Single numeric value (for Embodiment lines)
                let num_prefix: String = vt
                    .chars()
                    .take_while(|c| c.is_ascii_digit() || *c == '.' || *c == '-')
                    .collect();
                if let Ok(val) = num_prefix.parse::<f64>() {
                    let canon = canonical_oxide_name(kt);
                    if OXIDES.iter().any(|(ox, _)| *ox == canon) && val >= 0.0 && val <= 98.0 {
                        single_oxides.push(Component {
                            oxide: canon,
                            amount: val,
                        });
                    } else if kl == "e" || kl.contains("modulus") || kt.contains("模數") {
                        prop_e = Some(val);
                    } else if kl == "ts" || kl.contains("strain") || kt.contains("應變點") {
                        prop_ts = Some(val);
                    } else if kl == "tg" {
                        // A glass-transition temperature is not a strain point: keep it in notes.
                        prop_tg = Some(val);
                    } else if kl == "cte" || kt.contains("膨脹") {
                        prop_cte = Some(val);
                    } else if kl == "density" || kl == "rho" || kt.contains("密度") {
                        prop_rho = Some(val);
                    } else if kl == "tl" || kl.contains("liquidus") || kt.prose_contains_tl() {
                        prop_tl = Some(val);
                    }
                }
            }
        }

        if single_oxides.len() >= 3 || (is_example_prefix && single_oxides.len() >= 2) {
            // Keep the example exactly as reported (names canonicalised, no rescaling, no rounding).
            let mut reported: Vec<Component> = Vec::new();
            for c in &single_oxides {
                match reported.iter_mut().find(|r| r.oxide == c.oxide) {
                    Some(r) => r.amount += c.amount,
                    None => reported.push(c.clone()),
                }
            }
            reported.retain(|c| c.amount > 0.0);
            if !reported.is_empty() {
                let ex_id = if !ex_name.is_empty() {
                    format!("{}-{}", detected_id, ex_name)
                } else {
                    format!("{}-Ex{}", detected_id, embodiments.len() + 1)
                };
                let mut notes = format!("Extracted from patent {} line {}", detected_id, line_idx + 1);
                if let Some(tg) = prop_tg {
                    notes.push_str(&format!("; reported Tg {tg} °C (glass transition, not stored as strain point)"));
                }
                embodiments.push(Composition {
                    id: anonymize_text(&ex_id),
                    name: format!("{} 實施例 #{}", detected_id, embodiments.len() + 1),
                    source: format!("Patent {} ({}廠)", detected_id, brand_code),
                    source_kind: "patent_embodiment".into(),
                    basis: basis_enum,
                    components: reported,
                    // Only values printed in the patent; missing ones stay missing.
                    density: prop_rho,
                    young_modulus: prop_e,
                    strain_point: prop_ts,
                    cte: prop_cte,
                    liquidus: prop_tl,
                    notes,
                    patent_id: Some(detected_id.clone()),
                });
            }
        }
    }

    // No claim range is ever inferred from examples: a claim set without parsed ranges is stored
    // without them and the FTO scan reports it as SCOPE UNKNOWN.
    let mut warnings = Vec::new();
    if oxide_bounds.is_empty() && relational_constraints.is_empty() {
        warnings.push("no claim composition range was parsed: the claim set is stored without composition bounds (FTO verdict SCOPE UNKNOWN until the patent team enters them)".to_string());
    }
    if brand_code == "UNK" {
        warnings.push("assignee not recognised: brand code set to UNK (pass brand_code to set it)".to_string());
    }
    warnings.push("filing/grant/expiry dates and legal status were not parsed: set expiry_date and have the patent team confirm the status".to_string());

    let title_str = override_title
        .filter(|s| !s.trim().is_empty())
        .map(anonymize_text)
        .unwrap_or_else(|| format!("{brand_code} 廠專利請求項 ({detected_id})"));

    let summary = format!(
        "已解析專利 [{}] ({} 廠, 基準 {}): 擷取 {} 項氧化物請求項範圍、{} 項複合比例限制、{} 組實施例配方與性質",
        detected_id,
        brand_code,
        basis_str,
        oxide_bounds.len(),
        relational_constraints.len(),
        embodiments.len()
    );

    let patent_claim = PatentClaimRecord {
        patent_id: detected_id,
        family_group: title_str.clone(),
        title: title_str,
        assignee: brand_code.clone(),
        manufacturer_group: brand_code,
        filing_date: String::new(),
        grant_date: String::new(),
        expiry_date: String::new(),
        status: "Unverified (AI ingested; legal status not parsed)".into(),
        application_domain: "Display / Specialty Glass".into(),
        basis: basis_str.into(),
        oxide_bounds,
        relational_constraints,
        property_bounds,
        itc_337_status: String::new(),
        url: String::new(),
    };

    ParsedPatentIngestion {
        patent_claim,
        embodiments,
        summary,
        warnings,
    }
}

trait ProseHelper {
    fn prose_contains_tl(&self) -> bool;
}

impl ProseHelper for str {
    fn prose_contains_tl(&self) -> bool {
        self.contains("液相") || self.eq_ignore_ascii_case("t_l")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::composition::parse_components;

    #[test]
    fn test_models_fto_and_patent_parser() {
        let comp = parse_components("SiO2:67, Al2O3:11, B2O3:11, MgO:2, CaO:8, SrO:1").unwrap();
        let pred = predict_with_basis(&comp, Basis::Mol);
        assert_eq!(pred.breakdowns.len(), 10);

        let raw_pat = "Patent: US12999888B2, Brand: Corning\nClaim 1 (mol%): SiO2: 64-72, Al2O3: 13-18, B2O3: 1-6, MgO: 4-9, CaO: 3-8, RO/Al2O3: 0.70-1.05\nEx1: SiO2:67, Al2O3:16, B2O3:4, MgO:6, CaO:5, SrO:2, E:81.5, Ts:722, CTE:33.4";
        let parsed = parse_patent_text(raw_pat, None, None, None);
        assert_eq!(parsed.patent_claim.patent_id, "US12999888B2");
        assert_eq!(parsed.patent_claim.manufacturer_group, "C");
        assert!(parsed.patent_claim.oxide_bounds.contains_key("SiO2"));
        assert_eq!(parsed.embodiments.len(), 1);
        let ex = &parsed.embodiments[0];
        assert_eq!(ex.young_modulus, Some(81.5));
        assert_eq!(ex.strain_point, Some(722.0));
        assert_eq!(ex.density, None, "density was not reported: it must stay missing");
        assert_eq!(ex.liquidus, None);
        assert_eq!(ex.patent_id.as_deref(), Some("US12999888B2"));
    }

    #[test]
    fn ingest_never_invents_claim_scope_dates_or_brand() {
        let raw = "US11111111B2\nEx1: SiO2:67.5, Al2O3:16, B2O3:4, MgO:6, CaO:5, SrO:1.5\nEx2: SiO2:66, Al2O3:17, B2O3:5, MgO:5, CaO:5, SrO:2";
        let parsed = parse_patent_text(raw, None, None, None);
        let c = &parsed.patent_claim;
        assert!(c.oxide_bounds.is_empty(), "no claim range may be inferred from examples");
        assert!(c.relational_constraints.is_empty());
        assert_eq!(c.manufacturer_group, "UNK");
        assert!(c.expiry_date.is_empty() && c.filing_date.is_empty() && c.grant_date.is_empty());
        assert!(!c.status.to_ascii_lowercase().contains("active"));
        assert!(parsed.warnings.iter().any(|w| w.contains("no claim composition range")));
        // Reported amounts are kept as printed (no rescaling or rounding).
        let si = parsed.embodiments[0].components.iter().find(|p| p.oxide == "SiO2").unwrap();
        assert_eq!(si.amount, 67.5);
        assert!(parsed.embodiments.iter().all(|e| e.young_modulus.is_none()));

        // A claim set without composition bounds is SCOPE UNKNOWN, never HIGH RISK.
        let (comp, pred) = test_pred("SiO2:67, Al2O3:16, B2O3:4, MgO:6, CaO:5, SrO:2");
        let rep = evaluate_fto_at(&comp, Basis::Mol, &pred, std::slice::from_ref(c), (2026, 1, 1));
        let r = rep.results.iter().find(|r| r.patent_id == "US11111111B2").unwrap();
        assert_eq!(r.verdict, FtoVerdict::ScopeNotParsed);
        assert_eq!(rep.scope_unknown_count, 1);
    }

    #[test]
    fn tg_in_patent_text_is_not_a_strain_point() {
        let raw = "US22222222B2 Corning\nClaim 1: SiO2: 60-70, Tg: 700-800\nEx1: SiO2:67, Al2O3:16, B2O3:4, MgO:6, CaO:5, Tg:745";
        let parsed = parse_patent_text(raw, None, None, None);
        assert!(parsed.patent_claim.property_bounds.contains_key("tg_C"));
        assert!(!parsed.patent_claim.property_bounds.contains_key("strain_point_C"));
        assert_eq!(parsed.embodiments[0].strain_point, None);
        assert!(parsed.embodiments[0].notes.contains("745"));
    }

    fn test_pred(spec: &str) -> (Vec<Component>, Prediction) {
        let comp = parse_components(spec).unwrap();
        let pred = predict_with_basis(&comp, Basis::Mol);
        (comp, pred)
    }

    #[test]
    fn expression_parser_matches_claim_relations() {
        let vars = |n: &str| match n {
            "MgO" => Some(2.0),
            "CaO" => Some(8.0),
            "SrO" => Some(1.0),
            "BaO" => Some(0.0),
            "Al2O3" => Some(10.0),
            _ => None,
        };
        let v = eval_expr("(MgO + CaO + SrO + BaO) / Al2O3", &vars).unwrap();
        assert!((v - 1.1).abs() < 1e-9, "{v}");
        let v = eval_expr("MgO / (CaO + SrO) * 2 - 1", &vars).unwrap();
        assert!((v - (2.0 / 9.0 * 2.0 - 1.0)).abs() < 1e-9, "{v}");
        assert!(eval_expr("MgO +", &vars).is_err());
        assert!(eval_expr("Foo / 2", &vars).is_err());
        assert!(eval_expr("(MgO", &vars).is_err());
        assert!(eval_expr("", &vars).is_err());
        assert!(eval_expr("MgO / BaO", &vars).unwrap().is_finite(), "zero denominator must not give infinity");
    }

    #[test]
    fn dates_parse() {
        assert_eq!(parse_ymd("2026-10-07"), Some((2026, 10, 7)));
        assert_eq!(parse_ymd("2026-10-07T00:00:00"), Some((2026, 10, 7)));
        assert_eq!(parse_ymd("2036"), None);
        assert_eq!(parse_ymd("2026-13-01"), None);
    }

    #[test]
    fn bundle_has_all_properties_and_honest_metadata() {
        let b = model_bundle();
        for k in REQUIRED_MODEL_KEYS {
            let m = b.models.get(k).unwrap_or_else(|| panic!("missing model {k}"));
            assert!(m.train_min.is_some() && m.train_max.is_some(), "{k}: train range missing");
            assert!(m.cv_abs_err_q90.is_some(), "{k}: error band missing");
            assert!(!m.cv_scheme.is_empty(), "{k}: cv scheme missing");
        }
        // Single-source models must never claim a validated score.
        for (k, m) in &b.models {
            if m.n_samples > 0 && !m.cv_valid {
                assert!(m.cv_scheme.contains("NOT a generalisation estimate"), "{k}");
            }
        }
        assert!(!b.feature_ranges.is_empty());
    }

    #[test]
    fn predictions_are_not_rewritten_by_hidden_corrections() {
        // A composition far outside the training data: values must be the raw ensemble output
        // (no clamping, no forced offsets) and the problem must be reported as warnings.
        let (_, pred) = test_pred("SiO2:40, Al2O3:5, B2O3:5, Li2O:25, Na2O:20, K2O:5");
        let strain = pred.breakdowns.iter().find(|b| b.property_key == "strain_point_C").unwrap();
        assert_eq!(pred.strain_point_c, strain.ensemble_val);
        let anneal = pred.breakdowns.iter().find(|b| b.property_key == "anneal_point_C").unwrap();
        assert_eq!(pred.anneal_point_c, anneal.ensemble_val);
        assert!(!pred.warnings.is_empty(), "an alkali glass is outside the display-glass training range");
        assert_eq!(pred.tg, pred.strain_point_c, "tg stays a documented alias");
        // specific modulus is the exact quotient
        assert!((pred.specific_modulus - pred.young_modulus / pred.density).abs() < 1e-9);
        // uncertainty is the Young's-modulus error band in GPa, not a clamped dimensionless number
        let e = pred.breakdowns.iter().find(|b| b.property_key == "youngs_modulus_GPa").unwrap();
        assert_eq!(pred.uncertainty, e.err_q90.unwrap_or(e.cv_rmse));
    }

    #[test]
    fn every_stored_relation_is_evaluable() {
        let (comp, pred) = test_pred("SiO2:67, Al2O3:11, B2O3:11, MgO:2, CaO:8, SrO:1");
        let rep = evaluate_fto_at(&comp, Basis::Mol, &pred, &[], (2026, 11, 3));
        assert_eq!(rep.results.len(), fto_bundle().patents.len());
        for r in &rep.results {
            let bad: Vec<_> = r.unevaluated.iter().filter(|u| u.contains('[')).collect();
            assert!(bad.is_empty(), "{}: relation(s) not evaluated: {:?}", r.patent_id, bad);
        }
    }

    #[test]
    fn fto_distance_and_verdict_are_consistent() {
        for spec in [
            "SiO2:67, Al2O3:11, B2O3:11, MgO:2, CaO:8, SrO:1",
            "SiO2:60, Al2O3:20, B2O3:2, MgO:8, CaO:7, BaO:3",
            "SiO2:75, Al2O3:6, B2O3:4, MgO:1, CaO:2, Na2O:12",
        ] {
            let (comp, pred) = test_pred(spec);
            let rep = evaluate_fto_at(&comp, Basis::Mol, &pred, &[], (2026, 11, 3));
            for r in &rep.results {
                match r.verdict {
                    FtoVerdict::ExpiredPublicDomain => {}
                    FtoVerdict::ScopeNotParsed => panic!("every built-in claim set has composition bounds: {}", r.patent_id),
                    FtoVerdict::HighRiskLiteralMatch | FtoVerdict::CompositionInsidePropertyOutside => {
                        assert_eq!(r.violated_count, 0, "{} {spec}", r.patent_id);
                        assert!(r.gap_to_claim_norm.is_none());
                    }
                    FtoVerdict::LowRiskSingleElementEscape => {
                        assert!(r.violated_count > 0);
                        assert!(r.gap_to_claim_norm.unwrap() < NEAR_BOUNDARY_NORM, "{} {:?}", r.patent_id, r.gap_to_claim_norm);
                    }
                    FtoVerdict::ClearMultipleSafeHarbors => {
                        assert!(r.gap_to_claim_norm.unwrap() >= NEAR_BOUNDARY_NORM, "{} {:?}", r.patent_id, r.gap_to_claim_norm);
                    }
                }
            }
        }
    }

    #[test]
    fn near_boundary_is_borderline_not_clear() {
        let claim = PatentClaimRecord {
            patent_id: "TEST1".into(),
            family_group: "t".into(),
            title: "t".into(),
            assignee: "t".into(),
            manufacturer_group: "C".into(),
            filing_date: String::new(),
            grant_date: String::new(),
            expiry_date: "2099-01-01".into(),
            status: "Active".into(),
            application_domain: String::new(),
            basis: "mol%".into(),
            oxide_bounds: HashMap::from([("SiO2".to_string(), [60.0, 70.0])]),
            relational_constraints: vec![],
            property_bounds: HashMap::new(),
            itc_337_status: String::new(),
            url: String::new(),
        };
        let verdict_of = |spec: &str| {
            let (comp, pred) = test_pred(spec);
            let rep = evaluate_fto_at(&comp, Basis::Mol, &pred, &[claim.clone()], (2026, 11, 3));
            rep.results.into_iter().find(|r| r.patent_id == "TEST1").unwrap()
        };
        let inside = verdict_of("SiO2:69.8, Al2O3:10, B2O3:10, MgO:2, CaO:8.2");
        assert_eq!(inside.verdict, FtoVerdict::HighRiskLiteralMatch);
        let near = verdict_of("SiO2:70.3, Al2O3:10, B2O3:10, MgO:2, CaO:7.7");
        assert_eq!(near.verdict, FtoVerdict::LowRiskSingleElementEscape);
        let far = verdict_of("SiO2:75, Al2O3:10, B2O3:5, MgO:2, CaO:8");
        assert_eq!(far.verdict, FtoVerdict::ClearMultipleSafeHarbors);
    }

    #[test]
    fn scan_scope_can_leave_out_the_builtin_claim_sets() {
        // Pure function, so this never touches the process-wide switch other tests rely on.
        let claim = PatentClaimRecord {
            patent_id: "ONLY-ONE".into(),
            family_group: String::new(),
            title: String::new(),
            assignee: "UNK".into(),
            manufacturer_group: "UNK".into(),
            filing_date: String::new(),
            grant_date: String::new(),
            expiry_date: "2099-01-01".into(),
            status: "Active".into(),
            application_domain: String::new(),
            basis: "mol%".into(),
            oxide_bounds: HashMap::from([("SiO2".to_string(), [60.0, 70.0])]),
            relational_constraints: vec![],
            property_bounds: HashMap::new(),
            itc_337_status: String::new(),
            url: String::new(),
        };
        let (comp, pred) = test_pred("SiO2:67, Al2O3:16, B2O3:5, MgO:6, CaO:4, BaO:2");
        let day = (2026, 11, 20);
        let with_builtin = evaluate_fto_scoped(&comp, Basis::Mol, &pred, &[claim.clone()], day, true);
        assert_eq!(with_builtin.results.len(), fto_bundle().patents.len() + 1);
        let only_loaded = evaluate_fto_scoped(&comp, Basis::Mol, &pred, &[claim.clone()], day, false);
        assert_eq!(only_loaded.results.len(), 1);
        assert_eq!(only_loaded.results[0].patent_id, "ONLY-ONE");
        let nothing = evaluate_fto_scoped(&comp, Basis::Mol, &pred, &[], day, false);
        assert!(nothing.results.is_empty(), "no claim set scanned means no result, not a clearance");
        assert_eq!(nothing.high_risk_count, 0);
        // the default (switch on) equals scanning everything
        assert!(builtin_patent_scan());
        let default_scan = evaluate_fto_at(&comp, Basis::Mol, &pred, &[claim], day);
        assert_eq!(default_scan.results.len(), with_builtin.results.len());
    }

    #[test]
    fn expiry_uses_the_date_not_just_the_status_text() {
        let (comp, pred) = test_pred("SiO2:67, Al2O3:11, B2O3:11, MgO:2, CaO:8, SrO:1");
        let before = evaluate_fto_at(&comp, Basis::Mol, &pred, &[], (2026, 9, 1));
        let after = evaluate_fto_at(&comp, Basis::Mol, &pred, &[], (2026, 11, 3));
        let pick = |rep: &FtoSummaryReport| {
            rep.results.iter().find(|r| r.patent_id == "FAKE-0001").unwrap().clone()
        };
        assert_ne!(pick(&before).verdict, FtoVerdict::ExpiredPublicDomain);
        let a = pick(&after);
        assert_eq!(a.verdict, FtoVerdict::ExpiredPublicDomain);
        assert!(a.notes.iter().any(|n| n.contains("expiry_date")), "{:?}", a.notes);
        assert!(after.expired_count > before.expired_count);
    }

    #[test]
    fn tg_bounds_are_reported_as_unevaluated_not_compared_to_the_strain_point() {
        let (comp, pred) = test_pred("SiO2:67, Al2O3:11, B2O3:11, MgO:2, CaO:8, SrO:1");
        let rep = evaluate_fto_at(&comp, Basis::Mol, &pred, &[], (2026, 1, 1));
        let any_tg = fto_bundle().patents.iter().any(|p| p.property_bounds.keys().any(|k| k.to_ascii_lowercase().starts_with("tg")));
        if any_tg {
            assert!(rep.results.iter().any(|r| r.unevaluated.iter().any(|u| u.contains("glass-transition"))));
        }
    }

    #[test]
    fn custom_training_uses_only_measured_values_and_validates_by_source() {
        // 40 measured strain points from 4 sources: trained, validated, honest.
        let mut records = Vec::new();
        for i in 0..40usize {
            let si = 60.0 + (i % 10) as f64;
            let al = 10.0 + (i % 4) as f64;
            let spec = format!("SiO2:{si}, Al2O3:{al}, B2O3:10, MgO:3, CaO:{}", 100.0 - si - al - 13.0);
            records.push(Composition {
                id: format!("c{i}"),
                name: format!("c{i}"),
                source: format!("src{}", i % 4),
                source_kind: "lab".into(),
                basis: Basis::Mol,
                components: parse_components(&spec).unwrap(),
                density: None,
                young_modulus: None,
                strain_point: Some(650.0 + si * 0.8 + al * 1.5),
                cte: None,
                liquidus: None,
                notes: String::new(),
                patent_id: None,
            });
        }
        let m = train_custom_model_with_source("t1", "t", "d", "patents_and_lab", &records).unwrap();
        assert!(m.properties.contains_key("strain_point_C"));
        for absent in ["youngs_modulus_GPa", "cte_10e7_per_C", "density_g_cm3", "liquidus_temp_C"] {
            assert!(!m.properties.contains_key(absent), "{absent} had no measurements and must not be trained");
        }
        let p = &m.properties["strain_point_C"];
        assert!(p.cv_valid, "4 sources allow grouped validation");
        assert!(p.cv_r2 <= 1.0 && p.cv_r2 > -50.0);
        assert!(p.err_q90.is_some() && p.train_min.is_some());
        assert!(m.description.contains("not trained"));

        // One source only: still trained, but flagged as not validated.
        for r in &mut records {
            r.source = "single".into();
        }
        let m = train_custom_model_with_source("t2", "t", "d", "patents_and_lab", &records).unwrap();
        assert!(!m.properties["strain_point_C"].cv_valid);

        // Too few measurements: refuse instead of inventing labels.
        let few: Vec<_> = records.iter().take(12).cloned().collect();
        assert!(train_custom_model_with_source("t3", "t", "d", "patents_and_lab", &few).is_err());
    }
}
