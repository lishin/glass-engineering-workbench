//! Import of an externally trained neural network as a selectable prediction model.
//!
//! The file format (`gew_network_v1`, JSON) is exactly what the built-in MLPs use: for every
//! property one hidden layer of `tanh` units over the 29 features of the workbench
//! (`all_features` in `data/trained_models.json`: 20 oxides in mol% followed by 9 engineered
//! ratios). A network trained anywhere (PyTorch, numpy, ...) can be exported to it.
//!
//! GEW did not train the network and cannot validate it: the imported model is stored with
//! `cv_valid = false`, so every prediction carries the "no cross-patent validation" warning;
//! the provider's own metrics (optional) are kept as a note only. Properties the file does not
//! provide keep the built-in prediction.

use super::composition::{Basis, COMMERCIAL_PRESETS, contains_company_name};
use super::design::{
    BUILTIN_MODEL_ID, CustomPropertyModel, CustomTrainedModel, MlpModel, REQUIRED_MODEL_KEYS, model_bundle,
    predict_with_model,
};
use super::vocab::canonical_property_key;
use anyhow::{Result, bail};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};

pub const NETWORK_FORMAT: &str = "gew_network_v1";
pub const N_FEATURES: usize = 29;
pub const MAX_HIDDEN: usize = 512;
pub const TRAINING_SOURCE_IMPORTED: &str = "imported_network";

#[derive(Debug, Deserialize)]
struct RawMetrics {
    #[serde(default)]
    cv_r2: Option<f64>,
    #[serde(default)]
    cv_mae: Option<f64>,
    #[serde(default)]
    cv_rmse: Option<f64>,
    #[serde(default)]
    err_q90: Option<f64>,
    #[serde(default)]
    train_min: Option<f64>,
    #[serde(default)]
    train_max: Option<f64>,
    #[serde(default)]
    n_samples: Option<usize>,
    /// How the numbers above were obtained (free text).
    #[serde(default)]
    validation: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RawProp {
    x_mean: Vec<f64>,
    x_std: Vec<f64>,
    y_mean: f64,
    y_std: f64,
    w1: Vec<Vec<f64>>,
    b1: Vec<f64>,
    w2: Vec<f64>,
    b2: f64,
    #[serde(default)]
    metrics: Option<RawMetrics>,
}

#[derive(Debug, Deserialize)]
struct RawNet {
    format: String,
    #[serde(default)]
    name: String,
    #[serde(default)]
    description: String,
    /// Who or what trained it, on which data (free text, shown with the model).
    #[serde(default)]
    trained_by: String,
    properties: HashMap<String, RawProp>,
}

fn finite_all(v: &[f64]) -> bool {
    v.iter().all(|x| x.is_finite())
}

fn check_prop(key: &str, p: &RawProp) -> Result<MlpModel> {
    let h = p.b1.len();
    if h == 0 || h > MAX_HIDDEN {
        bail!("{key}: the hidden layer must have 1 to {MAX_HIDDEN} units (b1 has {h})");
    }
    if p.x_mean.len() != N_FEATURES || p.x_std.len() != N_FEATURES {
        bail!(
            "{key}: x_mean and x_std need {N_FEATURES} values (one per feature), got {} and {}",
            p.x_mean.len(),
            p.x_std.len()
        );
    }
    if p.w1.len() != N_FEATURES || p.w1.iter().any(|r| r.len() != h) {
        bail!("{key}: w1 must be [{N_FEATURES} inputs][{h} hidden] (layout [input][hidden])");
    }
    if p.w2.len() != h {
        bail!("{key}: w2 needs {h} values (one per hidden unit), got {}", p.w2.len());
    }
    let all_finite = finite_all(&p.x_mean)
        && finite_all(&p.x_std)
        && finite_all(&p.b1)
        && finite_all(&p.w2)
        && p.w1.iter().all(|r| finite_all(r))
        && [p.y_mean, p.y_std, p.b2].iter().all(|x| x.is_finite());
    if !all_finite {
        bail!("{key}: a weight is NaN or infinite");
    }
    if p.x_std.iter().any(|s| *s <= 0.0) || p.y_std <= 0.0 {
        bail!("{key}: x_std and y_std must be > 0");
    }
    Ok(MlpModel {
        x_mean: p.x_mean.clone(),
        x_std: p.x_std.clone(),
        y_mean: p.y_mean,
        y_std: p.y_std,
        w1: p.w1.clone(),
        b1: p.b1.clone(),
        w2: p.w2.clone(),
        b2: p.b2,
    })
}

/// A model id: 2-40 characters of letters, digits, `-`, `_`; no company name; not the built-in id.
pub fn valid_model_id(id: &str) -> Result<()> {
    let ok = (2..=40).contains(&id.len())
        && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
    if !ok {
        bail!("model_id must be 2-40 characters of letters, digits, '-' or '_' (got '{id}')");
    }
    if id.eq_ignore_ascii_case(BUILTIN_MODEL_ID) || id.eq_ignore_ascii_case("builtin") {
        bail!("'{id}' is the built-in model id");
    }
    if contains_company_name(id) {
        bail!("model_id must not contain a company or brand name");
    }
    Ok(())
}

/// Parse and check a `gew_network_v1` JSON text and build the model plus a report of what was
/// imported, how it compares with the built-in model on a reference glass, and what to be careful
/// about. Nothing is stored here.
pub fn import_network(
    text: &str,
    model_id: &str,
    name: Option<&str>,
    description: Option<&str>,
) -> Result<(CustomTrainedModel, Value)> {
    valid_model_id(model_id)?;
    let raw: RawNet = serde_json::from_str(text.trim_start_matches('\u{feff}'))
        .map_err(|e| anyhow::anyhow!("the file is not a valid {NETWORK_FORMAT} JSON: {e}"))?;
    if raw.format != NETWORK_FORMAT {
        bail!("format must be \"{NETWORK_FORMAT}\" (got \"{}\")", raw.format);
    }
    if raw.properties.is_empty() {
        bail!("the file contains no property network (the template is empty on purpose; add at least one)");
    }
    let bundle = model_bundle();
    let mut props: BTreeMap<String, CustomPropertyModel> = BTreeMap::new();
    let mut declared: BTreeMap<String, Value> = BTreeMap::new();
    let mut skipped: Vec<String> = Vec::new();
    for (k, p) in &raw.properties {
        let key = canonical_property_key(k);
        if !REQUIRED_MODEL_KEYS.contains(&key.as_str()) {
            skipped.push(format!("{k}: not one of the predicted properties ({})", REQUIRED_MODEL_KEYS.join(", ")));
            continue;
        }
        let net = check_prop(&key, p)?;
        let (label_zh, unit) = bundle
            .models
            .get(&key)
            .map(|m| (m.label_zh.clone(), m.unit.clone()))
            .unwrap_or_default();
        let m = p.metrics.as_ref();
        let note = match m {
            Some(m) => {
                declared.insert(
                    key.clone(),
                    json!({
                        "cv_r2": m.cv_r2, "cv_mae": m.cv_mae, "cv_rmse": m.cv_rmse, "err_q90": m.err_q90,
                        "train_min": m.train_min, "train_max": m.train_max, "n_samples": m.n_samples,
                        "validation": m.validation,
                    }),
                );
                format!(
                    "imported network, NOT validated by GEW; the provider declares cv_r2={} ({})",
                    m.cv_r2.map_or("n/a".to_string(), |v| format!("{v:.2}")),
                    m.validation.as_deref().unwrap_or("no description of how it was validated")
                )
            }
            None => "imported network, NOT validated by GEW; no metrics supplied".to_string(),
        };
        props.insert(
            key.clone(),
            CustomPropertyModel {
                property_key: key.clone(),
                label_zh,
                unit,
                n_samples: m.and_then(|m| m.n_samples).unwrap_or(0),
                // Never taken over as a GEW validation result: cv_valid stays false.
                cv_r2: 0.0,
                cv_mae: m.and_then(|m| m.cv_mae).unwrap_or(0.0),
                cv_rmse: m.and_then(|m| m.cv_rmse).unwrap_or(0.0),
                cv_valid: false,
                err_q90: m.and_then(|m| m.err_q90),
                train_min: m.and_then(|m| m.train_min),
                train_max: m.and_then(|m| m.train_max),
                intercept: 0.0,
                weights: Vec::new(),
                gbdt: None,
                blend_custom: 1.0,
                top_features: note,
                mlp: Some(net),
                network_only: true,
            },
        );
    }
    if props.is_empty() {
        bail!("none of the properties in the file can be imported. {}", skipped.join("; "));
    }
    let n_total = props.values().map(|p| p.n_samples).max().unwrap_or(0);
    let mut description_text = description
        .map(str::to_string)
        .filter(|d| !d.trim().is_empty())
        .unwrap_or_else(|| {
            if raw.description.trim().is_empty() {
                "Imported neural network".to_string()
            } else {
                raw.description.clone()
            }
        });
    if !raw.trained_by.trim().is_empty() {
        description_text.push_str(&format!(" | trained by: {}", raw.trained_by.trim()));
    }
    let model = CustomTrainedModel {
        model_id: model_id.to_string(),
        name: name
            .map(str::to_string)
            .filter(|n| !n.trim().is_empty())
            .or_else(|| Some(raw.name.clone()).filter(|n| !n.trim().is_empty()))
            .unwrap_or_else(|| format!("Imported network ({model_id})")),
        description: description_text,
        training_source: TRAINING_SOURCE_IMPORTED.to_string(),
        created_at: chrono::Utc::now().format("%Y-%m-%d %H:%M UTC").to_string(),
        sample_count: n_total,
        cv_r2_e: 0.0,
        cv_r2_ts: 0.0,
        cv_r2_cte: 0.0,
        properties: props.into_iter().collect::<HashMap<_, _>>(),
    };

    // Reference check: the same glass through the imported network and the built-in model.
    let preset = &COMMERCIAL_PRESETS[0];
    let parts = preset.to_components();
    let with_net = predict_with_model(&parts, Basis::Mol, Some(&model));
    let builtin = predict_with_model(&parts, Basis::Mol, None);
    let mut reference = serde_json::Map::new();
    let mut warnings: Vec<String> = vec![
        "GEW did not train or validate this network: every prediction it makes carries the 'no cross-patent validation' warning (cv_valid=false). Check it against your own measured glasses before relying on it.".into(),
    ];
    for (key, pm) in &model.properties {
        let n = with_net.breakdowns.iter().find(|b| &b.property_key == key).map(|b| b.ensemble_val);
        let b = builtin.breakdowns.iter().find(|b| &b.property_key == key).map(|b| b.ensemble_val);
        match (n, b) {
            (Some(n), Some(b)) => {
                if !n.is_finite() {
                    bail!("{key}: the network gives a non-finite value on the reference glass; the weights look wrong");
                }
                if b.abs() > 1e-9 && ((n - b) / b).abs() > 0.5 {
                    warnings.push(format!(
                        "{key}: on the reference glass the network gives {n:.2} but the built-in model {b:.2} (more than 50 % apart): check the feature order and units"
                    ));
                }
                reference.insert(key.clone(), json!({"network": n, "builtin": b, "hidden_units": pm.mlp.as_ref().map(|m| m.b1.len())}));
            }
            _ => bail!("{key}: could not evaluate the network"),
        }
    }
    let no_band: Vec<&str> = model
        .properties
        .iter()
        .filter(|(_, p)| p.err_q90.is_none())
        .map(|(k, _)| k.as_str())
        .collect();
    if !no_band.is_empty() {
        warnings.push(format!(
            "no error band (err_q90) was supplied for: {}. The ± band shown next to a prediction is then the BUILT-IN model's, not the network's; the network's real error is unknown",
            no_band.join(", ")
        ));
    }
    let provided: Vec<&String> = model.properties.keys().collect();
    let missing: Vec<&str> = REQUIRED_MODEL_KEYS
        .iter()
        .copied()
        .filter(|k| !model.properties.contains_key(*k))
        .collect();
    if !missing.is_empty() {
        warnings.push(format!("properties without a network keep the built-in prediction: {}", missing.join(", ")));
    }
    let report = json!({
        "format": NETWORK_FORMAT,
        "properties_imported": provided,
        "properties_skipped": skipped,
        "declared_metrics_not_verified": declared,
        "reference_glass": preset.code,
        "reference_check": Value::Object(reference),
        "warnings": warnings,
    });
    Ok((model, report))
}

/// Empty template with one documented example property (ignored by the importer).
pub fn network_template_json() -> String {
    let h = 3usize;
    let zeros = |n: usize| vec![0.0_f64; n];
    let v = json!({
        "format": NETWORK_FORMAT,
        "name": "my network",
        "description": "what it predicts and on which data it was trained",
        "trained_by": "who or what trained it (free text)",
        "properties": {},
        "_how_to": "Move the object under _example_property into properties under a predicted property key, replace the numbers with your trained weights. Inputs are the 29 features in the order of all_features (data/trained_models.json): 20 oxides in mol% (SiO2, Al2O3, B2O3, MgO, CaO, SrO, BaO, ZnO, Li2O, Na2O, K2O, P2O5, TiO2, ZrO2, SnO2, Fe2O3, Sb2O3, As2O3, La2O3, Y2O3) then RO_total, R2O_total, network_former_sum, RO_over_Al2O3, MgO_over_RO, CaO_over_RO, SrO_plus_BaO, Al2O3_over_B2O3, excess_modifier_RO_R2O_minus_Al2O3. One hidden layer, tanh. w1 is [29 inputs][hidden]. Output = (tanh((x-x_mean)/x_std . w1 + b1) . w2 + b2) * y_std + y_mean.",
        "_property_keys": REQUIRED_MODEL_KEYS,
        "_example_property": {
            "youngs_modulus_GPa": {
                "x_mean": zeros(N_FEATURES), "x_std": vec![1.0_f64; N_FEATURES],
                "y_mean": 75.0, "y_std": 5.0,
                "w1": vec![zeros(h); N_FEATURES], "b1": zeros(h), "w2": zeros(h), "b2": 0.0,
                "metrics": {"cv_r2": null, "cv_mae": null, "cv_rmse": null, "err_q90": null,
                            "train_min": null, "train_max": null, "n_samples": null,
                            "validation": "how these numbers were obtained (optional; GEW does not verify them)"}
            }
        }
    });
    serde_json::to_string_pretty(&v).unwrap_or_default() + "\n"
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::composition::Basis;

    /// The built-in MLP of one property, re-expressed as a `gew_network_v1` file.
    fn builtin_as_file(keys: &[&str]) -> Value {
        let raw: Value = serde_json::from_str(include_str!("../../data/trained_models.json")).unwrap();
        let mut props = serde_json::Map::new();
        for k in keys {
            let mut m = raw["models"][*k]["mlp"].clone();
            m["metrics"] = json!({"cv_r2": 0.9, "validation": "claimed by the provider"});
            props.insert((*k).to_string(), m);
        }
        json!({"format": NETWORK_FORMAT, "name": "builtin copy", "trained_by": "test", "properties": props})
    }

    #[test]
    fn imported_network_reproduces_the_builtin_mlp_and_is_never_marked_validated() {
        let file = builtin_as_file(&["youngs_modulus_GPa", "density_g_cm3"]).to_string();
        let (model, report) = import_network(&file, "net-1", None, None).unwrap();
        assert_eq!(model.training_source, TRAINING_SOURCE_IMPORTED);
        assert!(model.properties.values().all(|p| p.network_only && !p.cv_valid && p.mlp.is_some()));
        // declared metrics are echoed as a note, not taken over as a GEW validation result
        assert_eq!(model.properties["youngs_modulus_GPa"].cv_r2, 0.0);
        // no error band was supplied: the ± next to E must not collapse to 0 ("exactly known")
        let parts0 = COMMERCIAL_PRESETS[0].to_components();
        let band = predict_with_model(&parts0, Basis::Mol, Some(&model)).uncertainty;
        assert!(band > 0.1, "uncertainty band must not read as zero: {band}");
        assert_eq!(band, predict_with_model(&parts0, Basis::Mol, None).uncertainty, "falls back to the built-in band");
        assert!(report["warnings"].to_string().contains("BUILT-IN model's"));
        assert!(model.properties["youngs_modulus_GPa"].top_features.contains("NOT validated"));
        assert_eq!(report["declared_metrics_not_verified"]["youngs_modulus_GPa"]["cv_r2"], json!(0.9));

        let parts = COMMERCIAL_PRESETS[1].to_components();
        let with = predict_with_model(&parts, Basis::Mol, Some(&model));
        let base = predict_with_model(&parts, Basis::Mol, None);
        let get = |p: &super::super::design::Prediction, k: &str| {
            p.breakdowns.iter().find(|b| b.property_key == k).unwrap().clone()
        };
        let e = get(&with, "youngs_modulus_GPa");
        // the network's value is the prediction and equals the built-in MLP component
        assert!((e.ensemble_val - get(&base, "youngs_modulus_GPa").mlp_val).abs() < 1e-9);
        assert!((e.mlp_val - e.ensemble_val).abs() < 1e-12);
        assert!(!e.cv_valid);
        assert!(with.warnings.iter().any(|w| w.starts_with("youngs_modulus_GPa") && w.contains("no cross-patent validation")));
        // a property the file does not provide keeps the built-in prediction exactly
        assert_eq!(get(&with, "strain_point_C").ensemble_val, get(&base, "strain_point_C").ensemble_val);
        assert!(report["warnings"].to_string().contains("keep the built-in prediction"));
    }

    #[test]
    fn broken_files_are_refused_with_a_reason() {
        let mut f = builtin_as_file(&["density_g_cm3"]);
        let ok = |v: &Value| import_network(&v.to_string(), "net-2", None, None);
        assert!(ok(&f).is_ok());
        // wrong format tag
        let mut g = f.clone();
        g["format"] = json!("other");
        assert!(format!("{:#}", ok(&g).unwrap_err()).contains("gew_network_v1"));
        // wrong number of features
        let mut g = f.clone();
        g["properties"]["density_g_cm3"]["x_mean"].as_array_mut().unwrap().pop();
        assert!(format!("{:#}", ok(&g).unwrap_err()).contains("x_mean"));
        // w1 not [input][hidden]
        let mut g = f.clone();
        g["properties"]["density_g_cm3"]["w1"].as_array_mut().unwrap()[0].as_array_mut().unwrap().pop();
        assert!(format!("{:#}", ok(&g).unwrap_err()).contains("w1"));
        // zero std
        let mut g = f.clone();
        g["properties"]["density_g_cm3"]["y_std"] = json!(0.0);
        assert!(format!("{:#}", ok(&g).unwrap_err()).contains("std"));
        // unknown property only
        let mut h = f.clone();
        let p = h["properties"]["density_g_cm3"].clone();
        h["properties"] = json!({"viscosity": p});
        assert!(format!("{:#}", ok(&h).unwrap_err()).contains("none of the properties"));
        // empty template-like file, not JSON
        f["properties"] = json!({});
        assert!(format!("{:#}", ok(&f).unwrap_err()).contains("no property network"));
        assert!(import_network("not json", "net-2", None, None).is_err());
        // ids: company names, built-in id, bad characters
        for bad in ["corning-net", BUILTIN_MODEL_ID, "a", "has space"] {
            assert!(valid_model_id(bad).is_err(), "{bad}");
        }
        // a UTF-8 byte-order mark (Notepad, PowerShell) is accepted
        let with_bom = format!("\u{feff}{}", builtin_as_file(&["density_g_cm3"]));
        assert!(import_network(&with_bom, "net-3", None, None).is_ok());
    }

    #[test]
    fn template_is_valid_json_and_needs_filling_in() {
        let t = network_template_json();
        let v: Value = serde_json::from_str(&t).unwrap();
        assert_eq!(v["format"], json!(NETWORK_FORMAT));
        assert!(import_network(&t, "net-4", None, None).is_err(), "an empty template must not import");
        // moving the example into properties makes it importable (weights are all zero but valid)
        let mut v = v;
        v["properties"] = v["_example_property"].clone();
        assert!(import_network(&v.to_string(), "net-4", None, None).is_ok());
    }

    #[test]
    fn model_survives_storage_as_json() {
        let file = builtin_as_file(&["cte_10e7_per_C"]).to_string();
        let (model, _) = import_network(&file, "net-5", Some("Mine"), Some("d")).unwrap();
        let back: CustomTrainedModel = serde_json::from_str(&serde_json::to_string(&model).unwrap()).unwrap();
        assert!(back.properties["cte_10e7_per_C"].network_only);
        assert_eq!(back.properties["cte_10e7_per_C"].mlp.as_ref().unwrap().b1.len(), model.properties["cte_10e7_per_C"].mlp.as_ref().unwrap().b1.len());
        assert_eq!(back.name, "Mine");
        // an older stored model without the new fields still loads
        let old = json!({"property_key":"x","label_zh":"","unit":"","n_samples":1,"cv_r2":0.1,"cv_mae":0.0,"cv_rmse":0.0,
            "intercept":0.0,"weights":[],"blend_custom":0.5,"top_features":""});
        let p: CustomPropertyModel = serde_json::from_value(old).unwrap();
        assert!(!p.network_only && p.mlp.is_none());
    }
}
