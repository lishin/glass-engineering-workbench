//! Trust signals for AI-driven optimisation.
//!
//! An agent that optimises against a surrogate model will happily walk off the edge of the
//! training domain and report a "win" that is pure extrapolation (Goodhart). The GUI already
//! shows `in_domain`, but the AI bridge never exposed it. Every prediction an agent receives now
//! carries a `reliability` block, and `auto_tune` results state whether a success claim is
//! justified.
//!
//! The thresholds are deliberately conservative heuristics, documented here and surfaced in the
//! output so a human can judge them; they are not statistical guarantees.

use crate::domain::design::{MIN_USABLE_CV_R2, Prediction, in_domain};
use serde_json::{Value, json};

/// Relative disagreement (max-min of GBDT/MLP/Ridge over |ensemble|) above which we say "caution".
pub const SPREAD_CAUTION_PCT: f64 = 8.0;
/// … and above which the prediction is called unreliable.
pub const SPREAD_UNRELIABLE_PCT: f64 = 20.0;

#[derive(Debug, Clone, PartialEq)]
pub struct Reliability {
    pub in_domain: bool,
    pub uncertainty: f64,
    pub max_spread_pct: f64,
    pub worst_property: String,
    /// "ok" | "caution" | "unreliable"
    pub level: &'static str,
    pub warnings: Vec<String>,
    /// Properties whose model has no cross-patent validation or a patent-grouped CV R² below
    /// [`MIN_USABLE_CV_R2`]: their values must not be used as design constraints.
    pub weak_properties: Vec<String>,
}

impl Reliability {
    pub fn verified(&self) -> bool {
        self.level != "unreliable"
    }

    pub fn to_json(&self) -> Value {
        json!({
            "in_domain": self.in_domain,
            "uncertainty": self.uncertainty,
            "ensemble_spread_pct_max": (self.max_spread_pct * 10.0).round() / 10.0,
            "worst_property": self.worst_property,
            "level": self.level,
            "verified": self.verified(),
            "warnings": self.warnings,
            "weak_properties": self.weak_properties,
            "thresholds": {
                "caution_spread_pct": SPREAD_CAUTION_PCT,
                "unreliable_spread_pct": SPREAD_UNRELIABLE_PCT,
                "min_usable_grouped_cv_r2": MIN_USABLE_CV_R2,
                "domain_rule": "network_former_sum >= 35 mol%, R2O total <= 45 mol%, and every oxide/ratio within the training range",
            },
        })
    }
}

pub fn assess(pred: &Prediction) -> Reliability {
    let mut warnings = Vec::new();
    let dom = in_domain(pred);
    if !dom {
        let detail = if pred.out_of_range_features.is_empty() {
            String::new()
        } else {
            format!(" Out of the training range: {}.", pred.out_of_range_features.join(", "))
        };
        warnings.push(format!(
            "Composition is outside the model's training envelope (network formers < 35 mol%, R2O > 45 mol%, \
             or an oxide/ratio beyond the range seen in training): predictions are extrapolation.{detail}"
        ));
    }
    let mut max_spread = 0.0_f64;
    let mut worst = String::new();
    for b in &pred.breakdowns {
        let vals = [b.gbdt_val, b.mlp_val, b.ridge_val];
        let (lo, hi) = vals
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| (lo.min(*v), hi.max(*v)));
        let denom = b.ensemble_val.abs();
        if denom > 1e-9 && lo.is_finite() && hi.is_finite() {
            let pct = (hi - lo) / denom * 100.0;
            if pct > max_spread {
                max_spread = pct;
                worst = b.property_key.clone();
            }
        }
    }
    if max_spread > SPREAD_UNRELIABLE_PCT {
        warnings.push(format!(
            "Sub-models disagree by {max_spread:.1}% on '{worst}': treat this prediction as unreliable."
        ));
    } else if max_spread > SPREAD_CAUTION_PCT {
        warnings.push(format!(
            "Sub-models disagree by {max_spread:.1}% on '{worst}': confirm experimentally."
        ));
    }
    let weak_properties: Vec<String> = pred
        .breakdowns
        .iter()
        .filter(|b| !b.cv_valid || b.cv_r2 < MIN_USABLE_CV_R2)
        .map(|b| {
            if b.cv_valid {
                format!("{} (patent-grouped CV R²={:.2})", b.property_key, b.cv_r2)
            } else {
                format!("{} (no cross-patent validation)", b.property_key)
            }
        })
        .collect();
    if !weak_properties.is_empty() {
        warnings.push(format!(
            "Weak property models, do not use them as design constraints or quote them as results: {}.",
            weak_properties.join(", ")
        ));
    }
    // `pred.warnings` (per-property notices) stay in `prediction.warnings` only; copying them here
    // doubled every response. The reliability block carries the summary-level verdicts.
    let level = if !dom || max_spread > SPREAD_UNRELIABLE_PCT {
        "unreliable"
    } else if max_spread > SPREAD_CAUTION_PCT || !weak_properties.is_empty() {
        "caution"
    } else {
        "ok"
    };
    Reliability {
        in_domain: dom,
        uncertainty: pred.uncertainty,
        max_spread_pct: max_spread,
        worst_property: worst,
        level,
        warnings,
        weak_properties,
    }
}

/// `Some(reason)` when the Young's-modulus model cannot support a claim about modulus changes.
pub fn modulus_model_weakness(pred: &Prediction) -> Option<String> {
    let b = pred.breakdowns.iter().find(|b| {
        let k = b.property_key.to_ascii_lowercase();
        k.contains("modulus") && !k.contains("specific")
    })?;
    if !b.cv_valid {
        Some("the Young's-modulus model has no cross-patent validation".to_string())
    } else if b.cv_r2 < MIN_USABLE_CV_R2 {
        Some(format!(
            "the Young's-modulus model predicts unseen patents poorly (patent-grouped CV R²={:.2} < {:.1})",
            b.cv_r2, MIN_USABLE_CV_R2
        ))
    } else {
        None
    }
}

/// Cross-validated MAE of the Young's-modulus sub-model, if present.
pub fn modulus_cv_mae(pred: &Prediction) -> Option<f64> {
    pred.breakdowns
        .iter()
        .find(|b| {
            let k = b.property_key.to_ascii_lowercase();
            k.contains("modulus") && !k.contains("specific")
        })
        .map(|b| b.cv_mae)
}

/// Attach `reliability` (and for auto_tune a success verdict) to a legacy executor result.
/// `predict_spec` re-predicts a mol% spec string for per-candidate assessment.
pub fn annotate(
    action: &str,
    result: &mut Value,
    predict_spec: &dyn Fn(&str) -> Option<Prediction>,
) {
    let snapshot_pred: Option<Prediction> = result
        .get("snapshot")
        .and_then(|s| s.get("prediction"))
        .and_then(|p| serde_json::from_value(p.clone()).ok());

    if let Some(pred) = &snapshot_pred {
        let rel = assess(pred);
        let mut rel_json = rel.to_json();

        if action == "auto_tune" {
            let delta = result
                .get("after")
                .and_then(|a| a.get("delta_modulus_gpa"))
                .and_then(Value::as_f64);
            let mae = modulus_cv_mae(pred);
            let mut claim_ok = rel.verified();
            let mut notes = rel.warnings.clone();
            if let Some(why) = modulus_model_weakness(pred) {
                claim_ok = false;
                notes.push(format!(
                    "A modulus improvement cannot be claimed: {why}. Treat the suggested formula as a hypothesis to melt and measure."
                ));
            }
            if let (Some(d), Some(m)) = (delta, mae) {
                if d.abs() <= m {
                    claim_ok = false;
                    notes.push(format!(
                        "Predicted ΔE = {d:+.2} GPa is within the model's cross-validated MAE ({m:.2} GPa): \
                         the improvement is not distinguishable from model error."
                    ));
                }
                rel_json["modulus_cv_mae_gpa"] = json!(m);
            }
            if !claim_ok {
                notes.push(
                    "Do not report this as a confirmed improvement; it is a surrogate-model suggestion that \
                     needs a melt and a measurement."
                        .to_string(),
                );
            }
            result["success_claim_allowed"] = json!(claim_ok);
            rel_json["warnings"] = json!(notes);
        }
        result["reliability"] = rel_json;
    }

    if let Some(cands) = result.get_mut("candidates").and_then(Value::as_array_mut) {
        for c in cands.iter_mut() {
            let spec = c
                .get("spec_mol")
                .or_else(|| c.get("spec"))
                .and_then(Value::as_str)
                .map(str::to_string);
            if let Some(spec) = spec {
                if let Some(pred) = predict_spec(&spec) {
                    c["reliability"] = assess(&pred).to_json();
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pred_json(nf: f64, r2o: f64, gb: f64, ml: f64, rd: f64, ens: f64, mae: f64) -> Prediction {
        serde_json::from_value(json!({
            "density": 2.5, "young_modulus": ens, "tg": 700.0, "cte": 35.0, "liquidus": 1200.0,
            "uncertainty": 1.5, "strain_point_c": 700.0, "anneal_point_c": 750.0,
            "softening_point_c": 950.0, "specific_modulus": 30.0,
            "liquidus_viscosity_log10_p": 5.0, "liquidus_viscosity_kp": 100.0,
            "melting_temp_t200p_c": 1600.0,
            "features": {
                "ro_total_mol": 10.0, "r2o_total_mol": r2o, "network_former_sum_mol": nf,
                "ro_over_al2o3_mol": 1.0, "mgo_over_ro_mol": 0.5, "cao_over_ro_mol": 0.5,
                "sro_plus_bao_mol": 1.0, "al2o3_over_b2o3_mol": 3.0, "excess_modifier_mol": 0.0
            },
            "breakdowns": [{
                "property_key": "young_modulus", "label_zh": "楊氏模數", "unit": "GPa",
                "ensemble_val": ens, "gbdt_val": gb, "mlp_val": ml, "ridge_val": rd,
                "cv_r2": 0.9, "cv_mae": mae, "cv_rmse": mae * 1.2, "top_features": "SiO2"
            }]
        }))
        .unwrap()
    }

    #[test]
    fn healthy_prediction_is_ok() {
        let r = assess(&pred_json(85.0, 5.0, 80.0, 81.0, 80.5, 80.5, 1.0));
        assert!(r.in_domain);
        assert_eq!(r.level, "ok");
        assert!(r.verified());
        assert!(r.warnings.is_empty());
    }

    #[test]
    fn out_of_domain_is_unreliable_even_if_models_agree() {
        let r = assess(&pred_json(20.0, 5.0, 80.0, 80.0, 80.0, 80.0, 1.0));
        assert!(!r.in_domain);
        assert_eq!(r.level, "unreliable");
        assert!(!r.verified());
    }

    #[test]
    fn disagreement_raises_caution_then_unreliable() {
        // spread 10%: (84-76)/80
        let r = assess(&pred_json(85.0, 5.0, 76.0, 80.0, 84.0, 80.0, 1.0));
        assert_eq!(r.level, "caution");
        assert_eq!(r.worst_property, "young_modulus");
        // spread 30%
        let r = assess(&pred_json(85.0, 5.0, 68.0, 80.0, 92.0, 80.0, 1.0));
        assert_eq!(r.level, "unreliable");
    }

    #[test]
    fn auto_tune_claim_is_withheld_when_gain_is_inside_model_error() {
        let pred = pred_json(85.0, 5.0, 80.0, 81.0, 80.5, 80.5, 2.5);
        let mut res = json!({
            "status": "ok",
            "snapshot": { "prediction": serde_json::to_value(&pred).unwrap() },
            "after": { "delta_modulus_gpa": 2.0 }
        });
        annotate("auto_tune", &mut res, &|_| None);
        assert_eq!(res["success_claim_allowed"], json!(false));
        let w = res["reliability"]["warnings"].to_string();
        assert!(w.contains("cross-validated MAE"), "{w}");

        let mut res = json!({
            "status": "ok",
            "snapshot": { "prediction": serde_json::to_value(&pred).unwrap() },
            "after": { "delta_modulus_gpa": 5.0 }
        });
        annotate("auto_tune", &mut res, &|_| None);
        assert_eq!(res["success_claim_allowed"], json!(true));
        assert_eq!(res["reliability"]["modulus_cv_mae_gpa"], json!(2.5));
    }

    #[test]
    fn candidates_are_assessed_individually() {
        let good = pred_json(85.0, 5.0, 80.0, 80.0, 80.0, 80.0, 1.0);
        let bad = pred_json(10.0, 5.0, 80.0, 80.0, 80.0, 80.0, 1.0);
        let mut res = json!({"candidates": [{"spec_mol": "good"}, {"spec_mol": "bad"}, {"spec_mol": "none"}]});
        annotate("inverse_design", &mut res, &|s| match s {
            "good" => Some(good.clone()),
            "bad" => Some(bad.clone()),
            _ => None,
        });
        assert_eq!(res["candidates"][0]["reliability"]["level"], json!("ok"));
        assert_eq!(res["candidates"][1]["reliability"]["level"], json!("unreliable"));
        assert!(res["candidates"][2].get("reliability").is_none());
    }

    #[test]
    fn weak_models_downgrade_to_caution_and_block_modulus_claims() {
        let mut p = pred_json(85.0, 5.0, 80.0, 80.5, 80.2, 80.4, 1.0);
        p.breakdowns[0].cv_r2 = 0.28;
        let r = assess(&p);
        assert_eq!(r.level, "caution");
        assert_eq!(r.weak_properties.len(), 1);
        assert!(r.weak_properties[0].contains("0.28"), "{:?}", r.weak_properties);
        assert!(r.verified(), "caution is still verified; the modulus claim is what gets blocked");

        let mut res = json!({
            "status": "ok",
            "snapshot": { "prediction": serde_json::to_value(&p).unwrap() },
            "after": { "delta_modulus_gpa": 9.0 }
        });
        annotate("auto_tune", &mut res, &|_| None);
        assert_eq!(res["success_claim_allowed"], json!(false));
        assert!(res["reliability"]["warnings"].to_string().contains("patent-grouped CV R"));

        // A model with no cross-patent validation is weak regardless of its R².
        p.breakdowns[0].cv_r2 = 0.95;
        p.breakdowns[0].cv_valid = false;
        assert_eq!(assess(&p).weak_properties.len(), 1);
        assert!(modulus_model_weakness(&p).unwrap().contains("no cross-patent validation"));

        p.breakdowns[0].cv_valid = true;
        assert!(modulus_model_weakness(&p).is_none());
        assert_eq!(assess(&p).level, "ok");
    }
}
