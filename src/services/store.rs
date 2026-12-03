//! Store images and patches: the mechanism behind undo/redo and "what exactly did that change".
//!
//! Before any command that mutates stored data the engine captures a [`StoreImage`] of the
//! affected tables, runs the command, captures a second image, and keeps the [`Patch`] that turns
//! the new state back into the old one. Applying a patch returns the opposite patch, so redo is
//! the same mechanism as undo. Patches only contain the rows that actually changed.

use crate::domain::composition::Composition;
use crate::domain::design::{CustomTrainedModel, PatentClaimRecord};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StoreImage {
    pub compositions: BTreeMap<String, Composition>,
    pub patents: BTreeMap<String, PatentClaimRecord>,
    /// Original ingested text per custom patent (so a restored patent is complete).
    pub patent_raw: BTreeMap<String, String>,
    pub models: BTreeMap<String, CustomTrainedModel>,
    pub active_model: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Patch {
    pub put_compositions: Vec<Composition>,
    pub delete_compositions: Vec<String>,
    pub put_patents: Vec<(PatentClaimRecord, String)>,
    pub delete_patents: Vec<String>,
    pub put_models: Vec<CustomTrainedModel>,
    pub delete_models: Vec<String>,
    pub set_active_model: Option<String>,
}

impl Patch {
    pub fn is_empty(&self) -> bool {
        self.put_compositions.is_empty()
            && self.delete_compositions.is_empty()
            && self.put_patents.is_empty()
            && self.delete_patents.is_empty()
            && self.put_models.is_empty()
            && self.delete_models.is_empty()
            && self.set_active_model.is_none()
    }

    pub fn touches_models(&self) -> bool {
        !self.put_models.is_empty() || !self.delete_models.is_empty() || self.set_active_model.is_some()
    }

    /// Machine-readable one-glance description of what the patch touches.
    pub fn summary(&self) -> Value {
        json!({
            "compositions_restored_or_set": self.put_compositions.iter().map(|c| c.id.clone()).collect::<Vec<_>>(),
            "compositions_removed": self.delete_compositions,
            "patents_restored_or_set": self.put_patents.iter().map(|(p, _)| p.patent_id.clone()).collect::<Vec<_>>(),
            "patents_removed": self.delete_patents,
            "models_restored_or_set": self.put_models.iter().map(|m| m.model_id.clone()).collect::<Vec<_>>(),
            "models_removed": self.delete_models,
            "active_model": self.set_active_model,
        })
    }
}

fn differs<T: Serialize>(a: &T, b: &T) -> bool {
    serde_json::to_value(a).ok() != serde_json::to_value(b).ok()
}

/// The patch that transforms state `from` into state `to`.
pub fn patch_between(from: &StoreImage, to: &StoreImage) -> Patch {
    let mut p = Patch::default();
    for (id, c) in &to.compositions {
        if from.compositions.get(id).is_none_or(|f| differs(f, c)) {
            p.put_compositions.push(c.clone());
        }
    }
    for id in from.compositions.keys() {
        if !to.compositions.contains_key(id) {
            p.delete_compositions.push(id.clone());
        }
    }
    for (id, c) in &to.patents {
        let raw_to = to.patent_raw.get(id).cloned().unwrap_or_default();
        let changed = match from.patents.get(id) {
            None => true,
            Some(f) => differs(f, c) || from.patent_raw.get(id).cloned().unwrap_or_default() != raw_to,
        };
        if changed {
            p.put_patents.push((c.clone(), raw_to));
        }
    }
    for id in from.patents.keys() {
        if !to.patents.contains_key(id) {
            p.delete_patents.push(id.clone());
        }
    }
    for (id, m) in &to.models {
        if from.models.get(id).is_none_or(|f| differs(f, m)) {
            p.put_models.push(m.clone());
        }
    }
    for id in from.models.keys() {
        if !to.models.contains_key(id) {
            p.delete_models.push(id.clone());
        }
    }
    if from.active_model != to.active_model {
        p.set_active_model = Some(to.active_model.clone());
    }
    p
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::*;
    use crate::domain::composition::Basis;

    pub fn comp(id: &str, e: f64) -> Composition {
        Composition {
            id: id.into(),
            name: format!("glass {id}"),
            source: "test".into(),
            source_kind: "test".into(),
            basis: Basis::Mol,
            components: vec![],
            density: Some(2.5),
            young_modulus: Some(e),
            strain_point: None,
            cte: None,
            liquidus: None,
            notes: String::new(),
            patent_id: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::comp;
    use super::*;

    fn img(items: &[(&str, f64)], active: &str) -> StoreImage {
        let mut i = StoreImage {
            active_model: active.into(),
            ..Default::default()
        };
        for (id, e) in items {
            i.compositions.insert((*id).into(), comp(id, *e));
        }
        i
    }

    #[test]
    fn identical_images_give_empty_patch() {
        let a = img(&[("A", 80.0)], "builtin");
        assert!(patch_between(&a, &a.clone()).is_empty());
    }

    #[test]
    fn patch_covers_add_change_delete_and_active_model() {
        let before = img(&[("A", 80.0), ("B", 70.0)], "builtin");
        let after = img(&[("A", 81.0), ("C", 60.0)], "custom_v1");
        let forward = patch_between(&before, &after);
        let ids: Vec<_> = forward.put_compositions.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(ids, vec!["A", "C"]);
        assert_eq!(forward.delete_compositions, vec!["B".to_string()]);
        assert_eq!(forward.set_active_model.as_deref(), Some("custom_v1"));
        assert!(forward.touches_models());

        // The inverse patch restores the old state.
        let back = patch_between(&after, &before);
        let ids: Vec<_> = back.put_compositions.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(ids, vec!["A", "B"]);
        assert_eq!(back.delete_compositions, vec!["C".to_string()]);
        assert_eq!(back.set_active_model.as_deref(), Some("builtin"));
    }

    #[test]
    fn summary_lists_touched_ids() {
        let before = img(&[("A", 80.0)], "builtin");
        let after = img(&[], "builtin");
        let s = patch_between(&before, &after).summary();
        assert_eq!(s["compositions_removed"], json!(["A"]));
    }
}
