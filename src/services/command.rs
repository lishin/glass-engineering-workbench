//! The typed command contract: the ONE definition of what can be done to GEW.
//!
//! * Every verb has its own field set (no 80-field bag). Unknown or misspelled fields are errors
//!   that list the valid fields and the closest match.
//! * JSON Schema is derived from these types (`schemars`) and drives MCP `tools/list`, the HTTP
//!   `schema` action and the generated agent guide, so documentation can never drift from behaviour.
//! * Each command has a [`Tier`]; the engine uses it for policy, approval, undo and audit.
//! * Units are never defaulted: a composition must say whether it is `mol%` or `wt%`.
//!
//! Migration note: execution is still performed by the (battle-tested) legacy executor in
//! `ai_bridge::execute_ai_command`; [`Command::into_request`] adapts the typed command to it.
//! Verbs can be moved off the legacy executor one at a time without changing this contract.

use super::ai_bridge::AiCommandRequest;
use super::normalize::{ENVELOPE_FIELDS, NormError, Normalized, closest, normalize};
use schemars::{JsonSchema, schema_for};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::OnceLock;

/// Who is acting. Humans (the GUI) are never subject to agent policy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "name", rename_all = "snake_case")]
pub enum Actor {
    Human,
    Agent(String),
}

impl Actor {
    pub fn label(&self) -> String {
        match self {
            Actor::Human => "human".into(),
            Actor::Agent(n) => format!("agent:{n}"),
        }
    }
    pub fn is_human(&self) -> bool {
        matches!(self, Actor::Human)
    }
}

/// Capability tiers, ordered by blast radius.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Tier {
    /// No state change.
    Read,
    /// Changes only transient UI/session state (e.g. pushes a formula into the window).
    Propose,
    /// Changes stored data; recorded in the audit log and undoable.
    Write,
    /// Deletes stored data; needs human approval under the default policy.
    Destructive,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum BasisArg {
    #[serde(rename = "mol%")]
    Mol,
    #[serde(rename = "wt%")]
    Wt,
}

impl BasisArg {
    pub fn as_str(self) -> &'static str {
        match self {
            BasisArg::Mol => "mol%",
            BasisArg::Wt => "wt%",
        }
    }
}

/// Batch (raw-material weighing) options shared by the composition commands.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct BatchOpts {
    /// Target glass mass in kg (default 0.5, clamped 0.05–100000).
    pub batch_kg: Option<f64>,
    /// Fraction of B2O3 retained in the melt (default 0.95, clamped 0.5–1.0).
    pub b2o3_retention: Option<f64>,
    /// Use Al(OH)3 instead of Al2O3 as the alumina source.
    pub use_hydrated_alumina: Option<bool>,
    pub b_source: Option<String>,
    pub al_source: Option<String>,
    pub mg_source: Option<String>,
    pub ca_source: Option<String>,
    pub sr_source: Option<String>,
    pub ba_source: Option<String>,
    pub na_source: Option<String>,
    pub k_source: Option<String>,
    pub li_source: Option<String>,
    pub p_source: Option<String>,
    pub fining_source: Option<String>,
    /// Oxide → raw-material map, e.g. {"B2O3":"H3BO3","Na2O":"Na2CO3"}.
    pub raw_materials: Option<HashMap<String, String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum Command {
    /// Engine state: revision, active formula, active model, pending approvals, policy.
    Status {},
    /// Describe every command and its fields (JSON Schema).
    Schema {},
    /// List the built-in commercial benchmark presets.
    Presets {},
    /// List built-in and custom (ingested) patents.
    ListPatents {},
    /// List the built-in ensemble and all custom trained models with CV metrics.
    ListModels {},
    /// Read-only SQL. Unified tables: glasses, glass_components, property_values (kind =
    /// reported | measured | predicted | legacy_unverified), patents, claims, claim_oxide_bounds,
    /// claim_relations, claim_property_bounds, patent_events, experiments, trained_models.
    /// Views: composition_properties (wide, mol%), patent_ranges (wide claim bounds),
    /// v_glass_mol, v_glass_wt, v_glass_property_best. Reference: sciglass.
    Sql {
        sql: String,
        /// Max rows (default 50, max 1000).
        top_k: Option<u64>,
    },
    /// Predict 10 properties, scan patent FTO risk, compute the batch weighing sheet. By default
    /// this does NOT write to the database (set save_to_db=true) and pushes the result into the GUI.
    Analyze {
        /// Oxide composition, e.g. "SiO2:67, Al2O3:16, B2O3:5, MgO:6, CaO:4, BaO:2".
        spec: String,
        /// REQUIRED unit of `spec`: "mol%" or "wt%". Never guessed.
        basis: BasisArg,
        id: Option<String>,
        name: Option<String>,
        /// Round components to integers.
        integer_only: Option<bool>,
        /// Persist the formula to the database (default false).
        save_to_db: Option<bool>,
        /// Show the result in the desktop window (default true).
        sync_gui: Option<bool>,
        #[serde(flatten)]
        batch: BatchOpts,
    },
    /// Multi-objective inverse design: find formulas meeting property targets; top result is shown in the GUI.
    InverseDesign {
        /// Minimum Young's modulus E (GPa).
        min_modulus: Option<f64>,
        /// Minimum strain point (°C).
        min_strain_point: Option<f64>,
        /// Maximum CTE (10^-7/K).
        max_cte: Option<f64>,
        /// Maximum liquidus (°C).
        max_liquidus: Option<f64>,
        /// Only return candidates with no HIGH-risk patent hit.
        require_fto_clear: Option<bool>,
        /// Number of candidates (default 5).
        top_k: Option<u64>,
        id: Option<String>,
        name: Option<String>,
        sync_gui: Option<bool>,
        #[serde(flatten)]
        batch: BatchOpts,
    },
    /// One-shot optimiser: raise Young's modulus by `delta_modulus` (or to `target_modulus`) while
    /// driving HIGH-risk patent hits on `avoid_brands` to zero and respecting limits. Starts from
    /// `spec` (+`basis`) or, if omitted, from the formula currently in the GUI.
    AutoTune {
        spec: Option<String>,
        /// Required when `spec` is given.
        basis: Option<BasisArg>,
        id: Option<String>,
        name: Option<String>,
        /// Target increase of E in GPa (default +2.0).
        delta_modulus: Option<f64>,
        /// Absolute target E in GPa (overrides delta_modulus).
        target_modulus: Option<f64>,
        max_cte: Option<f64>,
        max_liquidus: Option<f64>,
        min_strain_point: Option<f64>,
        /// Brand groups to keep at zero HIGH risk (default ["C","N"]; "ALL" for every brand).
        avoid_brands: Option<Vec<String>>,
        integer_only: Option<bool>,
        save_to_db: Option<bool>,
        sync_gui: Option<bool>,
        #[serde(flatten)]
        batch: BatchOpts,
    },
    /// 1-D oxide sensitivity sweep with least-squares slope per +1 mol%.
    Sweep {
        /// Defaults to the formula currently in the GUI.
        spec: Option<String>,
        /// Required when `spec` is given.
        basis: Option<BasisArg>,
        /// Oxide to vary (default Al2O3).
        oxide: Option<String>,
        /// Half span in mol% (default 4, clamped 0.5–10).
        span: Option<f64>,
    },
    /// Parse patent text/file, store the claim set (origin 'ingested') and the examples as glasses
    /// linked to the patent. Nothing is inferred: unparsed claim ranges stay empty (FTO verdict
    /// SCOPE UNKNOWN), dates stay empty, unknown assignee = UNK, example properties only as printed.
    /// Re-ingesting an existing id (ingested or built-in) needs human approval and creates a new
    /// version. File reads are confined to the inbox folder (and GEW_ALLOWED_DIRS).
    IngestPatent {
        raw_text: Option<String>,
        /// A file inside the allowed inbox directory (.txt .md .json .html .csv, ≤5 MB).
        file_path: Option<String>,
        patent_id: Option<String>,
        brand_code: Option<String>,
        name: Option<String>,
        /// Oxide → [min, max] in mol%.
        oxide_bounds: Option<HashMap<String, [f64; 2]>>,
        /// List of relational constraints (see `list_patents` output for the shape).
        relational_constraints: Option<Value>,
        /// Map of property → bound object (see `list_patents` output for the shape).
        property_bounds: Option<Value>,
        /// ISO date.
        expiry_date: Option<String>,
    },
    /// Add or update a glass (preset or experimental). Overwriting an existing id needs approval
    /// under the default policy; built-in patent examples are read-only. The composition is stored
    /// as sent (set integer_only=true to round). Property fields are REPORTED/MEASURED values only:
    /// omit what was not measured (predictions are stored separately, never as data).
    UpsertGlass {
        id: String,
        spec: String,
        /// REQUIRED unit of `spec`.
        basis: BasisArg,
        name: Option<String>,
        /// Round to integer percentages before storing (default false).
        integer_only: Option<bool>,
        density: Option<f64>,
        young_modulus: Option<f64>,
        /// Strain point (°C).
        strain_point: Option<f64>,
        /// Deprecated alias of `strain_point` (it never meant Tg).
        tg: Option<f64>,
        cte: Option<f64>,
        liquidus: Option<f64>,
        notes: Option<String>,
    },
    /// Delete a stored glass. Destructive.
    DeleteGlass { id: String },
    /// Delete a custom patent. Destructive.
    DeletePatent { patent_id: String },
    /// Train a new 29-feature model from the database and (by default) activate it. Runs as a
    /// background job unless `background=false`.
    TrainModel {
        /// Id of the NEW model (default custom_glass_v1 / sciglass_model_v1).
        model_id: Option<String>,
        name: Option<String>,
        description: Option<String>,
        /// "patents_and_lab" (default) or "sciglass".
        training_source: Option<String>,
        /// Activate after training (default true).
        activate: Option<bool>,
        /// Glass data sources to train on (see `list_sources`). Default: the active glass sources.
        source_ids: Option<Vec<String>>,
    },
    /// Switch the active prediction model ("builtin" or a trained model id/name).
    SelectModel { model_id: String },
    /// Undo the last `steps` (default 1) stored-data changes made through the engine.
    Undo { steps: Option<u64> },
    /// Redo changes that were undone.
    Redo { steps: Option<u64> },
    /// Recent engine events (who did what, at which revision).
    History { top_k: Option<u64> },
    /// Status/result of a background job.
    GetJob { job_id: String },
    /// List background jobs.
    ListJobs {},
    /// Cancel a background job (the result is discarded; a running computation is not interrupted).
    CancelJob { job_id: String },
    /// Pending human-approval requests.
    ListProposals {},
    /// List the glass (composition) and patent data sources: which are loaded, which are active,
    /// and whether each is `verified` (shipped and checked) or `format_checked` (loaded by a person:
    /// readable and range-checked, content not confirmed). Only verified sources are active by default.
    ListSources {
        /// `glass` or `patent` (default: both).
        kind: Option<String>,
    },
    /// Load a database file as a new, inactive data source. Glass databases: .csv/.tsv/.parquet in the
    /// `gew_glass_v1` format (see `source_template`) or the full SciGlass table (`sciglass_wide`);
    /// patent databases: .json (`gew_patent_v1`). The file must be inside the inbox folder (or
    /// GEW_ALLOWED_DIRS). Only the format is checked; nothing is marked verified.
    LoadSource {
        /// New source id: 2-40 characters of a-z, 0-9, '-' or '_' (no company names).
        source_id: String,
        file_path: String,
        /// `glass` or `patent` (detected from the file type when omitted).
        kind: Option<String>,
        name: Option<String>,
        /// `gew_glass_v1` or `sciglass_wide` (detected from the columns when omitted).
        format: Option<String>,
        /// Unit of rows that carry no `basis` value. Rows of unknown basis are never used for training.
        basis: Option<BasisArg>,
    },
    /// Turn a data source on or off. Glass sources: which data `train_model` uses by default.
    /// Patent sources: which claim sets the FTO scan covers (`builtin-patents` is the shipped set).
    SetSourceActive {
        source_id: String,
        active: bool,
    },
    /// Remove a loaded data source and its stored copy (the original file is untouched). Destructive.
    RemoveSource { source_id: String },
    /// Write an empty template file for a user-made database into the inbox folder and explain its format.
    /// `kind`: `glass`, `patent` or `network` (the weights file of `import_network`).
    SourceTemplate {
        /// `glass`, `patent` or `network`.
        kind: String,
    },
    /// Import a neural network trained elsewhere as a new selectable model. The JSON file
    /// (format `gew_network_v1`, see `source_template` kind=network) holds, per predicted property, one
    /// hidden tanh layer over the 29 workbench features. GEW cannot validate it: its predictions always carry the
    /// 'no cross-patent validation' warning; properties the file lacks keep the built-in prediction.
    /// Not activated: use `select_model` afterwards. The file must be inside the inbox folder.
    ImportNetwork {
        file_path: String,
        /// New model id (default imported_network_v1; an existing id is replaced).
        model_id: Option<String>,
        name: Option<String>,
        description: Option<String>,
    },
}

impl Command {
    pub fn action_name(&self) -> &'static str {
        match self {
            Command::Status {} => "status",
            Command::Schema {} => "schema",
            Command::Presets {} => "presets",
            Command::ListPatents {} => "list_patents",
            Command::ListModels {} => "list_models",
            Command::Sql { .. } => "sql",
            Command::Analyze { .. } => "analyze",
            Command::InverseDesign { .. } => "inverse_design",
            Command::AutoTune { .. } => "auto_tune",
            Command::Sweep { .. } => "sweep",
            Command::IngestPatent { .. } => "ingest_patent",
            Command::UpsertGlass { .. } => "upsert_glass",
            Command::DeleteGlass { .. } => "delete_glass",
            Command::DeletePatent { .. } => "delete_patent",
            Command::TrainModel { .. } => "train_model",
            Command::SelectModel { .. } => "select_model",
            Command::Undo { .. } => "undo",
            Command::Redo { .. } => "redo",
            Command::History { .. } => "history",
            Command::GetJob { .. } => "get_job",
            Command::ListJobs {} => "list_jobs",
            Command::CancelJob { .. } => "cancel_job",
            Command::ListProposals {} => "list_proposals",
            Command::ListSources { .. } => "list_sources",
            Command::LoadSource { .. } => "load_source",
            Command::SetSourceActive { .. } => "set_source_active",
            Command::RemoveSource { .. } => "remove_source",
            Command::SourceTemplate { .. } => "source_template",
            Command::ImportNetwork { .. } => "import_network",
        }
    }

    /// Capability tier of this concrete invocation.
    pub fn tier(&self) -> Tier {
        match self {
            Command::Status {}
            | Command::Schema {}
            | Command::Presets {}
            | Command::ListPatents {}
            | Command::ListModels {}
            | Command::Sql { .. }
            | Command::Sweep { .. }
            | Command::History { .. }
            | Command::GetJob { .. }
            | Command::ListJobs {}
            | Command::ListProposals {}
            | Command::ListSources { .. } => Tier::Read,
            Command::Analyze {
                save_to_db,
                sync_gui,
                ..
            }
            | Command::AutoTune {
                save_to_db,
                sync_gui,
                ..
            } => {
                if save_to_db.unwrap_or(false) {
                    Tier::Write
                } else if sync_gui.unwrap_or(true) {
                    Tier::Propose
                } else {
                    Tier::Read
                }
            }
            Command::InverseDesign { sync_gui, .. } => {
                if sync_gui.unwrap_or(true) {
                    Tier::Propose
                } else {
                    Tier::Read
                }
            }
            Command::IngestPatent { .. }
            | Command::UpsertGlass { .. }
            | Command::TrainModel { .. }
            | Command::SelectModel { .. }
            | Command::Undo { .. }
            | Command::Redo { .. }
            | Command::CancelJob { .. }
            | Command::LoadSource { .. }
            | Command::SetSourceActive { .. }
            | Command::SourceTemplate { .. }
            | Command::ImportNetwork { .. } => Tier::Write,
            Command::DeleteGlass { .. } | Command::DeletePatent { .. } | Command::RemoveSource { .. } => {
                Tier::Destructive
            }
        }
    }

    /// Commands that change stored data (need the single-writer lock, pre-image capture, undo).
    pub fn mutates_store(&self) -> bool {
        matches!(
            self,
            Command::IngestPatent { .. }
                | Command::UpsertGlass { .. }
                | Command::DeleteGlass { .. }
                | Command::DeletePatent { .. }
                | Command::TrainModel { .. }
                | Command::SelectModel { .. }
                | Command::ImportNetwork { .. }
        ) || matches!(self, Command::Analyze { save_to_db: Some(true), .. })
            || matches!(self, Command::AutoTune { save_to_db: Some(true), .. })
    }

    /// Commands that may run as background jobs.
    pub fn job_capable(&self) -> bool {
        matches!(self, Command::TrainModel { .. } | Command::InverseDesign { .. })
    }

    /// Default for `background` when the caller does not say.
    pub fn default_background(&self) -> bool {
        matches!(self, Command::TrainModel { .. })
    }

    /// Adapt to the legacy executor request. Defaults are made explicit here (notably
    /// `save_to_db=false`: the legacy default silently wrote to the database on every analyze).
    pub fn into_request(&self, env: &Envelope) -> Result<AiCommandRequest, NormError> {
        let mut r = AiCommandRequest {
            action: self.action_name().to_string(),
            agent: env.agent.clone(),
            model_id: env.model_id.clone(),
            ..Default::default()
        };
        fn apply_batch(r: &mut AiCommandRequest, b: &BatchOpts) {
            r.batch_kg = b.batch_kg;
            r.b2o3_retention = b.b2o3_retention;
            r.use_hydrated_alumina = b.use_hydrated_alumina;
            r.b_source = b.b_source.clone();
            r.al_source = b.al_source.clone();
            r.mg_source = b.mg_source.clone();
            r.ca_source = b.ca_source.clone();
            r.sr_source = b.sr_source.clone();
            r.ba_source = b.ba_source.clone();
            r.na_source = b.na_source.clone();
            r.k_source = b.k_source.clone();
            r.li_source = b.li_source.clone();
            r.p_source = b.p_source.clone();
            r.fining_source = b.fining_source.clone();
            r.raw_materials = b.raw_materials.clone();
        }
        match self {
            Command::Status {}
            | Command::Schema {}
            | Command::Presets {}
            | Command::ListPatents {}
            | Command::ListModels {} => {}
            Command::Sql { sql, top_k } => {
                r.sql = Some(sql.clone());
                r.top_k = top_k.map(|v| v as usize);
            }
            Command::Analyze {
                spec,
                basis,
                id,
                name,
                integer_only,
                save_to_db,
                sync_gui,
                batch,
            } => {
                r.spec = Some(spec.clone());
                r.basis = Some(basis.as_str().into());
                r.id = id.clone();
                r.name = name.clone();
                r.integer_only = *integer_only;
                r.save_to_db = Some(save_to_db.unwrap_or(false));
                r.sync_gui = Some(sync_gui.unwrap_or(true));
                apply_batch(&mut r, batch);
            }
            Command::InverseDesign {
                min_modulus,
                min_strain_point,
                max_cte,
                max_liquidus,
                require_fto_clear,
                top_k,
                id,
                name,
                sync_gui,
                batch,
            } => {
                r.min_modulus = *min_modulus;
                r.min_strain_point = *min_strain_point;
                r.max_cte = *max_cte;
                r.max_liquidus = *max_liquidus;
                r.require_fto_clear = *require_fto_clear;
                r.top_k = top_k.map(|v| v as usize);
                r.id = id.clone();
                r.name = name.clone();
                r.sync_gui = Some(sync_gui.unwrap_or(true));
                apply_batch(&mut r, batch);
            }
            Command::AutoTune {
                spec,
                basis,
                id,
                name,
                delta_modulus,
                target_modulus,
                max_cte,
                max_liquidus,
                min_strain_point,
                avoid_brands,
                integer_only,
                save_to_db,
                sync_gui,
                batch,
            } => {
                if spec.is_some() && basis.is_none() {
                    return Err(basis_required("auto_tune"));
                }
                r.spec = spec.clone();
                r.basis = basis.map(|b| b.as_str().into());
                r.id = id.clone();
                r.name = name.clone();
                r.delta_modulus = *delta_modulus;
                r.target_modulus = *target_modulus;
                r.max_cte = *max_cte;
                r.max_liquidus = *max_liquidus;
                r.min_strain_point = *min_strain_point;
                r.avoid_brands = avoid_brands.clone();
                r.integer_only = *integer_only;
                r.save_to_db = Some(save_to_db.unwrap_or(false));
                r.sync_gui = Some(sync_gui.unwrap_or(true));
                apply_batch(&mut r, batch);
            }
            Command::Sweep {
                spec,
                basis,
                oxide,
                span,
            } => {
                if spec.is_some() && basis.is_none() {
                    return Err(basis_required("sweep"));
                }
                r.spec = spec.clone();
                r.basis = basis.map(|b| b.as_str().into());
                r.oxide = oxide.clone();
                r.span = *span;
            }
            Command::IngestPatent {
                raw_text,
                file_path,
                patent_id,
                brand_code,
                name,
                oxide_bounds,
                relational_constraints,
                property_bounds,
                expiry_date,
            } => {
                if raw_text.as_deref().unwrap_or("").trim().is_empty()
                    && file_path.as_deref().unwrap_or("").trim().is_empty()
                {
                    return Err(NormError::new(
                        "missing_field",
                        "ingest_patent needs 'raw_text' or 'file_path'",
                    ));
                }
                r.raw_text = raw_text.clone();
                r.file_path = file_path.clone();
                r.patent_id = patent_id.clone();
                r.brand_code = brand_code.clone();
                r.name = name.clone();
                r.oxide_bounds = oxide_bounds.clone();
                if let Some(v) = relational_constraints {
                    r.relational_constraints = Some(serde_json::from_value(v.clone()).map_err(|e| {
                        NormError::new(
                            "invalid_field",
                            format!("relational_constraints has the wrong shape: {e}"),
                        )
                    })?);
                }
                if let Some(v) = property_bounds {
                    r.property_bounds = Some(serde_json::from_value(v.clone()).map_err(|e| {
                        NormError::new(
                            "invalid_field",
                            format!("property_bounds has the wrong shape: {e}"),
                        )
                    })?);
                }
                r.expiry_date = expiry_date.clone();
            }
            Command::UpsertGlass {
                id,
                spec,
                basis,
                name,
                integer_only,
                density,
                young_modulus,
                strain_point,
                tg,
                cte,
                liquidus,
                notes,
            } => {
                r.id = Some(id.clone());
                r.spec = Some(spec.clone());
                r.basis = Some(basis.as_str().into());
                r.name = name.clone();
                r.integer_only = *integer_only;
                r.density = *density;
                r.young_modulus = *young_modulus;
                r.tg = strain_point.or(*tg);
                r.cte = *cte;
                r.liquidus = *liquidus;
                r.notes = notes.clone();
            }
            Command::DeleteGlass { id } => r.id = Some(id.clone()),
            Command::DeletePatent { patent_id } => r.patent_id = Some(patent_id.clone()),
            Command::TrainModel {
                model_id,
                name,
                description,
                training_source,
                activate,
                source_ids,
            } => {
                r.model_id = model_id.clone();
                r.name = name.clone();
                r.description = description.clone();
                r.training_source = training_source.clone();
                r.activate = *activate;
                r.source_ids = source_ids.clone();
            }
            Command::ListSources { kind } => r.kind = kind.clone(),
            Command::LoadSource {
                source_id,
                file_path,
                kind,
                name,
                format,
                basis,
            } => {
                r.source_id = Some(source_id.clone());
                r.file_path = Some(file_path.clone());
                r.kind = kind.clone();
                r.name = name.clone();
                r.format = format.clone();
                r.basis = basis.map(|b| b.as_str().into());
            }
            Command::SetSourceActive { source_id, active } => {
                r.source_id = Some(source_id.clone());
                r.active = Some(*active);
            }
            Command::RemoveSource { source_id } => r.source_id = Some(source_id.clone()),
            Command::SourceTemplate { kind } => r.kind = Some(kind.clone()),
            Command::ImportNetwork {
                file_path,
                model_id,
                name,
                description,
            } => {
                r.file_path = Some(file_path.clone());
                r.model_id = model_id.clone();
                r.name = name.clone();
                r.description = description.clone();
            }
            Command::SelectModel { model_id } => r.model_id = Some(model_id.clone()),
            // Engine-native verbs never reach the legacy executor.
            Command::Undo { .. }
            | Command::Redo { .. }
            | Command::History { .. }
            | Command::GetJob { .. }
            | Command::ListJobs {}
            | Command::CancelJob { .. }
            | Command::ListProposals {} => {}
        }
        Ok(r)
    }
}

fn basis_required(action: &str) -> NormError {
    NormError::new(
        "basis_required",
        format!(
            "'{action}': when 'spec' is given the unit must be explicit — add \"basis\":\"mol%\" or \"wt%\" \
             (or use 'spec_mol' / 'spec_wt'). The unit is never guessed."
        ),
    )
}

/// Cross-cutting request controls.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Envelope {
    pub agent: Option<String>,
    /// Predict with this model instead of the active one (train/select use their own `model_id`).
    pub model_id: Option<String>,
    /// Do not execute; return the plan (tier, approval need, pre-image of what would change).
    pub dry_run: bool,
    /// Optimistic concurrency: fail with `rev_conflict` if the engine revision differs.
    pub expected_rev: Option<u64>,
    /// Retrying with the same key returns the first result instead of repeating a write.
    pub idempotency_key: Option<String>,
    /// Run as a background job and return a `job_id` immediately.
    pub background: Option<bool>,
}

#[derive(Debug, Clone)]
pub struct Parsed {
    pub command: Command,
    pub envelope: Envelope,
    pub notes: Vec<String>,
}

// ---------------------------------------------------------------------------
// Catalog: JSON Schema per verb, derived from the types above.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub fields: BTreeSet<String>,
    pub required: Vec<String>,
    /// Self-contained JSON Schema (object) for the arguments, without the `action` tag.
    pub input_schema: Value,
}

fn build_catalog() -> BTreeMap<String, ToolSpec> {
    let root = serde_json::to_value(schema_for!(Command)).unwrap_or(Value::Null);
    let definitions = root.get("definitions").cloned().unwrap_or_else(|| json!({}));
    let variants = root
        .get("oneOf")
        .or_else(|| root.get("anyOf"))
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut out = BTreeMap::new();
    for v in variants {
        let props = v
            .get("properties")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        let name = props
            .get("action")
            .and_then(|a| {
                a.get("enum")
                    .and_then(|e| e.get(0))
                    .or_else(|| a.get("const"))
            })
            .and_then(Value::as_str)
            .map(str::to_string);
        let Some(name) = name else { continue };
        let mut args_props = Map::new();
        for (k, pv) in &props {
            if k != "action" {
                args_props.insert(k.clone(), pv.clone());
            }
        }
        let fields: BTreeSet<String> = args_props.keys().cloned().collect();
        let required: Vec<String> = v
            .get("required")
            .and_then(Value::as_array)
            .map(|r| {
                r.iter()
                    .filter_map(Value::as_str)
                    .filter(|s| *s != "action")
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        let description = v
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let mut schema = json!({
            "type": "object",
            "properties": Value::Object(args_props),
            "additionalProperties": false,
        });
        if !required.is_empty() {
            schema["required"] = json!(required);
        }
        if definitions.as_object().is_some_and(|d| !d.is_empty()) {
            schema["definitions"] = definitions.clone();
        }
        out.insert(
            name.clone(),
            ToolSpec {
                name,
                description,
                fields,
                required,
                input_schema: schema,
            },
        );
    }
    out
}

/// Baseline tier of a verb (the actual tier of an invocation can be lower, e.g. `analyze`
/// with `sync_gui=false`). Used for MCP tool annotations and documentation.
pub fn baseline_tier(action: &str) -> Tier {
    match action {
        "status" | "schema" | "presets" | "list_patents" | "list_models" | "sql" | "sweep" | "history"
        | "get_job" | "list_jobs" | "list_proposals" | "list_sources" => Tier::Read,
        "analyze" | "inverse_design" | "auto_tune" => Tier::Propose,
        "delete_glass" | "delete_patent" | "remove_source" => Tier::Destructive,
        _ => Tier::Write,
    }
}

pub fn catalog() -> &'static BTreeMap<String, ToolSpec> {
    static CAT: OnceLock<BTreeMap<String, ToolSpec>> = OnceLock::new();
    CAT.get_or_init(build_catalog)
}

fn envelope_fields_for(action: &str) -> Vec<&'static str> {
    ENVELOPE_FIELDS
        .iter()
        .copied()
        // train/select use `model_id` as a verb field of their own.
        .filter(|f| !(*f == "model_id" && matches!(action, "train_model" | "select_model" | "import_network")))
        .collect()
}

/// Parse and validate a raw request into a typed command.
pub fn parse_command(raw: Value, default_action: Option<&str>) -> Result<Parsed, NormError> {
    let Normalized {
        action,
        mut args,
        notes,
    } = normalize(raw, default_action)?;

    let cat = catalog();
    let Some(spec) = cat.get(&action) else {
        let names: Vec<&str> = cat.keys().map(String::as_str).collect();
        let mut e = NormError::new(
            "unknown_action",
            format!("Unknown action '{action}'. Valid actions: {}", names.join(", ")),
        );
        let mut detail = json!({"valid_actions": names});
        if let Some(c) = closest(&action, names.iter().copied()) {
            detail["did_you_mean"] = json!(c);
        }
        e = e.with_detail(detail);
        return Err(e);
    };

    // Split off the envelope.
    let mut env_map = Map::new();
    for f in envelope_fields_for(&action) {
        if let Some(v) = args.remove(f) {
            env_map.insert(f.to_string(), v);
        }
    }
    let envelope: Envelope = serde_json::from_value(Value::Object(env_map)).map_err(|e| {
        NormError::new("invalid_field", format!("invalid control field: {e}"))
    })?;

    // Unknown fields -> actionable error.
    let unknown: Vec<String> = args
        .keys()
        .filter(|k| !spec.fields.contains(*k))
        .cloned()
        .collect();
    if !unknown.is_empty() {
        let mut suggestions = Map::new();
        for u in &unknown {
            if let Some(c) = closest(u, spec.fields.iter().map(String::as_str)) {
                suggestions.insert(u.clone(), json!(c));
            }
        }
        return Err(NormError::new(
            "unknown_field",
            format!(
                "Unknown field(s) {:?} for action '{action}'. Valid fields: {}",
                unknown,
                spec.fields.iter().cloned().collect::<Vec<_>>().join(", ")
            ),
        )
        .with_detail(json!({
            "unknown_fields": unknown,
            "did_you_mean": suggestions,
            "valid_fields": spec.fields,
            "required_fields": spec.required,
        })));
    }

    // Missing required fields -> actionable error (basis gets its own code).
    let missing: Vec<&String> = spec.required.iter().filter(|r| !args.contains_key(*r)).collect();
    if !missing.is_empty() {
        if missing.iter().any(|m| *m == "basis") && args.contains_key("spec") {
            return Err(basis_required(&action));
        }
        return Err(NormError::new(
            "missing_field",
            format!(
                "Action '{action}' is missing required field(s): {}",
                missing.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", ")
            ),
        )
        .with_detail(json!({
            "required_fields": spec.required,
            "valid_fields": spec.fields,
        })));
    }

    args.insert("action".into(), Value::String(action.clone()));
    let command: Command = serde_json::from_value(Value::Object(args)).map_err(|e| {
        NormError::new("invalid_field", format!("Action '{action}': {e}")).with_detail(json!({
            "valid_fields": spec.fields,
            "required_fields": spec.required,
        }))
    })?;
    Ok(Parsed {
        command,
        envelope,
        notes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(v: Value) -> Result<Parsed, NormError> {
        parse_command(v, None)
    }

    #[test]
    fn catalog_covers_every_verb_with_descriptions() {
        let cat = catalog();
        for must in [
            "status", "analyze", "inverse_design", "auto_tune", "sweep", "ingest_patent", "upsert_glass",
            "delete_glass", "delete_patent", "train_model", "select_model", "list_models", "list_patents",
            "presets", "sql", "undo", "redo", "history", "get_job", "list_jobs", "cancel_job", "list_proposals",
        ] {
            let s = cat.get(must).unwrap_or_else(|| panic!("verb {must} missing from catalog"));
            assert!(!s.description.is_empty(), "{must} has no description");
        }
        let analyze = &cat["analyze"];
        assert!(analyze.required.contains(&"spec".to_string()));
        assert!(analyze.required.contains(&"basis".to_string()));
        // flattened batch options are visible in the schema
        assert!(analyze.fields.contains("batch_kg"));
        assert!(analyze.fields.contains("raw_materials"));
        assert_eq!(analyze.input_schema["additionalProperties"], json!(false));
        // 'basis' schema is the closed set
        let rendered = analyze.input_schema.to_string();
        assert!(rendered.contains("mol%") && rendered.contains("wt%"), "{rendered}");
    }

    #[test]
    fn typed_parse_with_aliases_and_envelope() {
        let p = parse(json!({
            "tool": "predict", "formula": "SiO2:67, Al2O3:16", "unit": "mol",
            "mass_kg": 2, "agent": "claude", "dry_run": true, "rev": 7
        }))
        .unwrap();
        assert!(matches!(p.command, Command::Analyze { .. }));
        assert_eq!(p.envelope.agent.as_deref(), Some("claude"));
        assert!(p.envelope.dry_run);
        assert_eq!(p.envelope.expected_rev, Some(7));
        let req = p.command.into_request(&p.envelope).unwrap();
        assert_eq!(req.action, "analyze");
        assert_eq!(req.basis.as_deref(), Some("mol%"));
        assert_eq!(req.batch_kg, Some(2.0));
        // the legacy default (save_to_db = true) is gone
        assert_eq!(req.save_to_db, Some(false));
        assert_eq!(req.sync_gui, Some(true));
    }

    #[test]
    fn unit_is_never_guessed() {
        let e = parse(json!({"action":"analyze","spec":"SiO2:70, Al2O3:10"})).unwrap_err();
        assert_eq!(e.code, "basis_required");
        let e = parse(json!({"action":"upsert_glass","id":"X","spec":"SiO2:70"})).unwrap_err();
        assert_eq!(e.code, "basis_required");
        let e = parse(json!({"action":"auto_tune","spec":"SiO2:70"}))
            .unwrap()
            .command
            .into_request(&Envelope::default())
            .unwrap_err();
        assert_eq!(e.code, "basis_required");
        // but spec_wt carries its unit
        let p = parse(json!({"action":"analyze","spec_wt":"SiO2:60, Al2O3:40"})).unwrap();
        let req = p.command.into_request(&p.envelope).unwrap();
        assert_eq!(req.basis.as_deref(), Some("wt%"));
        // and active-formula tuning needs no unit
        assert!(parse(json!({"action":"auto_tune","delta_modulus":2.0})).is_ok());
    }

    #[test]
    fn unknown_fields_are_errors_with_suggestions() {
        let e = parse(json!({"action":"inverse_design","min_modulos":80})).unwrap_err();
        assert_eq!(e.code, "unknown_field");
        let j = e.to_json();
        assert_eq!(j["did_you_mean"]["min_modulos"], json!("min_modulus"));
        assert!(j["valid_fields"].as_array().unwrap().iter().any(|v| v == "max_cte"));
        // a field that belongs to another verb is rejected, not ignored
        let e = parse(json!({"action":"sql","sql":"SELECT 1","spec":"SiO2:70"})).unwrap_err();
        assert_eq!(e.code, "unknown_field");
    }

    #[test]
    fn missing_required_and_unknown_action() {
        let e = parse(json!({"action":"delete_glass"})).unwrap_err();
        assert_eq!(e.code, "missing_field");
        assert!(e.message.contains("id"));
        let e = parse(json!({"action":"analyse"})).unwrap_err();
        assert_eq!(e.code, "unknown_action");
        assert_eq!(e.to_json()["did_you_mean"], json!("analyze"));
        let e = parse(json!({"action":"ingest_patent"}))
            .unwrap()
            .command
            .into_request(&Envelope::default())
            .unwrap_err();
        assert_eq!(e.code, "missing_field");
    }

    #[test]
    fn source_verbs_parse_map_and_have_the_right_tiers() {
        let p = parse(json!({"action":"load_source","source_id":"my-db","file_path":"a.csv","basis":"mol%","kind":"glass"})).unwrap();
        assert_eq!(p.command.tier(), Tier::Write);
        assert!(!p.command.mutates_store(), "source changes are audited but not undo entries");
        let req = p.command.into_request(&p.envelope).unwrap();
        assert_eq!(
            (req.action.as_str(), req.source_id.as_deref(), req.file_path.as_deref(), req.basis.as_deref(), req.kind.as_deref()),
            ("load_source", Some("my-db"), Some("a.csv"), Some("mol%"), Some("glass"))
        );
        // unit is not guessed here either: a bad one is an error
        assert!(parse(json!({"action":"load_source","source_id":"x1","file_path":"a.csv","basis":"fraction"})).is_err());

        assert_eq!(parse(json!({"action":"list_sources"})).unwrap().command.tier(), Tier::Read);
        assert_eq!(parse(json!({"action":"remove_source","source_id":"x1"})).unwrap().command.tier(), Tier::Destructive);
        assert_eq!(baseline_tier("remove_source"), Tier::Destructive);
        assert_eq!(baseline_tier("list_sources"), Tier::Read);

        // aliases, boolean and list coercion from strings (what the CLI sends)
        let p = parse(json!({"action":"enable_source","source_id":"x1","active":"true"})).unwrap();
        let req = p.command.into_request(&p.envelope).unwrap();
        assert_eq!((req.action.as_str(), req.active), ("set_source_active", Some(true)));
        let p = parse(json!({"action":"train_model","source_ids":"a, b"})).unwrap();
        let req = p.command.into_request(&p.envelope).unwrap();
        assert_eq!(req.source_ids, Some(vec!["a".to_string(), "b".to_string()]));

        // importing a network: a stored-data change (undoable), `model_id` belongs to the verb
        let p = parse(json!({"action":"import_network","file_path":"n.json","model_id":"my-net","name":"N"})).unwrap();
        assert_eq!(p.command.tier(), Tier::Write);
        assert!(p.command.mutates_store(), "the imported model is part of the undoable store");
        assert!(p.envelope.model_id.is_none(), "model_id is the new model's id, not the predict-with control field");
        let req = p.command.into_request(&p.envelope).unwrap();
        assert_eq!(
            (req.action.as_str(), req.model_id.as_deref(), req.file_path.as_deref(), req.name.as_deref()),
            ("import_network", Some("my-net"), Some("n.json"), Some("N"))
        );
        assert_eq!(
            parse(json!({"action":"load_network","file_path":"n.json"})).unwrap().command.action_name(),
            "import_network"
        );
        assert_eq!(parse(json!({"action":"import_network"})).unwrap_err().code, "missing_field");

        // required fields and strict fields
        assert_eq!(parse(json!({"action":"set_source_active","source_id":"x1"})).unwrap_err().code, "missing_field");
        assert_eq!(parse(json!({"action":"load_source","source_id":"x1","file_path":"a.csv","spec":"SiO2:70"})).unwrap_err().code, "unknown_field");
        for must in ["list_sources", "load_source", "set_source_active", "remove_source", "source_template", "import_network"] {
            assert!(!catalog()[must].description.is_empty(), "{must}");
        }
    }

    #[test]
    fn tiers_reflect_blast_radius() {
        let t = |v: Value| parse(v).unwrap().command.tier();
        assert_eq!(t(json!({"action":"sql","sql":"select 1"})), Tier::Read);
        assert_eq!(t(json!({"action":"analyze","spec":"a","basis":"mol%","sync_gui":false})), Tier::Read);
        assert_eq!(t(json!({"action":"analyze","spec":"a","basis":"mol%"})), Tier::Propose);
        assert_eq!(t(json!({"action":"analyze","spec":"a","basis":"mol%","save_to_db":true})), Tier::Write);
        assert_eq!(t(json!({"action":"upsert_glass","id":"x","spec":"a","basis":"wt%"})), Tier::Write);
        assert_eq!(t(json!({"action":"delete_glass","id":"x"})), Tier::Destructive);
        assert_eq!(t(json!({"action":"train_model"})), Tier::Write);
        assert!(Tier::Read < Tier::Propose && Tier::Write < Tier::Destructive);
    }

    #[test]
    fn model_id_is_envelope_except_for_train_and_select() {
        let p = parse(json!({"action":"analyze","spec":"a","basis":"mol%","model":"custom_glass_v1"})).unwrap();
        assert_eq!(p.envelope.model_id.as_deref(), Some("custom_glass_v1"));
        let p = parse(json!({"action":"select_model","model":"builtin"})).unwrap();
        assert!(matches!(&p.command, Command::SelectModel { model_id } if model_id == "builtin"));
        assert!(p.envelope.model_id.is_none());
        let p = parse(json!({"action":"train_model","model_id":"v2"})).unwrap();
        assert!(matches!(&p.command, Command::TrainModel { model_id: Some(m), .. } if m == "v2"));
    }

    #[test]
    fn constraint_json_shape_errors_are_reported() {
        let p = parse(json!({"action":"ingest_patent","raw_text":"x","relational_constraints":"nope"})).unwrap();
        let e = p.command.into_request(&p.envelope).unwrap_err();
        assert_eq!(e.code, "invalid_field");
    }

    #[test]
    fn job_and_mutation_flags() {
        let p = parse(json!({"action":"train_model"})).unwrap();
        assert!(p.command.job_capable() && p.command.default_background() && p.command.mutates_store());
        let p = parse(json!({"action":"inverse_design"})).unwrap();
        assert!(p.command.job_capable() && !p.command.default_background() && !p.command.mutates_store());
        let p = parse(json!({"action":"analyze","spec":"a","basis":"mol%"})).unwrap();
        assert!(!p.command.mutates_store());
    }
}
