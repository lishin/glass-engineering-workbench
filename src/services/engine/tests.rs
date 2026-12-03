use super::*;
use crate::services::store::test_support::comp;
use serde_json::json;
use std::sync::atomic::{AtomicBool, Ordering};

struct Fake {
    path: PathBuf,
    store: Mutex<StoreImage>,
    persisted: Mutex<Option<AiBridgeSnapshot>>,
    train_delay: Duration,
    train_started: AtomicBool,
}

fn fake_snapshot(id: &str, spec: &str) -> AiBridgeSnapshot {
    serde_json::from_value(json!({
        "updated_at": format!("t-{id}-{spec}"), "source_agent": "fake", "action_summary": "x",
        "active_model_id": "builtin", "id": id, "name": id, "basis": "mol%",
        "spec_wt": "", "spec_mol": spec, "wt_components": [], "mol_components": [],
        "prediction": {
            "density": 2.5, "young_modulus": 80.0, "tg": 700.0, "cte": 35.0, "liquidus": 1200.0,
            "uncertainty": 1.5, "strain_point_c": 700.0, "anneal_point_c": 750.0,
            "softening_point_c": 950.0, "specific_modulus": 30.0,
            "liquidus_viscosity_log10_p": 5.0, "liquidus_viscosity_kp": 100.0,
            "melting_temp_t200p_c": 1600.0,
            "features": {"ro_total_mol": 10.0, "r2o_total_mol": 5.0, "network_former_sum_mol": 20.0,
                "ro_over_al2o3_mol": 1.0, "mgo_over_ro_mol": 0.5, "cao_over_ro_mol": 0.5,
                "sro_plus_bao_mol": 1.0, "al2o3_over_b2o3_mol": 3.0, "excess_modifier_mol": 0.0},
            "breakdowns": []
        },
        "evaluated_patents_total": 0, "fto_high_risk": 0, "fto_watch": 0, "fto_borderline": 0,
        "fto_clear": 0, "fto_expired": 0,
        "batch_config": serde_json::to_value(crate::services::batch::BatchConfig::default()).unwrap(),
        "batch_lines": [], "total_batch_raw_g": 0.0, "sensitivity_jacobian": []
    }))
    .unwrap()
}

impl Backend for Fake {
    fn db_path(&self) -> PathBuf {
        self.path.clone()
    }
    fn execute(&self, req: &AiCommandRequest, cell: &Arc<Mutex<Option<AiBridgeSnapshot>>>) -> Result<Value> {
        match req.action.as_str() {
            "upsert_glass" => {
                let id = req.id.clone().unwrap();
                self.store
                    .lock()
                    .unwrap()
                    .compositions
                    .insert(id.clone(), comp(&id, req.young_modulus.unwrap_or(0.0)));
                Ok(json!({"status": "ok", "saved": id}))
            }
            "delete_glass" => {
                let id = req.id.clone().unwrap();
                self.store.lock().unwrap().compositions.remove(&id);
                Ok(json!({"status": "ok", "deleted_id": id}))
            }
            "analyze" => {
                let snap = fake_snapshot(req.id.as_deref().unwrap_or("AI-GLASS-01"), req.spec.as_deref().unwrap());
                let sj = serde_json::to_value(&snap).unwrap();
                if req.sync_gui == Some(true) {
                    *cell.lock().unwrap() = Some(snap);
                }
                Ok(json!({"status": "ok", "snapshot": sj, "save_to_db_seen": req.save_to_db}))
            }
            "train_model" => {
                self.train_started.store(true, Ordering::SeqCst);
                std::thread::sleep(self.train_delay);
                self.store.lock().unwrap().active_model = "m2".into();
                Ok(json!({"status": "ok", "trained": "m2"}))
            }
            "ingest_patent" => Ok(json!({"status": "ok", "file_seen": req.file_path})),
            "fail_after_write" => unreachable!(),
            _ => Ok(json!({"status": "ok"})),
        }
    }
    fn store_image(&self) -> Result<StoreImage> {
        Ok(self.store.lock().unwrap().clone())
    }
    fn apply_patch(&self, p: &Patch) -> Result<()> {
        let mut s = self.store.lock().unwrap();
        for id in &p.delete_compositions {
            s.compositions.remove(id);
        }
        for c in &p.put_compositions {
            s.compositions.insert(c.id.clone(), c.clone());
        }
        if let Some(a) = &p.set_active_model {
            s.active_model = a.clone();
        }
        Ok(())
    }
    fn describe_target(&self, cmd: &Command) -> Result<Value> {
        Ok(match cmd {
            Command::UpsertGlass { id, .. } | Command::DeleteGlass { id } => {
                json!({"exists": self.store.lock().unwrap().compositions.contains_key(id)})
            }
            // Pretend FAKE-0001 is a built-in claim set.
            Command::IngestPatent { patent_id, .. } => {
                json!({"exists": patent_id.as_deref() == Some("FAKE-0001")})
            }
            _ => json!({}),
        })
    }
    fn predict_spec(&self, _: &str) -> Option<Prediction> {
        None
    }
    fn load_snapshot(&self) -> Option<AiBridgeSnapshot> {
        None
    }
    fn persist_snapshot(&self, s: &AiBridgeSnapshot) {
        *self.persisted.lock().unwrap() = Some(s.clone());
    }
}

struct Rig {
    engine: Arc<Engine>,
    fake: Arc<Fake>,
    dir: tempfile::TempDir,
}

fn rig(policy: AgentPolicy, train_delay_ms: u64) -> Rig {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(dir.path().join("inbox")).unwrap();
    let fake = Arc::new(Fake {
        path: dir.path().join("w.duckdb"),
        store: Mutex::new(StoreImage {
            active_model: "builtin".into(),
            ..Default::default()
        }),
        persisted: Mutex::new(None),
        train_delay: Duration::from_millis(train_delay_ms),
        train_started: AtomicBool::new(false),
    });
    let engine = Engine::with_backend(
        fake.clone(),
        EngineConfig {
            policy,
            paths: PathPolicy::with_roots(vec![dir.path().join("inbox")]),
            audit_path: Some(dir.path().join("ai_audit.jsonl")),
        },
    );
    Rig { engine, fake, dir }
}

fn status(v: &Value) -> &str {
    v.get("status").and_then(Value::as_str).unwrap_or("")
}

fn has(r: &Rig, id: &str) -> bool {
    r.fake.store.lock().unwrap().compositions.contains_key(id)
}

fn upsert(id: &str, e: f64) -> Value {
    json!({"action":"upsert_glass","id":id,"spec":"SiO2:70, Al2O3:10","basis":"mol%","young_modulus":e,"agent":"claude"})
}

#[test]
fn new_glass_is_allowed_then_undo_and_redo_roundtrip() {
    let r = rig(AgentPolicy::Standard, 0);
    let out = r.engine.handle(upsert("G1", 70.0), None, false);
    assert_eq!(status(&out), "ok", "{out}");
    assert_eq!(out["undoable"], json!(true));
    assert!(has(&r, "G1"));

    let out = r.engine.handle(json!({"action":"undo"}), None, false);
    assert_eq!(status(&out), "ok", "{out}");
    assert!(!has(&r, "G1"));

    let out = r.engine.handle(json!({"action":"redo"}), None, false);
    assert_eq!(status(&out), "ok", "{out}");
    assert!(has(&r, "G1"));

    // nothing left to redo
    let out = r.engine.handle(json!({"action":"redo"}), None, false);
    assert_eq!(out["code"], json!("nothing_to_do"));
}

#[test]
fn overwrite_needs_human_approval_and_approval_is_undoable() {
    let r = rig(AgentPolicy::Standard, 0);
    r.engine.handle(upsert("G1", 70.0), None, false);

    let out = r.engine.handle(upsert("G1", 99.0), None, false);
    assert_eq!(status(&out), "pending_approval", "{out}");
    let pid = out["proposal_id"].as_u64().unwrap();
    // Not executed yet.
    assert_eq!(r.fake.store.lock().unwrap().compositions["G1"].young_modulus, Some(70.0));
    assert_eq!(r.engine.pending_proposals().len(), 1);

    let res = r.engine.approve(pid);
    assert_eq!(status(&res), "ok", "{res}");
    assert_eq!(r.fake.store.lock().unwrap().compositions["G1"].young_modulus, Some(99.0));
    assert!(r.engine.pending_proposals().is_empty());

    // The agent can see the outcome.
    let lp = r.engine.handle(json!({"action":"list_proposals"}), None, false);
    assert_eq!(lp["recently_resolved"][0]["outcome"], json!("approved"));

    // And the human can undo it.
    r.engine.handle(json!({"action":"undo"}), None, true);
    assert_eq!(r.fake.store.lock().unwrap().compositions["G1"].young_modulus, Some(70.0));
}

#[test]
fn ingesting_an_existing_patent_id_needs_human_approval() {
    let r = rig(AgentPolicy::Standard, 0);
    let new_one = r.engine.handle(
        json!({"action":"ingest_patent","raw_text":"US12345678B2 SiO2: 60-70","patent_id":"US12345678B2","agent":"claude"}),
        None,
        false,
    );
    assert_eq!(status(&new_one), "ok", "{new_one}");
    let existing = r.engine.handle(
        json!({"action":"ingest_patent","raw_text":"SiO2: 60-70","patent_id":"FAKE-0001","agent":"claude"}),
        None,
        false,
    );
    assert_eq!(status(&existing), "pending_approval", "{existing}");
    // A file outside the inbox is refused before anything reads it.
    let outside = r.engine.handle(
        json!({"action":"ingest_patent","file_path":"C:/Windows/win.ini","agent":"claude"}),
        None,
        false,
    );
    assert_eq!(outside["code"], json!("path_not_allowed"), "{outside}");
}

#[test]
fn destructive_commands_wait_for_approval_and_can_be_rejected() {
    let r = rig(AgentPolicy::Standard, 0);
    r.engine.handle(upsert("G1", 70.0), None, false);
    let out = r.engine.handle(json!({"action":"delete_glass","id":"G1","agent":"claude"}), None, false);
    assert_eq!(status(&out), "pending_approval");
    assert!(has(&r, "G1"));
    let pid = out["proposal_id"].as_u64().unwrap();
    let rej = r.engine.reject(pid, "no");
    assert_eq!(rej["result"], json!("rejected"));
    assert!(has(&r, "G1"));
    assert_eq!(r.engine.approve(pid)["code"], json!("unknown_proposal"));
}

#[test]
fn humans_are_never_gated() {
    let r = rig(AgentPolicy::ReadOnly, 0);
    r.engine.handle(upsert("G1", 70.0), None, true);
    assert!(has(&r, "G1"));
    let out = r.engine.handle(json!({"action":"delete_glass","id":"G1"}), None, true);
    assert_eq!(status(&out), "ok");
    assert!(!has(&r, "G1"));
}

#[test]
fn policies_gate_agents_by_tier() {
    let ro = rig(AgentPolicy::ReadOnly, 0);
    let out = ro.engine.handle(upsert("G1", 1.0), None, false);
    assert_eq!(out["code"], json!("forbidden_by_policy"));
    assert_eq!(status(&ro.engine.handle(json!({"action":"list_jobs"}), None, false)), "ok");

    let pr = rig(AgentPolicy::Propose, 0);
    assert_eq!(status(&pr.engine.handle(upsert("G1", 1.0), None, false)), "pending_approval");

    let tr = rig(AgentPolicy::Trusted, 0);
    tr.engine.handle(upsert("G1", 1.0), None, false);
    let out = tr.engine.handle(json!({"action":"delete_glass","id":"G1"}), None, false);
    assert_eq!(status(&out), "ok");
}

#[test]
fn dry_run_changes_nothing() {
    let r = rig(AgentPolicy::Standard, 0);
    r.engine.handle(upsert("G1", 70.0), None, false);
    let mut req = upsert("G1", 5.0);
    req["dry_run"] = json!(true);
    let out = r.engine.handle(req, None, false);
    assert_eq!(status(&out), "dry_run");
    assert_eq!(out["would_need_approval"], json!(true));
    assert_eq!(out["target"]["exists"], json!(true));
    assert_eq!(r.fake.store.lock().unwrap().compositions["G1"].young_modulus, Some(70.0));
    assert!(r.engine.pending_proposals().is_empty());
}

#[test]
fn rev_conflict_and_idempotency() {
    let r = rig(AgentPolicy::Standard, 0);
    let rev0 = r.engine.rev();
    let mut a = upsert("G1", 1.0);
    a["expected_rev"] = json!(rev0);
    a["idempotency_key"] = json!("k1");
    assert_eq!(status(&r.engine.handle(a.clone(), None, false)), "ok");

    // Retrying with the same key replays instead of writing again (and ignores the stale rev).
    let again = r.engine.handle(a, None, false);
    assert_eq!(again["idempotent_replay"], json!(true));
    assert_eq!(r.engine.lock().undo.len(), 1);

    // A different request with the old revision conflicts.
    let mut b = upsert("G2", 1.0);
    b["expected_rev"] = json!(rev0);
    let out = r.engine.handle(b, None, false);
    assert_eq!(out["code"], json!("rev_conflict"));
    assert_eq!(out["current_rev"], json!(r.engine.rev()));
    assert!(!has(&r, "G2"));
}

#[test]
fn analyze_publishes_snapshot_events_and_reliability_without_saving() {
    let r = rig(AgentPolicy::Standard, 0);
    let rx = r.engine.subscribe();
    let out = r.engine.handle(
        json!({"action":"analyze","spec_wt":"SiO2:60, Al2O3:40","agent":"claude"}),
        None,
        false,
    );
    assert_eq!(status(&out), "ok", "{out}");
    // legacy default (save to DB) is gone
    assert_eq!(out["save_to_db_seen"], json!(false));
    assert!(r.fake.store.lock().unwrap().compositions.is_empty());
    // fake prediction is out of domain (network formers 20) → agent is told
    assert_eq!(out["reliability"]["in_domain"], json!(false));
    assert_eq!(out["reliability"]["level"], json!("unreliable"));
    // snapshot is the engine's latest, with a revision, and was persisted
    let snap = r.engine.latest_snapshot().unwrap();
    assert!(snap.rev >= 1);
    assert!(r.fake.persisted.lock().unwrap().is_some());
    let ev = rx.try_recv().unwrap();
    assert_eq!(ev.kind, EventKind::Snapshot);
    assert_eq!(ev.actor, "agent:claude");
    assert_eq!(out["snapshot"]["rev"], json!(snap.rev));
}

#[test]
fn gui_publish_dedupes_echoes_and_advances_rev() {
    let r = rig(AgentPolicy::Standard, 0);
    let s1 = fake_snapshot("A", "SiO2:70");
    let rev = r.engine.publish_snapshot(s1.clone()).unwrap();
    assert_eq!(r.engine.rev(), rev);
    // identical formula (e.g. GUI re-publishing what an agent just pushed) is ignored
    assert!(r.engine.publish_snapshot(s1).is_none());
    assert!(r.engine.publish_snapshot(fake_snapshot("A", "SiO2:71")).is_some());
    assert!(r.engine.note_external_change("saved glass in GUI") > rev);
    let evs = r.engine.events_since(0);
    assert!(evs.iter().any(|e| e.kind == EventKind::External));
}

#[test]
fn file_reads_are_confined_to_the_inbox() {
    let r = rig(AgentPolicy::Standard, 0);
    std::fs::write(r.dir.path().join("inbox").join("p.txt"), "claim").unwrap();
    std::fs::write(r.dir.path().join("secret.txt"), "secret").unwrap();

    let ok = r.engine.handle(json!({"action":"ingest_patent","file_path":"p.txt"}), None, false);
    assert_eq!(status(&ok), "ok", "{ok}");
    let seen = ok["file_seen"].as_str().unwrap();
    assert!(seen.ends_with("p.txt") && Path::new(seen).is_absolute());

    for bad in [
        "../secret.txt".to_string(),
        r.dir.path().join("secret.txt").to_string_lossy().into_owned(),
        "/etc/passwd".to_string(),
    ] {
        let out = r.engine.handle(json!({"action":"ingest_patent","file_path":bad}), None, false);
        assert_eq!(out["code"], json!("path_not_allowed"), "{out}");
    }
}

use std::path::Path;

#[test]
fn background_training_job_succeeds() {
    let r = rig(AgentPolicy::Standard, 50);
    let out = r.engine.handle(json!({"action":"train_model","agent":"claude"}), None, false);
    assert_eq!(status(&out), "accepted", "{out}");
    let id = out["job_id"].as_str().unwrap().to_string();
    let t = Instant::now();
    loop {
        let j = r.engine.handle(json!({"action":"get_job","job_id":id}), None, false);
        if j["job"]["state"] == json!("succeeded") {
            break;
        }
        assert!(t.elapsed() < Duration::from_secs(5), "{j}");
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(r.fake.store.lock().unwrap().active_model, "m2");
    // …and the training is undoable like any other write.
    r.engine.handle(json!({"action":"undo"}), None, false);
    assert_eq!(r.fake.store.lock().unwrap().active_model, "builtin");
}

#[test]
fn cancelling_a_running_job_rolls_its_changes_back() {
    let r = rig(AgentPolicy::Standard, 300);
    let out = r.engine.handle(json!({"action":"train_model"}), None, false);
    let id = out["job_id"].as_str().unwrap().to_string();
    let t = Instant::now();
    while !r.fake.train_started.load(Ordering::SeqCst) {
        assert!(t.elapsed() < Duration::from_secs(5));
        std::thread::sleep(Duration::from_millis(5));
    }
    let c = r.engine.handle(json!({"action":"cancel_job","job_id":id}), None, false);
    assert_eq!(status(&c), "ok");
    loop {
        let j = r.engine.handle(json!({"action":"get_job","job_id":id}), None, false);
        if j["job"]["state"] == json!("cancelled") {
            assert!(j["job"]["message"].as_str().unwrap().contains("rolled back"), "{j}");
            break;
        }
        assert!(t.elapsed() < Duration::from_secs(5), "{j}");
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(r.fake.store.lock().unwrap().active_model, "builtin");
}

#[test]
fn errors_are_structured_and_audited() {
    let r = rig(AgentPolicy::Standard, 0);
    let out = r.engine.handle(json!({"action":"analyze","spec":"SiO2:70"}), None, false);
    assert_eq!(out["code"], json!("basis_required"));
    let out = r.engine.handle(json!({"action":"analyze","spec":"x","basis":"mol%","batch_kgg":1}), None, false);
    assert_eq!(out["code"], json!("unknown_field"));

    r.engine.handle(upsert("G1", 1.0), None, false);
    let long = "x".repeat(2000);
    r.engine.handle(
        json!({"action":"ingest_patent","raw_text":long,"agent":"claude"}),
        None,
        false,
    );
    let log = std::fs::read_to_string(r.dir.path().join("ai_audit.jsonl")).unwrap();
    let lines: Vec<Value> = log.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert!(lines.len() >= 4);
    assert!(lines.iter().any(|l| l["code"] == json!("basis_required")));
    let up = lines.iter().find(|l| l["action"] == json!("upsert_glass")).unwrap();
    assert_eq!(up["actor"], json!("agent:claude"));
    assert_eq!(up["tier"], json!("write"));
    // big payloads are summarised, not stored
    let ing = lines.iter().find(|l| l["action"] == json!("ingest_patent")).unwrap();
    assert!(ing["args"]["raw_text"].as_str().unwrap().contains("2000 chars"));
}

#[test]
fn status_and_schema_describe_the_engine() {
    let r = rig(AgentPolicy::Standard, 0);
    let s = r.engine.handle(json!({"action":"status"}), None, false);
    assert_eq!(s["engine"]["protocol"], json!(PROTOCOL_VERSION));
    assert_eq!(s["engine"]["policy"], json!("standard"));
    let sc = r.engine.handle(json!({"action":"schema"}), None, false);
    assert!(sc["actions"].as_array().unwrap().len() >= 20);
    assert!(sc["envelope_fields"]["dry_run"].is_string());
}

#[test]
fn history_lists_who_did_what() {
    let r = rig(AgentPolicy::Standard, 0);
    r.engine.handle(upsert("G1", 1.0), None, false);
    let h = r.engine.handle(json!({"action":"history"}), None, false);
    assert_eq!(h["events"][0]["actor"], json!("agent:claude"));
    assert_eq!(h["events"][0]["kind"], json!("store"));
}

#[test]
fn aliases_still_work_for_weak_models() {
    let r = rig(AgentPolicy::Trusted, 0);
    let out = r.engine.handle(
        json!({"cmd":"save_glass","code":"G9","formula":"SiO2:70","unit":"weight","E":71.5}),
        None,
        false,
    );
    assert_eq!(status(&out), "ok", "{out}");
    assert_eq!(r.fake.store.lock().unwrap().compositions["G9"].young_modulus, Some(71.5));
    assert!(out["interpreted"].as_array().unwrap().len() >= 3);
}

// ---- Real DuckDB glue (DbBackend): images, patches and describe_target ----

#[test]
fn db_backend_active_model_patch_roundtrip_on_real_duckdb() {
    use crate::db::DatabaseService;
    let dir = tempfile::tempdir().unwrap();
    let db = DatabaseService::new(dir.path().join("w.duckdb")).unwrap();
    let backend = DbBackend { db: db.clone() };
    let a = backend.store_image().unwrap();
    db.set_active_model_id("custom_x").unwrap();
    let b = backend.store_image().unwrap();
    assert_eq!(b.active_model, "custom_x");
    backend.apply_patch(&patch_between(&b, &a)).unwrap();
    assert_eq!(backend.store_image().unwrap().active_model, a.active_model);
    backend.apply_patch(&patch_between(&a, &b)).unwrap();
    assert_eq!(db.get_active_model_id(), "custom_x");
    // nothing targeted: describe_target is harmless
    assert_eq!(backend.describe_target(&Command::Status {}).unwrap(), json!({}));
}

/// Needs the real `data/trained_models.json` (save_composition predicts). Run with
/// `cargo test -- --ignored` in the project checkout.
#[test]
#[ignore = "needs the real data/trained_models.json"]
fn db_backend_images_patches_roundtrip_on_real_duckdb() {
    use crate::db::DatabaseService;
    let dir = tempfile::tempdir().unwrap();
    let db = DatabaseService::new(dir.path().join("w.duckdb")).unwrap();
    let backend = DbBackend { db: db.clone() };

    // save_composition validates amounts, so give the fixtures real oxides summing to 100.
    let valid = |id: &str, e: f64| {
        let mut c = comp(id, e);
        c.components = crate::domain::composition::parse_components("SiO2:70, Al2O3:15, CaO:15").unwrap();
        c
    };
    let before = backend.store_image().unwrap();
    db.save_composition(&valid("T-1", 77.0)).unwrap();
    db.save_composition(&valid("T-2", 66.0)).unwrap();
    let mid = backend.store_image().unwrap();
    assert!(mid.compositions.contains_key("T-1") && mid.compositions.contains_key("T-2"));

    // target description sees existing / missing glass
    let up = |id: &str| Command::DeleteGlass { id: id.into() };
    assert_eq!(backend.describe_target(&up("T-1")).unwrap()["exists"], json!(true));
    assert_eq!(backend.describe_target(&up("NOPE")).unwrap()["exists"], json!(false));

    // Delete one, change the other; then the undo patch must restore both exactly.
    db.delete_composition("T-1").unwrap();
    db.save_composition(&valid("T-2", 11.0)).unwrap();
    let after = backend.store_image().unwrap();
    let undo = patch_between(&after, &mid);
    assert_eq!(undo.put_compositions.len(), 2);
    backend.apply_patch(&undo).unwrap();
    let restored = backend.store_image().unwrap();
    assert!(patch_between(&restored, &mid).is_empty(), "undo did not restore the state exactly");

    // …and redo (the reverse patch) re-applies the change.
    let redo = patch_between(&mid, &after);
    backend.apply_patch(&redo).unwrap();
    assert!(patch_between(&backend.store_image().unwrap(), &after).is_empty());

    // Back to the very beginning: removing both new glasses.
    let to_start = patch_between(&after, &before);
    backend.apply_patch(&to_start).unwrap();
    assert!(!backend.store_image().unwrap().compositions.contains_key("T-2"));
}

#[test]
fn import_network_is_confined_to_the_inbox_and_checked_in_dry_run() {
    let r = rig(AgentPolicy::Standard, 0);
    let inbox = r.dir.path().join("inbox");
    std::fs::write(inbox.join("net.json"), "{\"format\":\"nope\"}").unwrap();
    std::fs::write(inbox.join("net.txt"), "x").unwrap();
    let outside = r.dir.path().join("outside.json");
    std::fs::write(&outside, "{}").unwrap();
    let imp = |file: &str, extra: Value| {
        let mut v = json!({"action":"import_network","file_path":file,"model_id":"my-net","agent":"claude"});
        v.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        r.engine.handle(v, None, false)
    };
    assert_eq!(imp(outside.to_str().unwrap(), json!({}))["code"], json!("path_not_allowed"));
    assert_eq!(imp("net.txt", json!({}))["code"], json!("path_not_allowed"));
    // a dry run reads the file and says why it would fail, without importing anything
    let d = imp("net.json", json!({"dry_run": true}));
    assert_eq!(d["would_succeed"], json!(false), "{d}");
    assert!(d["problems"][0].as_str().unwrap().contains("gew_network_v1"), "{d}");
    assert_eq!(d["mutates_stored_data"], json!(true));
    assert_eq!(d["undoable"], json!(true));
    // a bad id is reported too
    let d = imp("net.json", json!({"dry_run": true, "model_id": "Bad Id"}));
    assert!(d["problems"].to_string().contains("model_id"), "{d}");
    // the backend decides the content; a file inside the inbox gets that far
    assert_eq!(status(&imp("net.json", json!({}))), "ok");
    // read-only agents cannot import
    let ro = rig(AgentPolicy::ReadOnly, 0);
    std::fs::write(ro.dir.path().join("inbox").join("net.json"), "{}").unwrap();
    let denied = ro.engine.handle(
        json!({"action":"import_network","file_path":"net.json","agent":"claude"}),
        None,
        false,
    );
    assert_eq!(denied["code"], json!("forbidden_by_policy"), "{denied}");
}

#[test]
fn data_source_commands_policy_paths_and_audit() {
    let r = rig(AgentPolicy::Standard, 0);
    let inbox = r.dir.path().join("inbox");
    std::fs::write(inbox.join("g.csv"), "id,SiO2,density\n1,70,2.4\n").unwrap();
    std::fs::write(inbox.join("g.parquet"), "x").unwrap();
    std::fs::write(inbox.join("bad.exe"), "x").unwrap();
    let outside = r.dir.path().join("outside.csv");
    std::fs::write(&outside, "id\n1\n").unwrap();

    // reading the catalog is always allowed
    assert_eq!(status(&r.engine.handle(json!({"action":"list_sources","agent":"claude"}), None, false)), "ok");

    // a file outside the inbox, or of the wrong type, is refused before anything reads it
    let load = |file: &str| {
        r.engine.handle(
            json!({"action":"load_source","source_id":"my-db","file_path":file,"agent":"claude"}),
            None,
            false,
        )
    };
    assert_eq!(load(outside.to_str().unwrap())["code"], json!("path_not_allowed"));
    assert_eq!(load("bad.exe")["code"], json!("path_not_allowed"));
    // data files of the allowed types (csv, parquet) pass the path check; the backend decides the rest
    assert_eq!(status(&load("g.csv")), "ok");
    assert_eq!(status(&load("g.parquet")), "ok");

    // dry run says what would go wrong
    let d = r.engine.handle(
        json!({"action":"load_source","source_id":"Bad ID","file_path":"g.csv","dry_run":true}),
        None,
        false,
    );
    assert_eq!(d["would_succeed"], json!(false), "{d}");
    assert!(d["problems"][0].as_str().unwrap().contains("source_id"));

    // switching a source changes what scans cover and what training uses: an agent needs approval
    let sw = r.engine.handle(
        json!({"action":"set_source_active","source_id":"my-db","active":true,"agent":"claude"}),
        None,
        false,
    );
    assert_eq!(status(&sw), "pending_approval", "{sw}");
    // removing is destructive: also approval
    let rm = r.engine.handle(json!({"action":"remove_source","source_id":"my-db","agent":"claude"}), None, false);
    assert_eq!(status(&rm), "pending_approval", "{rm}");
    assert_eq!(r.engine.pending_proposals().len(), 2);

    // a person is never gated; source changes are audited but are not undo entries
    let human = r.engine.handle(json!({"action":"set_source_active","source_id":"my-db","active":true}), None, true);
    assert_eq!(status(&human), "ok", "{human}");
    assert_eq!(r.engine.undo_redo_depth(), (0, 0));
    let rev_before = r.engine.rev();
    r.engine.handle(json!({"action":"set_source_active","source_id":"my-db","active":false}), None, true);
    assert!(r.engine.rev() > rev_before, "the window learns about source changes through a Store event");

    // a read-only agent cannot load anything
    let ro = rig(AgentPolicy::ReadOnly, 0);
    std::fs::write(ro.dir.path().join("inbox").join("g.csv"), "id,SiO2,density\n1,70,2.4\n").unwrap();
    let denied = ro.engine.handle(
        json!({"action":"load_source","source_id":"my-db","file_path":"g.csv","agent":"claude"}),
        None,
        false,
    );
    assert_eq!(denied["code"], json!("forbidden_by_policy"), "{denied}");
}
