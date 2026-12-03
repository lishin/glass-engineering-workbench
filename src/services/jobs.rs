//! Background jobs for long-running commands (`train_model`, `inverse_design`).
//!
//! The old bridge executed everything inline on a single accept-loop thread, so one slow request
//! froze every other agent call. Jobs return a `job_id` immediately; agents poll `get_job`.
//! Cancellation is cooperative and honest: a running computation is not interrupted, but its
//! effects are discarded (for store-mutating jobs the engine rolls the change back, see engine.rs).

use serde::Serialize;
use serde_json::Value;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

const KEEP_FINISHED: usize = 100;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum JobState {
    Queued,
    Running,
    Succeeded,
    Failed,
    Cancelled,
}

impl JobState {
    pub fn is_final(self) -> bool {
        matches!(self, Self::Succeeded | Self::Failed | Self::Cancelled)
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct JobInfo {
    pub job_id: String,
    pub action: String,
    pub actor: String,
    pub state: JobState,
    pub created_at: String,
    pub finished_at: Option<String>,
    pub message: String,
    pub result: Option<Value>,
    pub error: Option<String>,
}

#[derive(Clone)]
pub struct JobCtx {
    cancel: Arc<AtomicBool>,
}

impl JobCtx {
    pub fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::SeqCst)
    }
}

struct Record {
    info: JobInfo,
    cancel: Arc<AtomicBool>,
}

#[derive(Clone, Default)]
pub struct JobManager {
    jobs: Arc<Mutex<HashMap<String, Record>>>,
    order: Arc<Mutex<VecDeque<String>>>,
    counter: Arc<AtomicU64>,
}

fn now() -> String {
    chrono::Utc::now().format("%Y-%m-%dT%H:%M:%S%.3fZ").to_string()
}

pub type JobOutput = Result<(Value, JobState, String), String>;

impl JobManager {
    pub fn new() -> Self {
        Self::default()
    }

    /// Start `work` on its own thread. `work` returns `(result, final_state, message)`; the final
    /// state lets the engine report "cancelled (rolled back)" instead of "succeeded".
    /// `on_update` fires on every state change (used to publish engine events).
    pub fn spawn<W, U>(&self, action: &str, actor: &str, work: W, on_update: U) -> String
    where
        W: FnOnce(&JobCtx) -> JobOutput + Send + 'static,
        U: Fn(&JobInfo) + Send + Sync + 'static,
    {
        let n = self.counter.fetch_add(1, Ordering::SeqCst) + 1;
        let id = format!("job-{n}");
        let cancel = Arc::new(AtomicBool::new(false));
        let info = JobInfo {
            job_id: id.clone(),
            action: action.to_string(),
            actor: actor.to_string(),
            state: JobState::Queued,
            created_at: now(),
            finished_at: None,
            message: "queued".into(),
            result: None,
            error: None,
        };
        {
            let mut jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
            jobs.insert(
                id.clone(),
                Record {
                    info: info.clone(),
                    cancel: Arc::clone(&cancel),
                },
            );
            let mut order = self.order.lock().unwrap_or_else(|e| e.into_inner());
            order.push_back(id.clone());
            self.trim(&mut jobs, &mut order);
        }
        on_update(&info);

        let mgr = self.clone();
        let job_id = id.clone();
        std::thread::spawn(move || {
            mgr.update(&job_id, |i| {
                i.state = JobState::Running;
                i.message = "running".into();
            });
            if let Some(i) = mgr.get(&job_id) {
                on_update(&i);
            }
            let ctx = JobCtx {
                cancel: Arc::clone(&cancel),
            };
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(&ctx)))
                .unwrap_or_else(|_| Err("job panicked".to_string()));
            mgr.update(&job_id, |i| {
                i.finished_at = Some(now());
                match outcome {
                    Ok((value, state, msg)) => {
                        i.state = state;
                        i.message = msg;
                        i.result = Some(value);
                    }
                    Err(e) => {
                        i.state = JobState::Failed;
                        i.message = "failed".into();
                        i.error = Some(e);
                    }
                }
            });
            if let Some(i) = mgr.get(&job_id) {
                on_update(&i);
            }
        });
        id
    }

    fn trim(&self, jobs: &mut HashMap<String, Record>, order: &mut VecDeque<String>) {
        let finished = order
            .iter()
            .filter(|id| jobs.get(*id).is_some_and(|r| r.info.state.is_final()))
            .count();
        let mut excess = finished.saturating_sub(KEEP_FINISHED);
        order.retain(|id| {
            let drop_it = excess > 0 && jobs.get(id).is_some_and(|r| r.info.state.is_final());
            if drop_it {
                excess -= 1;
                jobs.remove(id);
            }
            !drop_it
        });
    }

    fn update(&self, id: &str, f: impl FnOnce(&mut JobInfo)) {
        let mut jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(r) = jobs.get_mut(id) {
            f(&mut r.info);
        }
    }

    pub fn get(&self, id: &str) -> Option<JobInfo> {
        let jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
        jobs.get(id).map(|r| r.info.clone())
    }

    pub fn list(&self) -> Vec<JobInfo> {
        let jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
        let order = self.order.lock().unwrap_or_else(|e| e.into_inner());
        order
            .iter()
            .rev()
            .filter_map(|id| jobs.get(id).map(|r| r.info.clone()))
            .collect()
    }

    /// Request cancellation. Returns the job (state unchanged until the worker observes the flag).
    pub fn cancel(&self, id: &str) -> Option<JobInfo> {
        let jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
        let r = jobs.get(id)?;
        if !r.info.state.is_final() {
            r.cancel.store(true, Ordering::SeqCst);
        }
        Some(r.info.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::time::{Duration, Instant};

    fn wait_final(m: &JobManager, id: &str) -> JobInfo {
        let t = Instant::now();
        loop {
            let i = m.get(id).unwrap();
            if i.state.is_final() {
                return i;
            }
            assert!(t.elapsed() < Duration::from_secs(5), "job did not finish");
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    #[test]
    fn job_runs_and_reports_result() {
        let m = JobManager::new();
        let updates = Arc::new(Mutex::new(Vec::new()));
        let u2 = Arc::clone(&updates);
        let id = m.spawn(
            "train_model",
            "agent:x",
            |_| Ok((json!({"ok": true}), JobState::Succeeded, "done".into())),
            move |i| u2.lock().unwrap().push(i.state),
        );
        let info = wait_final(&m, &id);
        assert_eq!(info.state, JobState::Succeeded);
        assert_eq!(info.result, Some(json!({"ok": true})));
        let seen = updates.lock().unwrap().clone();
        assert_eq!(seen.first(), Some(&JobState::Queued));
        assert_eq!(seen.last(), Some(&JobState::Succeeded));
    }

    #[test]
    fn failure_and_panic_are_captured() {
        let m = JobManager::new();
        let id = m.spawn("a", "x", |_| Err("boom".into()), |_| {});
        let i = wait_final(&m, &id);
        assert_eq!(i.state, JobState::Failed);
        assert_eq!(i.error.as_deref(), Some("boom"));
        let id = m.spawn("a", "x", |_| panic!("kaboom"), |_| {});
        let i = wait_final(&m, &id);
        assert_eq!(i.state, JobState::Failed);
        assert!(i.error.unwrap().contains("panicked"));
    }

    #[test]
    fn cancel_flag_is_visible_to_worker() {
        let m = JobManager::new();
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let id = m.spawn(
            "train_model",
            "x",
            move |ctx| {
                rx.recv().unwrap();
                if ctx.is_cancelled() {
                    Ok((json!({}), JobState::Cancelled, "cancelled".into()))
                } else {
                    Ok((json!({}), JobState::Succeeded, "done".into()))
                }
            },
            |_| {},
        );
        assert!(m.cancel(&id).is_some());
        tx.send(()).unwrap();
        assert_eq!(wait_final(&m, &id).state, JobState::Cancelled);
        assert!(m.cancel("job-nope").is_none());
    }

    #[test]
    fn finished_jobs_are_trimmed() {
        let m = JobManager::new();
        let mut last = String::new();
        for _ in 0..(KEEP_FINISHED + 20) {
            last = m.spawn("a", "x", |_| Ok((json!(null), JobState::Succeeded, "ok".into())), |_| {});
            wait_final(&m, &last);
        }
        assert!(m.list().len() <= KEEP_FINISHED + 1);
        assert!(m.get(&last).is_some());
    }
}
