use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Experiment {
    pub id: String,
    pub glass_id: String,
    pub sample_id: String,
    pub property: String,
    pub measured_value: f64,
    pub unit: String,
    pub status: String,
    pub method: String,
    pub notes: String,
    pub measured_at: String,
}

impl Experiment {
    pub fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self.id.trim().is_empty() && !self.glass_id.trim().is_empty(),
            "experiment and glass IDs are required"
        );
        anyhow::ensure!(
            self.measured_value.is_finite(),
            "measurement must be finite"
        );
        anyhow::ensure!(
            ["PASS", "WARNING", "OUTLIER", "MEASURED"].contains(&self.status.as_str()),
            "unsupported experiment status"
        );
        Ok(())
    }
}
