use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct ModelPrediction {
    pub model_name: String,
    pub sample_index: u32,
    pub pred_text: String,
    pub latency_us: u64,
    pub peak_rss_kb: u64,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct EnergyRunSummary {
    pub model_name: String,
    pub crop_method: String,
    pub total_boards: u32,
    pub wall_time_sec: f64,
    pub total_joules: f64,
    pub mj_per_board: f64,
    pub gco2e_india: f64,   // CEA factor: 716 gCO2e/kWh
    pub gco2e_global: f64,  // IEA factor: 475 gCO2e/kWh
    pub peak_rss_mb: f64,
}
