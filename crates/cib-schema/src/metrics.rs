use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct BenchmarkRow {
    pub model_name: String,
    pub crop_method: String,
    pub scheme: String,
    pub lang: String,
    pub boards_evaluated: u32,
    pub full_cer: f64,
    pub header_cer: f64,
    pub body_cer: f64,
    pub numeric_integrity: f64,
    pub boards_per_sec: f64,
    pub mj_per_board: f64,
    pub mg_co2e_per_board: f64,
    pub peak_rss_mb: f64,
}
