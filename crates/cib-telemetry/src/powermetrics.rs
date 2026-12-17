use anyhow::Result;
use cib_schema::prediction::EnergyRunSummary;
use std::io::{BufRead, BufReader};
use std::process::{Child, Command, Stdio};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::thread::{self, JoinHandle};
use std::time::Instant;

/// India CEA CO2 Baseline Database v22.0 (August 2026), FY 2025-26 weighted average: 675 gCO2e/kWh
const INDIA_CEA_GCO2E_PER_KWH: f64 = 675.0;
/// IEA global grid average baseline: 475 gCO2e/kWh
const GLOBAL_IEA_GCO2E_PER_KWH: f64 = 475.0;

pub struct PowerMonitor {
    start_time: Instant,
    stop_flag: Arc<AtomicBool>,
    child: Option<Child>,
    reader_handle: Option<JoinHandle<f64>>,
}

/// Extract milliwatts from lines like:
/// "Combined Power (CPU + GPU + ANE): 17017 mW"
/// "CPU Power: 16935 mW"
fn parse_power_mw(line: &str) -> Option<f64> {
    let (_, rhs) = line.split_once(':')?;
    let token = rhs.trim().split_whitespace().next()?;
    let val = token.parse::<f64>().ok()?;
    if rhs.contains(" mW") {
        Some(val)
    } else if rhs.contains(" W") {
        Some(val * 1000.0)
    } else {
        None
    }
}

impl PowerMonitor {
    pub fn start(interval_ms: u64) -> Result<Self> {
        let start_time = Instant::now();
        let stop_flag = Arc::new(AtomicBool::new(false));

        let spawn_res = Command::new("powermetrics")
            .args([
                "--samplers",
                "cpu_power,gpu_power,ane_power",
                "-i",
                &interval_ms.to_string(),
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn();

        let mut child = match spawn_res {
            Ok(c) => c,
            Err(_) => {
                eprintln!(
                    "[telemetry] Could not spawn powermetrics (run with `sudo` for real mJ/board)."
                );
                return Ok(Self {
                    start_time,
                    stop_flag,
                    child: None,
                    reader_handle: None,
                });
            }
        };

        let stdout = child.stdout.take();
        let stop_clone = Arc::clone(&stop_flag);
        let dt_sec = interval_ms as f64 / 1000.0;

        let reader_handle = stdout.map(|out| {
            thread::spawn(move || {
                let reader = BufReader::new(out);
                let mut total_joules = 0.0_f64;
                let mut pending_sum_mw = 0.0_f64;
                let mut saw_component = false;

                for line in reader.lines().map_while(Result::ok) {
                    if stop_clone.load(Ordering::Relaxed) {
                        break;
                    }
                    let trimmed = line.trim();

                    if trimmed.starts_with("Combined Power") {
                        if let Some(mw) = parse_power_mw(trimmed) {
                            total_joules += (mw / 1000.0) * dt_sec;
                        }
                        pending_sum_mw = 0.0;
                        saw_component = false;
                    } else if trimmed.starts_with("CPU Power:")
                        || trimmed.starts_with("GPU Power:")
                        || trimmed.starts_with("ANE Power:")
                    {
                        if let Some(mw) = parse_power_mw(trimmed) {
                            pending_sum_mw += mw;
                            saw_component = true;
                        }
                    } else if saw_component && trimmed.is_empty() {
                        total_joules += (pending_sum_mw / 1000.0) * dt_sec;
                        pending_sum_mw = 0.0;
                        saw_component = false;
                    }
                }

                if saw_component && pending_sum_mw > 0.0 {
                    total_joules += (pending_sum_mw / 1000.0) * dt_sec;
                }
                total_joules
            })
        });

        Ok(Self {
            start_time,
            stop_flag,
            child: Some(child),
            reader_handle,
        })
    }

    pub fn finish(mut self, model_name: &str, crop_method: &str, total_boards: u32) -> EnergyRunSummary {
        self.stop_flag.store(true, Ordering::Relaxed);
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }

        let total_joules = self
            .reader_handle
            .take()
            .and_then(|h| h.join().ok())
            .unwrap_or(0.0);

        let wall_time_sec = self.start_time.elapsed().as_secs_f64();
        let boards = total_boards.max(1) as f64;
        let mj_per_board = (total_joules * 1000.0) / boards;

        // 1 kWh = 3,600,000 J
        let kwh = total_joules / 3_600_000.0;
        let gco2e_india = kwh * INDIA_CEA_GCO2E_PER_KWH;
        let gco2e_global = kwh * GLOBAL_IEA_GCO2E_PER_KWH;

        EnergyRunSummary {
            model_name: model_name.to_string(),
            crop_method: crop_method.to_string(),
            total_boards,
            wall_time_sec,
            total_joules,
            mj_per_board,
            gco2e_india,
            gco2e_global,
            peak_rss_mb: 0.0,
        }
    }
}
