use anyhow::Result;
use cib_schema::prediction::EnergyRunSummary;
use regex::Regex;
use std::io::{BufRead, BufReader};
use std::process::{Child, Command, Stdio};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use std::thread::{self, JoinHandle};
use std::time::Instant;
use sysinfo::{Pid, ProcessesToUpdate, System};

pub struct PowerMonitor {
    stop_flag: Arc<AtomicBool>,
    total_joules: Arc<Mutex<f64>>,
    peak_rss_kb: Arc<Mutex<u64>>,
    handle: Option<JoinHandle<()>>,
    start_time: Instant,
}

impl PowerMonitor {
    pub fn start(sample_interval_ms: u64) -> Result<Self> {
        let stop_flag = Arc::new(AtomicBool::new(false));
        let total_joules = Arc::new(Mutex::new(0.0_f64));
        let peak_rss_kb = Arc::new(Mutex::new(0_u64));

        let stop_clone = Arc::clone(&stop_flag);
        let joules_clone = Arc::clone(&total_joules);
        let rss_clone = Arc::clone(&peak_rss_kb);
        let pid = Pid::from_u32(std::process::id());

        let handle = thread::spawn(move || {
            let mut sys = System::new();
            let dt_sec = sample_interval_ms as f64 / 1000.0;
            let mw_re = Regex::new(r"(CPU|GPU|ANE)\s+Power:\s+(\d+)\s+mW").unwrap();

            let mut child: Option<Child> = Command::new("sudo")
                .args([
                    "-n",
                    "/usr/bin/powermetrics",
                    "-i",
                    &sample_interval_ms.to_string(),
                    "--samplers",
                    "cpu_power,gpu_power,ane_power",
                ])
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
                .ok();

            if let Some(ref mut proc) = child
                && let Some(stdout) = proc.stdout.take()
            {
                let reader = BufReader::new(stdout);
                for line in reader.lines().map_while(Result::ok) {
                    if stop_clone.load(Ordering::Relaxed) {
                        break;
                    }
                    if let Some(caps) = mw_re.captures(&line)
                        && let Ok(mw) = caps[2].parse::<f64>()
                    {
                        let joules = (mw / 1000.0) * dt_sec;
                        *joules_clone.lock().unwrap() += joules;
                    }
                    sys.refresh_processes(ProcessesToUpdate::Some(&[pid]), true);
                    if let Some(p) = sys.process(pid) {
                        let rss = p.memory() / 1024;
                        let mut peak = rss_clone.lock().unwrap();
                        if rss > *peak {
                            *peak = rss;
                        }
                    }
                }
            }
            if let Some(mut proc) = child {
                let _ = proc.kill();
                let _ = proc.wait();
            }
        });

        Ok(Self {
            stop_flag,
            total_joules,
            peak_rss_kb,
            handle: Some(handle),
            start_time: Instant::now(),
        })
    }

    pub fn finish(mut self, model_name: &str, crop_method: &str, total_boards: u32) -> EnergyRunSummary {
        self.stop_flag.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        let wall_time_sec = self.start_time.elapsed().as_secs_f64();
        let total_joules = *self.total_joules.lock().unwrap();
        let peak_rss_kb = *self.peak_rss_kb.lock().unwrap();
        let kwh = total_joules / 3_600_000.0;

        EnergyRunSummary {
            model_name: model_name.to_string(),
            crop_method: crop_method.to_string(),
            total_boards,
            wall_time_sec,
            total_joules,
            mj_per_board: if total_boards > 0 { (total_joules * 1000.0) / total_boards as f64 } else { 0.0 },
            gco2e_india: kwh * 716.0,
            gco2e_global: kwh * 475.0,
            peak_rss_mb: peak_rss_kb as f64 / 1024.0,
        }
    }
}
