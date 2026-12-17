use anyhow::Result;
use clap::Parser;
use cib_schema::dataset::ArchivedCroppedDataset;
use cib_schema::prediction::ModelPrediction;
use cib_telemetry::powermetrics::PowerMonitor;
use memmap2::Mmap;
use std::fs::{self, File};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "data/packed/dataset_yolo.rkyv")]
    dataset: PathBuf,
    #[arg(long)]
    model: String,
    #[arg(long, default_value = "artifacts")]
    out_dir: PathBuf,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let file = File::open(&args.dataset)?;
    let mmap = unsafe { Mmap::map(&file)? };
    let archived = rkyv::access::<ArchivedCroppedDataset, rkyv::rancor::Error>(&mmap)?;

    let monitor = PowerMonitor::start(250)?;
    let count = archived.samples.len() as u32;
    println!("Running '{}' on {} memory-mapped boards...", args.model, count);

    let mut preds: Vec<ModelPrediction> = Vec::with_capacity(count as usize);
    for (idx, _sample) in archived.samples.iter().enumerate() {
        let t0 = Instant::now();
        // Stub inference until cib-runners engines are wired up
        let pred_text = String::new();
        let latency_us = t0.elapsed().as_micros() as u64;

        preds.push(ModelPrediction {
            model_name: args.model.clone(),
            sample_index: idx as u32,
            pred_text,
            latency_us,
            peak_rss_kb: 0,
        });
    }

    let summary = monitor.finish(&args.model, archived.crop_method.as_str(), count);

    let telemetry_dir = args.out_dir.join("telemetry");
    let preds_dir = args.out_dir.join("predictions");
    fs::create_dir_all(&telemetry_dir)?;
    fs::create_dir_all(&preds_dir)?;

    let telemetry_bytes = postcard::to_allocvec(&summary)?;
    fs::write(
        telemetry_dir.join(format!("{}_energy.bin", args.model)),
        telemetry_bytes,
    )?;

    let pred_bytes = postcard::to_allocvec(&preds)?;
    fs::write(
        preds_dir.join(format!("{}_preds.bin", args.model)),
        pred_bytes,
    )?;

    println!(
        "Completed in {:.2}s | {:.2} mJ/board | {:.4} gCO2e (India CEA)",
        summary.wall_time_sec, summary.mj_per_board, summary.gco2e_india
    );
    Ok(())
}
