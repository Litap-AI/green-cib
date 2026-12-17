use anyhow::Result;
use clap::Parser;
use cib_schema::dataset::ArchivedCroppedDataset;
use cib_telemetry::powermetrics::PowerMonitor;
use memmap2::Mmap;
use std::fs::{self, File};
use std::path::PathBuf;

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

    let summary = monitor.finish(&args.model, archived.crop_method.as_str(), count);
    let telemetry_bytes = postcard::to_allocvec(&summary)?;
    fs::write(
        args.out_dir.join(format!("telemetry/{}_energy.bin", args.model)),
        telemetry_bytes,
    )?;
    println!(
        "Completed in {:.2}s | {:.2} mJ/board | {:.4} gCO2e (India CEA)",
        summary.wall_time_sec, summary.mj_per_board, summary.gco2e_india
    );
    Ok(())
}
