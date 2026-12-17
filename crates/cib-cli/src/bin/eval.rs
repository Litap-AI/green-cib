use anyhow::{Context, Result};
use arrow::array::{Float64Array, StringArray, UInt64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use clap::Parser;
use cib_schema::dataset::CroppedDataset;
use cib_schema::prediction::{EnergyRunSummary, ModelPrediction};
use parquet::arrow::ArrowWriter;
use std::collections::HashMap;
use std::fs::{self, File};
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "data/packed/dataset_yolo.rkyv")]
    dataset: PathBuf,
    #[arg(long, default_value = "artifacts")]
    artifacts_dir: PathBuf,
    #[arg(long, default_value = "artifacts/tables/green_cib_pareto.parquet")]
    output: PathBuf,
}

fn levenshtein(a: &str, b: &str) -> usize {
    let b_chars: Vec<char> = b.chars().collect();
    let m = b_chars.len();
    let mut prev: Vec<usize> = (0..=m).collect();
    let mut curr: Vec<usize> = vec![0; m + 1];

    for (i, ca) in a.chars().enumerate() {
        curr[0] = i + 1;
        for (j, cb) in b_chars.iter().enumerate() {
            let cost = if ca == *cb { 0 } else { 1 };
            curr[j + 1] = (prev[j + 1] + 1)
                .min(curr[j] + 1)
                .min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[m]
}

fn compute_cer(gt: &str, pred: &str) -> f64 {
    let gt_norm = gt.split_whitespace().collect::<Vec<_>>().join(" ");
    let pred_norm = pred.split_whitespace().collect::<Vec<_>>().join(" ");
    let len = gt_norm.chars().count();
    if len == 0 {
        return 0.0;
    }
    levenshtein(&gt_norm, &pred_norm) as f64 / len as f64
}

fn extract_numbers(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in s.chars() {
        if ch.is_ascii_digit() || ch == '.' {
            cur.push(ch);
        } else if !cur.is_empty() {
            if cur.chars().any(|c| c.is_ascii_digit()) {
                out.push(cur.clone());
            }
            cur.clear();
        }
    }
    if !cur.is_empty() && cur.chars().any(|c| c.is_ascii_digit()) {
        out.push(cur);
    }
    out
}

fn compute_neir(gt: &str, pred: &str) -> f64 {
    let gt_nums = extract_numbers(gt);
    if gt_nums.is_empty() {
        return 1.0;
    }
    let pred_nums = extract_numbers(pred);
    let hits = gt_nums.iter().filter(|n| pred_nums.contains(n)).count();
    hits as f64 / gt_nums.len() as f64
}

fn main() -> Result<()> {
    let args = Args::parse();

    let raw_bytes = fs::read(&args.dataset)
        .with_context(|| format!("Failed reading dataset {:?}", args.dataset))?;
    let dataset: CroppedDataset =
        rkyv::from_bytes::<CroppedDataset, rkyv::rancor::Error>(&raw_bytes)
            .map_err(|e| anyhow::anyhow!("rkyv decode error: {e}"))?;

    let mut energy_map: HashMap<String, EnergyRunSummary> = HashMap::new();
    let telemetry_dir = args.artifacts_dir.join("telemetry");
    if telemetry_dir.exists() {
        for entry in fs::read_dir(&telemetry_dir)? {
            let path = entry?.path();
            if path.extension().and_then(|s| s.to_str()) != Some("bin") {
                continue;
            }
            let data = fs::read(&path)?;
            if let Ok(summary) = postcard::from_bytes::<EnergyRunSummary>(&data) {
                energy_map.insert(summary.model_name.clone(), summary);
            }
        }
    }

    let preds_dir = args.artifacts_dir.join("predictions");
    let mut models = Vec::new();
    let mut boards = Vec::new();
    let mut avg_cer = Vec::new();
    let mut avg_neir = Vec::new();
    let mut avg_latency_ms = Vec::new();
    let mut avg_mj_per_board = Vec::new();
    let mut gco2e_india = Vec::new();
    let mut gco2e_global = Vec::new();

    if preds_dir.exists() {
        for entry in fs::read_dir(&preds_dir)? {
            let path = entry?.path();
            if path.extension().and_then(|s| s.to_str()) != Some("bin") {
                continue;
            }
            let data = fs::read(&path)?;
            let preds: Vec<ModelPrediction> = match postcard::from_bytes(&data) {
                Ok(v) => v,
                Err(_) => continue,
            };
            if preds.is_empty() {
                continue;
            }

            let model_name = preds[0].model_name.clone();
            let mut cer_sum = 0.0;
            let mut neir_sum = 0.0;
            let mut lat_ms_sum = 0.0;
            let mut count = 0u64;

            for p in &preds {
                if let Some(sample) = dataset.samples.get(p.sample_index as usize) {
                    cer_sum += compute_cer(&sample.gt_full_text, &p.pred_text);
                    neir_sum += compute_neir(&sample.gt_full_text, &p.pred_text);
                    lat_ms_sum += p.latency_us as f64 / 1000.0;
                    count += 1;
                }
            }

            if count == 0 {
                continue;
            }

            let n = count as f64;
            let (mj, india, global) = energy_map
                .get(&model_name)
                .map(|e| (e.mj_per_board, e.gco2e_india, e.gco2e_global))
                .unwrap_or((0.0, 0.0, 0.0));

            println!(
                "{model_name:18} | boards={count:3} | CER={:.4} | NEIR={:.4} | lat={:.3} ms | energy={:.1} mJ | India={:.6} gCO2e",
                cer_sum / n,
                neir_sum / n,
                lat_ms_sum / n,
                mj,
                india
            );

            models.push(model_name);
            boards.push(count);
            avg_cer.push(cer_sum / n);
            avg_neir.push(neir_sum / n);
            avg_latency_ms.push(lat_ms_sum / n);
            avg_mj_per_board.push(mj);
            gco2e_india.push(india);
            gco2e_global.push(global);
        }
    }

    if models.is_empty() {
        anyhow::bail!("No valid prediction .bin files found in {:?}", preds_dir);
    }

    let schema = Arc::new(Schema::new(vec![
        Field::new("model", DataType::Utf8, false),
        Field::new("boards", DataType::UInt64, false),
        Field::new("avg_cer", DataType::Float64, false),
        Field::new("avg_neir", DataType::Float64, false),
        Field::new("avg_latency_ms", DataType::Float64, false),
        Field::new("avg_mj_per_board", DataType::Float64, false),
        Field::new("gco2e_india", DataType::Float64, false),
        Field::new("gco2e_global", DataType::Float64, false),
    ]));

    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(models)),
            Arc::new(UInt64Array::from(boards)),
            Arc::new(Float64Array::from(avg_cer)),
            Arc::new(Float64Array::from(avg_neir)),
            Arc::new(Float64Array::from(avg_latency_ms)),
            Arc::new(Float64Array::from(avg_mj_per_board)),
            Arc::new(Float64Array::from(gco2e_india)),
            Arc::new(Float64Array::from(gco2e_global)),
        ],
    )?;

    if let Some(parent) = args.output.parent() {
        fs::create_dir_all(parent)?;
    }
    let file = File::create(&args.output)?;
    let mut writer = ArrowWriter::try_new(file, schema, None)?;
    writer.write(&batch)?;
    writer.close()?;

    println!("Exported Pareto summary to {:?}", args.output);
    Ok(())
}
