use anyhow::{Context, Result};
use arrow::array::{Float64Array, StringArray, UInt64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use clap::Parser;
use cib_schema::dataset::CroppedDataset;
use cib_schema::prediction::PredictionRecord;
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
    #[arg(long, default_value = "artifacts/green_cib_pareto.parquet")]
    output: PathBuf,
    /// India CEA grid factor default: ~0.708 kg CO2e / kWh -> 0.0001967 mg CO2e / mJ
    #[arg(long, default_value_t = 0.0001967)]
    co2_mg_per_mj: f64,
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

    let gt_map: HashMap<String, &str> = dataset
        .samples
        .iter()
        .map(|s| (s.id.clone(), s.gt_full_text.as_str()))
        .collect();

    let mut models = Vec::new();
    let mut boards = Vec::new();
    let mut avg_cer = Vec::new();
    let mut avg_neir = Vec::new();
    let mut avg_latency_ms = Vec::new();
    let mut avg_mj_per_board = Vec::new();
    let mut gco2_per_board = Vec::new();

    for entry in fs::read_dir(&args.artifacts_dir)? {
        let path = entry?.path();
        if path.extension().and_then(|s| s.to_str()) != Some("bin") {
            continue;
        }
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown")
            .to_string();

        let data = fs::read(&path)?;
        let preds: Vec<PredictionRecord> = match postcard::from_bytes(&data) {
            Ok(v) => v,
            Err(_) => continue,
        };
        if preds.is_empty() {
            continue;
        }

        let mut cer_sum = 0.0;
        let mut neir_sum = 0.0;
        let mut lat_sum = 0.0;
        let mut mj_sum = 0.0;
        let mut count = 0u64;

        for p in &preds {
            if let Some(gt) = gt_map.get(&p.id) {
                cer_sum += compute_cer(gt, &p.text);
                neir_sum += compute_neir(gt, &p.text);
                lat_sum += p.latency_ms;
                mj_sum += p.energy_mj;
                count += 1;
            }
        }

        if count == 0 {
            continue;
        }
        let n = count as f64;
        let mj = mj_sum / n;
        let gco2 = (mj * args.co2_mg_per_mj) / 1000.0;

        println!(
            "{stem:18} | boards={count:3} | CER={:.4} | NEIR={:.4} | lat={:.1} ms | energy={:.1} mJ | {:.6} gCO2e",
            cer_sum / n,
            neir_sum / n,
            lat_sum / n,
            mj,
            gco2
        );

        models.push(stem);
        boards.push(count);
        avg_cer.push(cer_sum / n);
        avg_neir.push(neir_sum / n);
        avg_latency_ms.push(lat_sum / n);
        avg_mj_per_board.push(mj);
        gco2_per_board.push(gco2);
    }

    if models.is_empty() {
        anyhow::bail!("No valid prediction .bin files found in {:?}", args.artifacts_dir);
    }

    let schema = Arc::new(Schema::new(vec![
        Field::new("model", DataType::Utf8, false),
        Field::new("boards", DataType::UInt64, false),
        Field::new("avg_cer", DataType::Float64, false),
        Field::new("avg_neir", DataType::Float64, false),
        Field::new("avg_latency_ms", DataType::Float64, false),
        Field::new("avg_mj_per_board", DataType::Float64, false),
        Field::new("gco2_per_board", DataType::Float64, false),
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
            Arc::new(Float64Array::from(gco2_per_board)),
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
