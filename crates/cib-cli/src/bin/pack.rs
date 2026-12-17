use anyhow::{Context, Result};
use arrow::array::{
    Array, BinaryArray, Float64Array, LargeBinaryArray, LargeStringArray, StringArray, StructArray,
};
use clap::Parser;
use cib_cropper::{crop_board_bytes, CropMode};
use cib_schema::dataset::{BoardSample, CroppedDataset};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use std::collections::HashMap;
use std::fs::{self, File};
use std::path::PathBuf;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "data/raw_parquet")]
    input_dir: PathBuf,
    #[arg(long, default_value = "data/raw_images")]
    images_dir: PathBuf,
    #[arg(long, default_value = "data/packed/dataset_yolo.rkyv")]
    output: PathBuf,
    #[arg(long, default_value = "doclayout_yolo")]
    crop_method: String,
    #[arg(long, default_value_t = 0.5)]
    sample_ratio: f64,
}

fn parse_crop_mode(s: &str) -> CropMode {
    match s {
        "nocrop" => CropMode::NoCrop,
        "mobilesam" => CropMode::MobileSam,
        _ => CropMode::DocLayoutYolo,
    }
}

fn get_string(col: &dyn Array, row: usize) -> Option<String> {
    if col.is_null(row) {
        return None;
    }
    if let Some(arr) = col.as_any().downcast_ref::<StringArray>() {
        Some(arr.value(row).to_string())
    } else if let Some(arr) = col.as_any().downcast_ref::<LargeStringArray>() {
        Some(arr.value(row).to_string())
    } else {
        None
    }
}

fn get_f64(col: &dyn Array, row: usize) -> Option<f64> {
    if col.is_null(row) {
        return None;
    }
    col.as_any()
        .downcast_ref::<Float64Array>()
        .map(|arr| arr.value(row))
}

fn get_bytes(col: &dyn Array, row: usize) -> Option<Vec<u8>> {
    if col.is_null(row) {
        return None;
    }
    if let Some(arr) = col.as_any().downcast_ref::<BinaryArray>() {
        let b = arr.value(row);
        if !b.is_empty() {
            return Some(b.to_vec());
        }
    }
    if let Some(arr) = col.as_any().downcast_ref::<LargeBinaryArray>() {
        let b = arr.value(row);
        if !b.is_empty() {
            return Some(b.to_vec());
        }
    }
    None
}

fn get_image_bytes_and_path(col: &dyn Array, row: usize) -> (Option<Vec<u8>>, Option<String>) {
    if col.is_null(row) {
        return (None, None);
    }
    if let Some(struct_arr) = col.as_any().downcast_ref::<StructArray>() {
        let bytes = struct_arr
            .column_by_name("bytes")
            .and_then(|c| get_bytes(c.as_ref(), row));
        let path = struct_arr
            .column_by_name("path")
            .and_then(|c| get_string(c.as_ref(), row));
        return (bytes, path);
    }
    (get_bytes(col, row), None)
}

fn main() -> Result<()> {
    let args = Args::parse();
    let mode = parse_crop_mode(&args.crop_method);

    let mut parquet_files: Vec<PathBuf> = fs::read_dir(&args.input_dir)
        .with_context(|| format!("Failed to read input_dir: {:?}", args.input_dir))?
        .filter_map(|e| e.ok().map(|entry| entry.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("parquet"))
        .collect();
    parquet_files.sort();

    if parquet_files.is_empty() {
        anyhow::bail!("No .parquet shards found in {:?}", args.input_dir);
    }

    let mut all_samples: Vec<BoardSample> = Vec::new();
    let mut rows_seen = 0usize;
    let mut missing_bytes = 0usize;
    let mut first_path: Option<String> = None;

    for pq_path in &parquet_files {
        let file = File::open(pq_path)?;
        let reader = ParquetRecordBatchReaderBuilder::try_new(file)?.build()?;

        for batch_res in reader {
            let batch = batch_res?;
            let schema = batch.schema();

            let img_idx = schema.index_of("image").ok();
            let id_idx = schema.index_of("work_id").ok();
            let scheme_idx = schema.index_of("data_type").ok();
            let lang_idx = schema.index_of("language").ok();
            let body_idx = schema.index_of("table_markdown").ok();
            let work_name_idx = schema.index_of("work_name").ok();
            let district_idx = schema.index_of("district").ok();
            let fy_idx = schema.index_of("financial_year").ok();
            let sanct_idx = schema.index_of("sanctioned_amount_lakhs").ok();
            let labor_idx = schema.index_of("labor_cost_lakhs").ok();
            let mat_idx = schema.index_of("material_cost_lakhs").ok();

            for row in 0..batch.num_rows() {
                rows_seen += 1;
                let (bytes_opt, path_opt) = img_idx
                    .map(|i| get_image_bytes_and_path(batch.column(i).as_ref(), row))
                    .unwrap_or((None, None));

                if first_path.is_none() {
                    first_path = path_opt.clone();
                }

                let raw_img = if let Some(b) = bytes_opt {
                    b
                } else if let Some(rel_path) = path_opt.as_deref() {
                    let candidate = args.images_dir.join(rel_path);
                    if let Ok(b) = fs::read(&candidate) {
                        b
                    } else {
                        missing_bytes += 1;
                        continue;
                    }
                } else {
                    missing_bytes += 1;
                    continue;
                };

                let id = id_idx
                    .and_then(|i| get_string(batch.column(i).as_ref(), row))
                    .unwrap_or_else(|| format!("board_{rows_seen}"));
                let scheme = scheme_idx
                    .and_then(|i| get_string(batch.column(i).as_ref(), row))
                    .unwrap_or_else(|| "MGNREGA".to_string());
                let lang = lang_idx
                    .and_then(|i| get_string(batch.column(i).as_ref(), row))
                    .unwrap_or_else(|| "unknown".to_string());
                let gt_body_text = body_idx
                    .and_then(|i| get_string(batch.column(i).as_ref(), row))
                    .unwrap_or_default();

                let mut header_parts = Vec::new();
                if let Some(w) = work_name_idx.and_then(|i| get_string(batch.column(i).as_ref(), row)) {
                    header_parts.push(w);
                }
                if let Some(d) = district_idx.and_then(|i| get_string(batch.column(i).as_ref(), row)) {
                    header_parts.push(d);
                }
                if let Some(fy) = fy_idx.and_then(|i| get_string(batch.column(i).as_ref(), row)) {
                    header_parts.push(fy);
                }
                let gt_header_text = header_parts.join(" | ");

                let mut extras = Vec::new();
                if let Some(v) = sanct_idx.and_then(|i| get_f64(batch.column(i).as_ref(), row)) {
                    extras.push(format!("{v:.2}"));
                }
                if let Some(v) = labor_idx.and_then(|i| get_f64(batch.column(i).as_ref(), row)) {
                    extras.push(format!("{v:.2}"));
                }
                if let Some(v) = mat_idx.and_then(|i| get_f64(batch.column(i).as_ref(), row)) {
                    extras.push(format!("{v:.2}"));
                }
                let gt_full_text = format!(
                    "{}\n{}\n{}\n{}",
                    id,
                    gt_header_text,
                    gt_body_text,
                    extras.join(" ")
                );

                all_samples.push(BoardSample {
                    id,
                    scheme,
                    lang,
                    crop_method: args.crop_method.clone(),
                    image_bytes: raw_img,
                    gt_full_text,
                    gt_header_text,
                    gt_body_text,
                });
            }
        }
    }

    println!(
        "Scanned {rows_seen} rows | missing image bytes: {missing_bytes} | first image.path: {:?}",
        first_path
    );

    let mut strata: HashMap<(String, String), Vec<BoardSample>> = HashMap::new();
    for s in all_samples {
        strata.entry((s.scheme.clone(), s.lang.clone())).or_default().push(s);
    }

    let mut selected: Vec<BoardSample> = Vec::new();
    for ((scheme, lang), mut group) in strata {
        let keep = ((group.len() as f64) * args.sample_ratio).round().max(1.0) as usize;
        let keep = keep.min(group.len());
        group.truncate(keep);
        println!("Stratum ({scheme}, {lang}): keeping {keep} boards");
        for mut sample in group {
            sample.image_bytes = crop_board_bytes(&sample.image_bytes, mode)?;
            selected.push(sample);
        }
    }

    let dataset = CroppedDataset {
        crop_method: args.crop_method.clone(),
        samples: selected,
    };

    if let Some(parent) = args.output.parent() {
        fs::create_dir_all(parent)?;
    }
    let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&dataset)?;
    fs::write(&args.output, &bytes)?;
    println!(
        "Packed {} boards ({:.2} MB) into {:?}",
        dataset.samples.len(),
        bytes.len() as f64 / (1024.0 * 1024.0),
        args.output
    );
    Ok(())
}
