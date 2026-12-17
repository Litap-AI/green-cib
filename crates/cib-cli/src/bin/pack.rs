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
use std::io::Read;
use std::path::{Path, PathBuf};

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
    #[arg(long, default_value_t = 0.05)]
    sample_ratio: f64,
    /// Download missing sampled images directly from Hugging Face over HTTPS
    #[arg(long, default_value_t = true)]
    fetch_missing: bool,
}

struct PendingSample {
    id: String,
    scheme: String,
    lang: String,
    gt_full_text: String,
    gt_header_text: String,
    gt_body_text: String,
    embedded_bytes: Option<Vec<u8>>,
    hf_path: Option<String>,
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

/// Converts `hf://datasets/<org>/<repo>@<rev>/<rel_path>` into
/// `(local_relative_path, https_resolve_url)`
fn parse_hf_uri(uri: &str) -> (String, Option<String>) {
    if let Some(stripped) = uri.strip_prefix("hf://datasets/")
        && let Some((repo_and_rev, rel_path)) = stripped.split_once('/')
    {
        if let Some((org_repo, rest)) = stripped.split_once('@')
            && let Some((rev, file_path)) = rest.split_once('/')
        {
            let url = format!("https://huggingface.co/datasets/{org_repo}/resolve/{rev}/{file_path}");
            return (file_path.to_string(), Some(url));
        }
        let _ = repo_and_rev;
        return (rel_path.to_string(), None);
    }
    (uri.to_string(), None)
}

fn fetch_or_load_image(
    images_dir: &Path,
    hf_path: &str,
    fetch_missing: bool,
) -> Result<Vec<u8>> {
    let (clean_rel, url_opt) = parse_hf_uri(hf_path);
    let local_path = images_dir.join(&clean_rel);

    if local_path.exists() {
        return fs::read(&local_path)
            .with_context(|| format!("Failed reading cached image {:?}", local_path));
    }

    if !fetch_missing {
        anyhow::bail!("Image not found locally at {:?}", local_path);
    }

    let url = url_opt
        .with_context(|| format!("Cannot derive Hugging Face HTTPS URL from path: {hf_path}"))?;

    if let Some(parent) = local_path.parent() {
        fs::create_dir_all(parent)?;
    }

    let mut resp = ureq::get(&url)
        .call()
        .with_context(|| format!("Failed GET {url}"))?;
    let mut bytes = Vec::new();
    resp.body_mut().as_reader().read_to_end(&mut bytes)?;
    fs::write(&local_path, &bytes)?;
    Ok(bytes)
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

    let mut strata: HashMap<(String, String), Vec<PendingSample>> = HashMap::new();
    let mut rows_seen = 0usize;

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
                let (embedded_bytes, hf_path) = img_idx
                    .map(|i| get_image_bytes_and_path(batch.column(i).as_ref(), row))
                    .unwrap_or((None, None));

                if embedded_bytes.is_none() && hf_path.is_none() {
                    continue;
                }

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

                strata
                    .entry((scheme.clone(), lang.clone()))
                    .or_default()
                    .push(PendingSample {
                        id,
                        scheme,
                        lang,
                        gt_full_text,
                        gt_header_text,
                        gt_body_text,
                        embedded_bytes,
                        hf_path,
                    });
            }
        }
    }

    println!("Scanned {rows_seen} rows across {} parquet shard(s)", parquet_files.len());

    let mut selected: Vec<BoardSample> = Vec::new();
    let mut fetch_errors = 0usize;

    for ((scheme, lang), mut group) in strata {
        let keep = ((group.len() as f64) * args.sample_ratio).round().max(1.0) as usize;
        let keep = keep.min(group.len());
        group.truncate(keep);
        println!("Stratum ({scheme}, {lang}): fetching & packing {keep} boards");

        for sample in group {
            let raw_img = match sample.embedded_bytes {
                Some(b) => b,
                None => match sample.hf_path.as_deref() {
                    Some(p) => match fetch_or_load_image(&args.images_dir, p, args.fetch_missing) {
                        Ok(b) => b,
                        Err(e) => {
                            eprintln!("  [skip] {}: {e}", sample.id);
                            fetch_errors += 1;
                            continue;
                        }
                    },
                    None => continue,
                },
            };

            let cropped = crop_board_bytes(&raw_img, mode)?;
            selected.push(BoardSample {
                id: sample.id,
                scheme: sample.scheme,
                lang: sample.lang,
                crop_method: args.crop_method.clone(),
                image_bytes: cropped,
                gt_full_text: sample.gt_full_text,
                gt_header_text: sample.gt_header_text,
                gt_body_text: sample.gt_body_text,
            });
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
        "Packed {} boards ({:.2} MB, {} fetch errors) into {:?}",
        dataset.samples.len(),
        bytes.len() as f64 / (1024.0 * 1024.0),
        fetch_errors,
        args.output
    );
    Ok(())
}
