use anyhow::{Context, Result};
use arrow::array::{Float64Array, StringArray, UInt64Array};
use clap::Parser;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use std::fs::File;
use std::path::PathBuf;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "artifacts/tables/green_cib_pareto.parquet")]
    input: PathBuf,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let file = File::open(&args.input)
        .with_context(|| format!("Failed to open Parquet table at {:?}", args.input))?;

    let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
    let reader = builder.build()?;

    println!(
        "| Model | Boards | Avg CER | Avg NEIR | Avg Latency (ms) | Energy (mJ/board) | India CEA (gCO2e) | Global IEA (gCO2e) |"
    );
    println!(
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    );

    let mut total_rows = 0usize;

    for batch_res in reader {
        let batch = batch_res?;

        let models = batch
            .column(0)
            .as_any()
            .downcast_ref::<StringArray>()
            .context("Column 0 (model) is not Utf8")?;
        let boards = batch
            .column(1)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .context("Column 1 (boards) is not UInt64")?;
        let avg_cer = batch
            .column(2)
            .as_any()
            .downcast_ref::<Float64Array>()
            .context("Column 2 (avg_cer) is not Float64")?;
        let avg_neir = batch
            .column(3)
            .as_any()
            .downcast_ref::<Float64Array>()
            .context("Column 3 (avg_neir) is not Float64")?;
        let avg_latency_ms = batch
            .column(4)
            .as_any()
            .downcast_ref::<Float64Array>()
            .context("Column 4 (avg_latency_ms) is not Float64")?;
        let avg_mj = batch
            .column(5)
            .as_any()
            .downcast_ref::<Float64Array>()
            .context("Column 5 (avg_mj_per_board) is not Float64")?;
        let gco2e_india = batch
            .column(6)
            .as_any()
            .downcast_ref::<Float64Array>()
            .context("Column 6 (gco2e_india) is not Float64")?;
        let gco2e_global = batch
            .column(7)
            .as_any()
            .downcast_ref::<Float64Array>()
            .context("Column 7 (gco2e_global) is not Float64")?;

        for i in 0..batch.num_rows() {
            println!(
                "| `{}` | {} | {:.4} | {:.4} | {:.3} | {:.2} | {:.6} | {:.6} |",
                models.value(i),
                boards.value(i),
                avg_cer.value(i),
                avg_neir.value(i),
                avg_latency_ms.value(i),
                avg_mj.value(i),
                gco2e_india.value(i),
                gco2e_global.value(i),
            );
            total_rows += 1;
        }
    }

    if total_rows == 0 {
        eprintln!("(No rows found in {:?})", args.input);
    }

    Ok(())
}
