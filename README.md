# Green-CIB

A **pure-Rust, zero-Python, zero-JSON** low-carbon OCR benchmark suite for evaluating Indic Citizen Information Boards (MGNREGA & PMGSY) on Apple Silicon.

Green-CIB measures both **transcription accuracy** (Character Error Rate and Numeric Entity Integrity) and **hardware-level energy cost** (`mJ/board` and `gCO₂e`) across 7 OCR and quantized multimodal VLM architectures using memory-mapped binary datasets (`rkyv`), compact prediction/telemetry logs (`postcard`), and native macOS `powermetrics` sampling.

---

## Architecture

| Crate | Responsibility |
| :--- | :--- |
| **`cib-schema`** | Shared `rkyv` zero-copy dataset structs (`CroppedDataset`) and `postcard` binary schemas (`ModelPrediction`, `EnergyRunSummary`). |
| **`cib-cropper`** | Optional ROI cropping (`NoCrop`, `DocLayoutYolo`, `MobileSam`) with `DocLayout-YOLO-Nano` INT8 ONNX support behind `--features cib-cropper/onnx`. |
| **`cib-runners`** | Unified `OcrEngine` trait and modular runners for lightweight OCR (`onnx`, `candle`) and quantized GGUF VLMs (`vlm`). |
| **`cib-telemetry`** | Native macOS `powermetrics` energy monitor (`CPU + GPU + ANE`) integrating `mW × dt` into Joules, `mJ/board`, and `gCO₂e`. |
| **`cib-cli`** | Workspace binaries: **`pack`** (data ingestion), **`bench`** (zero-copy inference + telemetry), **`eval`** (CER/NEIR + Parquet exporter), and **`table`** (Markdown table viewer). |

### Data Flow
```text
Parquet shards (Arrow) ─► pack (ureq + cib-cropper) ─► data/packed/dataset_yolo.rkyv
                                                                 │
artifacts/tables/green_cib_pareto.parquet ◄─ eval ◄─ bench (mmap + powermetrics)
7-Model RosterModel IDFamily / ArchitectureBackend FeatureExpected Weights Pathindra_ocrIndra OCR (oar-ocr / ONNX)cib-runners/onnxweights/indra_ocr/model.onnxdoctrDocTR 1.1 (LinkNet + MASTER)cib-runners/onnxweights/doctr/{linknet_det,master_rec}.onnxtrocrTrOCR (ViT + autoregressive)cib-runners/candleweights/trocr/model.safetensorsovis_ocr2OvisOCR2 (quantized GGUF VLM)cib-runners/vlmweights/ovis_ocr2/{model,mmproj}.ggufglm_ocrGLM-OCR (quantized GGUF VLM)cib-runners/vlmweights/glm_ocr/{model,mmproj}.gguflighton_ocr3LightOnOCR-3 (quantized GGUF VLM)cib-runners/vlmweights/lighton_ocr3/{model,mmproj}.gguftele_ocrTeleOCR (quantized GGUF VLM)cib-runners/vlmweights/tele_ocr/{model,mmproj}.ggufWhen a model's weights or optional feature flag are omitted, the runner gracefully falls back to decode-only timing so end-to-end benchmarking and evaluation remain reproducible.DatasetSource: Litap007/indic-citizen-information-board (default/train/0000.parquet)Stratification: 150 boards (25 per language across Marathi, Hindi, Malayalam, Telugu, Kannada, and Tamil)Packed Artifact: data/packed/dataset_yolo.rkyv (zero-copy mmap, 169.18 MB)Energy Telemetry & Carbon Accountingcib-telemetry spawns powermetrics --samplers cpu_power,gpu_power,ane_power -i 250 on a background thread during bench, integrating Combined Power (or CPU + GPU + ANE sums) over time:Energy per board: $\text{mJ/board} = \dfrac{E_{\text{total (J)}} \times 1000}{N_{\text{boards}}}$India CEA Grid Factor: 675 gCO₂e/kWh (CEA CO₂ Baseline Database v22.0, August 2026 — FY 2025–26 weighted average)Global IEA Baseline: 475 gCO₂e/kWhReproducible Commands1. BuildBashcargo build --release --bin pack --bin bench --bin eval --bin table
cargo build --release --bin pack --features cib-cropper/onnx
cargo build --release --bin bench --features cib-runners/vlm
2. Pack Stratified DatasetBash./target/release/pack \
  --input-dir data/raw_parquet \
  --images-dir data/raw_images \
  --crop-method doclayout_yolo \
  --sample-ratio 0.05 \
  --output data/packed/dataset_yolo.rkyv
3. Benchmark Models (with Real Energy Telemetry)Run with sudo on Apple Silicon so powermetrics records real mJ/board and gCO₂e:Bashfor m in indra_ocr doctr trocr ovis_ocr2 glm_ocr lighton_ocr3 tele_ocr; do
  sudo ./target/release/bench \
    --dataset data/packed/dataset_yolo.rkyv \
    --model "$m" \
    --weights-dir weights \
    --out-dir artifacts
done
4. Evaluate & Print Pareto TableBash./target/release/eval \
  --dataset data/packed/dataset_yolo.rkyv \
  --artifacts-dir artifacts \
  --output artifacts/tables/green_cib_pareto.parquet

./target/release/table --input artifacts/tables/green_cib_pareto.parquet
LicenseMIT — Maintained by Rohit Manikrao Patil
