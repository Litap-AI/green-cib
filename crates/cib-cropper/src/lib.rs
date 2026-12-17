use anyhow::{Context, Result};
use image::{DynamicImage, GenericImageView, ImageFormat};
use std::io::Cursor;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CropMode {
    NoCrop,
    DocLayoutYolo,
    MobileSam,
}

#[derive(Debug, Clone, Copy)]
pub struct BoundingBox {
    pub x1: u32,
    pub y1: u32,
    pub x2: u32,
    pub y2: u32,
    pub score: f32,
}

/// Default location where `pack` looks for DocLayout-YOLO-Nano INT8 ONNX weights.
pub const DEFAULT_YOLO_WEIGHTS: &str = "weights/doclayout_yolo_nano_int8.onnx";

/// Crop raw JPEG/PNG board bytes according to the requested `CropMode`.
/// Falls back cleanly to the original bytes if weights are missing or no ROI clears threshold.
pub fn crop_board_bytes(image_bytes: &[u8], mode: CropMode) -> Result<Vec<u8>> {
    match mode {
        CropMode::NoCrop => Ok(image_bytes.to_vec()),
        CropMode::DocLayoutYolo => {
            let weights = Path::new(DEFAULT_YOLO_WEIGHTS);
            if !weights.exists() {
                return Ok(image_bytes.to_vec());
            }
            let cropper = DocLayoutYoloCropper::new(weights.to_path_buf(), 0.25)?;
            cropper.crop_bytes(image_bytes)
        }
        CropMode::MobileSam => {
            // MobileSAM2 hook: falls back to pass-through until MobileSAM2 weights are wired
            Ok(image_bytes.to_vec())
        }
    }
}

/// Stateful DocLayout-YOLO-Nano INT8 ONNX ROI cropper.
pub struct DocLayoutYoloCropper {
    weights_path: PathBuf,
    conf_threshold: f32,
    input_size: u32,
}

impl DocLayoutYoloCropper {
    pub fn new(weights_path: PathBuf, conf_threshold: f32) -> Result<Self> {
        Ok(Self {
            weights_path,
            conf_threshold,
            input_size: 640,
        })
    }

    pub fn crop_bytes(&self, image_bytes: &[u8]) -> Result<Vec<u8>> {
        let img = image::load_from_memory(image_bytes)
            .context("Failed to decode image bytes in cib-cropper")?;

        let Some(bbox) = self.detect_board_roi(&img)? else {
            return Ok(image_bytes.to_vec());
        };

        let (orig_w, orig_h) = img.dimensions();
        let pad = 8u32;
        let x = bbox.x1.saturating_sub(pad);
        let y = bbox.y1.saturating_sub(pad);
        let w = (bbox.x2.saturating_add(pad).min(orig_w)).saturating_sub(x);
        let h = (bbox.y2.saturating_add(pad).min(orig_h)).saturating_sub(y);

        if w < 16 || h < 16 {
            return Ok(image_bytes.to_vec());
        }

        let cropped = img.crop_imm(x, y, w, h);
        let mut out = Cursor::new(Vec::new());
        cropped
            .write_to(&mut out, ImageFormat::Jpeg)
            .context("Failed to encode cropped ROI as JPEG")?;
        Ok(out.into_inner())
    }

    fn detect_board_roi(&self, img: &DynamicImage) -> Result<Option<BoundingBox>> {
        #[cfg(feature = "onnx")]
        {
            use ort::environment::Environment;
            use ort::session::Session;
            use ort::value::Tensor;

            let (orig_w, orig_h) = img.dimensions();
            let resized = img.resize_exact(
                self.input_size,
                self.input_size,
                image::imageops::FilterType::Triangle,
            );
            let rgb = resized.to_rgb8();

            // Build NCHW f32 tensor normalized to [0, 1]
            let s = self.input_size as usize;
            let mut input_data = vec![0.0f32; 3 * s * s];
            for (y, row) in rgb.rows().enumerate() {
                for (x, px) in row.enumerate() {
                    let idx = y * s + x;
                    input_data[idx] = px[0] as f32 / 255.0;
                    input_data[s * s + idx] = px[1] as f32 / 255.0;
                    input_data[2 * s * s + idx] = px[2] as f32 / 255.0;
                }
            }

            let env = Environment::builder()
                .with_name("green_cib_cropper")
                .build()?;

            let mut session = Session::builder(&env)?
                .commit_from_file(&self.weights_path)
                .with_context(|| {
                    format!("Failed loading ONNX model at {:?}", self.weights_path)
                })?;

            let input_tensor = Tensor::from_array(([1usize, 3, s, s], input_data))?;
            let outputs = session.run(ort::inputs![input_tensor])?;
            let (shape, data) = outputs[0].try_extract_tensor::<f32>()?;

            let sx = orig_w as f32 / self.input_size as f32;
            let sy = orig_h as f32 / self.input_size as f32;

            // Compute union of all detections above confidence threshold for [1, N, 6] layout
            let mut best: Option<BoundingBox> = None;
            if shape.len() == 3 && shape[2] >= 6 {
                let n = shape[1] as usize;
                let stride = shape[2] as usize;
                for i in 0..n {
                    let base = i * stride;
                    let score = data[base + 4];
                    if score < self.conf_threshold {
                        continue;
                    }
                    let bx1 = (data[base] * sx).clamp(0.0, orig_w as f32) as u32;
                    let by1 = (data[base + 1] * sy).clamp(0.0, orig_h as f32) as u32;
                    let bx2 = (data[base + 2] * sx).clamp(0.0, orig_w as f32) as u32;
                    let by2 = (data[base + 3] * sy).clamp(0.0, orig_h as f32) as u32;
                    if bx2 <= bx1 || by2 <= by1 {
                        continue;
                    }

                    best = Some(match best {
                        None => BoundingBox {
                            x1: bx1,
                            y1: by1,
                            x2: bx2,
                            y2: by2,
                            score,
                        },
                        Some(acc) => BoundingBox {
                            x1: acc.x1.min(bx1),
                            y1: acc.y1.min(by1),
                            x2: acc.x2.max(bx2),
                            y2: acc.y2.max(by2),
                            score: acc.score.max(score),
                        },
                    });
                }
            }
            return Ok(best);
        }

        #[cfg(not(feature = "onnx"))]
        {
            let _ = (img, &self.weights_path, self.conf_threshold, self.input_size);
            Ok(None)
        }
    }
}
