use crate::OcrEngine;
use anyhow::{Context, Result};
use std::path::Path;

pub struct OnnxOcrRunner {
    model_name: String,
    input_w: u32,
    input_h: u32,
    #[cfg(feature = "onnx")]
    session: ort::session::Session,
}

impl OnnxOcrRunner {
    pub fn new(model_name: &str, weights_path: &Path, input_w: u32, input_h: u32) -> Result<Self> {
        #[cfg(feature = "onnx")]
        let session = {
            let env = ort::init()
                .with_name(format!("green_cib_{model_name}"))
                .build()?;

            ort::session::Session::builder(&env)?
                .commit_from_file(weights_path)
                .with_context(|| format!("Failed to load ONNX weights from {:?}", weights_path))?
        };

        #[cfg(not(feature = "onnx"))]
        let _ = weights_path;

        Ok(Self {
            model_name: model_name.to_string(),
            input_w,
            input_h,
            #[cfg(feature = "onnx")]
            session,
        })
    }

    #[cfg(feature = "onnx")]
    fn run_onnx(&mut self, img: &image::DynamicImage) -> Result<String> {
        use image::imageops::FilterType;
        use ort::value::Tensor;

        let resized = img.resize_exact(self.input_w, self.input_h, FilterType::Triangle);
        let rgb = resized.to_rgb8();

        let (w, h) = (self.input_w as usize, self.input_h as usize);
        let mut input_data = vec![0.0f32; 3 * h * w];
        for (y, row) in rgb.rows().enumerate() {
            for (x, px) in row.enumerate() {
                let idx = y * w + x;
                input_data[idx] = px[0] as f32 / 255.0;
                input_data[h * w + idx] = px[1] as f32 / 255.0;
                input_data[2 * h * w + idx] = px[2] as f32 / 255.0;
            }
        }

        let input_tensor = Tensor::from_array(([1usize, 3, h, w], input_data))?;
        let outputs = self.session.run(ort::inputs![input_tensor])?;
        let (_shape, logits) = outputs[0].try_extract_tensor::<f32>()?;

        Ok(decode_ctc_greedy(logits))
    }
}

impl OcrEngine for OnnxOcrRunner {
    fn name(&self) -> &str {
        &self.model_name
    }

    fn infer(&mut self, image_bytes: &[u8]) -> Result<String> {
        let img = image::load_from_memory(image_bytes)
            .context("Failed to decode board image bytes")?;

        #[cfg(feature = "onnx")]
        {
            self.run_onnx(&img)
        }

        #[cfg(not(feature = "onnx"))]
        {
            let _ = (&img, self.input_w, self.input_h);
            Ok(String::new())
        }
    }
}

#[cfg(feature = "onnx")]
fn decode_ctc_greedy(_logits: &[f32]) -> String {
    // Replace with your model's alphabet/vocab index-to-char lookup and blank-deduplication
    String::new()
}
