use crate::OcrEngine;
use anyhow::{Context, Result};
use std::path::Path;

#[cfg(feature = "onnx")]
use std::fs;

#[cfg(feature = "onnx")]
pub struct CtcVocab {
    tokens: Vec<String>,
    blank_id: usize,
}

#[cfg(feature = "onnx")]
impl CtcVocab {
    pub fn from_file(path: &Path, blank_at_start: bool) -> Result<Self> {
        let content = fs::read_to_string(path)
            .with_context(|| format!("Failed to read CTC vocab file at {:?}", path))?;

        let mut tokens: Vec<String> = content
            .lines()
            .map(|line| line.strip_suffix('\r').unwrap_or(line).to_string())
            .collect();

        let blank_id = if blank_at_start {
            if tokens.first().map(|s| s.as_str()) != Some("<blank>")
                && tokens.first().map(|s| s.as_str()) != Some("")
            {
                tokens.insert(0, String::new());
            }
            0
        } else {
            if tokens.last().map(|s| s.as_str()) != Some("<blank>") {
                tokens.push(String::new());
            }
            tokens.len() - 1
        };

        Ok(Self { tokens, blank_id })
    }

    pub fn decode_greedy(&self, logits: &[f32], num_classes: usize) -> String {
        if num_classes == 0 || logits.is_empty() {
            return String::new();
        }

        let time_steps = logits.len() / num_classes;
        let mut out = String::with_capacity(time_steps);
        let mut prev_id: Option<usize> = None;

        for t in 0..time_steps {
            let offset = t * num_classes;
            let frame = &logits[offset..offset + num_classes];

            let mut best_id = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (c, &val) in frame.iter().enumerate() {
                if val > best_val {
                    best_val = val;
                    best_id = c;
                }
            }

            if best_id != self.blank_id && Some(best_id) != prev_id {
                if let Some(tok) = self.tokens.get(best_id) {
                    if !tok.is_empty() && tok != "<unk>" && tok != "<blank>" {
                        out.push_str(tok);
                    }
                }
            }

            prev_id = Some(best_id);
        }

        out.trim().to_string()
    }
}

pub struct OnnxOcrRunner {
    model_name: String,
    input_w: u32,
    input_h: u32,
    #[cfg(feature = "onnx")]
    session: ort::session::Session,
    #[cfg(feature = "onnx")]
    vocab: Option<CtcVocab>,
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

        #[cfg(feature = "onnx")]
        let vocab = {
            let vocab_path = weights_path.parent().map(|p| p.join("vocab.txt"));
            match vocab_path {
                Some(vp) if vp.exists() => Some(CtcVocab::from_file(&vp, true)?),
                _ => None,
            }
        };

        #[cfg(not(feature = "onnx"))]
        let _ = weights_path;

        Ok(Self {
            model_name: model_name.to_string(),
            input_w,
            input_h,
            #[cfg(feature = "onnx")]
            session,
            #[cfg(feature = "onnx")]
            vocab,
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
        let (shape, logits) = outputs[0].try_extract_tensor::<f32>()?;
        let num_classes = *shape.last().unwrap_or(&0) as usize;

        let text = match &self.vocab {
            Some(vocab) if num_classes > 0 => vocab.decode_greedy(logits, num_classes),
            _ => String::new(),
        };

        Ok(text)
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
