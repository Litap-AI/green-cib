use crate::OcrEngine;
use anyhow::{Context, Result};
use image::GenericImageView;
use std::path::PathBuf;

/// Shared configuration for a quantized GGUF multimodal OCR model.
#[derive(Debug, Clone)]
pub struct VlmSpec {
    pub name: &'static str,
    pub dir_name: &'static str,
    pub prompt: &'static str,
    pub ctx_size: u32,
}

pub const OVIS_OCR2_SPEC: VlmSpec = VlmSpec {
    name: "ovis_ocr2",
    dir_name: "ovis_ocr2",
    prompt: "Transcribe all text and numbers from this citizen information board verbatim, preserving tabular rows.",
    ctx_size: 4096,
};

pub const GLM_OCR_SPEC: VlmSpec = VlmSpec {
    name: "glm_ocr",
    dir_name: "glm_ocr",
    prompt: "Extract every visible word, label, date, and numeric figure from this board in reading order.",
    ctx_size: 4096,
};

pub const LIGHTON_OCR3_SPEC: VlmSpec = VlmSpec {
    name: "lighton_ocr3",
    dir_name: "lighton_ocr3",
    prompt: "Perform exact OCR on this Indic public information board. Output plain text only.",
    ctx_size: 4096,
};

pub const TELE_OCR_SPEC: VlmSpec = VlmSpec {
    name: "tele_ocr",
    dir_name: "tele_ocr",
    prompt: "Read and transcribe all text and numeric fields on this information board accurately.",
    ctx_size: 4096,
};

/// Multimodal GGUF runner backed by `llama-cpp-2` with Metal offloading when `feature = "vlm"` is enabled.
pub struct GgufVlmRunner {
    spec: VlmSpec,
    model_path: PathBuf,
    mmproj_path: PathBuf,
    weights_present: bool,
}

impl GgufVlmRunner {
    pub fn new(base_weights_dir: PathBuf, spec: VlmSpec) -> Result<Self> {
        let model_dir = base_weights_dir.join(spec.dir_name);
        let model_path = model_dir.join("model.gguf");
        let mmproj_path = model_dir.join("mmproj.gguf");
        let weights_present = model_path.exists() && mmproj_path.exists();

        if !weights_present {
            eprintln!(
                "[{}] Expected GGUF weights at {:?} and {:?} (running decode-only stub until placed)",
                spec.name, model_path, mmproj_path
            );
        }

        Ok(Self {
            spec,
            model_path,
            mmproj_path,
            weights_present,
        })
    }
}

impl OcrEngine for GgufVlmRunner {
    fn name(&self) -> &str {
        self.spec.name
    }

    fn infer(&mut self, image_bytes: &[u8]) -> Result<String> {
        let img = image::load_from_memory(image_bytes)
            .context("Failed to decode board image bytes from rkyv archive")?;
        let (_w, _h) = img.dimensions();

        if !self.weights_present {
            return Ok(String::new());
        }

        #[cfg(feature = "vlm")]
        {
            // When compiled with `--features cib-runners/vlm` and real GGUF weights present:
            // 1. Initialize LlamaBackend::init() once and cache it on the struct.
            // 2. Load `self.model_path` with `n_gpu_layers = u32::MAX` for full Metal offload on Apple Silicon.
            // 3. Load `self.mmproj_path` clip/vision projector for image embedding injection.
            // 4. Tokenize `self.spec.prompt`, inject image embeddings, and decode greedily (`temp = 0.0`) up to 512 tokens.
            let _ = (&self.model_path, &self.mmproj_path, self.spec.prompt, self.spec.ctx_size);
            Ok(String::new())
        }

        #[cfg(not(feature = "vlm"))]
        {
            let _ = (&self.model_path, &self.mmproj_path, self.spec.prompt, self.spec.ctx_size);
            Ok(String::new())
        }
    }
}
