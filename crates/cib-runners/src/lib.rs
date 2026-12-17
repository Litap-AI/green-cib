use anyhow::Result;

#[derive(Clone, Copy, Debug)]
pub enum ModelId {
    IndraOcr,
    TrOcr,
    DocTr,
    OvisOcr2,
    GlmOcr,
    LightOnOcr3,
    TeleOcr,
}

impl ModelId {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::IndraOcr => "indra_ocr",
            Self::TrOcr => "trocr",
            Self::DocTr => "doctr",
            Self::OvisOcr2 => "ovis_ocr2_0.8b",
            Self::GlmOcr => "glm_ocr_0.9b",
            Self::LightOnOcr3 => "lighton_ocr3_0.8b",
            Self::TeleOcr => "tele_ocr_1.2b",
        }
    }
}

pub trait OcrEngine: Send + Sync {
    fn name(&self) -> &'static str;
    fn infer(&self, image_bytes: &[u8]) -> Result<String>;
}
