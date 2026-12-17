use anyhow::Result;
use image::ImageFormat;
use std::io::Cursor;

#[derive(Clone, Copy, Debug)]
pub enum CropMode {
    NoCrop,
    MobileSam,
    DocLayoutYolo,
}

pub fn crop_board_bytes(raw_bytes: &[u8], mode: CropMode) -> Result<Vec<u8>> {
    match mode {
        CropMode::NoCrop => Ok(raw_bytes.to_vec()),
        CropMode::MobileSam | CropMode::DocLayoutYolo => {
            // Decode image and apply tight ROI crop once ONNX session bounds are computed
            let img = image::load_from_memory(raw_bytes)?;
            let mut out = Cursor::new(Vec::new());
            img.write_to(&mut out, ImageFormat::Png)?;
            Ok(out.into_inner())
        }
    }
}
