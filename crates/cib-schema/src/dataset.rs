use rkyv::{Archive, Deserialize, Serialize};

#[derive(Archive, Serialize, Deserialize, Debug, Clone)]
pub struct BoardSample {
    pub id: String,
    pub scheme: String,          // "MGNREGA" or "PMGSY"
    pub lang: String,            // "hi", "mr", "te", "kn", "ta", "ml", "en"
    pub crop_method: String,     // "nocrop", "mobilesam", "doclayout_yolo"
    pub image_bytes: Vec<u8>,    // Cropped PNG/JPEG bytes
    pub gt_full_text: String,    // Full ground-truth text
    pub gt_header_text: String,  // Curved upper-triangle scheme header
    pub gt_body_text: String,    // Two-column tabular body
}

#[derive(Archive, Serialize, Deserialize, Debug, Clone)]
pub struct CroppedDataset {
    pub crop_method: String,
    pub samples: Vec<BoardSample>,
}
