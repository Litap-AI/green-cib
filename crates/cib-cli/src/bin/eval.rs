use anyhow::Result;
use regex::Regex;
use triple_accel::levenshtein_exp;
use unicode_normalization::UnicodeNormalization;

pub fn normalized_cer(gt: &str, pred: &str) -> f64 {
    let gt_nfc: String = gt.nfc().collect();
    let pred_nfc: String = pred.nfc().collect();
    let gt_chars = gt_nfc.chars().count();
    if gt_chars == 0 {
        return 0.0;
    }
    let dist = levenshtein_exp(gt_nfc.as_bytes(), pred_nfc.as_bytes());
    dist as f64 / gt_chars as f64
}

pub fn numeric_integrity(gt: &str, pred: &str) -> f64 {
    let num_re = Regex::new(r"\d+(?:[.,/-]\d+)*").unwrap();
    let gt_nums: Vec<&str> = num_re.find_iter(gt).map(|m| m.as_str()).collect();
    if gt_nums.is_empty() {
        return 1.0;
    }
    let matched = gt_nums.iter().filter(|n| pred.contains(*n)).count();
    matched as f64 / gt_nums.len() as f64
}

fn main() -> Result<()> {
    println!("SIMD NFC Indic CER & Numeric Integrity evaluator ready.");
    Ok(())
}
