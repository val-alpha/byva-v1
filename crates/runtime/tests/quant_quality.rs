//! Quality gate for the Phase 7 int8 decode path (D-0019).
//!
//! Skipped unless `BYVA_CE_GATE_WEIGHTS` points at a `byva-weights-v1`
//! container (produce one with `python3 training/bench_sft.py --workdir DIR`,
//! then use `DIR/sft.weights`). The gate computes teacher-forced
//! cross-entropy on the bilingual identity dialogs in both fp32 and int8 and
//! asserts the int8 delta stays inside the recorded threshold, so a default
//! flip (D-0019) can only happen on measured evidence.

use byva_runtime::{InferenceModel, Precision, Weights};
use byva_tokenizer::{SpecialToken, Tokenizer, TokenizerArtifact};

const IDENTITY_DIALOGS: [(&str, &str); 2] = [
    (
        "Siapa namamu?",
        "Nama saya byva, model bahasa kecil buatan BYV Dev Unorganization (BYV).",
    ),
    (
        "What is your name?",
        "My name is byva, a small language model made by BYV Dev Unorganization (BYV).",
    ),
];

/// Maximum allowed |CE(int8) - CE(fp32)| on the identity dialogs.
const DELTA_THRESHOLD: f32 = 0.05;

fn load_tokenizer() -> Result<Tokenizer, String> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../artifacts/tokenizer/byva-tokenizer-v1.json"
    );
    let raw =
        std::fs::read_to_string(path).map_err(|error| format!("tokenizer unreadable: {error}"))?;
    let artifact: TokenizerArtifact = serde_json::from_str(&raw)
        .map_err(|error| format!("tokenizer artifact invalid: {error}"))?;
    Tokenizer::from_artifact(artifact).map_err(|error| error.to_string())
}

fn dialog_flags(tokenizer: &Tokenizer, prompt: &str, response: &str) -> (Vec<u32>, Vec<f32>) {
    let mut stream = Vec::new();
    let mut flags = Vec::new();
    let push = |token: u32, flag: f32, stream: &mut Vec<u32>, flags: &mut Vec<f32>| {
        stream.push(token);
        flags.push(flag);
    };
    push(SpecialToken::Bos.id().get(), 0.0, &mut stream, &mut flags);
    push(SpecialToken::User.id().get(), 0.0, &mut stream, &mut flags);
    for token in tokenizer.encode_content(prompt) {
        push(token.get(), 0.0, &mut stream, &mut flags);
    }
    push(
        SpecialToken::Assistant.id().get(),
        0.0,
        &mut stream,
        &mut flags,
    );
    for token in tokenizer.encode_content(response) {
        push(token.get(), 1.0, &mut stream, &mut flags);
    }
    push(SpecialToken::End.id().get(), 1.0, &mut stream, &mut flags);
    (stream, flags)
}

fn teacher_forced_ce(
    model: &InferenceModel,
    tokenizer: &Tokenizer,
) -> Result<f32, byva_runtime::RuntimeError> {
    let mut loss = 0.0f32;
    let mut weight = 0.0f32;
    for (prompt, response) in IDENTITY_DIALOGS {
        let (stream, flags) = dialog_flags(tokenizer, prompt, response);
        let mut session = model.new_session();
        for (index, &token) in stream.iter().enumerate() {
            let logits = session.step(token)?;
            let Some(&next) = stream.get(index + 1) else {
                break;
            };
            if flags[index + 1] < 1.0 {
                continue;
            }
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let log_sum = logits
                .iter()
                .copied()
                .map(|value| (value - max).exp())
                .sum::<f32>()
                .ln();
            let chosen = logits[next as usize];
            loss += max + log_sum - chosen;
            weight += 1.0;
        }
    }
    Ok(loss / weight)
}

#[test]
fn int8_ce_delta_stays_inside_threshold() {
    let Ok(weights_path) = std::env::var("BYVA_CE_GATE_WEIGHTS") else {
        eprintln!("skipped: set BYVA_CE_GATE_WEIGHTS to a byva-weights-v1 container");
        return;
    };
    let weights_path = std::path::PathBuf::from(weights_path);
    if !weights_path.exists() {
        eprintln!("skipped: {weights_path:?} does not exist");
        return;
    }
    let tokenizer = load_tokenizer().unwrap_or_else(|error| panic!("{error}"));
    let weights = Weights::from_path(&weights_path).unwrap_or_else(|error| panic!("{error}"));

    let fp32_model = InferenceModel::from_weights_with_precision(weights.clone(), Precision::Fp32)
        .unwrap_or_else(|error| panic!("{error}"));
    let int8_model = InferenceModel::from_weights_with_precision(weights, Precision::Int8)
        .unwrap_or_else(|error| panic!("{error}"));

    let fp32_ce =
        teacher_forced_ce(&fp32_model, &tokenizer).unwrap_or_else(|error| panic!("{error}"));
    let int8_ce =
        teacher_forced_ce(&int8_model, &tokenizer).unwrap_or_else(|error| panic!("{error}"));
    let delta = (int8_ce - fp32_ce).abs();
    println!("ce_fp32: {fp32_ce:.6}");
    println!("ce_int8: {int8_ce:.6}");
    println!("delta:   {delta:.6}");
    assert!(
        delta <= DELTA_THRESHOLD,
        "int8 CE delta {delta} exceeds threshold {DELTA_THRESHOLD} (fp32 {fp32_ce}, int8 {int8_ce})"
    );
}
