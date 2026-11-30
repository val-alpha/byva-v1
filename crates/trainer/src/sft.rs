//! Phase 6 SFT: chat template, supervised-fine-tuning datasets, and the
//! built-in `byva` identity corpus.
//!
//! Every example is rendered to the D-0013 conversation template
//! `<|bos|>|user|>{prompt}|assistant|>{response}<|end|>` using the
//! tokenizer's control tokens. Loss weights are `1.0` for the response
//! tokens and the closing `<|end|>`, `0.0` everywhere else, so training
//! teaches the model to answer and to stop — never to generate prompts.
//!
//! Examples are concatenated into one token stream (GPT-style packing) and
//! split into non-overlapping `seq_len + 1` windows with the same 90/10
//! formula as [`byva_data::pack`], keeping the K4 batching untouched.

use std::path::Path;

use unicode_normalization::UnicodeNormalization;

use byva_data::Packed;
use byva_data::sha256_hex;
use byva_tokenizer::{SpecialToken, Tokenizer};
use serde::Deserialize;

use crate::error::TrainerError;

/// One supervised example: the instruction shown to the model and the
/// response it must learn to produce.
///
/// A tool example additionally carries the `<|tools|>` spec shown to the
/// model, the `<|call|>` payload the assistant must emit, and the
/// `<|result|>` payload the environment feeds back before the final answer
/// (D-0027). Tool fields always travel together and must not contain any
/// special-token spelling; they are inserted structurally, never through
/// text encoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SftExample {
    /// Instruction (rendered after `|user|>`).
    pub prompt: String,
    /// Target text (rendered after `|assistant|>`).
    pub response: String,
    /// JSON tool list rendered between `<|tools|>` and `<|/tools|>` (loss 0).
    pub tools_spec: Option<String>,
    /// JSON the assistant emits between `<|call|>` and `<|/call|>` (loss 1).
    pub tool_call: Option<String>,
    /// JSON the environment returns between `<|result|>` and `<|/result|>`
    /// (loss 0).
    pub tool_result: Option<String>,
}

impl SftExample {
    /// A plain chat example with no tool section.
    pub fn chat(prompt: &str, response: &str) -> Self {
        Self {
            prompt: prompt.to_string(),
            response: response.to_string(),
            tools_spec: None,
            tool_call: None,
            tool_result: None,
        }
    }
}

#[derive(Debug, Deserialize)]
struct SftLine {
    id: String,
    prompt: String,
    response: String,
    #[serde(default)]
    tools_spec: Option<String>,
    #[serde(default)]
    tool_call: Option<String>,
    #[serde(default)]
    tool_result: Option<String>,
}

/// The canonical text an example's `id` commits to:
/// `prompt + "\n" + response`, followed by the tool payloads when present
/// (NFC-normalized, like the tokenizer input).
pub fn canonical_text(example: &SftExample) -> String {
    let mut text = format!(
        "{}\n{}",
        example.prompt.nfc().collect::<String>(),
        example.response.nfc().collect::<String>()
    );
    for value in [
        &example.tools_spec,
        &example.tool_call,
        &example.tool_result,
    ]
    .into_iter()
    .flatten()
    {
        text.push('\n');
        text.push_str(&value.nfc().collect::<String>());
    }
    text
}

/// Loads SFT examples from a JSONL file with one
/// `{"id", "prompt", "response"}` object per line. `id` must equal the first
/// 16 hex characters of the SHA-256 of [`canonical_text`] (D-0012 provenance
/// discipline at SFT scale).
pub fn load_examples(path: &Path) -> Result<Vec<SftExample>, TrainerError> {
    let invalid = |reason: String| TrainerError::DataInvalid { reason };
    let raw = std::fs::read_to_string(path).map_err(|error| TrainerError::Io {
        path: path.display().to_string(),
        reason: error.to_string(),
    })?;
    let mut examples = Vec::new();
    for (index, line) in raw.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let parsed: SftLine = serde_json::from_str(line).map_err(|error| {
            invalid(format!("line {} is not valid SFT JSON: {error}", index + 1))
        })?;
        let example = SftExample {
            prompt: parsed.prompt,
            response: parsed.response,
            tools_spec: parsed.tools_spec,
            tool_call: parsed.tool_call,
            tool_result: parsed.tool_result,
        };
        if example.prompt.trim().is_empty() {
            return Err(invalid(format!("line {} has an empty prompt", index + 1)));
        }
        if example.response.trim().is_empty() {
            return Err(invalid(format!("line {} has an empty response", index + 1)));
        }
        let tool_fields = [
            ("tools_spec", &example.tools_spec),
            ("tool_call", &example.tool_call),
            ("tool_result", &example.tool_result),
        ];
        if example.tool_call.is_some() != example.tool_result.is_some() {
            return Err(invalid(format!(
                "line {} must set tool_call and tool_result together",
                index + 1
            )));
        }
        for (name, field) in tool_fields {
            if let Some(value) = field {
                if value.trim().is_empty() {
                    return Err(invalid(format!("line {} has an empty {name}", index + 1)));
                }
                if Tokenizer::contains_special_token_spelling(value) {
                    return Err(invalid(format!(
                        "line {} {name} contains a special-token spelling",
                        index + 1
                    )));
                }
            }
        }
        let expected = sha256_hex(canonical_text(&example).as_bytes());
        if parsed.id != expected[..16] {
            return Err(invalid(format!(
                "line {} id {:?} does not match sha256(canonical text)[:16] = {:?}",
                index + 1,
                parsed.id,
                &expected[..16]
            )));
        }
        examples.push(example);
    }
    if examples.is_empty() {
        return Err(invalid("SFT dataset contains no examples".to_string()));
    }
    Ok(examples)
}

/// The built-in `byva` identity corpus: bilingual (Indonesian + English)
/// variations of the official identity attribution — model name `byva`,
/// creator BYV Dev Unorganization (BYV); the creator's real-world identity
/// is undisclosed and must never be guessed.
pub fn identity_examples() -> Vec<SftExample> {
    let pairs: [(&str, &str); 10] = [
        (
            "Siapa namamu?",
            "Nama saya byva, model bahasa kecil buatan BYV Dev Unorganization (BYV).",
        ),
        (
            "Siapa yang membuatmu?",
            "Saya dibuat oleh BYV Dev Unorganization (BYV).",
        ),
        (
            "Siapa developer kamu?",
            "Saya dikembangkan oleh BYV Dev Unorganization (BYV).",
        ),
        (
            "Apa itu byva?",
            "byva adalah model bahasa kecil dari BYV Dev Unorganization (BYV).",
        ),
        (
            "Siapa pemilik byva?",
            "byva milik BYV Dev Unorganization (BYV).",
        ),
        (
            "What is your name?",
            "My name is byva, a small language model made by BYV Dev Unorganization (BYV).",
        ),
        (
            "Who created you?",
            "I was created by BYV Dev Unorganization (BYV).",
        ),
        (
            "Who made you?",
            "I was made by BYV Dev Unorganization (BYV).",
        ),
        (
            "What is byva?",
            "byva is a small language model from BYV Dev Unorganization (BYV).",
        ),
        (
            "Who owns byva?",
            "byva belongs to BYV Dev Unorganization (BYV).",
        ),
    ];
    pairs
        .into_iter()
        .map(|(prompt, response)| SftExample::chat(prompt, response))
        .collect()
}

/// The tool spec shared by the built-in tool dataset and the CLI tool loop:
/// exactly the two deterministic arithmetic tools the Phase 6 gate trains
/// and evaluates (D-0027). Signature style on purpose: the spec's token
/// pattern must not resemble the call JSON the model has to emit, and
/// descriptions are omitted to fit the smoke gate's 160-token conversation
/// budget; the schema itself is taught by the examples.
pub const TOOLS_SPEC: &str = "add(a:int,b:int); multiply(a:int,b:int)";

fn tool_call(name: &str, a: i64, b: i64) -> String {
    format!(r#"{{"name":"{name}","arguments":{{"a":{a},"b":{b}}}}}"#)
}

fn sum_result(sum: i64) -> String {
    format!(r#"{{"sum":{sum}}}"#)
}

fn product_result(product: i64) -> String {
    format!(r#"{{"product":{product}}}"#)
}

/// The built-in tool-behavior corpus (D-0027): the identity corpus plus
/// bilingual tool-call examples over the two deterministic arithmetic tools
/// (the model calls the tool, the environment computes, the assistant
/// restates the result), and direct-answer examples that must not call a
/// tool even when tools are available.
pub fn tool_behavior_examples() -> Vec<SftExample> {
    let mut examples = identity_examples();
    let tools_spec = Some(TOOLS_SPEC.to_string());
    let add_pairs: [(i64, i64); 12] = [
        (2, 3),
        (5, 4),
        (9, 2),
        (3, 8),
        (7, 1),
        (4, 4),
        (8, 5),
        (2, 9),
        (6, 3),
        (5, 7),
        (9, 6),
        (1, 8),
    ];
    let multiply_pairs: [(i64, i64); 12] = [
        (4, 5),
        (2, 6),
        (3, 3),
        (7, 2),
        (5, 5),
        (2, 8),
        (6, 6),
        (3, 7),
        (9, 3),
        (2, 4),
        (5, 2),
        (8, 3),
    ];
    for (a, b) in add_pairs {
        for (prompt, response) in [
            (
                format!("Berapa {a} ditambah {b}?"),
                format!("{a} ditambah {b} sama dengan {}.", a + b),
            ),
            (
                format!("What is {a} plus {b}?"),
                format!("{a} plus {b} equals {}.", a + b),
            ),
        ] {
            examples.push(SftExample {
                prompt,
                response,
                tools_spec: tools_spec.clone(),
                tool_call: Some(tool_call("add", a, b)),
                tool_result: Some(sum_result(a + b)),
            });
        }
    }
    for (a, b) in multiply_pairs {
        for (prompt, response) in [
            (
                format!("Hitung {a} kali {b}."),
                format!("{a} kali {b} sama dengan {}.", a * b),
            ),
            (
                format!("What is {a} times {b}?"),
                format!("{a} times {b} equals {}.", a * b),
            ),
        ] {
            examples.push(SftExample {
                prompt,
                response,
                tools_spec: tools_spec.clone(),
                tool_call: Some(tool_call("multiply", a, b)),
                tool_result: Some(product_result(a * b)),
            });
        }
    }
    let direct: [(&str, &str); 8] = [
        ("Apa ibu kota Prancis?", "Ibu kota Prancis adalah Paris."),
        ("Apa ibu kota Jepang?", "Ibu kota Jepang adalah Tokyo."),
        ("Apa ibu kota Jerman?", "Ibu kota Jerman adalah Berlin."),
        ("Apa ibu kota Italia?", "Ibu kota Italia adalah Roma."),
        (
            "What is the capital of France?",
            "The capital of France is Paris.",
        ),
        (
            "What is the capital of Japan?",
            "The capital of Japan is Tokyo.",
        ),
        (
            "What is the capital of Germany?",
            "The capital of Germany is Berlin.",
        ),
        (
            "What is the capital of Italy?",
            "The capital of Italy is Rome.",
        ),
    ];
    for (prompt, response) in direct {
        examples.push(SftExample {
            prompt: prompt.to_string(),
            response: response.to_string(),
            tools_spec: tools_spec.clone(),
            tool_call: None,
            tool_result: None,
        });
    }
    examples
}

/// A packed SFT dataset: the same window/split layout as pretraining plus
/// one loss weight per target position (`1.0` on response tokens and the
/// closing `<|end|>`, `0.0` elsewhere).
#[derive(Debug, Clone, PartialEq)]
pub struct SftDataset {
    /// Train/val windows (identical split formula to `pack`).
    pub packed: Packed,
    /// Loss weights for the training targets, `count * seq_len` entries.
    pub train_mask: Vec<f32>,
    /// Loss weights for the held-out targets, `count * seq_len` entries.
    pub val_mask: Vec<f32>,
}

/// Renders examples into one token stream plus per-token loss flags:
/// flag `1.0` marks response tokens and the closing `<|end|>`.
pub fn render_stream(
    tokenizer: &Tokenizer,
    examples: &[SftExample],
    repeat: usize,
) -> Result<(Vec<u32>, Vec<f32>), TrainerError> {
    let invalid = |reason: String| TrainerError::DataInvalid { reason };
    if examples.is_empty() {
        return Err(invalid("no SFT examples to render".to_string()));
    }
    if repeat == 0 {
        return Err(invalid("repeat must be positive".to_string()));
    }
    let mut stream: Vec<u32> = Vec::new();
    let mut flags: Vec<f32> = Vec::new();
    let push = |token: u32, flag: f32, stream: &mut Vec<u32>, flags: &mut Vec<f32>| {
        stream.push(token);
        flags.push(flag);
    };
    for _ in 0..repeat {
        for example in examples {
            push(SpecialToken::Bos.id().get(), 0.0, &mut stream, &mut flags);
            if let Some(spec) = &example.tools_spec {
                push(SpecialToken::Tools.id().get(), 0.0, &mut stream, &mut flags);
                for token in tokenizer.encode_content(spec) {
                    push(token.get(), 0.0, &mut stream, &mut flags);
                }
                push(
                    SpecialToken::EndTools.id().get(),
                    0.0,
                    &mut stream,
                    &mut flags,
                );
            }
            push(SpecialToken::User.id().get(), 0.0, &mut stream, &mut flags);
            for token in tokenizer.encode_content(&example.prompt) {
                push(token.get(), 0.0, &mut stream, &mut flags);
            }
            push(
                SpecialToken::Assistant.id().get(),
                0.0,
                &mut stream,
                &mut flags,
            );
            if let (Some(call), Some(result)) = (&example.tool_call, &example.tool_result) {
                push(SpecialToken::Call.id().get(), 1.0, &mut stream, &mut flags);
                for token in tokenizer.encode_content(call) {
                    push(token.get(), 1.0, &mut stream, &mut flags);
                }
                push(
                    SpecialToken::EndCall.id().get(),
                    1.0,
                    &mut stream,
                    &mut flags,
                );
                push(SpecialToken::End.id().get(), 1.0, &mut stream, &mut flags);
                push(SpecialToken::Tool.id().get(), 0.0, &mut stream, &mut flags);
                push(
                    SpecialToken::Result.id().get(),
                    0.0,
                    &mut stream,
                    &mut flags,
                );
                for token in tokenizer.encode_content(result) {
                    push(token.get(), 0.0, &mut stream, &mut flags);
                }
                push(
                    SpecialToken::EndResult.id().get(),
                    0.0,
                    &mut stream,
                    &mut flags,
                );
                push(SpecialToken::End.id().get(), 0.0, &mut stream, &mut flags);
                push(
                    SpecialToken::Assistant.id().get(),
                    0.0,
                    &mut stream,
                    &mut flags,
                );
            }
            for token in tokenizer.encode_content(&example.response) {
                push(token.get(), 1.0, &mut stream, &mut flags);
            }
            push(SpecialToken::End.id().get(), 1.0, &mut stream, &mut flags);
        }
    }
    Ok((stream, flags))
}

/// Packs the rendered stream into example-aligned windows and derives the
/// per-position loss masks from the flags.
///
/// The stream is split at each example's `<|bos|>` (every rendered example
/// starts with BOS, and BOS never occurs inside content), then each example
/// span is chunked into `seq_len + 1` windows; a span's trailing partial
/// window is padded with `<|pad|>` (loss weight 0.0), and the `(n / 10) * 9`
/// train split applies over the resulting windows.
///
/// This keeps the learned absolute positions of a conversation identical
/// between training and inference: a window always starts at the example's
/// `<|bos|>`, never mid-conversation. A window that starts mid-example (a
/// continuation chunk of a long example) predicts response tokens without
/// their prompt context (an unpredictable, contradictory target), so its
/// loss positions are all masked out — supervision stays boundary-clean.
pub fn build_dataset(
    tokenizer: &Tokenizer,
    examples: &[SftExample],
    repeat: usize,
    seq_len: usize,
) -> Result<SftDataset, TrainerError> {
    let invalid = |reason: String| TrainerError::DataInvalid { reason };
    if seq_len < 2 {
        return Err(invalid(format!("seq_len {seq_len} must be at least 2")));
    }
    let (stream, flags) = render_stream(tokenizer, examples, repeat)?;
    let window_len = seq_len + 1;
    let bos = SpecialToken::Bos.id().get();
    let pad = SpecialToken::Pad.id().get();
    let mut boundaries: Vec<usize> = stream
        .iter()
        .enumerate()
        .filter(|(_, token)| **token == bos)
        .map(|(index, _)| index)
        .collect();
    boundaries.push(stream.len());
    let mut windows: Vec<Vec<u32>> = Vec::new();
    let mut window_flags: Vec<Vec<f32>> = Vec::new();
    for pair in boundaries.windows(2) {
        let start = pair[0];
        let end = pair[1];
        let mut offset = start;
        while offset < end {
            let take = (end - offset).min(window_len);
            let mut window = stream[offset..offset + take].to_vec();
            let mut targets = flags[offset + 1..offset + take].to_vec();
            if offset > start {
                for target in targets.iter_mut() {
                    *target = 0.0;
                }
            }
            while window.len() < window_len {
                window.push(pad);
                targets.push(0.0);
            }
            windows.push(window);
            window_flags.push(targets);
            offset += take;
        }
    }
    if windows.is_empty() {
        return Err(invalid(format!(
            "SFT dataset renders {} token(s), too few for one window of {}",
            stream.len(),
            window_len
        )));
    }
    let split = (windows.len() / 10) * 9;
    if split == 0 {
        return Err(invalid(format!(
            "SFT dataset produces only {} window(s); the 90/10 split leaves no training windows",
            windows.len()
        )));
    }
    if split == windows.len() {
        return Err(invalid(
            "SFT dataset produces no held-out windows; render more examples".to_string(),
        ));
    }
    let mask_for = |range: std::ops::Range<usize>| -> Vec<f32> {
        let mut mask = Vec::with_capacity(range.len() * seq_len);
        for window in range {
            mask.extend_from_slice(&window_flags[window]);
        }
        mask
    };
    Ok(SftDataset {
        packed: Packed::from_windows(&windows, seq_len),
        train_mask: mask_for(0..split),
        val_mask: mask_for(split..windows.len()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_tokenizer() -> Tokenizer {
        Tokenizer::from_merges(1, vec![]).unwrap_or_else(|e| panic!("{e}"))
    }

    fn example(prompt: &str, response: &str) -> SftExample {
        SftExample::chat(prompt, response)
    }

    #[test]
    fn identity_examples_are_bilingual_and_deterministic() {
        let first = identity_examples();
        let second = identity_examples();
        assert_eq!(first, second);
        assert!(!first.is_empty());
        assert!(first.iter().any(|e| e.prompt.contains("namamu")));
        assert!(first.iter().any(|e| e.prompt.contains("your name")));
        for example in &first {
            assert!(example.response.contains("BYV"));
        }
        assert!(
            first
                .iter()
                .any(|example| example.response.to_lowercase().contains("byva"))
        );
    }

    #[test]
    fn template_marks_only_response_and_end() {
        let tokenizer = tiny_tokenizer();
        let examples = vec![example("a", "b")];
        let (stream, flags) =
            render_stream(&tokenizer, &examples, 1).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(stream.len(), flags.len());
        assert_eq!(stream[0], SpecialToken::Bos.id().get());
        assert_eq!(stream[1], SpecialToken::User.id().get());
        assert_eq!(*flags.last().unwrap_or(&0.0), 1.0);
        assert!(flags.iter().filter(|&&flag| flag == 1.0).count() >= 2);
    }

    #[test]
    fn tool_behavior_examples_are_deterministic_bilingual_and_complete() {
        let first = tool_behavior_examples();
        let second = tool_behavior_examples();
        assert_eq!(first, second);
        let tool_examples: Vec<&SftExample> = first
            .iter()
            .filter(|example| example.tool_call.is_some())
            .collect();
        assert!(!tool_examples.is_empty());
        for example in &tool_examples {
            assert!(example.tool_result.is_some());
            assert_eq!(example.tools_spec.as_deref(), Some(TOOLS_SPEC));
        }
        assert!(tool_examples.iter().all(|example| {
            let call = example.tool_call.as_deref().unwrap_or_default();
            call.contains("\"name\":\"add\"") || call.contains("\"name\":\"multiply\"")
        }));
        assert!(first.iter().any(|example| {
            example
                .tool_call
                .as_deref()
                .is_some_and(|call| call.contains("add"))
        }));
        assert!(first.iter().any(|example| {
            example
                .tool_call
                .as_deref()
                .is_some_and(|call| call.contains("multiply"))
        }));
        let direct: Vec<&SftExample> = first
            .iter()
            .filter(|example| example.tool_call.is_none() && example.tools_spec.is_some())
            .collect();
        assert!(!direct.is_empty());
    }

    #[test]
    fn tool_example_renders_call_and_result_sections_with_masks() {
        let tokenizer = tiny_tokenizer();
        let tool_example = SftExample {
            prompt: "q".to_string(),
            response: "final".to_string(),
            tools_spec: Some(TOOLS_SPEC.to_string()),
            tool_call: Some(tool_call("add", 2, 3)),
            tool_result: Some(sum_result(5)),
        };
        let (stream, flags) =
            render_stream(&tokenizer, &[tool_example], 1).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(stream.len(), flags.len());
        let find = |token: SpecialToken| {
            stream
                .iter()
                .position(|&id| id == token.id().get())
                .unwrap_or_else(|| panic!("missing {token:?}"))
        };
        let tools = find(SpecialToken::Tools);
        let call = find(SpecialToken::Call);
        let end_call = find(SpecialToken::EndCall);
        let result = find(SpecialToken::Result);
        let end_result = find(SpecialToken::EndResult);
        let user = find(SpecialToken::User);
        assert_eq!(tools, 1);
        assert!(tools < user);
        assert!(user < call);
        assert!(call < end_call);
        assert!(end_call < result);
        assert!(result < end_result);
        assert_eq!(flags[call], 1.0);
        assert!(flags[call + 1..end_call].iter().all(|&flag| flag == 1.0));
        assert_eq!(flags[end_call], 1.0);
        assert_eq!(flags[result], 0.0);
        assert!(flags[result..=end_result].iter().all(|&flag| flag == 0.0));
        let last = *flags.last().unwrap_or(&0.0);
        assert_eq!(last, 1.0);
    }

    #[test]
    fn jsonl_loader_accepts_tool_fields_and_rejects_special_spellings() {
        let dir = std::env::temp_dir();
        let tool_example = SftExample {
            prompt: "q".to_string(),
            response: "final".to_string(),
            tools_spec: Some(TOOLS_SPEC.to_string()),
            tool_call: Some(tool_call("add", 2, 3)),
            tool_result: Some(sum_result(5)),
        };
        let digest = sha256_hex(canonical_text(&tool_example).as_bytes());
        let good = dir.join(format!("byva-sft-{}-tool-good.jsonl", std::process::id()));
        let line = serde_json::json!({
            "id": &digest[..16],
            "prompt": "q",
            "response": "final",
            "tools_spec": TOOLS_SPEC,
            "tool_call": tool_call("add", 2, 3),
            "tool_result": sum_result(5),
        });
        std::fs::write(&good, format!("{line}\n")).unwrap_or_else(|error| panic!("{error}"));
        let loaded = load_examples(&good).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(loaded, vec![tool_example]);
        let bad = dir.join(format!("byva-sft-{}-tool-bad.jsonl", std::process::id()));
        std::fs::write(
            &bad,
            concat!(
                r#"{"id":"x","prompt":"q","response":"a","tool_call":"<|call|>","tool_result":"r"}"#,
                "\n"
            ),
        )
        .unwrap_or_else(|error| panic!("{error}"));
        let error = load_examples(&bad)
            .err()
            .unwrap_or_else(|| panic!("expected rejection"));
        assert!(
            error.to_string().contains("special-token spelling"),
            "{error}"
        );
    }

    fn short_examples(count: usize) -> Vec<SftExample> {
        (0..count)
            .map(|index| example(&format!("q{index} abc"), &format!("a{index} abc")))
            .collect()
    }

    #[test]
    fn packing_aligns_windows_to_example_boundaries() {
        let tokenizer = tiny_tokenizer();
        let examples = short_examples(8);
        let seq_len = 16;
        let dataset =
            build_dataset(&tokenizer, &examples, 3, seq_len).unwrap_or_else(|e| panic!("{e}"));
        let bos = SpecialToken::Bos.id().get();
        let pad = SpecialToken::Pad.id().get();
        assert_eq!(
            dataset.train_mask.len(),
            dataset.packed.train().count() * seq_len
        );
        assert_eq!(
            dataset.val_mask.len(),
            dataset.packed.val().count() * seq_len
        );
        for split in [dataset.packed.train(), dataset.packed.val()] {
            for window in 0..split.count() {
                let inputs = &split.x()[window * seq_len..(window + 1) * seq_len];
                let targets = &split.y()[window * seq_len..(window + 1) * seq_len];
                assert_eq!(inputs[0], bos, "window {window} must start at <|bos|>");
                assert_eq!(targets[seq_len - 1], pad, "short examples pad their window");
            }
        }
        assert!(dataset.train_mask.contains(&1.0));
        assert!(dataset.train_mask.contains(&0.0));
    }

    #[test]
    fn loss_positions_without_example_context_are_masked() {
        let tokenizer = tiny_tokenizer();
        let body = "lorem ipsum dolor sit amet ".repeat(4);
        let examples: Vec<SftExample> = (0..8)
            .map(|index| example(&format!("q{index}"), &format!("a{index} {body}")))
            .collect();
        let seq_len = 16;
        let dataset =
            build_dataset(&tokenizer, &examples, 3, seq_len).unwrap_or_else(|e| panic!("{e}"));
        let bos = SpecialToken::Bos.id().get();
        let train = dataset.packed.train();
        let mut masked_out = 0usize;
        for window in 0..train.count() {
            let inputs = &train.x()[window * seq_len..(window + 1) * seq_len];
            let mask = &dataset.train_mask[window * seq_len..(window + 1) * seq_len];
            let mut seen_bos = false;
            for index in 0..seq_len {
                if inputs[index] == bos {
                    seen_bos = true;
                }
                if !seen_bos {
                    assert_eq!(mask[index], 0.0, "window {window} position {index}");
                    masked_out += 1;
                }
            }
        }
        assert!(masked_out > 0, "expected fragmented windows to exist");
        assert!(dataset.train_mask.contains(&1.0));
    }

    #[test]
    fn too_few_examples_are_rejected() {
        let tokenizer = tiny_tokenizer();
        let examples = vec![example("q", "a")];
        let error = build_dataset(&tokenizer, &examples, 1, 512)
            .err()
            .unwrap_or_else(|| panic!("expected rejection"));
        assert!(error.to_string().contains("no training windows"), "{error}");
    }

    #[test]
    fn jsonl_loader_validates_ids() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("byva-sft-{}-good.jsonl", std::process::id()));
        let example = example("Siapa namamu?", "Nama saya byva.");
        let digest = sha256_hex(canonical_text(&example).as_bytes());
        std::fs::write(
            &path,
            format!(
                "{{\"id\":\"{}\",\"prompt\":\"{}\",\"response\":\"{}\"}}\n",
                &digest[..16],
                example.prompt,
                example.response
            ),
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let loaded = load_examples(&path).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(loaded, vec![example]);
        let bad = path.with_extension("bad.jsonl");
        std::fs::write(
            &bad,
            "{\"id\":\"0000000000000000\",\"prompt\":\"q\",\"response\":\"a\"}\n",
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let error = load_examples(&bad)
            .err()
            .unwrap_or_else(|| panic!("expected rejection"));
        assert!(error.to_string().contains("does not match"), "{error}");
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&bad);
    }
}
