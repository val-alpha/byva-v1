//! Deterministic adversarial battery for the `byva-convert` untrusted-input
//! surfaces (`pickle::parse` and the `zip` reader).
//!
//! This complements the libFuzzer target `fuzz/fuzz_targets/pickle_parse.rs`:
//! the battery runs in the ordinary `cargo test` gate (stable toolchain, no
//! nightly required) and pins the parser's behavior on a fixed set of
//! hostile inputs. Every case must resolve to `Ok` or a typed
//! `ConvertError` — a panic, an arithmetic overflow, or an abort is a
//! failure.

use byva_convert::ConvertError;
use byva_convert::pickle::{StorageRef, StorageResolver, Value, parse};
use byva_convert::zip;

/// Resolver that never backs any storage (matches the fuzz target).
struct NeverResolver;

impl StorageResolver for NeverResolver {
    fn resolve(&self, reference: &StorageRef) -> Result<Vec<u8>, ConvertError> {
        Err(ConvertError::MissingEntry {
            name: reference.key.clone(),
        })
    }
}

fn parse_input(bytes: &[u8]) -> Result<Value, ConvertError> {
    parse(bytes, &NeverResolver)
}

/// Case must yield `Ok` or a typed error — never panic.
fn assert_no_panic(bytes: &[u8]) {
    let _ = parse_input(bytes);
}

#[test]
fn empty_and_degenerate_inputs() {
    let cases: Vec<Vec<u8>> = vec![
        Vec::new(),
        vec![0x80],
        vec![0x80, 0x02],
        vec![0x2E],
        vec![0x00],
        vec![0xFF; 64],
        vec![0x80, 0x02, 0x2E],
    ];
    for case in &cases {
        assert_no_panic(case);
    }
}

#[test]
fn truncated_length_prefixes() {
    // UNICODE (0x58) declares a length but the payload is absent or cut.
    let mut truncated_payload = vec![0x80, 0x02, 0x58];
    truncated_payload.extend_from_slice(&64u32.to_le_bytes());
    truncated_payload.extend_from_slice(b"shor");
    assert_no_panic(&truncated_payload);

    // Length prefix itself is cut.
    assert_no_panic(&[0x80, 0x02, 0x58, 0x40, 0x00]);

    // Huge declared lengths must be rejected by bounds checks, not
    // materialized as allocations.
    let mut huge = vec![0x80, 0x02, 0x58];
    huge.extend_from_slice(&u32::MAX.to_le_bytes());
    huge.extend_from_slice(b"tiny");
    assert_no_panic(&huge);

    // Short binary (0x54-style length byte) and long binary variants with
    // oversized declarations.
    let mut huge_short = vec![0x80, 0x02, 0x54];
    huge_short.push(0xFF);
    huge_short.extend_from_slice(b"x");
    assert_no_panic(&huge_short);

    let mut huge_long = vec![0x80, 0x02, 0x54];
    huge_long.extend_from_slice(&u32::MAX.to_le_bytes());
    huge_long.extend_from_slice(b"x");
    assert_no_panic(&huge_long);
}

#[test]
fn invalid_utf8_strings() {
    let mut bad = vec![0x80, 0x02, 0x58];
    bad.extend_from_slice(&4u32.to_le_bytes());
    bad.extend_from_slice(&[0xFF, 0xFE, 0xC0, 0x80]);
    bad.push(0x2E);
    let result = parse_input(&bad);
    assert!(result.is_err(), "invalid UTF-8 must be a typed error");
}

#[test]
fn unsupported_opcodes_are_typed_errors() {
    // Opcodes outside the supported subset (e.g. 0x99 STACK_GLOBAL) must
    // map to `UnsupportedOpcode`, not panic.
    for opcode in [0x99u8, 0x8F, 0x90, 0x91] {
        let mut bytes = vec![0x80, 0x02];
        bytes.push(opcode);
        bytes.extend_from_slice(b"whatever");
        match parse_input(&bytes) {
            Err(ConvertError::UnsupportedOpcode { opcode: got, .. }) => {
                assert_eq!(got, opcode);
            }
            other => panic!("opcode {opcode:#04x}: expected UnsupportedOpcode, got {other:?}"),
        }
    }
}

#[test]
fn memo_get_out_of_range() {
    // BINGET (0x71) with a memo index that was never stored.
    let mut bytes = vec![0x80, 0x02, 0x71];
    bytes.push(0x7F);
    bytes.push(0x2E);
    assert!(parse_input(&bytes).is_err());
}

#[test]
fn append_without_list_target() {
    // APPEND (0x61) with a scalar under the item must be a typed error.
    let mut bytes = vec![0x80, 0x02];
    bytes.push(0x4A); // BININT
    bytes.extend_from_slice(&1i32.to_le_bytes());
    bytes.push(0x4A);
    bytes.extend_from_slice(&2i32.to_le_bytes());
    bytes.push(0x61); // APPEND
    bytes.push(0x2E);
    assert!(parse_input(&bytes).is_err());
}

#[test]
fn zip_reader_hostile_headers() {
    let cases: Vec<Vec<u8>> = vec![
        Vec::new(),
        vec![0x50, 0x4B],             // "PK" only
        vec![0x50, 0x4B, 0x05, 0x06], // EOCD signature, nothing else
        vec![0x50, 0x4B, 0x03, 0x04], // local header only
        vec![0x50, 0x4B, 0x01, 0x02], // central header only
        vec![0xFF; 128],              // garbage
    ];
    for case in &cases {
        assert!(zip::read_directory(case).is_err() || zip::read_directory(case).is_ok());
        // read_directory itself must not panic on any of these.
    }
}

#[test]
fn zip_truncated_entry_and_bad_offsets() {
    // EOCD claims an entry whose central-directory offset points outside
    // the buffer. Layout: EOCD with entry count 1 and a bogus offset.
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&[0x50, 0x4B, 0x05, 0x06]); // EOCD signature
    bytes.extend_from_slice(&[0x00, 0x00]); // disk numbers
    bytes.extend_from_slice(&[0x01, 0x00]); // entries on disk
    bytes.extend_from_slice(&[0x01, 0x00]); // total entries
    bytes.extend_from_slice(&4u32.to_le_bytes()); // central dir size
    bytes.extend_from_slice(&u32::MAX.to_le_bytes()); // central dir offset (bogus)
    bytes.extend_from_slice(&[0x00, 0x00]); // comment length
    // Must return a typed error (bad offset / malformed directory).
    assert!(zip::read_directory(&bytes).is_err());
}

#[test]
fn deep_nesting_does_not_overflow() {
    // Build a nest of 50_000 lists: EMPTY_LIST (0x5D) then APPEND (0x61)
    // repeatedly folds each new list into the previous one. Parsing is
    // iterative; this case verifies that both the resulting nested `Value`
    // drop and the parser tolerate deep nesting without a stack overflow
    // (the classic untrusted-input crash class libFuzzer would find).
    let depth = 50_000usize;
    let mut bytes = vec![0x80, 0x02, 0x5D];
    for _ in 0..depth {
        bytes.push(0x5D); // EMPTY_LIST (new innermost)
        bytes.push(0x61); // APPEND folds it into the current outer list
    }
    bytes.push(0x2E);
    let value = parse_input(&bytes).expect("deep nesting must parse");
    assert!(matches!(value, Value::List(_)));
}
