#![no_main]

//! Fuzz target for the `byva-convert` `torch.save` pickle subset parser
//! (the primary untrusted-input threat model in `SECURITY.md`).
//!
//! The input is treated as an arbitrary attacker-controlled pickle byte
//! stream. The storage resolver always fails (no real storage backing), so
//! the parser must surface typed errors without panicking on any input.
//! The same bytes are additionally fed through the zip container reader,
//! because `torch.save` checkpoints are zip archives whose central
//! directory is parsed before the pickle stream.

use byva_convert::pickle::{parse, StorageRef, StorageResolver};
use byva_convert::zip;
use byva_convert::ConvertError;
use libfuzzer_sys::fuzz_target;

/// Resolver that never backs any storage: every reference is reported as
/// missing through the typed error path.
struct NeverResolver;

impl StorageResolver for NeverResolver {
    fn resolve(&self, reference: &StorageRef) -> Result<Vec<u8>, ConvertError> {
        Err(ConvertError::MissingEntry {
            name: reference.key.clone(),
        })
    }
}

fuzz_target!(|data: &[u8]| {
    // Zip container layer: central-directory parsing on arbitrary bytes.
    if let Ok(entries) = zip::read_directory(data) {
        for entry in &entries {
            // Slice extraction must stay bounds-checked for hostile
            // header fields (offsets, sizes, name lengths).
            let _bytes = zip::read_entry(data, entry);
        }
        let _missing = zip::find_entry(&entries, "data.pkl");
    }

    // Pickle opcode machine: must return a typed error or a `Value`,
    // never panic, on any byte stream.
    let resolver = NeverResolver;
    let _value = parse(data, &resolver);
});
