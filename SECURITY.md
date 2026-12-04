# Security Policy

## Supported versions

The project is pre-1.0 and in active development. Only the latest commit on
the default branch (`byva/implementation`) and the most recent tagged release
receive security fixes.

## Reporting a vulnerability

Please do **not** open a public GitHub issue for security problems.

Use GitHub's private vulnerability reporting
(**Security** tab -> **Report a vulnerability**) on
`https://github.com/val-alpha/byva-v1`. If that is unavailable, contact the
repository owner directly.

Include: affected component/crate, a minimal reproduction (input file or
command), and the observed impact. You will get an acknowledgment as soon as
possible; this is a best-effort, non-commercial project, so no fixed SLA is
promised.

## Scope and attack surface

The CLI parses **untrusted input files** by design — these are the areas to
watch:

- `byva-convert`: `torch.save` (zip + pickle) parser. The pickle subset
  parser is hand-written; malformed or hostile pickles are an explicit
  threat model. Any panic (indexing, arithmetic overflow, unbounded
  allocation) reachable from a malformed archive is in scope.
- `byva-weights` / `byva-format`: the `byva-weights-v1` binary container
  (header validation, canonical tensor order, bounds-checked parsing).
- `byva-tokenizer`: JSON artifact loading.
- `byva-data`: JSONL shard parsing (corpus files are external input).

Out of scope: training determinism/quality issues, performance problems,
and anything requiring local access to the victim's files beyond the
inputs the tool is asked to open.

## Hardening conventions already in place

- No `unwrap`/`expect` in library code; typed error taxonomy per crate.
- Bounds-checked parsing with explicit length validation before allocation.
- Deserialization limits: shapes and element counts are validated against
  the actual buffer length before any allocation or cast.
- `cargo fuzz` targets (CI-checked for compilation) cover the
  `byva-format` container parser (`parser_tokens`, `stream_parser`), a
  tokenizer round-trip, and the `byva-convert` `torch.save` pickle subset
  parser plus zip reader (`pickle_parse` — the primary untrusted-input
  surface, since checkpoints are attacker-controlled files).
- A deterministic adversarial battery (`crates/convert/tests/adversarial_parse.rs`)
  runs in the ordinary `cargo test` gate on stable: truncated length
  prefixes, invalid UTF-8, unsupported opcodes, out-of-range memo indices,
  hostile zip headers, and 50k-deep nested containers. During its
  introduction it caught a real bounds bug (`read_u8` indexing past the
  end of a truncated stream) which is fixed; the battery now pins the
  corrected behavior.
- **Known limitation, honestly recorded**: full libFuzzer execution
  (corpus-based mutation runs) has not been executed locally — the
  fuzz targets are compile-checked in CI and complemented by the
  deterministic battery above, but no nightly-toolchain fuzzing session
  has been run yet.
- `cargo clippy -- -D warnings` denies suspicious patterns CI-wide.

If you find a path where hostile input can cause a panic, OOM, or memory
unsafety, that is a reportable bug under this policy.
