# Phase 6 Report — SFT and Model Identity (smoke-scale)

Date: 2026-11-28. Branch: `vibe/phase6-sft-15e4a3` (stacked on the R0–R6
branch `vibe/rust-training-proposal-95b581`, D-0022/D-0025).

## Scope implemented

- `byva_autodiff`: `cross_entropy_tied_masked` op — per-row weighted mean
  cross-entropy (`sum(loss_i * w_i) / sum(w_i)`), returning 0.0 with zero
  gradients when `sum(w_i) == 0`, so all-zero-mask batches are well defined.
  The unmasked `cross_entropy_tied` was refactored onto the shared
  forward/backward helpers with bit-identical math.
- `byva_trainer::sft`: chat template
  `<|bos|>|user|>{prompt}|assistant|>{response}<|end|>` rendered through the
  existing control tokens, NFC-normalized JSONL loading
  (`id == sha256_hex(canonical_text)[:16]`), the built-in bilingual byva/BYV
  identity dataset (10 curated pairs, Indonesian + English), and GPT-style
  stream packing (windows `seq_len + 1`, canonical 90/10 split, per-target
  loss masks: response tokens + closing `<|end|>` only).
- `byva_trainer`: masked-loss training — `Trainer::new_masked`,
  `Trainer::fine_tune` (loads a Rust checkpoint, dims must match except
  `seq_len` may be shorter, position-embedding prefix copied, fresh
  optimizer), `Trainer::set_loss_masks`, `Trainer::resume_masked`
  (mask-consistency enforced against the checkpoint manifest), all-zero-mask
  batch tolerance (loss 0.0, optimizer update skipped), eval that only
  selects supervised windows, and `CheckpointMeta.masked_loss` recorded at
  save/resume. `Trainer::forward_loss` is now a public evaluation API.
- `byva_convert`: native Rust checkpoint support (`BYVATRCK` magic →
  `byva-train-rust-checkpoint-v1`), producing validated `byva-weights-v1`
  weights with `tie_embeddings = true`.
- `byva-cli`: `sft` subcommand (`--base`, `--tokenizer`, `--out`,
  `--sft-data <jsonl>` XOR `--identity`, `--repeat`, `--resume`, `--steps`,
  `--lr`, `--seq-len`, `--token-budget`, `--seed`, `--weight-decay`,
  `--warmup`, `--eval-every`, `--log-every`) and
  `generate --chat` (wraps the prompt as `<|bos|>|user|>…|assistant|>`).
- `training/bench_sft.py`: the identity-recall gate, run end to end through
  the released `byva-cli`.

## Gate status

| Phase 6 gate item | Status |
|---|---|
| Held-out format / schema / tool-selection / multi-step evals | ATTEMPTED (addendum below) — tool protocol implemented end-to-end (D-0027); held-out gate NOT PASSED at smoke scale |
| Identity recall (smoke-scale, recorded user scoping) | PASSED — see below |

Identity-recall gate (smoke-scale, 2026-11-28, 5-core Xeon 6985P-C, release
build): base `byva-cli train` d32/2L/2H/ffn64/vocab 32768/seq 64 for 10 steps
on the synthetic bilingual corpus, then `byva-cli sft --identity --repeat 32`
for 1000 steps (AdamW, lr 1e-3, token budget 512, loss masked to response
tokens). Result: train loss 0.0531, held-out 0.0644; after
`byva-cli convert`, greedy `--chat` continuations reproduce the exact
identity sentences in both languages:

- `"Siapa namamu?"` → `Nama saya byva, model bahasa kecil buatan BYV Dev Unorganization (BYV).`
- `"What is your name?"` → `My name is byva, a small language model made by BYV Dev Unorganization (BYV).`

`SFT GATE: PASS (identity recalled in Indonesian and English)`. This is a
smoke-scale identity check, not the full Phase 6 gate.

## Numeric anchoring

`crates/convert/tests/rust_checkpoint.rs`: a trainer-initialized Rust
checkpoint converts to runtime weights whose forward pass reproduces the
trainer's masked-capable cross-entropy on the same tokens —
trainer 10.372939 vs runtime 10.372940, max diff **9.537e-7** (tolerance
1e-3). The fine-tune → save → convert → serve path is numerically anchored.

## Verification

Full pre-commit suite (see the PR for the exact run): `cargo fmt --all --
--check`, `cargo check --workspace --all-targets`, `cargo clippy --workspace
--all-targets -- -D warnings`, `cargo test --workspace --all-targets`,
`cargo doc --workspace --no-deps`, `python3 -m unittest discover -s
training/tests`. Trainer-level SFT integration tests cover masked-loss
descent, exact base-weight loading, shorter-`seq_len` fine-tuning,
bit-exact masked resume, masked/plain resume rejection, mask validation, and
JSONL round trip.

## Decision record

See D-0025 in `docs/DECISIONS.md`.

## Addendum — full gate attempt: tool behavior (held-out), NOT PASSED at smoke scale

Date: 2026-11-28. The Phase 6 full-scope gate item ("held-out format,
schema, tool-selection, and multi-step evaluations") was implemented
end-to-end as D-0027: optional tool sections on `SftExample`, the built-in
bilingual tool-behavior dataset (48 call examples over `add`/`multiply`
plus 8 direct answers and the identity corpus), the CLI tool loop with a
deterministic built-in executor (`sft --tools`, `generate --tool-loop`),
and the gate harness `training/bench_tools.py`
(train → sft → convert → held-out evaluation).

Gate run (d32/2L/2H/ffn64/vocab 32768/seq 160, token budget 640, repeat 8,
6000 SFT steps, AdamW lr 1e-3): **FAIL, 8 of 8 held-out checks**. Held-out
loss 0.8188 (identity-gate comparison: 0.0644). Every arithmetic prompt
emitted a malformed call (the decode collapses into `{"a":{"a":...`);
tool selection leaked into non-tool prompts; identity recall diluted.

Controlled experiments isolating the cause:

- d32/2L plateaus at held-out ~0.83-0.85 under every variation tried:
  lr 1e-3 and 3e-3, staged decay (3e-3 → 1e-3 → 3e-4), a signature-style
  spec decoupled from the call JSON, chained identity→tools SFT, and a
  longer base pretraining (1500 steps on the small corpus — degenerate).
- Parameter accounting explains the plateau: d32/2L has ~22k non-embedding
  parameters (1.05M of 1.07M total is the tied embedding table) — too small
  to both memorize the 66-example dataset and learn digit copying into the
  call JSON. The earlier 22-example run that converged (0.0652) memorized
  only 4 distinct calls, which is exactly the replay behavior that failed
  generalization.
- d64/2L (~76k non-embedding parameters) learns 3-5x faster (held-out 0.76
  at step 300 vs 1.02 for d32) but diverges without gradient clipping:
  loss spikes then collapse at lr 3e-3, 1e-3, and 5e-4; at 1e-4 it descends
  monotonically to 1.10 by step 4000 and then oscillates upward
  (train-loss spike 3.43). The trainer has no gradient clipping.

Conclusion: the gate is **not achieved at smoke scale** for a structural
reason (capacity plus missing gradient clipping), not for protocol reasons.
Gradient clipping in the trainer (with the Python parity mirror and
fixture re-recording) is the recorded prerequisite for retrying the gate at
d64; the protocol, dataset, executor, and harness from D-0027 are complete
and tested (12 trainer lib tests) and unchanged by that retry.

## Full-gate-attempt verification

`cargo fmt --all -- --check`, `cargo check --workspace --all-targets`,
`cargo clippy --workspace --all-targets -- -D warnings`,
`cargo test --workspace --all-targets` (29 test binaries, 0 failures,
including the 3 new tool-behavior tests), `cargo doc --workspace
--no-deps`, `python3 -m unittest discover -s training/tests` — all clean
on this addendum's tree.

## Addendum decision record

See D-0027 in `docs/DECISIONS.md`.

## Addendum 3 — depth-first gate attempt (d64/16L): FAIL, points at the SFT task, not raw capacity

Date: 2026-11-29. Addendum 2's capacity hypothesis was tested with a
deeper gate model: d64/**16L**/4H/ffn128 (~533k non-embedding parameters,
7x the 2L gate) — a depth-first design nod to current frontier practice
(e.g. Thinking Machines' Inkling: a 66-layer MoE; its repeated-layer
Inkling 2 Mini is noted as a future idea at our scale).

Run (stable regime from Addendum 2: base 4000 steps lr 3e-4 + warmup 50 +
clip 1.0 — pretraining converges cleanly; SFT 6000 steps lr 3e-4 +
warmup 50 + clip 1.0, seed 7): **FAIL, 7 of 8 checks** (one no-tool check
passed vacuously on degenerate output). SFT masked loss ended at 5.68 /
held-out 5.90 — **worse** than the 2L attempt (3.66) — and generations
degenerate into `:.` punctuation spam; arithmetic prompts emit
unterminated tool calls.

Interpretation: depth alone at d64 width does not fix tool-behavior SFT.
The SFT task fails to converge at both 2L and 16L under the stable
regime, while converging runs exist: the identity gate (d32/2L, seq 64,
lr 1e-3, repeat 32, 1000 steps → held-out 0.0644) and an early 22-example
tool run (0.0652). The next lever is the SFT task/schedule/dataset
composition — curriculum over the 66 examples (few call templates first,
then widen), shorter sequences, and/or a higher SFT lr on a healthy base
— not more layers at this width.

`training/bench_tools.py` carries the 16L gate flags for reproducibility;
`--clip-norm` requires the D-0028 trainer.

## Addendum 2 — d64 gate retry with D-0028 clipping: FAIL, root cause revised

Date: 2026-11-29. After the opt-in global-norm gradient clipping landed
(D-0028, `--clip-norm`), the d64/2L/4H/ffn128 gate was retried
(base 4000 steps + SFT 6000 steps, clip 1.0, SFT lr 3e-3 + warmup 50):
**FAIL, 6 of 8 checks** — the model degenerated into repeated `'bbbb...'`
spam. Checkpoint loss history: eval 1.41 at step 100 (good) then monotone
divergence from step 150 (1.89 → 4.67 → ~6-7).

Root-cause revision (controlled pretraining runs, d64/2L, no SFT mask,
600 steps each, seed 1):

- lr 1e-3, warmup 0, no clip: collapse — train loss 0.43 at step 300 then
  3.11/4.13; held-out 4.82. Same failure with **no SFT involved**, so the
  instability is in the base training regime, not in tool-SFT masking.
- lr 1e-3, warmup 50: still unstable — spike 0.29 → 3.24 at step 500.
- lr 3e-4, warmup 50: **stable** — monotone 7.01 → 0.76, held-out 3.16.
- Key fact: global-norm clipping is ~inert under AdamW. AdamW is
  invariant to a global gradient rescale (m and v rescale together, only
  eps breaks exactness), so `--clip-norm` cannot fix a too-high lr. The
  earlier "diverges without gradient clipping" reading in Addendum 1 is
  superseded: the real knob is the learning rate, not gradient magnitude.

Gate retry v2 with the stable regime (d64/2L/4H/ffn128, base 4000 steps
lr 3e-4 + warmup 50 + clip 1.0; SFT 6000 steps lr 3e-4 + warmup 50 +
clip 1.0, seed 7): **FAIL, 8 of 8 checks, all with empty generated
answers**. SFT masked loss plateaus at ~3.75-4.07 (train 3.658, held-out
4.020 at step 6000). A direct 1000-step SFT diagnostic at the same lr
shows a noisy descent (spike to 12.2 at step 300) that plateaus at
~3.75 from step ~650 instead of converging.

Conclusion (updated): with training stabilized, the remaining blocker is
the structural capacity wall already seen at d32 — a 2-layer smoke-scale
model (~76k non-embedding parameters at d64) cannot fit the 66-example
tool-behavior protocol well enough to pass held-out behavioral checks.
Clipping (D-0028) stays in the trainer as a safety measure, but the
retry prerequisite in Addendum 1 is superseded: the next gate attempt
needs a larger gate model (more layers/width, e.g. 4L at d128) or a
curriculum change, not optimizer tuning at this scale.

`training/bench_tools.py` in this tree carries the v2 gate flags
(d64 + stable lr 3e-4/warmup 50 + clip 1.0) so the run is reproducible;
the `--clip-norm` flags require the D-0028 trainer.
## Addendum 4 — SFT packing root cause FIXED (D-0029): loss crashes below the old plateau; full gate still FAIL (1/8) at smoke scale — remaining blocker is model capacity

Date: 2026-11-29. Follows Addendum 3. Decisions: D-0029 (packing fix),
D-0028 (clipping flags, PR #9).

**Root cause found and fixed (D-0029).** The recurring SFT failures were
traced to `build_dataset` packing, not capacity or optimizer tuning: flat
`seq_len + 1` window slicing cut examples mid-conversation, so 29.9% of
loss-1 tokens (1661/5550, tokenizer-mirroring simulation of the 24-example
add set) were supervised in windows without their example's `<|bos|>` —
fragmented responses without prompt context, i.e. contradictory targets.
A second effect: with learned absolute positions (D-0013), flat windows
place the same conversation at varying absolute positions while inference
always starts BOS at position 0, so the inference alignment was almost
never supervised (teacher forcing through the Python reference measured
P(`<|call|>`) = 0.06 at the inference prefix of a converged run).
`build_dataset` now splits the stream at example boundaries, chunks per
example, pads trailing windows with `<|pad|>` (weight 0.0), and masks
loss in windows that do not start at an example boundary.

**Measured effect of the fix (d64/2L gate model, base 100 steps, seed 7,
lr 3e-4 + warmup 50 + clip 1.0 + eps 1e-5, SFT add-only 24 examples
x repeat 8, seq 160 / budget 640):**

| variant | held-out masked loss | held-out behavior |
|---|---|---|
| pre-fix (Addendum 2/3 era, same regime) | plateau ~1.63 | 0/8, JSON loop spam |
| masking fix only (flat packing) | 0.83 (min @900, overfit after) | 0/8, calls never/weakly emitted |
| masking + example-aligned packing | **0.55 (train 0.42)** | Call emitted; payload unterminated (END vs `<|endcall|>` confusion) |

The loss now crashes through the old plateau and keeps improving where
every pre-fix configuration (d32, d64, 16L, curriculum) was pinned at
1.6-5.7. lr 1e-3 remains unstable even with eps 1e-5 + clip 1.0
(oscillates 2.5-3.2); the stable regime is lr 3e-4. Resuming with an
extended step target re-plans the cosine decay and kicked a converged
run out of its minimum (0.55 -> 3.4) — recorded as an operational
hazard: chain runs with fresh `--base` fine-tunes at lower lr instead.

**Curriculum (add-only 24 -> add+multiply 48 -> built-in 66) with the
fix, chained via `--base`:** stage 1 plateaus at held-out 0.52 (lr 1e-4
continuation is stable but flat); stage 2 reaches 1.03 @500 then
overfits to 1.67; stage 3 (from stage 2, lr 1e-4) sits at 2.6-2.8;
stage 3 retried from the stage-1 checkpoint (lr 2e-4, 2000 steps) rises
1.92 -> 3.04. Full 8-check held-out gate on the final candidates:
**FAIL 7/8 and 1/8** (the single pass is a vacuous no-tool check whose
"answer" is garbage text). Failure modes shifted from pre-fix (always
empty/degenerate) to near-misses (calls emitted but unterminated, or
zero calls).

**Honest conclusion.** The packing fix is real, necessary, and
supervision is now boundary-clean — but it is not sufficient at this
scale: d64/2L (~76k non-embedding parameters) still cannot fit the
66-example tool protocol to the precision greedy decoding needs
(the historical convergent runs that generated valid calls were 4-22
example replays reaching loss <= 0.07). The gate blocker reverts to the
capacity diagnosis of Addendum 2, now with clean supervision: retry the
gate on a larger gate model (e.g. 4L/d128) or simplify the task surface;
optimizer-level tuning at this scale is exhausted. Backups are kept
(gate not passed).

## Addendum 5 — task-simplification experiment (compact `name(a,b)` calls): REJECTED at smoke scale; capacity confirmed as the blocker

Date: 2026-11-29. The remaining hypothesis after addendum 4 was that the
~14-token JSON call target is too long for the smoke-scale model's
precision (held-out 0.52-0.74 means per-token accuracy ~50-60%, so a
14-token call is emitted correctly with probability well under 1%, while
a ~4-token compact call would survive). The compact `add(2,3)` form was
wired end-to-end without touching the D-0027 protocol: the CLI executor
canonicalizes it to JSON before validation (`compact_call_to_json`,
backward compatible, 2 new unit tests), and the harness parses it with a
JSON-first fallback (`parse_call`); the tools spec, tool loop, and trace
format are unchanged, so `generate --tool-loop` stays in-distribution.

Experiments (all from the 100-step d64/2L base, seed 7, lr 3e-4, warmup
50, clip 1.0, eps 1e-5, 1500 steps, seq 160, budget 640):

| Variant | Data | Held-out | Behavioral (held-out checks) |
|---|---|---|---|
| JSON add-only (addendum 4 best) | 24 add | 0.55 | call emitted, unterminated |
| **Compact add-only** (same 24 add, call form only change) | 24 add | **0.7729** | **0/5** — wrong arguments even on in-distribution pairs (`add(9,2)` for "2 ditambah 3"), unterminated calls |
| Compact mixed | 24 add + 8 capitals | 0.740 | 0/6 tool checks; no-tool passes vacuously (wrong/degenerate content) |
| Compact mixed + lr 1e-4 chain | same | 0.60 | behavioral **mode collapse** — every prompt replays `add(1,8)`; chain abandoned |

The decisive comparison is row 1 vs row 2: identical data and
hyperparameters, only the call spelling changed — and the compact form
is *worse* (0.7729 vs 0.55) and fails every behavioral check. The
failure mode across all compact runs is replay of memorized training
pairs (or one collapsed pair) instead of copying the prompt's digits —
exactly the replay-not-copying limit that addendum 2's parameter
accounting predicted for ~76k non-embedding parameters. Lower held-out
loss does not imply better behavior (the 0.60 chain is the worst
behaviorally), so loss alone is not a sufficient gate proxy at this
scale.

**Honest conclusion.** The task-simplification path is rejected: the
gate blocker is model capacity, not target-sequence length, and the
D-0027 JSON protocol stays canonical (compact form accepted for input
robustness only, D-0030). The gate retry requires the larger gate model
(4L/d128) with the D-0029 packing fix; optimizer-level and format-level
levers at d64/2L are exhausted. Backups remain in place (gate not
passed).

## Addendum 6 — 4L/d128 gate retry: best full-set loss yet (held-out 0.44), still FAIL 0/8; long-schedule divergence found

Date: 2026-11-29. The D-0030 retry plan was executed: gate model d128/4L
(4H, ffn 256, ~524k non-embedding parameters, 4.74M total), 100-step
underfit base (the D-0029 recipe), SFT on the built-in 66-example
tool-behavior dataset (`--tools`, repeat 8, 528 windows), lr 3e-4,
warmup 50, clip 1.0, eps 1e-5, seed 7, seq 160, budget 640.

- A 6000-step schedule reached held-out 0.4482 @750 (train 0.46) — the
  best full-dataset numbers recorded at any smoke scale — then
  **diverged from both ends**: train 0.44 -> 0.74 -> 5.89 by step 1500
  and held-out up to 1.03+. Divergence struck mid-schedule at lr ≈ 2.7e-4
  despite clip 1.0 + eps 1e-5. New operational hazard: at this size the
  stable-SFT regime is schedule-bounded — a cosine tail that reaches the
  floor before ~step 1200 stays clean.
- A fresh 1000-step schedule (same flags, own cosine tail) completed
  cleanly: **held-out 0.4410, train 0.4134** (still monotone down at the
  end: 0.471 -> 0.453 -> 0.441).
- Held-out gate on the converted weights: **FAIL 0/8** — malformed calls
  (`call has no string name`), wrong tool selection (multiply for "6 plus
  7"), replayed arguments (add(2,3) for "3 times 4"), degenerate no-tool
  answers (`":"` spam ending in a JSON fragment), identity reduced to
  `byv`-letter spam. Failure modes remain near-misses at the emission
  level plus replay instead of digit copying.

**Interpretation.** The capacity ladder is confirmed monotonically:
2L/d32 (plateau 0.83) < 2L/d64 (0.52 on the add subset) < 4L/d128 (0.44
on the full set), but all remain 6-7x above the <= 0.07 replay precision
greedy decoding needs, and generalization to held-out prompts does not
emerge. A remaining untested confound was base quality: every SFT in this series
starts from a 100-step base whose language-modeling loss is still ~4.3
(near-random statistics). The isolation experiment settles it: a 500-step
gate-model base on the 40-document synthetic corpus overfits its base
data (train 0.0738, held-out 2.7965) and its SFT lands WORSE than the
100-step base (held-out 0.4985 vs 0.4410, gate FAIL 0/8 with heavier
degeneration — zero calls, letter/JSON-fragment spam), reproducing the
D-0029 overfit-base finding at the new scale. The synthetic base corpus
itself (40 documents) is the real ceiling: no base in between underfit
and overfit exists at this corpus size, so smoke-scale gate attempts are
closed — a real tool-behavior gate requires a real pretrained base
(the deferred larger-corpus pretraining), not another smoke variant.

## Addendum 7 — first real-corpus pretraining campaign (99 MB corpus, d128/4L): token budget is the lever, not learning rate; tb2560 exceeds the sandbox cgroup

Date: 2026-11-30. Follows Addendum 6. Corpus: 5 public sources via HF
datasets-server (wiki-id 2400, c4-id 2400, fineweb-2 ind_Latn 1200,
wiki-en 2400, fineweb-edu 1600; id:en = 60:40), 99-104 MB raw, ~9.9k docs
kept, 10 shards. Trainer: pure-Rust `byva-cli train` (D-0021/D-0022),
d128/4L/4H/ffn256, seq-len 160, vocab 32768, AdamW, clip 1.0 + eps 1e-5,
weight-decay 0.01, seed 1. All runs fresh (not resumed — see the
schedule-replan hazard below).

### Results

| Run | token_budget | lr | steps | outcome |
|---|---|---|---|---|
| #1 | 640 | 3e-4 | 5000 | diverged at ~2250 (9.13 -> 9.88), stopped |
| #2 | 640 | 2e-4 | 5000 | drift upward after the 8.92 @2000 minimum; final 9.67/9.55; generate degenerate (`didididid`) |
| #3 | 640 | 1.5e-4 | 5000 | identical drift shape (peak 9.95 @3750); final 9.76/9.72 — the "it is just lr" hypothesis is REFUTED |
| (test) | 2560 | 2e-4 | 8 | killed by cgroup OOM at 4.1 GB anon-rss (limit ~4.2 GB) |
| #4b | **1280** | 2e-4 | 1500 | **first healthy run**: final 9.04/9.08, curve ends DOWN through the cosine tail, RSS stable ~690 MB |
| #5 | **1280** | 2e-4 | 8000 | **best base**: final train 8.6776 / held-out 8.6344 (10.24M tokens ≈ 51% of corpus); oscillates 8.36-8.78 with no sustained drift |

### Findings

1. **Effective batch (token budget) is the lever, not lr.** Three runs at
   640 tokens/step failed with the same drift pattern across
   lr 3e-4/2e-4/1.5e-4 (including post-decay sections), while the single
   change to 1280 tokens/step flipped the curve shape at identical lr
   2e-4 and seed. Gradient noise at 640 tokens/step is the plausible
   mechanism; this matches the Addendum 1-6 smoke observation that loss
   instability was never about the optimizer knobs alone.
2. **Memory scaling is superlinear in token budget.** RSS ~690 MB at
   tb1280 vs 4.1 GB (OOM) at tb2560; tb640 fits easily. The activation
   footprint dominates at this model size, so the sandbox cgroup
   (~4.2 GB) caps the effective batch at 1280. Scaling further requires
   either gradient checkpointing (not implemented) or more RAM.
3. **Long schedules diverge mid-run at this scale, lr does not save
   them.** Consistent with the SFT 6000-step divergence in Addendum 6:
   schedules whose cosine tail reaches the floor before the instability
   window stay clean; schedules still at lr > 1e-4 past ~2000 steps
   drift. Practical rule: prefer short clean schedules chained via
   `--base`, or longer ones only with a larger effective batch.
4. **Data points for the scaling-law section of the paper** (workshop /
   arXiv material, deferred by decision): the table above plus run #5's
   final point give (tokens, budget, lr, final loss) tuples at a fixed
   4.74M-param model. Next points worth collecting when resources
   allow: tb1280 at 16k steps (full corpus), and d192/6L at tb1280.
   These points are now curated in `docs/SCALING_DATA.md` (including
   the completed 16k run: held-out 8.6270 at 20.48M tokens — held-out
   saturates at the d128 capacity, so the next lever is capacity,
   not tokens).

### Operational notes

- The label `s/step` in the training log misrepresents real wall-clock by
  ~5x (eval/shard accounting); real throughput at tb1280 is ~2.1-2.2
  s/step on 5 cores.
- Never run cargo builds/tests concurrently with a long training run in
  this sandbox: the trainer plus rustc in the same cgroup reproduced the
  OOM kill once (the 4.1 GB reading above included cargo test pressure).
- `--resume` across a different target step count replans the cosine
  schedule and caused an explosion in an earlier test; long runs are
  always started fresh here.

### Run #5 follow-up: SFT on top of the real pretrained base (BYVA-owned dataset)
- Base: run #5 checkpoint (held-out 8.6344). SFT: `--sft-data` with the
  BYVA-owned generated dataset (548 examples, PR #10), repeat 4, 1000
  steps, tb1280, lr 3e-4, seed 7.
- Loss: final train **3.6754 / held-out 3.5522** — the "SFT outcome
  follows base loss" pattern holds again: base 9.0 -> SFT 6.21 (earlier
  attempt); base 8.63 -> SFT 3.55. Monotone in base quality, but still
  far from the ~0.44 the synthetic-base chain reaches.
- Gate 8 check on the converted weights: **2/8 PASS, both vacuous**
  (no-tool prompts pass only because no call is emitted; the text is
  degenerate `yis/adalah`-spam). Zero tool calls emitted across all tool
  prompts; identity attribution missing. Effective behavior **0/8**.
- Interpretation: at base held-out ~8.6, SFT learns the response
  statistics (loss 3.55) but not yet the precise emission protocol
  (exact JSON + argument copying) that greedy decode requires. The base
  is still undertrained — the next lever is more pretraining tokens
  (full corpus at 16k+ steps) and/or capacity (d192/6L), per Addendum 7
  findings.
