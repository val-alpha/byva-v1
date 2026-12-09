# Documentation index

Every document under `docs/`, with a one-line description. Suggested reading
order for newcomers: [ONBOARDING.md](ONBOARDING.md), then [PHASES.md](PHASES.md),
then [DECISIONS.md](DECISIONS.md), then the documents matching the area you
work on.

## Orientation

| Document | What it is |
|---|---|
| [ONBOARDING.md](ONBOARDING.md) | Setup, first commands, ground rules (truthfulness, preregistration, no em-dash, PR target) |
| [PHASES.md](PHASES.md) | The gated phase plan (Phase 0 through 8) and each phase's required gate |
| [DECISIONS.md](DECISIONS.md) | All architecture and process decisions, one D-entry each (D-0001 onward) |
| [TRAINING_METHODS.md](TRAINING_METHODS.md) | The three standardized training tracks (`pytorch`, `ne2410-hybrid-pytorch`, `ne2410-native`, D-0033) with their measured status |
| [MODEL_CARD.md](MODEL_CARD.md) | Honest measured results, known failures, and limitations per D-0008 |

## Measured results

| Document | What it is |
|---|---|
| [PERFORMANCE.md](PERFORMANCE.md) | Measured performance numbers with their recorded environment; targets are labeled as targets (see the "Claims vs measured results" section) |
| [TRANSFORMER_BLOCK_AUDIT.md](TRANSFORMER_BLOCK_AUDIT.md) | The transformer-block and phase-effort audit chain (TB1-TB7, P1-P6): preregistrations, gates, and dispositions |
| [TOOLS_V3_BINDING_AUDIT.md](TOOLS_V3_BINDING_AUDIT.md) | Audit of the tool-call binding behavior at the current scale |

## Phase and campaign reports

| Document | What it is |
|---|---|
| [PHASE1_REPORT.md](PHASE1_REPORT.md) | Phase 1: tokenizer and BYVA format |
| [PHASE2_REPORT.md](PHASE2_REPORT.md) | Phase 2: verified data research and pipeline |
| [PHASE3_REPORT.md](PHASE3_REPORT.md) | Phase 3: BPE 32k training and from-scratch pretraining |
| [PHASE4_REPORT.md](PHASE4_REPORT.md) | Phase 4: native checkpoint conversion |
| [PHASE5_REPORT.md](PHASE5_REPORT.md) | Phase 5: Rust inference runtime |
| [PHASE6_REPORT.md](PHASE6_REPORT.md) | Phase 6: SFT and tool behavior, plus pretraining campaign addenda |
| [PHASE7_REPORT.md](PHASE7_REPORT.md) | Phase 7: runtime optimization and benchmarks |
| [RELEASE_NOTES_v0.1.0.md](RELEASE_NOTES_v0.1.0.md) | The v0.1.0 tagged release notes |

## Formats and data

| Document | What it is |
|---|---|
| [BYVA_FORMAT.md](BYVA_FORMAT.md) | The BYVA conversation/token format specification |
| [DATA.md](DATA.md) | Dataset sources, admission review, and shard pipeline notes |
| [DATASET_ROADMAP.md](DATASET_ROADMAP.md) | Planned dataset scale-up and admission candidates |

## Proposals and related work (hypotheses, not results)

| Document | What it is |
|---|---|
| [PROPOSAL_RUST_TRAINING.md](PROPOSAL_RUST_TRAINING.md) | The `ne2410` pure-Rust trainer proposal (D-0022) and the Kilat K1-K6 design |
| [PATH_F_FUSED_CE_PROPOSAL.md](PATH_F_FUSED_CE_PROPOSAL.md) | The fused cross-entropy (Path F) proposal and experiment plan |
| [BF16_PROBS_PROPOSAL.md](BF16_PROBS_PROPOSAL.md) | The bf16 probability-buffer proposal and A/B plan |
| [RELATED_WORK.md](RELATED_WORK.md) | Prior art for the other components (external projects compared to BYVA) |
