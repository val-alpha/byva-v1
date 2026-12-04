# Dataset Roadmap: Scaling the Pretraining Corpus (42M -> 150M)

Status: plan (not yet executed), 2026-12-04. Companion to `docs/DATA.md`
(admission policy + verified sources) and D-0016 (bilingual id+en only).
Nothing in this document has been fetched or trained yet; every number below
is an estimate recorded before execution so the D-0008 review can compare
plan vs reality.

## Where we are

| Stage | Params | Config (D-0013) | Corpus | Status |
|---|---|---|---|---|
| TINY | 4.74M (d128) and 11.67M | d128/4L / TINY | ~10k docs (~20M tok equivalent shards) | trained, run #6 lineage |
| d192/6L flagship | 9.15M | d192/6L | same corpus | trained on Colab T4, SFT gate 5/8 |
| SMALL | 42.48M | d512/8L/8H/ffn2048/seq1024 | **needs bigger corpus** | config frozen (test-pinned), never trained |
| Target | 150M | TBD (new D-0013 entry required) | needs ~2-3B tokens | not designed yet |

Chinchilla-style budget (~20 tokens/param) implies:

- **SMALL 42M**: ~0.85B tokens ideal; a pragmatic floor is ~0.4-0.5B tokens
  (multi-epoch on ~0.5B unique tokens).
- **150M**: ~3B tokens ideal; floor ~1.5-2B tokens. This is 75-150x the
  current corpus and is the real bottleneck, not VRAM (a T4 fits 150M
  training with grad accumulation; time is 1.5-3 s/step -> 7-13 h per 16k
  steps across sessions).

## Stage A — corpus v2 for SMALL 42M (~0.5B tokens)

Goal: bilingual corpus, ~60:40 id:en (D-0016), deduplicated, licensed,
sharded v2.

### Sources (all already verified in docs/DATA.md or pending re-verification)

| Source | Lang | Est. contribution | License (verify again at fetch) | Notes |
|---|---|---|---|---|
| FineWeb-2 (`HuggingFaceFW/fineweb-2`) config `ind` / `ind_Latn` | id | ~150M tok | ODC-BY (verify) | largest clean id web corpus; bulk parquet |
| mC4 / CC100 id (`allenai/c4`, `cc100`) | id | ~100M tok | ODC-BY / CC BY-SA (verify) | overlap with FineWeb-2 likely; dedupe |
| wikimedia/wikipedia `20231101.id` (full) | id | ~60M tok | CC BY-SA 3.0 + GFDL | clean, high quality |
| FineWeb-Edu (`HuggingFaceFW/fineweb-edu`) sample-10BT | en | ~120M tok | ODC-BY (verify) | education-filtered, high quality |
| c4 `en` sample | en | ~70M tok | ODC-BY | diversity filler |
| wikipedia `20231101.en` | en | ~50M tok | CC BY-SA 3.0 + GFDL | clean |

Target mixture 60:40 id:en by token count (D-0016; id carries identity
purpose, en carries transferable capability data).

### Fetch plan (Colab, resumable, D-0007-compliant)

- Storage: Google Drive `MyDrive/byva/corpus_v2/` (raw parquet kept, D-0007:
  never enters Git; sandbox /tmp is reset-prone).
- Method: `huggingface_hub` snapshot download of specific parquet shards,
  **resumable per-file**; retry {429,500,502,503,504} with 60 s backoff on
  429, 30 s on 5xx (pattern proven by the v1 fetcher).
- ~15 GB of parquet ≈ 1-2 h of pure download on Colab.
- Tokenization/sharding happens in the sandbox from Drive copies, 1000
  docs/shard, D-0012 manifests per shard.

### D-0008 review checklist (must pass before a 42M run starts)

1. License re-verified from the HF dataset API on fetch day (not from memory
   or third-party summaries) — record dataset sha per source.
2. Redistribution obligations recorded in docs/DATA.md before sharding.
3. Dedupe pass (at minimum exact + near-dup by normalized hash) with stats
   recorded in shard manifests.
4. Mixture ratio measured post-shard (tokens, not docs) and recorded.
5. Held-out split: fresh documents from a LATER corpus slice (see below),
   never the training pool.
6. Manifest chain complete per D-0012 (sources, sha256, normalization,
   filter config, stats).

### Held-out / fresh-corpus eval

- Reserve a **temporal holdout**: fetch a later-dated slice (e.g. FineWeb-2
  files beyond the training cutoff range) so held-out data cannot leak into
  training by dedupe accident.
- Eval: fixed perplexity panel + the existing behavioral gates (identity,
  tools-v3 gate8) so runs are comparable.

## Stage B — corpus v3 for 150M (~2-3B tokens)

- Same sources, massively more parquet shards; add at least one more
  id source (OSCAR id subset requires gated access — plan a HF token step)
  and one more en source (Dolma/C4 variant) to avoid over-relying on
  FineWeb-2.
- Storage grows to ~60-100 GB parquet: Drive-only is tight; plan A is
  streaming tokenization straight from HF parquet URLs to shard files on
  Drive (no full raw copy); plan B is a one-time paid storage upgrade or a
  Kaggle dataset mirror.
- New D-0013 architecture entry REQUIRED for 150M (d-model/layers/heads/ffn
  not yet chosen) — its own decision record with a scaling test first.
- Training: Colab T4 feasible per run segment (grad accumulation, AMP,
  resume-capable checkpoints v2 per D-0024), but expect ~40-60 h total GPU
  across multiple sessions; budget before starting.

## Milestones

| # | Milestone | Prereq |
|---|---|---|
| A1 | corpus v2 fetched (0.5B tok) + licenses re-verified | Colab session |
| A2 | shard v2 + mixture report (60:40 measured) | A1 |
| A3 | SMALL 42M pretrain run (T4, resume-capable) | A2, D-0013 SMALL config |
| A4 | SFT tools-v4 + gate re-run on 42M | A3, binding audit v4 dataset |
| B1 | corpus v3 fetched (2-3B tok) + dedupe stats | A4 (or parallel) |
| B2 | 150M architecture decision record | B1 |
| B3 | 150M training campaign | B2 |

## Non-goals / honesty notes

- No date promises: every GPU stage depends on Colab budget windows.
- The 42.48M SMALL count is test-pinned (`crates/model/src/lib.rs:182`); if
  the architecture decision record changes a hyperparameter, the test must
  change with it.
- Corpora, shards, and datasets never enter Git (D-0007); this document only
  records plans, commands, and manifests-by-reference.
