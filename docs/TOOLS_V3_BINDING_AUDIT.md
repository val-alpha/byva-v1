# Tools-v3 Argument-Binding Audit

Status: measured (reproducible audit script), 2026-12-04.
Artifacts: `training/analyze_tools_v3_binding.py` (+ 9 unit tests).
Motivation: Colab session #7 (T4, d192/6L) reached gate 5/8 with the best
recipe (repeat 8 x 1500 steps); every tool-call failure was an ARGUMENT
BINDING error (e.g. emitting `a=9` for the prompt "6+7"), never a format
error (4/4 format PASS on held-out prompts).

Run the audit yourself:

```bash
python3 training/analyze_tools_v3_binding.py --out-dir /tmp/byva_sft_v3
```

## Measured findings

### 1. The dataset is small enough to memorize, not generalize

- 258 total examples; **240 tool-call examples = 60 unique add pairs + 60
  unique multiply pairs, each in 2 languages**.
- The gate probe pairs (6,7) for add and (3,4) for multiply are excluded by
  construction, so at gate time the model always sees operand pairs that are
  **outside the training support**.
- With only 60 distinct pairs per tool, a 9.15M-parameter model can fit a
  pair->answer lookup table instead of learning position-indexed copying.
  Session #7's failure mode (confident format, wrong operand values that
  appear in *other* training pairs) is exactly what interpolation over a
  memorized lookup table looks like.

### 2. Operand-frequency skew is real but moderate

Position-a frequency across the 240 tool rows (audit output):

| value | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|-------|---|---|---|---|---|---|---|---|---|----|----|----|
| pos a | 22 | 26 | 18 | 18 | 14 | **12** | 18 | **32** | 20 | 24 | 18 | 18 |
| pos b | 20 | 26 | 18 | 20 | 22 | 18 | 20 | 22 | 16 | 24 | 18 | 16 |

- Skew: operand **8 appears 32x in position a** vs operand **6 only 12x**
  (2.7x ratio) — an artifact of `random.Random(11)` rejection sampling, not a
  design choice. The memory suspicion "operand 9 terlalu sering" is
  **disproven**: 9 is at 20/16, near the mean.
- Skew alone does not explain held-out failure, but it wastes capacity on
  over-represented values.

### 3. Reversed twins force order binding (keep this property)

- **32/60 add pairs and 24/60 multiply pairs also appear reversed** — i.e.
  both (a,b) and (b,a) exist with the same template, so the SAME prompt
  surface "N op M" maps to two different calls depending on order.
- Order relation: add 56/8/56 (a<b/a==b/a>b), multiply 56/12/52. Only 20
  a==b rows total.
- This is pedagogically correct (the call must match prompt order even for a
  commutative operation) and we should KEEP it — but it makes memorization
  harder, increasing the need for actual copy behavior.

### 4. Prompt order and call order are perfectly consistent

- 0/240 rows have prompt operands in a different order than the call
  arguments. The binding task is well-defined; there is no label noise.

### 5. Answer ranges are narrow

- sums 2..22, products 1..144. Products above 99 tokenize as two tokens
  ("144" -> "14","4"), so result copying spans variable token counts.

### 6. Tokenizer representation shift on EVERY operand (new finding)

The byte-BPE merges digits with their neighbours, so the same value has a
different token identity per field context:

| context | token for value 6 |
|---------|-------------------|
| prompt "…6 ditambah…"   | `"6 "` (digit+space merged) |
| call JSON `"a":6`       | `"6"` (bare digit)          |
| response "…13."         | `"13."` (digit+period merged)|

The audit confirms `prompt_first_token != call_first_token` for all probed
values (6,7,3,4,9,12). Binding therefore requires a **cross-token-form copy**
(prompt form -> call form), which is a harder induction head than same-form
copying. This is a plausible contributor to the session #7 binding failures
and was not previously documented anywhere.

## Recommendations for dataset v4 (in priority order)

1. **Explode pair coverage**: draw hundreds of unique pairs per tool over a
   wider operand range (e.g. 1..20), keeping (6,7)/(3,4) held out. Goal: the
   lookup-table shortcut becomes impossible and copy behavior is the only
   thing that fits. Session #7 evidence (total steps > repeat count) suggests
   more data at the same step budget is strictly better than more repeats.
2. **Stratified operand sampling** to flatten the pos-a skew (target: every
   value within +-20% of the mean per position).
3. **Keep reversed twins** and add explicit order-contrast rows (the same
   pair in both orders within one training pass) to sharpen position binding.
4. **Template variety**: 2-3 surface forms per language per tool so the model
   cannot overfit one template's token layout.
5. **Optional, measure first**: add a small "bare-form bridge" subset where
   the prompt shows operands without trailing-space merge ambiguity is NOT
   possible (tokenizer merges are what they are); instead, evaluate whether
   binding accuracy correlates with operand token form (single vs merged) in
   the session #8 gate logs before engineering around it.

## What this audit does NOT claim

- It does not prove the representation shift *causes* binding failures; it
  documents a measured, previously-undocumented hazard. Causation can be
  tested in session #8/#9 by comparing gate errors on single-digit vs
  teen-value operands.
- It does not change the session #8 recipe decision (repeat 8 x 2500-3000
  steps from `ckpt-phase4-d192-final-10k.pt`); it argues dataset v4 is the
  highest-leverage change for session #9.
