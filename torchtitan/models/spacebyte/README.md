# SpaceByte: hierarchical byte-level decoder

Tokenizer-free language model: byte-level transformer blocks, with wider blocks in
the middle that run only once per word. Generalized here to any number of nested
levels (bytes → words → sentences → ...), and built from the Llama3 block so it is
directly comparable to `smollm2_360m`.

- Paper: *SpaceByte: Towards Deleting Tokenization from Large Language Modeling*,
  Slagle, NeurIPS 2024, [arXiv:2404.14408](https://arxiv.org/abs/2404.14408).
- Reference code: https://github.com/kjslag/spacebyte

## Run

```bash
# all equal training FLOPs by the paper's accounting, same data stream and batch;
# the byte models run more steps because they cost fewer FLOPs per byte
MODULE=spacebyte CONFIG=smollm2_360m_flex_en_bpe_baseline NGPU=8 ./run_train.sh  # 2300 steps
MODULE=spacebyte CONFIG=spacebyte_360m_flex_en            NGPU=8 ./run_train.sh  # 2450 steps
MODULE=spacebyte CONFIG=spacebyte_360m_paper_flex_en       NGPU=8 ./run_train.sh  # 2365 steps, paper's shape

# smoke tests (tiny 2- and 3-level models, 10 steps)
MODULE=spacebyte CONFIG=spacebyte_debugmodel        NGPU=2 ./run_train.sh
MODULE=spacebyte CONFIG=spacebyte_debugmodel_3level NGPU=2 ./run_train.sh

uv run python -m pytest tests/unit_tests/test_spacebyte.py
```

Text is fed as raw UTF-8 bytes by `ByteTokenizer` (vocab 256, EOS = 255). The
logged loss is **nats per byte**. To compare with a BPE run on the same text:
`nats/byte = nats/token ÷ 4.648`, or compare total nats per document.

## Architecture

```
level 0, bytes  (dim 576):  embed → 3 blocks ───────────────┐            ┌→ 3 blocks → norm → logits
                                      │ lift (last byte      │ skip       │ merge (+=)
                                      ▼  of each word)       ▼            │
level 1, words  (dim 960):          32 blocks ────────────────────────────┘
```

- **lift**: the hidden state at the last byte of every unit is gathered into the
  next level, left-packed into a fixed number of slots per row (`max_len`).
- **merge**: the coarse level's output is added back at the positions it was lifted
  from. Every other position skips the coarse level.
- **width change**: zero-pad to widen, truncate to narrow (as in the paper; no
  learned projection).
- A level with a level above it has `n_pre` blocks before the lift and `n_post`
  after the merge. The recursion is the same at every level, so a third level is
  one more entry in `levels`.

Every block is a `Llama3TransformerBlock` (RMSNorm pre-norm, GQA 3:1 with head dim
64, SwiGLU FFN, RoPE θ=10000, flex block-causal attention). The model keeps
`Llama3Model`'s layout (`tok_embeddings` / flat `layers` ModuleDict / `norm` /
`output`), so `parallelize_llama` is used as is: per-block `torch.compile` and FSDP.

Attention per level:

| level | mask |
|---|---|
| bytes | causal, same document, sliding window of 512 bytes |
| words | causal, same document, over all words of the row |

RoPE positions are the index within the level (byte index, word index).

### Where things live

| file | contents |
|---|---|
| `boundaries.py` | boundary rules (registry), analytic BlockMask builder, `build_plan` |
| `model.py` | `LevelConfig`, `SpaceByteModel` |
| `__init__.py` | flavors (`spacebyte_configs`), `level()` / `bytes_words()` builders |
| `config_registry.py` | trainer configs, including the matched BPE baseline |

Nothing outside this folder changed except adding `"spacebyte"` to
`_supported_models` in `torchtitan/models/__init__.py`.

### The per-batch plan

The trainer already calls `model.get_attention_masks(tokens, tokenizer, extra_inputs)`
once per batch, outside the compiled blocks. Here that returns a *plan*: one
BlockMask per level, plus the lift indices and padding flags. The forward pass only
does fixed-shape `gather` / `index_add` with them, so the trainer, dataloader and
loss are untouched and nothing recompiles.

Block masks are built analytically from each 128-block's first and last document id
instead of with `create_block_mask`, which would materialize a dense
`[B, 9472, 9472]` grid (≈2 GB) every step. The result is identical (unit-tested)
and costs 0.8 ms per step.

### Differences from the paper

| paper | here | why |
|---|---|---|
| learned absolute position embeddings + RoPE | RoPE only | Llama3 backend; rows are packed documents |
| qk-layernorm | off (`GQAttention.Config.qk_norm` exists) | same block as the baseline |
| targets of bytes beyond the word budget are ignored | still predicted and counted | loss always covers every byte, so runs are comparable; affects 0.11% of words |
| global blocks inserted after a BOS token | forced boundary at EOS | this pipeline separates documents with EOS |
| 16 + 16 layers, local dim = D/2 | 32 word + 6 byte layers, 576 / 960 | measured throughput, see below |

## Boundary rules

A rule maps the byte tensor to a boolean mask marking the **last byte of each unit**.

| name | rule |
|---|---|
| `spacebyte_utf8` | the paper's: a byte that is not an ASCII letter/digit or a UTF-8 continuation byte, and is not preceded by another such byte. Default. |
| `ascii_nonalnum` | same, but only ASCII bytes can be boundaries, so multi-byte letters stay inside their word. **Use this for Arabic / Russian / Hindi**: under `spacebyte_utf8` every non-ASCII character opens its own patch. |
| `sentence_punct` | naive sentence ends (`. ! ? \n`), for a level above words. Only there to exercise 3-level models. |

To add one:

```python
@register_boundary_rule("my_rule")
def my_rule(tokens, eos_id, extra_inputs):   # tokens: [B, S] bytes
    return ...                               # bool [B, S], True on the last byte of each unit
```

`extra_inputs` is the dataloader's auxiliary dict, so a rule can also return
boundaries computed in the dataloader (e.g. BPE over words for "super-words").
Nesting is structural: a level can only lift positions the level below it lifted.

## Adding a level

```python
_model(
    level(576, 3, 3, attn_window=512),                           # bytes
    level(960, 12, 12, boundary="spacebyte_utf8", max_len=1728),  # words
    level(1152, 8, boundary="sentence_punct", max_len=192),      # sentences
    max_seq_len=9472,
)
```

`max_len` is the per-row slot budget of the level. Set it a little above the mean
units per row: unused slots cost FFN compute, units past the budget are not lifted.
`scripts/measure_byte_word_token_stats.py` prints the distribution.

## Calibration against smollm2_360m

Measured on 300k documents (1.47 GB) of the English FineWeb-Edu training shards
with `scripts/measure_byte_word_token_stats.py`:

| | |
|---|---|
| bytes per BPE token (65k_paired, incl. EOS) | 4.648 |
| bytes per whitespace word | 6.220 |
| bytes per patch, `spacebyte_utf8` | 6.053 (0.768 patches per token) |
| bytes per patch, `ascii_nonalnum` | 6.117 |
| bytes per character | 1.005 |
| patches per 8192-byte row | 1354 ± 75 (p99 1543) |
| patches per 9472-byte row | 1565 ± 83 (p99 1778) |

So one row of **9472 bytes** holds the text of one 2048-token row (9519 bytes),
and holds 1565 ± 83 words; **1728** word slots leaves 0.11% of words unlifted (2.4% of rows run over)
with 9.5% of slots unused.

For the **fair comparison, use the FLOP-matched `spacebyte_360m_paper_flex_en`**
(next section): it follows the paper's definition, equal training FLOPs. Speed is
not the criterion; the byte model runs in an environment tuned for the standard
transformer and can be optimized later.

`spacebyte_360m` below was instead sized to equal *wall-clock* per byte of corpus.
It costs 0.94× the baseline's FLOPs per byte, so its config
`spacebyte_360m_flex_en` (exp 359) runs 2450 steps to get the same training-FLOP
budget (6.5% more text than the baseline).

`scripts/bench_spacebyte.py`, one RTX PRO 6000, bf16, per-block compile:

| model (8 rows) | params | kB/s | vs baseline | GB/row |
|---|---|---|---|---|
| smollm2_360m (BPE) | 315M + 63M emb | 320 | 1.00× | 3.80 |
| 32 words@960 + (3+3) bytes@576 = **`spacebyte_360m`** | 336M | 313 | 0.98× | 2.98 |
| 28 words@960 + (4+4) bytes@576 | 304M | 306 | 0.96× | 3.07 |
| 24 words@960 + (5+5) bytes@576 = `spacebyte_360m_deepbytes` | 272M | 299 | 0.94× | 3.15 |
| 32 words@960 + (6+6) bytes@384 | 334M | 297 | 0.93× | 3.28 |
| 16 words@960 + (8+8) bytes@576 (the paper's split) | 214M | 262 | 0.82× | 3.65 |

At 24 rows: baseline 332 kB/s at 85 GB peak, `spacebyte_360m` 329 kB/s (0.99×) at
66 GB peak.

In the real trainer (8 x L40S on node n132, FSDP, `local_batch_size` 8,
`global_batch_size` 768, 40 steps each, back to back in one job):

| config | s / step | throughput per GPU | memory per GPU |
|---|---|---|---|
| `smollm2_360m_flex_en_bpe_baseline` | 18.2 | 10.8k tok/s = 50.1 kB/s | 20.9 GB |
| `spacebyte_360m_flex_en` | 14.7 | 62.1 kB/s (1.24×) | 21.3 GB |

Both steps cover the same text (1.573M tokens = 7.31 MB vs 7.27 MB).

**Dataloader.** The text dataloader builds a `[max_contrastive_seqs, seq_len]`
contrastive mask from Python lists for every row (384 rows by default). At 9472
bytes per row that takes 233 ms per row, i.e. 41 kB/s per worker, and throttles
the GPUs to a fraction of their speed; with `"max_contrastive_seqs": 0` on the
source it takes 3 ms. The spacebyte configs set this (the model takes no
contrastive inputs). Any new source added to a byte-level config needs it too.

**Early loss.** Do not compare the two runs early in training. A BPE model starts
from a token-unigram distribution that already encodes spelling (7.3 nats/token =
1.58 nats/byte after 40 steps), while the byte model has to learn spelling first
(2.60 nats/byte after the same 40 steps). Compare at the end of the run.

`spacebyte_360m` is the smollm2_360m backbone unchanged, run on words instead of
BPE tokens, with the 135m-sized block as byte encoder/decoder. Which split of
compute between bytes and words gives the best loss is not something the paper's
grid settles (it only tried equal depths); `spacebyte_360m_deepbytes` is there to
test the other direction.

## Matching the paper's way: `spacebyte_360m_paper`

The pair above is matched on **wall-clock per byte**. The paper matches differently:
every model gets the same **training-FLOP budget**, FLOPs counted analytically
(App. A.1): `FLOPs/token = 2 m + 2 L (2 W D)` (m = non-embedding params including
the de-embedding, W = attention span), divided by bytes per token; a level above
the bytes is scaled by its slots per byte; training = 3 × inference. A model that is
cheaper per byte then trains on more bytes. It also fixes the shape: as many word
blocks as byte blocks, split evenly before/after, byte width ½ (or ⅔, ¾) of the word
width, byte attention window = byte width.

`scripts/spacebyte_paper_flops.py`:

| model | inference FLOPs/byte | vs baseline | m | steps at equal training FLOPs |
|---|---|---|---|---|
| smollm2_360m (BPE) | 217M | 1.000 | 377M | 2300 |
| `spacebyte_360m` | 203M | 0.939 | 336M | 2450 |
| `spacebyte_360m_deepbytes` | 198M | 0.914 | 271M | 2516 |
| `spacebyte_360m_paper` | 211M | 0.972 | 248M | 2365 |

`spacebyte_360m_paper` = 14 word blocks @1152 + (7+7) byte blocks @576, byte
window 576. 960 has no ½ / ⅔ / ¾ width that is valid with 64-dim heads and 3:1 GQA,
hence 1152. Its config `spacebyte_360m_paper_flex_en` (exp 361) runs 2365 steps of
the same batch, i.e. the baseline's training-FLOP budget and 2.8% more text.
Wall-clock is not matched (see the benchmark below).

Same single-GPU benchmark (one RTX PRO 6000, 24 rows, `logs/bench_spacebyte_paper_rows24.json`):

| model | kB/s | vs baseline | peak GB |
|---|---|---|---|
| smollm2_360m (BPE) | 333 | 1.00× | 85.4 |
| `spacebyte_360m` | 329 | 0.99× | 66.3 |
| `spacebyte_360m_paper` | 276 | 0.83× | 78.1 |

So at equal training FLOPs the paper-shaped run takes about 1.24× the baseline's
wall-clock (2365 / 2300 / 0.83): byte-level blocks do less useful work per GPU-second
than the wide word blocks, which FLOP accounting does not see. On L40S use
`local_batch_size` 8 for it (3.2 GB/row before sharding; 12 rows would be ~95% of 44 GB).

The paper compares Pareto frontiers over a grid of widths and depths; this is one
point of that grid.

## Not done yet

- Generation / sampling (the plan must be rebuilt as bytes are appended).
- HF export (`state_dict_adapter=None`, keep `last_save_in_hf=False`) and the
  lm-evaluation-harness model wrapper.
- Fictive-entity injections in the configs: `get_injection_probabilities` is
  calibrated in BPE tokens per document and needs byte counts.
- Batch-level slot packing (share the word budget across the rows of a batch
  instead of per row), which would recover most of the 9.5% unused word slots.
