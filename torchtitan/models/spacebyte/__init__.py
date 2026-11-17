# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
#
# Hierarchical byte-level decoder (SpaceByte, arXiv:2404.14408) on the Llama3 block.
# See README.md for the design and how the flavors were calibrated.

from torchtitan.components.loss import build_loss
from torchtitan.models.common import (
    compute_ffn_hidden_dim,
    FeedForward,
    GQAttention,
    RoPE,
)
from torchtitan.models.llama3.model import Llama3TransformerBlock
from torchtitan.models.llama3.parallelize import parallelize_llama
from torchtitan.protocols.model_spec import ModelSpec

from .model import LevelConfig, SpaceByteModel

__all__ = [
    "LevelConfig",
    "SpaceByteModel",
    "level",
    "spacebyte_configs",
    "model_registry",
]

_HEAD_DIM = 64


def level(
    dim: int,
    n_pre: int,
    n_post: int = 0,
    *,
    boundary: str | None = None,
    max_len: int | None = None,
    attn_window: int | None = None,
) -> LevelConfig:
    """A level built with the smollm2_360m block recipe: head dim 64, 3:1 GQA,
    SwiGLU FFN = 8/3 x dim (rounded up to 256), flex block-causal attention."""
    n_heads = dim // _HEAD_DIM
    return LevelConfig(
        dim=dim,
        n_pre=n_pre,
        n_post=n_post,
        boundary=boundary,
        max_len=max_len,
        attn_window=attn_window,
        layer=Llama3TransformerBlock.Config(
            feed_forward=FeedForward.Config(
                hidden_dim=compute_ffn_hidden_dim(dim, multiple_of=256)
            ),
            attention=GQAttention.Config(
                n_heads=n_heads,
                n_kv_heads=max(1, n_heads // 3),
                attn_backend="flex",
                attn_mask_type="block_causal",
                rope_backend="complex",
            ),
        ),
    )


def _model(*levels: LevelConfig, max_seq_len: int) -> SpaceByteModel.Config:
    return SpaceByteModel.Config(
        levels=list(levels),
        vocab_size=256,
        rope=RoPE.Config(
            dim=_HEAD_DIM,
            max_seq_len=max_seq_len,  # synced to training.seq_len by the trainer
            theta=10000,  # same RoPE as smollm2_360m, shared by all levels
            backend="complex",
            scaling="llama",
        ),
    )


def bytes_words(
    *,
    byte_dim: int,
    byte_layers: tuple[int, int],
    word_dim: int,
    word_layers: int,
    seq_len: int = 9472,
    word_len: int = 1728,
    byte_window: int | None = 512,
    rule: str = "spacebyte_utf8",
) -> SpaceByteModel.Config:
    """Two-level SpaceByte: bytes -> words -> bytes.

    Defaults are calibrated on English FineWeb-Edu (scripts/measure_byte_word_token_stats.py):
    9472 bytes is the text of 2048 tokens of the 65k BPE (4.65 bytes/token); a row of
    that length holds 1565 +- 83 words, so 1728 slots leaves 0.11% of words unlifted
    (2.4% of rows run over) with 9.5% of the slots unused.
    """
    return _model(
        level(byte_dim, byte_layers[0], byte_layers[1], attn_window=byte_window),
        level(word_dim, word_layers, boundary=rule, max_len=word_len),
        max_seq_len=seq_len,
    )


spacebyte_configs = {
    # The smollm2_360m backbone (32 x 960, FFN 2560, 15/5 heads) run on WORDS instead of
    # BPE tokens, between 3 + 3 byte-level blocks at 576 (the smollm2_135m block).
    # 336M params (smollm2_360m: 315M + 63M tied embedding). Compute-matched to
    # smollm2_360m per byte of corpus: 0.98x its train throughput on a pro_6000.
    "spacebyte_360m": bytes_words(
        byte_dim=576, byte_layers=(3, 3), word_dim=960, word_layers=32
    ),
    # Same budget shifted towards the byte level (about half of the compute, closer to
    # the paper's split): 24 word blocks, 5 + 5 byte blocks. 272M params, 0.94x.
    "spacebyte_360m_deepbytes": bytes_words(
        byte_dim=576, byte_layers=(5, 5), word_dim=960, word_layers=24
    ),
    # The paper's shape rules (Sec. 4 / Table 3): as many word blocks as byte blocks
    # (14 = 7 + 7), byte width = word width / 2, byte attention window = byte width.
    # 960 has no valid half/two-thirds/three-quarter width with 64-dim heads and 3:1
    # GQA, so the word width is 1152; depth 14 makes its inference FLOPs per byte by
    # the paper's accounting 0.97x smollm2_360m (scripts/spacebyte_paper_flops.py).
    # 248M params. Trained on an equal training-FLOP budget, not equal wall-clock.
    "spacebyte_360m_paper": bytes_words(
        byte_dim=576, byte_layers=(7, 7), word_dim=1152, word_layers=14, byte_window=576
    ),
    # Tiny 2-level model for smoke tests.
    "debugmodel": _model(
        level(128, 1, 1, attn_window=64),
        level(256, 2, boundary="spacebyte_utf8", max_len=96),
        max_seq_len=512,
    ),
    # Tiny 3-level model (bytes -> words -> sentences) exercising the general path.
    "debugmodel_3level": _model(
        level(128, 1, 1, attn_window=64),
        level(192, 1, 1, boundary="spacebyte_utf8", max_len=96),
        level(256, 2, boundary="sentence_punct", max_len=24),
        max_seq_len=512,
    ),
}


def model_registry(flavor: str) -> ModelSpec:
    return ModelSpec(
        name="spacebyte",
        flavor=flavor,
        model=spacebyte_configs[flavor],
        # The model keeps the Llama3Model layout (tok_embeddings / layers / norm /
        # output), so per-block compile and FSDP are literally the llama3 ones.
        parallelize_fn=parallelize_llama,
        pipelining_fn=None,
        build_loss_fn=build_loss,
        post_optimizer_build_fn=None,
        state_dict_adapter=None,
    )
