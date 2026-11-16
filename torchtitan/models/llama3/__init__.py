# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# from torchtitan.components.loss import build_cross_entropy_loss
from torchtitan.components.loss import build_loss
from torchtitan.distributed.pipeline_parallel import pipeline_llm
from torchtitan.models.common import (
    compute_ffn_hidden_dim,
    FeedForward,
    GQAttention,
    RoPE,
)
from torchtitan.protocols.model_spec import ModelSpec

from .model import Llama3Model, Llama3TransformerBlock
from .parallelize import parallelize_llama
from .state_dict_adapter import Llama3StateDictAdapter

__all__ = [
    "parallelize_llama",
    "Llama3Model",
    "llama3_configs",
]


llama3_configs = {
    "debugmodel": Llama3Model.Config(
        dim=256,
        n_layers=6,
        vocab_size=2048,
        layer=Llama3TransformerBlock.Config(
            feed_forward=FeedForward.Config(
                hidden_dim=compute_ffn_hidden_dim(256, multiple_of=256)
            ),
            attention=GQAttention.Config(
                n_heads=16, attn_backend="sdpa", rope_backend="complex"
            ),
        ),
        rope=RoPE.Config(
            # TODO: find better ways to enforce dim = decoder dim // n_heads, for all models
            dim=256 // 16,
            max_seq_len=131072,
            theta=500000,
            backend="complex",
            scaling="llama",
        ),
    ),
    "debugmodel_flex_attn": Llama3Model.Config(
        dim=256,
        n_layers=6,
        vocab_size=2048,
        layer=Llama3TransformerBlock.Config(
            feed_forward=FeedForward.Config(
                hidden_dim=compute_ffn_hidden_dim(256, multiple_of=256)
            ),
            attention=GQAttention.Config(
                n_heads=16,
                attn_backend="flex",
                attn_mask_type="block_causal",
                rope_backend="complex",
            ),
        ),
        rope=RoPE.Config(
            dim=256 // 16,
            max_seq_len=131072,
            theta=500000,
            backend="complex",
            scaling="llama",
        ),
    ),
    "debugmodel_varlen_attn": Llama3Model.Config(
        dim=256,
        n_layers=6,
        vocab_size=2048,
        layer=Llama3TransformerBlock.Config(
            feed_forward=FeedForward.Config(
                hidden_dim=compute_ffn_hidden_dim(256, multiple_of=256)
            ),
            attention=GQAttention.Config(
                n_heads=16,
                attn_backend="varlen",
                attn_mask_type="block_causal",
                rope_backend="complex",
            ),
        ),
        rope=RoPE.Config(
            dim=256 // 16,
            max_seq_len=131072,
            theta=500000,
            backend="complex",
            scaling="llama",
        ),
    ),
    "160M_mha_baseline": Llama3Model.Config(
        dim=768,
        n_layers=12,
        # vocab_size=32768,
        vocab_size=65536,
        layer=Llama3TransformerBlock.Config(
            feed_forward=FeedForward.Config(
                hidden_dim=compute_ffn_hidden_dim(
                    768, multiple_of=256, ffn_dim_multiplier=1.3
                )
            ),
            attention=GQAttention.Config(
                n_heads=12,
                n_kv_heads=12,        # 1:1 Ratio (Multi-Head Attention)
                attn_backend="sdpa",  # Fast optimized kernel for fixed seq_len
                rope_backend="complex",
            ),
        ),
        rope=RoPE.Config(
            dim=768 // 12,
            max_seq_len=512,
            theta=10000,
            backend="complex",
            scaling="llama",
        ),
    ),
    "160M_mha_flex_baseline": Llama3Model.Config(
        dim=768,
        n_layers=12,
        # vocab_size=32768,
        vocab_size=65536,
        layer=Llama3TransformerBlock.Config(
            feed_forward=FeedForward.Config(
                hidden_dim=compute_ffn_hidden_dim(
                    768, multiple_of=256, ffn_dim_multiplier=1.5
                )
            ),
            attention=GQAttention.Config(
                n_heads=12,
                n_kv_heads=12,        # 1:1 Ratio (Multi-Head Attention)
                attn_backend="flex",  # Fast optimized kernel for packed variable seq_len inputs
                attn_mask_type="block_causal",
                rope_backend="complex",
            ),
        ),
        rope=RoPE.Config(
            dim=768 // 12,
            max_seq_len=2048,
            theta=10000,
            backend="complex",
            scaling="llama",
        ),
    ),
    "160M_gqa_balanced": Llama3Model.Config(
        dim=768,
        n_layers=12,
        layer=Llama3TransformerBlock.Config(
            feed_forward=FeedForward.Config(
                hidden_dim=compute_ffn_hidden_dim(
                    768, multiple_of=256, ffn_dim_multiplier=1.375 # Offset for KV parameter loss
                )
            ),
            attention=GQAttention.Config(
                n_heads=12,
                n_kv_heads=4,         # 3:1 Ratio (Grouped Query Attention)
                attn_backend="sdpa",  # Matches baseline for fair benchmark
                rope_backend="complex",
            ),
        ),
        rope=RoPE.Config(
            dim=768 // 12,
            max_seq_len=256,
            theta=10000,
            backend="complex",
            scaling="llama",
        ),
    ),
    "500M_mha_baseline": Llama3Model.Config(
        dim=1280,
        n_layers=20,
        vocab_size=65536,
        layer=Llama3TransformerBlock.Config(
            feed_forward=FeedForward.Config(
                hidden_dim=compute_ffn_hidden_dim(
                    1280, multiple_of=256, ffn_dim_multiplier=1#.3
                )
            ),
            attention=GQAttention.Config(
                n_heads=16,
                n_kv_heads=16,        # 1:1 Ratio (Multi-Head Attention)
                attn_backend="sdpa",  # Fast optimized kernel for fixed seq_len
                rope_backend="complex",
            ),
        ),
        rope=RoPE.Config(
            dim=1280 // 16,
            max_seq_len=2048,
            theta=10000,
            backend="complex",
            scaling="llama",
        ),
    ),
    "500M_mha_flex_baseline": Llama3Model.Config(
        dim=1280,
        n_layers=20,
        vocab_size=65536,
        layer=Llama3TransformerBlock.Config(
            feed_forward=FeedForward.Config(
                hidden_dim=compute_ffn_hidden_dim(
                    1280, multiple_of=256, ffn_dim_multiplier=1#.3
                )
            ),
            attention=GQAttention.Config(
                n_heads=16,
                n_kv_heads=16,        # 1:1 Ratio (Multi-Head Attention)
                attn_backend="flex",  # Fast optimized kernel for variable seq_len
                attn_mask_type="block_causal",
                rope_backend="complex",
            ),
        ),
        rope=RoPE.Config(
            dim=1280 // 16,
            max_seq_len=2048,
            theta=10000,
            backend="complex",
            scaling="llama",
        ),
    ),
    "smollm2_135m": Llama3Model.Config(
        dim=576,
        n_layers=30,
        vocab_size=49152,       # User override (Standard is 49152)
        enable_weight_tying=True,
        layer=Llama3TransformerBlock.Config(
            feed_forward=FeedForward.Config(
                hidden_dim=compute_ffn_hidden_dim(
                    576, multiple_of=256  # Omitting multiplier defaults to standard 8/3 -> 1536
                )
            ),
            attention=GQAttention.Config(
                n_heads=9,
                n_kv_heads=3,         # 3:1 GQA Ratio
                attn_backend="flex",  # Fast optimized kernel for packed variable seq_len inputs
                attn_mask_type="block_causal",
                rope_backend="complex",
            ),
        ),
        rope=RoPE.Config(
            dim=576 // 9,         # Head dim = 64
            max_seq_len=2048,
            theta=10000,         # SmolLM2 standard theta
            backend="complex",
            scaling="llama",
        ),
    ),

    "smollm2_360m": Llama3Model.Config(
        dim=960,
        n_layers=32,
        vocab_size=65536,    #*2 if tagging # User override (Standard is 49152)
        enable_weight_tying=True,
        # enable_contrastive_alignment=True,
        # contrastive_proj_dim=512,
        layer=Llama3TransformerBlock.Config(
            feed_forward=FeedForward.Config(
                hidden_dim=compute_ffn_hidden_dim(
                    960, multiple_of=256  # Omitting multiplier defaults to standard 8/3 -> 2560
                )
            ),
            attention=GQAttention.Config(
                n_heads=15,
                n_kv_heads=5,         # 3:1 GQA Ratio
                attn_backend="flex",  # Fast optimized kernel for packed variable seq_len inputs
                attn_mask_type="block_causal",
                rope_backend="complex",
            ),
        ),
        rope=RoPE.Config(
            dim=960 // 15,        # Head dim = 64
            max_seq_len=2048,
            theta=10000,         # SmolLM2 standard theta
            backend="complex",
            scaling="llama",
        ),
    ),
    "smollm2_360m_contrastive": Llama3Model.Config(
        dim=960,
        n_layers=32,
        vocab_size=65536,    #*2 if tagging # User override (Standard is 49152)
        enable_weight_tying=True,
        enable_contrastive_alignment=True,
        contrastive_proj_dim=512,
        contrastive_target_layer=4,  # Apply contrastive alignment at this layer index (0-based) -1 is embeddings, 0 is first layer, etc.
        layer=Llama3TransformerBlock.Config(
            feed_forward=FeedForward.Config(
                hidden_dim=compute_ffn_hidden_dim(
                    960, multiple_of=256  # Omitting multiplier defaults to standard 8/3 -> 2560
                )
            ),
            attention=GQAttention.Config(
                n_heads=15,
                n_kv_heads=5,         # 3:1 GQA Ratio
                attn_backend="flex",  # Fast optimized kernel for packed variable seq_len inputs
                attn_mask_type="block_causal",
                rope_backend="complex",
            ),
        ),
        rope=RoPE.Config(
            dim=960 // 15,        # Head dim = 64
            max_seq_len=2048,
            theta=10000,         # SmolLM2 standard theta
            backend="complex",
            scaling="llama",
        ),
    ),
    "smollm2_360m_contrastive_linear": Llama3Model.Config(
        dim=960,
        n_layers=32,
        vocab_size=65536,    #*2 if tagging # User override (Standard is 49152)
        enable_weight_tying=True,
        enable_contrastive_alignment=True,
        contrastive_head_type="linear",  # Use a single linear layer for the contrastive head instead of a 2-layer MLP
        contrastive_proj_dim=512,
        contrastive_target_layer=4,  # Apply contrastive alignment at this layer index (0-based) -1 is embeddings, 0 is first layer, etc.
        layer=Llama3TransformerBlock.Config(
            feed_forward=FeedForward.Config(
                hidden_dim=compute_ffn_hidden_dim(
                    960, multiple_of=256  # Omitting multiplier defaults to standard 8/3 -> 2560
                )
            ),
            attention=GQAttention.Config(
                n_heads=15,
                n_kv_heads=5,         # 3:1 GQA Ratio
                attn_backend="flex",  # Fast optimized kernel for packed variable seq_len inputs
                attn_mask_type="block_causal",
                rope_backend="complex",
            ),
        ),
        rope=RoPE.Config(
            dim=960 // 15,        # Head dim = 64
            max_seq_len=2048,
            theta=10000,         # SmolLM2 standard theta
            backend="complex",
            scaling="llama",
        ),
    ),
    "smollm2_360m_contrastive_identity": Llama3Model.Config(
        dim=960,
        n_layers=32,
        vocab_size=65536,    #*2 if tagging # User override (Standard is 49152)
        enable_weight_tying=True,
        enable_contrastive_alignment=True,
        contrastive_head_type="identity",  # Use a single linear layer for the contrastive head instead of a 2-layer MLP
        contrastive_proj_dim=512,
        contrastive_target_layer=4,  # Apply contrastive alignment at this layer index (0-based) -1 is embeddings, 0 is first layer, etc.
        layer=Llama3TransformerBlock.Config(
            feed_forward=FeedForward.Config(
                hidden_dim=compute_ffn_hidden_dim(
                    960, multiple_of=256  # Omitting multiplier defaults to standard 8/3 -> 2560
                )
            ),
            attention=GQAttention.Config(
                n_heads=15,
                n_kv_heads=5,         # 3:1 GQA Ratio
                attn_backend="flex",  # Fast optimized kernel for packed variable seq_len inputs
                attn_mask_type="block_causal",
                rope_backend="complex",
            ),
        ),
        rope=RoPE.Config(
            dim=960 // 15,        # Head dim = 64
            max_seq_len=2048,
            theta=10000,         # SmolLM2 standard theta
            backend="complex",
            scaling="llama",
        ),
    ),
    # Same as smollm2_360m_contrastive_identity, but applies the (identity) contrastive loss at
    # MULTIPLE depths simultaneously to force Ar<->En alignment to propagate through the upper layers
    # (single layer-4 contrast does not propagate). identity head -> the per-layer heads are
    # nn.Identity (no params), so checkpoints carry no head weights.
    "smollm2_360m_contrastive_identity_multidepth": Llama3Model.Config(
        dim=960,
        n_layers=32,
        vocab_size=65536,
        enable_weight_tying=True,
        enable_contrastive_alignment=True,
        contrastive_head_type="identity",
        contrastive_proj_dim=512,  # ignored for identity
        contrastive_target_layers=[4, 8, 12, 16, 20, 24, 28],
        layer=Llama3TransformerBlock.Config(
            feed_forward=FeedForward.Config(
                hidden_dim=compute_ffn_hidden_dim(960, multiple_of=256)
            ),
            attention=GQAttention.Config(
                n_heads=15,
                n_kv_heads=5,
                attn_backend="flex",
                attn_mask_type="block_causal",
                rope_backend="complex",
            ),
        ),
        rope=RoPE.Config(
            dim=960 // 15,
            max_seq_len=2048,
            theta=10000,
            backend="complex",
            scaling="llama",
        ),
    ),
    # Same as smollm2_360m_contrastive but with early-exit drop enabled: the wordwise translation
    # member only reaches contrastive_target_layer, then the kept (non-translation) tokens are
    # compacted to `keep_len` for the remaining layers + output head. Pair with a training config
    # whose seq_len is ~1.5x keep_len (so the kept/CE budget matches a normal keep_len run) and a
    # source that sets contrastive_early_exit=True. keep_len is sized with headroom above
    # (2/3)*seq_len; tune via the logged kept-token distribution.
    "smollm2_360m_contrastive_shallow": Llama3Model.Config(
        dim=960,
        n_layers=32,
        vocab_size=65536,
        enable_weight_tying=True,
        enable_contrastive_alignment=True,
        contrastive_head_type="identity",
        contrastive_proj_dim=512,
        contrastive_target_layer=4,
        keep_len=2304,  # ~ (2/3)*3072 + ~12% headroom; see the new training config (seq_len=3072)
        layer=Llama3TransformerBlock.Config(
            feed_forward=FeedForward.Config(
                hidden_dim=compute_ffn_hidden_dim(
                    960, multiple_of=256
                )
            ),
            attention=GQAttention.Config(
                n_heads=15,
                n_kv_heads=5,
                attn_backend="flex",
                attn_mask_type="block_causal",
                rope_backend="complex",
            ),
        ),
        rope=RoPE.Config(
            dim=960 // 15,
            max_seq_len=2048,  # auto-synced to training.seq_len (3072) via update_from_config
            theta=10000,
            backend="complex",
            scaling="llama",
        ),
    ),
    "smollm2_360m_contrastive_2xvocab": Llama3Model.Config(
        dim=960,
        n_layers=32,
        vocab_size=65536*2,    #*2 if tagging # User override (Standard is 49152)
        enable_weight_tying=True,
        enable_contrastive_alignment=True,
        contrastive_proj_dim=512,
        contrastive_target_layer=4,  # Apply contrastive alignment at this layer index (0-based) -1 is embeddings, 0 is first layer, etc.
        layer=Llama3TransformerBlock.Config(
            feed_forward=FeedForward.Config(
                hidden_dim=compute_ffn_hidden_dim(
                    960, multiple_of=256  # Omitting multiplier defaults to standard 8/3 -> 2560
                )
            ),
            attention=GQAttention.Config(
                n_heads=15,
                n_kv_heads=5,         # 3:1 GQA Ratio
                attn_backend="flex",  # Fast optimized kernel for packed variable seq_len inputs
                attn_mask_type="block_causal",
                rope_backend="complex",
            ),
        ),
        rope=RoPE.Config(
            dim=960 // 15,        # Head dim = 64
            max_seq_len=2048,
            theta=10000,         # SmolLM2 standard theta
            backend="complex",
            scaling="llama",
        ),
    ),
    "smollm2_360m_contrastive_2xvocab_sameinit": Llama3Model.Config(
        dim=960,
        n_layers=32,
        vocab_size=65536*2,    #*2 if tagging # User override (Standard is 49152)
        enable_weight_tying=True,
        en1en2_shared_embeddings_init=True,
        enable_contrastive_alignment=True,
        contrastive_proj_dim=512,
        contrastive_target_layer=4,  # Apply contrastive alignment at this layer index (0-based) -1 is embeddings, 0 is first layer, etc.
        layer=Llama3TransformerBlock.Config(
            feed_forward=FeedForward.Config(
                hidden_dim=compute_ffn_hidden_dim(
                    960, multiple_of=256  # Omitting multiplier defaults to standard 8/3 -> 2560
                )
            ),
            attention=GQAttention.Config(
                n_heads=15,
                n_kv_heads=5,         # 3:1 GQA Ratio
                attn_backend="flex",  # Fast optimized kernel for packed variable seq_len inputs
                attn_mask_type="block_causal",
                rope_backend="complex",
            ),
        ),
        rope=RoPE.Config(
            dim=960 // 15,        # Head dim = 64
            max_seq_len=2048,
            theta=10000,         # SmolLM2 standard theta
            backend="complex",
            scaling="llama",
        ),
    ),
    "smollm2_360m_2xvocab_sameinit": Llama3Model.Config(
        dim=960,
        n_layers=32,
        vocab_size=65536*2,    #*2 if tagging # User override (Standard is 49152)
        enable_weight_tying=True,
        en1en2_shared_embeddings_init=True,
        layer=Llama3TransformerBlock.Config(
            feed_forward=FeedForward.Config(
                hidden_dim=compute_ffn_hidden_dim(
                    960, multiple_of=256  # Omitting multiplier defaults to standard 8/3 -> 2560
                )
            ),
            attention=GQAttention.Config(
                n_heads=15,
                n_kv_heads=5,         # 3:1 GQA Ratio
                attn_backend="flex",  # Fast optimized kernel for packed variable seq_len inputs
                attn_mask_type="block_causal",
                rope_backend="complex",
            ),
        ),
        rope=RoPE.Config(
            dim=960 // 15,        # Head dim = 64
            max_seq_len=2048,
            theta=10000,         # SmolLM2 standard theta
            backend="complex",
            scaling="llama",
        ),
    ),
    "smollm2_360m_contrastive_2xvocab_sameinit_notying": Llama3Model.Config(
        dim=960,
        n_layers=32,
        vocab_size=65536*2,    #*2 if tagging # User override (Standard is 49152)
        enable_weight_tying=False,
        en1en2_shared_embeddings_init=True,
        # enable_contrastive_alignment=True,
        contrastive_proj_dim=512,
        contrastive_target_layer=4,  # Apply contrastive alignment at this layer index (0-based) -1 is embeddings, 0 is first layer, etc.
        layer=Llama3TransformerBlock.Config(
            feed_forward=FeedForward.Config(
                hidden_dim=compute_ffn_hidden_dim(
                    960, multiple_of=256  # Omitting multiplier defaults to standard 8/3 -> 2560
                )
            ),
            attention=GQAttention.Config(
                n_heads=15,
                n_kv_heads=5,         # 3:1 GQA Ratio
                attn_backend="flex",  # Fast optimized kernel for packed variable seq_len inputs
                attn_mask_type="block_causal",
                rope_backend="complex",
            ),
        ),
        rope=RoPE.Config(
            dim=960 // 15,        # Head dim = 64
            max_seq_len=2048,
            theta=10000,         # SmolLM2 standard theta
            backend="complex",
            scaling="llama",
        ),
    ),
    "smollm2_360m_contrastive_2xvocab_id": Llama3Model.Config(
        dim=960,
        n_layers=32,
        vocab_size=65536*2,    #*2 if tagging # User override (Standard is 49152)
        enable_weight_tying=True,
        contrastive_head_type="identity",
        enable_contrastive_alignment=True,
        contrastive_proj_dim=512,
        contrastive_target_layer=4,  # Apply contrastive alignment at this layer index (0-based) -1 is embeddings, 0 is first layer, etc.
        layer=Llama3TransformerBlock.Config(
            feed_forward=FeedForward.Config(
                hidden_dim=compute_ffn_hidden_dim(
                    960, multiple_of=256  # Omitting multiplier defaults to standard 8/3 -> 2560
                )
            ),
            attention=GQAttention.Config(
                n_heads=15,
                n_kv_heads=5,         # 3:1 GQA Ratio
                attn_backend="flex",  # Fast optimized kernel for packed variable seq_len inputs
                attn_mask_type="block_causal",
                rope_backend="complex",
            ),
        ),
        rope=RoPE.Config(
            dim=960 // 15,        # Head dim = 64
            max_seq_len=2048,
            theta=10000,         # SmolLM2 standard theta
            backend="complex",
            scaling="llama",
        ),
    ),
    "smollm2_360m_contrastive2_2xvocab": Llama3Model.Config(
        dim=960,
        n_layers=32,
        vocab_size=65536*2,    #*2 if tagging # User override (Standard is 49152)
        enable_weight_tying=True,
        enable_contrastive_alignment=True,
        contrastive_proj_dim=512,
        contrastive_target_layer=2,  # Apply contrastive alignment at this layer index (0-based) -1 is embeddings, 0 is first layer, etc.
        layer=Llama3TransformerBlock.Config(
            feed_forward=FeedForward.Config(
                hidden_dim=compute_ffn_hidden_dim(
                    960, multiple_of=256  # Omitting multiplier defaults to standard 8/3 -> 2560
                )
            ),
            attention=GQAttention.Config(
                n_heads=15,
                n_kv_heads=5,         # 3:1 GQA Ratio
                attn_backend="flex",  # Fast optimized kernel for packed variable seq_len inputs
                attn_mask_type="block_causal",
                rope_backend="complex",
            ),
        ),
        rope=RoPE.Config(
            dim=960 // 15,        # Head dim = 64
            max_seq_len=2048,
            theta=10000,         # SmolLM2 standard theta
            backend="complex",
            scaling="llama",
        ),
    ),
    "smollm2_360m_contrastive8_2xvocab": Llama3Model.Config(
        dim=960,
        n_layers=32,
        vocab_size=65536*2,    #*2 if tagging # User override (Standard is 49152)
        enable_weight_tying=True,
        enable_contrastive_alignment=True,
        contrastive_proj_dim=512,
        contrastive_target_layer=8,  # Apply contrastive alignment at this layer index (0-based) -1 is embeddings, 0 is first layer, etc.
        layer=Llama3TransformerBlock.Config(
            feed_forward=FeedForward.Config(
                hidden_dim=compute_ffn_hidden_dim(
                    960, multiple_of=256  # Omitting multiplier defaults to standard 8/3 -> 2560
                )
            ),
            attention=GQAttention.Config(
                n_heads=15,
                n_kv_heads=5,         # 3:1 GQA Ratio
                attn_backend="flex",  # Fast optimized kernel for packed variable seq_len inputs
                attn_mask_type="block_causal",
                rope_backend="complex",
            ),
        ),
        rope=RoPE.Config(
            dim=960 // 15,        # Head dim = 64
            max_seq_len=2048,
            theta=10000,         # SmolLM2 standard theta
            backend="complex",
            scaling="llama",
        ),
    ),
    "smollm2_360m_contrastive8": Llama3Model.Config(
        dim=960,
        n_layers=32,
        vocab_size=65536,    #*2 if tagging # User override (Standard is 49152)
        enable_weight_tying=True,
        enable_contrastive_alignment=True,
        contrastive_proj_dim=512,
        contrastive_target_layer=8,  # Apply contrastive alignment at this layer index (0-based) -1 is embeddings, 0 is first layer, etc.
        layer=Llama3TransformerBlock.Config(
            feed_forward=FeedForward.Config(
                hidden_dim=compute_ffn_hidden_dim(
                    960, multiple_of=256  # Omitting multiplier defaults to standard 8/3 -> 2560
                )
            ),
            attention=GQAttention.Config(
                n_heads=15,
                n_kv_heads=5,         # 3:1 GQA Ratio
                attn_backend="flex",  # Fast optimized kernel for packed variable seq_len inputs
                attn_mask_type="block_causal",
                rope_backend="complex",
            ),
        ),
        rope=RoPE.Config(
            dim=960 // 15,        # Head dim = 64
            max_seq_len=2048,
            theta=10000,         # SmolLM2 standard theta
            backend="complex",
            scaling="llama",
        ),
    ),
    "smollm2_360m_contrastive16_2xvocab": Llama3Model.Config(
        dim=960,
        n_layers=32,
        vocab_size=65536*2,    #*2 if tagging # User override (Standard is 49152)
        enable_weight_tying=True,
        enable_contrastive_alignment=True,
        contrastive_proj_dim=512,
        contrastive_target_layer=16,  # Apply contrastive alignment at this layer index (0-based) -1 is embeddings, 0 is first layer, etc.
        layer=Llama3TransformerBlock.Config(
            feed_forward=FeedForward.Config(
                hidden_dim=compute_ffn_hidden_dim(
                    960, multiple_of=256  # Omitting multiplier defaults to standard 8/3 -> 2560
                )
            ),
            attention=GQAttention.Config(
                n_heads=15,
                n_kv_heads=5,         # 3:1 GQA Ratio
                attn_backend="flex",  # Fast optimized kernel for packed variable seq_len inputs
                attn_mask_type="block_causal",
                rope_backend="complex",
            ),
        ),
        rope=RoPE.Config(
            dim=960 // 15,        # Head dim = 64
            max_seq_len=2048,
            theta=10000,         # SmolLM2 standard theta
            backend="complex",
            scaling="llama",
        ),
    ),
    "smollm2_360m_contrastive16": Llama3Model.Config(
        dim=960,
        n_layers=32,
        vocab_size=65536,    #*2 if tagging # User override (Standard is 49152)
        enable_weight_tying=True,
        enable_contrastive_alignment=True,
        contrastive_proj_dim=512,
        contrastive_target_layer=16,  # Apply contrastive alignment at this layer index (0-based) -1 is embeddings, 0 is first layer, etc.
        layer=Llama3TransformerBlock.Config(
            feed_forward=FeedForward.Config(
                hidden_dim=compute_ffn_hidden_dim(
                    960, multiple_of=256  # Omitting multiplier defaults to standard 8/3 -> 2560
                )
            ),
            attention=GQAttention.Config(
                n_heads=15,
                n_kv_heads=5,         # 3:1 GQA Ratio
                attn_backend="flex",  # Fast optimized kernel for packed variable seq_len inputs
                attn_mask_type="block_causal",
                rope_backend="complex",
            ),
        ),
        rope=RoPE.Config(
            dim=960 // 15,        # Head dim = 64
            max_seq_len=2048,
            theta=10000,         # SmolLM2 standard theta
            backend="complex",
            scaling="llama",
        ),
    ),
    "smollm2_360m_2xvocab": Llama3Model.Config(
        dim=960,
        n_layers=32,
        vocab_size=65536*2,
        enable_weight_tying=True,
        # enable_contrastive_alignment=True,
        # contrastive_proj_dim=512,
        layer=Llama3TransformerBlock.Config(
            feed_forward=FeedForward.Config(
                hidden_dim=compute_ffn_hidden_dim(
                    960, multiple_of=256  # Omitting multiplier defaults to standard 8/3 -> 2560
                )
            ),
            attention=GQAttention.Config(
                n_heads=15,
                n_kv_heads=5,         # 3:1 GQA Ratio
                attn_backend="flex",  # Fast optimized kernel for packed variable seq_len inputs
                attn_mask_type="block_causal",
                rope_backend="complex",
            ),
        ),
        rope=RoPE.Config(
            dim=960 // 15,        # Head dim = 64
            max_seq_len=2048,
            theta=10000,         # SmolLM2 standard theta
            backend="complex",
            scaling="llama",
        ),
    ),
    "smollm2_360m_3xvocab": Llama3Model.Config(
        dim=960,
        n_layers=32,
        vocab_size=65536*3,
        enable_weight_tying=True,
        # enable_contrastive_alignment=True,
        # contrastive_proj_dim=512,
        layer=Llama3TransformerBlock.Config(
            feed_forward=FeedForward.Config(
                hidden_dim=compute_ffn_hidden_dim(
                    960, multiple_of=256  # Omitting multiplier defaults to standard 8/3 -> 2560
                )
            ),
            attention=GQAttention.Config(
                n_heads=15,
                n_kv_heads=5,         # 3:1 GQA Ratio
                attn_backend="flex",  # Fast optimized kernel for packed variable seq_len inputs
                attn_mask_type="block_causal",
                rope_backend="complex",
            ),
        ),
        rope=RoPE.Config(
            dim=960 // 15,        # Head dim = 64
            max_seq_len=2048,
            theta=10000,         # SmolLM2 standard theta
            backend="complex",
            scaling="llama",
        ),
    ),
    "8B": Llama3Model.Config(
        dim=4096,
        n_layers=32,
        layer=Llama3TransformerBlock.Config(
            feed_forward=FeedForward.Config(
                hidden_dim=compute_ffn_hidden_dim(
                    4096, multiple_of=1024, ffn_dim_multiplier=1.3
                )
            ),
            attention=GQAttention.Config(
                n_heads=32, n_kv_heads=8, attn_backend="sdpa", rope_backend="complex"
            ),
        ),
        rope=RoPE.Config(
            dim=4096 // 32,
            max_seq_len=131072,
            theta=500000,
            backend="complex",
            scaling="llama",
        ),
    ),
    "8B_flex": Llama3Model.Config(
        dim=4096,
        n_layers=32,
        layer=Llama3TransformerBlock.Config(
            feed_forward=FeedForward.Config(
                hidden_dim=compute_ffn_hidden_dim(
                    4096, multiple_of=1024, ffn_dim_multiplier=1.3
                )
            ),
            attention=GQAttention.Config(
                n_heads=32,
                n_kv_heads=8,
                attn_backend="flex",
                attn_mask_type="block_causal",
                rope_backend="complex",
            ),
        ),
        rope=RoPE.Config(
            dim=4096 // 32,
            max_seq_len=131072,
            theta=500000,
            backend="complex",
            scaling="llama",
        ),
    ),
    "8B_varlen": Llama3Model.Config(
        dim=4096,
        n_layers=32,
        layer=Llama3TransformerBlock.Config(
            feed_forward=FeedForward.Config(
                hidden_dim=compute_ffn_hidden_dim(
                    4096, multiple_of=1024, ffn_dim_multiplier=1.3
                )
            ),
            attention=GQAttention.Config(
                n_heads=32,
                n_kv_heads=8,
                attn_backend="varlen",
                attn_mask_type="block_causal",
                rope_backend="complex",
            ),
        ),
        rope=RoPE.Config(
            dim=4096 // 32,
            max_seq_len=131072,
            theta=500000,
            backend="complex",
            scaling="llama",
        ),
    ),
    "70B": Llama3Model.Config(
        dim=8192,
        n_layers=80,
        layer=Llama3TransformerBlock.Config(
            feed_forward=FeedForward.Config(
                hidden_dim=compute_ffn_hidden_dim(
                    8192, multiple_of=4096, ffn_dim_multiplier=1.3
                )
            ),
            attention=GQAttention.Config(
                n_heads=64, n_kv_heads=8, attn_backend="sdpa", rope_backend="complex"
            ),
        ),
        rope=RoPE.Config(
            dim=8192 // 64,
            max_seq_len=131072,
            theta=500000,
            backend="complex",
            scaling="llama",
        ),
    ),
    "405B": Llama3Model.Config(
        dim=16384,
        n_layers=126,
        layer=Llama3TransformerBlock.Config(
            feed_forward=FeedForward.Config(
                hidden_dim=compute_ffn_hidden_dim(
                    16384, multiple_of=4096, ffn_dim_multiplier=1.2
                )
            ),
            attention=GQAttention.Config(
                n_heads=128, n_kv_heads=8, attn_backend="sdpa", rope_backend="complex"
            ),
        ),
        rope=RoPE.Config(
            dim=16384 // 128,
            max_seq_len=131072,
            theta=500000,
            backend="complex",
            scaling="llama",
        ),
    ),
}

# Shallow-contrastive variants with alternative projection heads, derived from
# "smollm2_360m_contrastive_shallow" (same dim/layers/keep_len/target_layer, only the head differs).
# "linear" / "identity" put more of the contrastive pressure on the layer-`target` representation
# itself instead of letting a 2-layer MLP absorb it into a throwaway projection.
import dataclasses as _dc

for _head in ("linear", "identity"):
    llama3_configs[f"smollm2_360m_contrastive_shallow_{_head}"] = _dc.replace(
        llama3_configs["smollm2_360m_contrastive_shallow"],
        contrastive_head_type=_head,
    )

# Hybrid (partial) anchor embedding variant of "smollm2_360m" -- same architecture, but
# tok_embeddings is a HybridAnchorEmbedding (matched AR/EN 1-to-1 token pairs share the first
# half of the embedding dim). Registered here (not just wired into the
# smollm2_360m_flex_hybrid_anchor Trainer config in config_registry.py) so tools that resolve a
# model purely by flavor name -- e.g. scripts/checkpoint_conversion/convert_to_hf.py's
# `model_registry(model_flavor)` -- can build the matching architecture directly via
# --model_flavor=smollm2_360m_hybrid_anchor instead of accidentally building the stock
# (non-anchor) model and failing to load an anchor checkpoint into it.
llama3_configs["smollm2_360m_hybrid_anchor"] = _dc.replace(
    llama3_configs["smollm2_360m"],
    anchor_embedding_path="/home/adamga/leshemg/adamga/data/translations/ar_en_1to1_token_map.json",
    anchor_shared_dim_fraction=0.5,
)

# Tagged hybrid-anchor variant of "smollm2_360m_2xvocab" -- the doubled vocab is split into an
# EN-origin first half [0, 65536) and a "tagged" AR-origin second half [65536, 131072). Each
# second-half token V+i is partially tied (shared anchor subspace) to its first-half twin i via the
# synthetic "identity_shift:65536" anchor map (see HybridAnchorEmbedding._compute_group_id_list),
# so no data file is needed. Pair with a training config that translates Arabic word-wise to English
# and then tags the AR-origin tokens into the second half (stochastic_word_tagging, vocab_size
# 65536) -- see smollm2_360m_flex_en_TrAr_hybrid_anchor in config_registry.py. Registered here (not
# only wired into that Trainer config) so flavor-name resolvers -- e.g.
# scripts/checkpoint_conversion/convert_to_hf.py's model_registry(model_flavor) -- rebuild the exact
# architecture instead of the stock 2xvocab (non-anchor) model.
llama3_configs["smollm2_360m_tagged_hybrid_anchor"] = _dc.replace(
    llama3_configs["smollm2_360m_2xvocab"],
    anchor_embedding_path="identity_shift:65536",
    anchor_shared_dim_fraction=0.999,
    enable_weight_tying=True,  # weight tying is incompatible with the identity_shift anchor map
)
llama3_configs["smollm2_360m_tagged_hybrid_anchor_0.99"] = _dc.replace(
    llama3_configs["smollm2_360m_2xvocab"],
    anchor_embedding_path="identity_shift:65536",
    anchor_shared_dim_fraction=0.99,
    enable_weight_tying=True,  # weight tying is incompatible with the identity_shift anchor map
)

# "Full-tie fraction-of-tokens" variants: near-fully tie (anchor_shared_dim_fraction=0.999, i.e.
# nearly the ENTIRE embedding dim is shared within an anchored pair, leaving a 1-dim independent
# sliver) but only for the first `token_fraction` of the token pairs -- via the
# "identity_shift:65536:<token_fraction>" map. The remaining tagged tokens
# (and their untagged counterparts) stay fully independent. token_fraction is orthogonal to
# shared_dim_fraction: it picks WHICH pairs anchor, not how much of the dim they share. p08/p16/p32/p64
# tie 8/16/32/64% of tokens. Pair with the matching smollm2_360m_flex_en1_en2_hybrid_anchor_fulltie_p*
# Trainer configs in config_registry.py.
def tie_pct_tag(pct: float | int) -> str:
    """Flavor/folder suffix for a tie percentage: 0.1 -> "00_1", 2 -> "02", 64 -> "64".

    Fractional percentages need this because "{:02d}" only accepts ints -- formatting 0.1 with
    it raises ValueError at import time, which takes down the whole llama3 module (and with it
    every config and every checkpoint-conversion script, not just the fulltie ones).
    """
    if float(pct).is_integer():
        return f"{int(pct):02d}"
    whole, frac = str(float(pct)).split(".")
    return f"{int(whole):02d}_{frac}"


for _tie_pct in (0.1, 0.5, 2, 4, 8, 16, 32, 64):
    llama3_configs[f"smollm2_360m_tagged_hybrid_anchor_fulltie_p{tie_pct_tag(_tie_pct)}"] = _dc.replace(
        llama3_configs["smollm2_360m_2xvocab"],
        anchor_embedding_path=f"identity_shift:65536:{_tie_pct / 100}",
        anchor_shared_dim_fraction=0.999,  # near-full tie: keeps a 1-dim independent sliver per pair
        enable_weight_tying=True,
    )

# Same fulltie mechanism, but the tied set is not an id prefix: it is exactly the 5,255 English
# tokens the AR/EN anchor experiments use as anchors (built by
# scripts/build_en1_en2_aranchor_map.py). A p-cut is a frequency cut -- ids track frequency rank
# (Spearman +0.68) -- whereas these ids are scattered (259..65529, median 17718), so this arm ties
# 8.0% of the vocabulary yet covers only ~47% of English tokens, versus 69% for the same-SIZE
# prefix cut p08 and 50% for the coverage-matched p02. Comparing the three separates "how many
# types are tied" from "how much running text is covered". It also makes the tied token set
# identical to the AR/EN experiments', removing that confound when their KT scores are compared.
llama3_configs["smollm2_360m_tagged_hybrid_anchor_fulltie_aranchors"] = _dc.replace(
    llama3_configs["smollm2_360m_2xvocab"],
    anchor_embedding_path="/home/adamga/leshemg/adamga/data/translations/en1_en2_aranchor_tie_map.json",
    anchor_shared_dim_fraction=0.999,
    enable_weight_tying=True,
)

# Arabic-side twin: ties the ARABIC half (the id_remap KEYS) of the same 1-to-1 translation pairs
# whose ENGLISH half the arm above ties. Both tie 5,255 tokens, so the two are count-matched;
# they are not coverage-matched (34.6% vs 47.0% of own-language document tokens), because Arabic
# fragments into more tokens per word under the 65k_paired tokenizer.
llama3_configs["smollm2_360m_tagged_hybrid_anchor_fulltie_aranchors_ar"] = _dc.replace(
    llama3_configs["smollm2_360m_2xvocab"],
    anchor_embedding_path="/home/adamga/leshemg/adamga/data/translations/ar1_ar2_aranchor_tie_map.json",
    anchor_shared_dim_fraction=0.999,
    enable_weight_tying=True,
)


# ---------------------------------------------------------------------------------------
# Frozen off-the-shelf anchored embedding (Gemma-3-270m).
#
# emb(t) = concat(anchor(t), E[t]) where E is Gemma-3-270m's 640-dim input embedding, so the
# model dim is 2*640 = 1280 with NO dimensionality reduction -- the pretrained vectors are used
# verbatim. Matched AR/EN token pairs index the identical anchor row. Both tables are frozen.
#
# Block shape mirrors smollm2_360m: head_dim 1280/20 = 64 and the same RoPE theta, so the only
# intended differences from the existing runs are the width, the vocabulary and the embedding.
# 32 layers at width 1280 is ~1.8x the compute of the 360M baseline.
#
# vocab_size must equal the pruned tokenizer's size (scripts/prune_bpe_tokenizer.py). A stale
# value fails loudly: HybridAnchorEmbedding checks the bundle's table shapes against the
# configured vocab_size at init.
_GEMMA_VOCAB = 108_320
_FROZEN_ROOT = "/home/adamga/leshemg/adamga/data/frozen_anchor"

llama3_configs["gemma1280_base"] = Llama3Model.Config(
    dim=1280,
    n_layers=32,
    vocab_size=_GEMMA_VOCAB,
    enable_weight_tying=True,
    layer=Llama3TransformerBlock.Config(
        feed_forward=FeedForward.Config(
            hidden_dim=compute_ffn_hidden_dim(1280, multiple_of=256)  # 3584
        ),
        attention=GQAttention.Config(
            n_heads=20,
            n_kv_heads=5,  # 4:1 GQA
            attn_backend="flex",
            attn_mask_type="block_causal",
            rope_backend="complex",
        ),
    ),
    rope=RoPE.Config(
        dim=1280 // 20,  # head dim 64, same as smollm2_360m
        max_seq_len=2048,
        theta=10000,
        backend="complex",
        scaling="llama",
    ),
)

# Primary: frozen structured embedding, tied head + learnable softmax temperature (a frozen
# tied head cannot otherwise correct its own logit scale).
llama3_configs["gemma1280_frozen_anchor_tied"] = _dc.replace(
    llama3_configs["gemma1280_base"],
    anchor_embedding_path=f"{_FROZEN_ROOT}/bundle_anchor_tied",
    pretrained_bundle_path=f"{_FROZEN_ROOT}/bundle_anchor_tied",
    anchor_shared_dim_fraction=0.5,
    freeze_tok_embeddings=True,
    enable_weight_tying=True,
    learnable_logit_scale=True,
    cache_dense_embedding=True,
    cache_embedding_dtype="bfloat16",
)

# Secondary: freeze only the input side, leave the LM head trainable and untied.
llama3_configs["gemma1280_frozen_anchor_untied"] = _dc.replace(
    llama3_configs["gemma1280_frozen_anchor_tied"],
    anchor_embedding_path=f"{_FROZEN_ROOT}/bundle_anchor_untied",
    pretrained_bundle_path=f"{_FROZEN_ROOT}/bundle_anchor_untied",
    enable_weight_tying=False,
    learnable_logit_scale=False,
)

# Control: anchor(t) = E[t] for EVERY token, i.e. emb = [E[t]; E[t]]. Same frozen pretrained
# values, same doubled dim, but ZERO cross-lingual sharing -- isolates the AR<->EN tying from
# both the pretrained init and the dim duplication. This is the primary comparison.
llama3_configs["gemma1280_frozen_selfanchor_tied"] = _dc.replace(
    llama3_configs["gemma1280_frozen_anchor_tied"],
    anchor_embedding_path=f"{_FROZEN_ROOT}/bundle_self_tied",
    pretrained_bundle_path=f"{_FROZEN_ROOT}/bundle_self_tied",
)

# Variant: unmatched Arabic tokens anchor on themselves instead of on the global English mean.
# Worth having because ~46% of Arabic corpus mass has no dictionary entry, and under the
# global-mean rule all of it shares one constant anchor row.
llama3_configs["gemma1280_frozen_anchor_selfunmatched_tied"] = _dc.replace(
    llama3_configs["gemma1280_frozen_anchor_tied"],
    anchor_embedding_path=f"{_FROZEN_ROOT}/bundle_anchor_selfunmatched_tied",
    pretrained_bundle_path=f"{_FROZEN_ROOT}/bundle_anchor_selfunmatched_tied",
)

# Control: identical group structure, but random init -- isolates "pretrained" from
# "frozen + structured". pretrained_bundle_path=None keeps the bundle's groups and drops its
# values. cache_dense_embedding stays on (still frozen, so still safe to cache).
llama3_configs["gemma1280_frozen_anchor_random_tied"] = _dc.replace(
    llama3_configs["gemma1280_frozen_anchor_tied"],
    pretrained_bundle_path=None,
)

# Control: same structure and pretrained init, but TRAINABLE -- isolates "frozen" from
# "structured + pretrained".
llama3_configs["gemma1280_anchor_trainable_tied"] = _dc.replace(
    llama3_configs["gemma1280_frozen_anchor_tied"],
    freeze_tok_embeddings=False,
    cache_dense_embedding=False,
    learnable_logit_scale=False,
)

# Reference run: ordinary trainable embedding at the same width/tokenizer. Mandatory -- no
# existing run shares this architecture or vocabulary, so nothing else is a valid comparison.
llama3_configs["gemma1280_baseline_tied"] = llama3_configs["gemma1280_base"]


# ---------------------------------------------------------------------------------------
# Scale sweep (75M / 135M / 220M) for the en1_en2 / en_ar / en_TrAr knowledge-transfer arms.
# Same block recipe as smollm2_360m (tied embeddings, flex block-causal attention, 3:1 GQA,
# head dim 64, theta 10000, seq 2048) -- only width/depth/FFN change. FFN dims equal the 8/3
# rule (compute_ffn_hidden_dim(dim, 256)) but are written out explicitly. Each scale has a
# 1x vocab (65536, en_ar / en_TrAr) and a 2x vocab (131072, en1_en2) flavor.
# Param counts (tied, 1x vocab, total / non-emb): 75m 75.5M / 50.3M, 135m 144M / 106M,
# 220m 227M / 176M. 75m uses 32 layers: with head dim 64 + 3:1 GQA + 8/3 FFN the only width
# below 576 is 384, so depth is the free knob (16L would be only 50M total). Trainer configs: llama3_{scale}_flex_* in config_registry.py (325-333).
def _scale_flavor(
    dim: int, n_layers: int, ffn_dim: int, n_heads: int, n_kv_heads: int, vocab_size: int
) -> Llama3Model.Config:
    return Llama3Model.Config(
        dim=dim,
        n_layers=n_layers,
        vocab_size=vocab_size,
        enable_weight_tying=True,
        layer=Llama3TransformerBlock.Config(
            feed_forward=FeedForward.Config(hidden_dim=ffn_dim),
            attention=GQAttention.Config(
                n_heads=n_heads,
                n_kv_heads=n_kv_heads,
                attn_backend="flex",
                attn_mask_type="block_causal",
                rope_backend="complex",
            ),
        ),
        rope=RoPE.Config(
            dim=dim // n_heads,  # head dim 64 for all three scales
            max_seq_len=2048,
            theta=10000,
            backend="complex",
            scaling="llama",
        ),
    )


for _scale, (_dim, _n_layers, _ffn, _nh, _nkv) in {
    "75m": (384, 32, 1024, 6, 2),  # 32L (not 16) to reach ~75M total; depth matches the 28-32L family
    "135m": (576, 30, 1536, 9, 3),
    "220m": (768, 28, 2048, 12, 4),
    # 600m: 585M total / 510M non-emb (tied, 1x vocab). Width and heads follow MobileLLM-600M
    # (1152, 18/6), the lineage our 135m/360m shapes (576x30, 960x32) come from. 36L keeps the
    # width/depth ratio on the sweep's trend (12 -> 19 -> 27 -> 30 -> 32).
    "600m": (1152, 36, 3072, 18, 6),
}.items():
    llama3_configs[f"llama3_{_scale}"] = _scale_flavor(_dim, _n_layers, _ffn, _nh, _nkv, 65536)
    llama3_configs[f"llama3_{_scale}_2xvocab"] = _scale_flavor(_dim, _n_layers, _ffn, _nh, _nkv, 65536 * 2)


def model_registry(flavor: str) -> ModelSpec:
    return ModelSpec(
        name="llama3",
        flavor=flavor,
        model=llama3_configs[flavor],
        parallelize_fn=parallelize_llama,
        pipelining_fn=pipeline_llm,
        # build_loss_fn=build_cross_entropy_loss,
        build_loss_fn=build_loss,
        post_optimizer_build_fn=None,
        state_dict_adapter=Llama3StateDictAdapter,
    )
