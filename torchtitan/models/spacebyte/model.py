# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
#
# Hierarchical byte-level decoder (SpaceByte, arXiv:2404.14408), generalized to any
# number of nested levels and built from the Llama3 transformer block.
#
#   level 0 (bytes):  n_pre blocks ──────────────┐          ┌──> n_post blocks -> logits
#   level 1 (words):         lift ──> n_pre ──┐  │ (skip)   │ merge (+=)
#   level 2 (e.g. sentences):        lift ──> blocks ──> merge
#
# "lift" gathers the hidden state at the last byte of every unit into the next level;
# "merge" adds the coarse level's output back at those same positions. Positions that
# are not lifted skip the coarse levels entirely. See README.md.

import dataclasses
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from torchtitan.components.tokenizer import BaseTokenizer
from torchtitan.models.common.decoder import TransformerBlock
from torchtitan.models.common.rope import RoPE
from torchtitan.models.common.utils import trunc_normal_
from torchtitan.protocols.model import BaseModel
from torchtitan.tools.logging import logger

from .boundaries import BOUNDARY_RULES, build_plan


@dataclass(kw_only=True, slots=True)
class LevelConfig:
    """One level of the hierarchy. ``levels[0]`` is the byte level."""

    dim: int
    # Blocks run before descending into the next (coarser) level. For the last level
    # these are all of its blocks.
    n_pre: int
    # Blocks run after the coarser level has been merged back (0 for the last level).
    n_post: int = 0
    layer: TransformerBlock.Config
    # Name in boundaries.BOUNDARY_RULES of the rule that picks which positions of the
    # level below are lifted into this one. None for level 0.
    boundary: str | None = None
    # Sequence-length budget of this level, per row. Level 0 always uses the input
    # length (training.seq_len), so leave it None there.
    max_len: int | None = None
    # Causal sliding-window attention over this level's positions (None = full causal).
    attn_window: int | None = None


class SpaceByteModel(BaseModel):
    """N-level hierarchical decoder. Two levels (bytes, words) is SpaceByte."""

    @dataclass(kw_only=True, slots=True)
    class Config(BaseModel.Config):
        levels: list[LevelConfig]
        # One RoPE table shared by every level, so all levels need the same head dim.
        rope: RoPE.Config
        vocab_size: int = 256
        norm_eps: float = 1e-5
        # Used to build the plan when forward() is called without one (eval scripts,
        # generation). In training the trainer's tokenizer.eos_id is used.
        eos_id: int = 255

        # The trainer and parallelize_llama read ``config.layer.attention`` to decide
        # whether to call get_attention_masks / how to parallelize.
        @property
        def layer(self) -> TransformerBlock.Config:
            return self.levels[0].layer

        @property
        def dim(self) -> int:
            return self.levels[0].dim

        @property
        def n_layers(self) -> int:
            return sum(lv.n_pre + lv.n_post for lv in self.levels)

        def update_from_config(self, *, trainer_config, **kwargs) -> None:
            seq_len = trainer_config.training.seq_len
            parallelism = trainer_config.parallelism
            for attr in (
                "tensor_parallel_degree",
                "pipeline_parallel_degree",
                "context_parallel_degree",
            ):
                if (getattr(parallelism, attr, 1) or 1) > 1:
                    raise NotImplementedError(
                        f"{attr} > 1 is not supported for the hierarchical model: "
                        "levels have different sequence lengths and are connected by "
                        "gather / index_add. Use FSDP / data parallelism."
                    )
            self.rope = dataclasses.replace(self.rope, max_seq_len=seq_len)
            self.validate(seq_len)

        def validate(self, seq_len: int) -> None:
            assert len(self.levels) >= 1
            below = seq_len
            for k, lv in enumerate(self.levels):
                attn = lv.layer.attention
                if attn.attn_backend != "flex":
                    raise ValueError(
                        f"level {k}: attn_backend must be 'flex' (document, window and "
                        f"padding masks are BlockMasks), got {attn.attn_backend!r}"
                    )
                if lv.dim % attn.n_heads or lv.dim // attn.n_heads != self.rope.dim:
                    raise ValueError(
                        f"level {k}: head dim {lv.dim}/{attn.n_heads} must equal the "
                        f"shared rope.dim={self.rope.dim}"
                    )
                last = k == len(self.levels) - 1
                if last and lv.n_post:
                    raise ValueError("the last level has nothing above it: n_post must be 0")
                if k == 0:
                    if lv.boundary is not None or lv.max_len not in (None, seq_len):
                        raise ValueError(
                            "level 0 is the input sequence: leave boundary and max_len unset"
                        )
                    continue
                if lv.boundary not in BOUNDARY_RULES:
                    raise ValueError(
                        f"level {k}: unknown boundary rule {lv.boundary!r}; "
                        f"registered: {sorted(BOUNDARY_RULES)}"
                    )
                if lv.max_len is None or not 0 < lv.max_len <= below:
                    raise ValueError(
                        f"level {k}: max_len must be set and <= the level below "
                        f"({below}), got {lv.max_len}"
                    )
                below = lv.max_len

        def get_nparams_and_flops(
            self, model: nn.Module, seq_len: int
        ) -> tuple[int, int]:
            """FLOPs per input byte, torchtitan convention (6 x params + attention),
            with each level weighted by how many of its positions exist per byte."""
            nparams = sum(p.numel() for p in model.parameters())
            flops = 6 * sum(p.numel() for p in model.output.parameters())
            for k, lv in enumerate(self.levels):
                length = seq_len if k == 0 else lv.max_len
                per_block = sum(
                    p.numel() for p in model.layers[model.level_layers[k][0]].parameters()
                )
                span = min(lv.attn_window or length, length)
                per_position = (lv.n_pre + lv.n_post) * (
                    6 * per_block + 6 * 2 * lv.dim * span
                )
                flops += per_position * length / seq_len
            return nparams, int(flops)

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        levels = config.levels
        n_levels = len(levels)

        self.tok_embeddings = nn.Embedding(config.vocab_size, levels[0].dim)
        self.rope = config.rope.build()
        self.register_buffer("freqs_cis", self.rope.cache, persistent=False)

        # All blocks live in ONE flat ModuleDict in execution order, exactly like
        # Llama3Model.layers, so parallelize_llama (per-block compile + FSDP) and the
        # checkpoint layout work unchanged. ``pre`` / ``post`` hold the keys per level.
        self.layers = nn.ModuleDict()
        self.pre: list[list[str]] = [[] for _ in levels]
        self.post: list[list[str]] = [[] for _ in levels]
        schedule = [(k, self.pre, levels[k].n_pre) for k in range(n_levels)]
        schedule += [(k, self.post, levels[k].n_post) for k in reversed(range(n_levels))]
        total = config.n_layers
        for k, group, count in schedule:
            for _ in range(count):
                key = str(len(self.layers))
                self.layers[key] = levels[k].layer.build(
                    layer_id=len(self.layers), dim=levels[k].dim, n_layers=total
                )
                group[k].append(key)
        self.level_layers = [self.pre[k] + self.post[k] for k in range(n_levels)]

        self.norm = nn.RMSNorm(levels[0].dim, eps=config.norm_eps)
        self.output = nn.Linear(levels[0].dim, config.vocab_size, bias=False)

    def init_weights(self, *, buffer_device: torch.device | None = None, **kwargs):
        buffer_device = buffer_device or self.freqs_cis.device
        self.rope.init_weights(buffer_device=buffer_device)
        self.freqs_cis = self.rope.cache
        for layer in self.layers.values():
            layer.init_weights(buffer_device=buffer_device)
        self.norm.reset_parameters()
        self.reinit_embeddings()

    def reinit_embeddings(self):
        """Same distributions as Decoder (untied): N(0, 1) input, small trunc-normal head."""
        nn.init.normal_(self.tok_embeddings.weight)
        std = self.config.levels[0].dim ** -0.5
        trunc_normal_(self.output.weight, mean=0.0, std=std, a=-3 * std, b=3 * std)

    # ------------------------------------------------------------------ plan
    def get_attention_masks(
        self,
        input_batch: torch.Tensor,
        tokenizer: BaseTokenizer | None = None,
        extra_inputs: dict[str, torch.Tensor] | None = None,
    ) -> dict:
        """Called by the trainer / validator once per batch, outside the compiled
        blocks. Returns the level plan (masks + lift indices); see build_plan."""
        levels = self.config.levels
        eos_id = getattr(tokenizer, "eos_id", None)
        return build_plan(
            input_batch,
            eos_id=self.config.eos_id if eos_id is None else eos_id,
            boundaries=[lv.boundary for lv in levels],
            max_lens=[lv.max_len for lv in levels],
            windows=[lv.attn_window for lv in levels],
            block_causal=levels[0].layer.attention.attn_mask_type == "block_causal",
            extra_inputs=extra_inputs,
        )

    # --------------------------------------------------------------- forward
    @staticmethod
    def _resize(x: torch.Tensor, dim: int) -> torch.Tensor:
        """Change the model dimension between levels the SpaceByte way: zero-pad to
        widen, truncate to narrow. The level's own dims are always the LAST ones."""
        d = x.shape[-1]
        if dim > d:
            return F.pad(x, (dim - d, 0))
        return x[..., d - dim :]

    def _run_level(self, k: int, x: torch.Tensor, plan: dict) -> torch.Tensor:
        mask = plan["masks"][k]
        for key in self.pre[k]:
            x = self.layers[key](x, self.freqs_cis, mask, None)
        if k + 1 == len(self.pre):
            return x

        B, S, d = x.shape
        index, valid = plan["index"][k + 1], plan["valid"][k + 1]
        # lift: [B, S, d] -> [B, L, D]
        y = x.reshape(B * S, d)[index].view(B, -1, d)
        y = self._run_level(k + 1, self._resize(y, self.config.levels[k + 1].dim), plan)
        # merge: add the coarse output back where it was lifted from (padding adds 0)
        y = (self._resize(y, d) * valid).to(x.dtype)
        x = x.reshape(B * S, d).index_add(0, index, y.reshape(-1, d)).view(B, S, d)

        for key in self.post[k]:
            x = self.layers[key](x, self.freqs_cis, mask, None)
        return x

    def forward(
        self,
        tokens: torch.Tensor,
        attention_masks: dict | None = None,
        **kwargs,  # dataloader extras (contrastive_masks, ...) are not used
    ):
        plan = attention_masks
        if plan is None:
            plan = self.get_attention_masks(tokens)
        h = self._run_level(0, self.tok_embeddings(tokens), plan)
        return {"output": self.output(self.norm(h))}

    def extra_repr(self) -> str:
        return " | ".join(
            f"L{k}: dim={lv.dim} blocks={lv.n_pre}+{lv.n_post} "
            f"len={lv.max_len} window={lv.attn_window} rule={lv.boundary}"
            for k, lv in enumerate(self.config.levels)
        )


def log_plan_stats(plan: dict, max_lens: list[int | None]) -> None:
    """Debug helper: how full each level's budget is for this batch."""
    for k in range(1, len(plan["n_units"])):
        n = plan["n_units"][k].float()
        over = (n - max_lens[k]).clamp(min=0).sum() / n.sum().clamp(min=1)
        logger.info(
            f"level {k}: units/row mean {n.mean():.0f} max {n.max():.0f} "
            f"budget {max_lens[k]} fill {n.clamp(max=max_lens[k]).mean() / max_lens[k]:.1%} "
            f"not lifted {over:.2%}"
        )
