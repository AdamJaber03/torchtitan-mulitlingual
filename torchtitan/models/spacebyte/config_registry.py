# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
#
# Training configs for the hierarchical byte/word model. Launch with, e.g.:
#   MODULE=spacebyte CONFIG=spacebyte_360m_flex_en NGPU=8 ./run_train.sh
#
# The matched BPE baseline lives here too (it only *uses* the llama3 flavor), so the
# pair is defined side by side and the llama3 registry stays untouched:
#   MODULE=spacebyte CONFIG=smollm2_360m_flex_en_bpe_baseline NGPU=8 ./run_train.sh

from torchtitan.components.checkpoint import CheckpointManager
from torchtitan.components.lr_scheduler import LRSchedulersContainer
from torchtitan.components.metrics import MetricsProcessor
from torchtitan.components.optimizer import OptimizersContainer
from torchtitan.components.tokenizer import ByteTokenizer
from torchtitan.components.validate import Validator
from torchtitan.config import (
    ActivationCheckpointConfig,
    CompileConfig,
    LossConfig,
    TrainingConfig,
)
from torchtitan.hf_datasets.text_datasets import HuggingFaceTextDataLoader
from torchtitan.models.llama3 import model_registry as llama3_model_registry
from torchtitan.trainer import Trainer

from . import model_registry

_BYTE_EOS = 255
_CKPT_ROOT = "/home/adamga/leshemg/adamga/train/torchtitan"

# One row of the byte model holds the text of one row of the BPE baseline:
# 2048 tokens x 4.648 bytes/token (65k_paired on English FineWeb-Edu) = 9519 bytes,
# rounded to a multiple of flex attention's 128 block. With the same global batch size
# and step count, both runs therefore see the same amount of text per step (-0.5%).
BYTE_SEQ_LEN = 9472
BPE_SEQ_LEN = 2048
_EN_STEPS = 2300  # 2300 x 768 x 2048 tok = 3.6B tokens = 16.8 GB of text, as exp 207


# The dataloader builds a [max_contrastive_seqs, seq_len] contrastive mask out of Python
# lists for every row (384 rows by default). At 9472 bytes that is 233 ms per row -- 41 kB/s
# per worker, 6x slower than the GPU consumes -- versus 3 ms with it switched off. The
# byte model takes no contrastive inputs, so its sources disable it.
_NO_CONTRASTIVE_MASKS = {"max_contrastive_seqs": 0}


def _en_loader(
    steps: int, eos_token_id: int, start_idx: int = 0, **source_extra
) -> HuggingFaceTextDataLoader.Config:
    source = {"name": "fineweb-edu-ar-en", "weight": 1.0, **source_extra}
    if start_idx:
        source["start_idx"] = start_idx
    return HuggingFaceTextDataLoader.Config(
        num_workers=3,
        stages=[{"steps": steps, "sources": [source]}],
        eos_token_id=eos_token_id,
    )


def _en_run(
    *,
    folder: str,
    seq_len: int,
    local_batch_size: int,
    eos_token_id: int,
    source_extra: dict | None = None,
    steps: int = _EN_STEPS,
    **overrides,
) -> Trainer.Config:
    """English-only FineWeb-Edu run with the 360M recipe (smollm2_360m_flex_en_halfdata
    minus the fictive-entity injections, whose rates are calibrated in BPE tokens)."""
    return Trainer.Config(
        dataloader=_en_loader(steps, eos_token_id, **(source_extra or {})),
        activation_checkpoint=ActivationCheckpointConfig(mode="none"),
        optimizer=OptimizersContainer.Config(lr=5e-4, weight_decay=0.1),
        lr_scheduler=LRSchedulersContainer.Config(
            warmup_steps=150,
            decay_ratio=1.0,
            decay_type="cosine",
            min_lr_factor=0.05,
        ),
        training=TrainingConfig(
            local_batch_size=local_batch_size,
            global_batch_size=768,
            seq_len=seq_len,
            steps=steps,
            max_norm=1.0,
        ),
        compile=CompileConfig(enable=True),
        metrics=MetricsProcessor.Config(
            enable_tensorboard=False, enable_wandb=True, log_freq=10
        ),
        checkpoint=CheckpointManager.Config(
            interval=500,
            folder=f"{_CKPT_ROOT}/{folder}",
            enable=True,
            enable_first_step_checkpoint=True,
            last_save_in_hf=False,
            async_mode="disabled",  # async DCP saves OOM in the background on L40S
        ),
        validator=Validator.Config(
            freq=500,
            steps=30,
            enable=True,
            dataloader={
                "english": _en_loader(
                    300, eos_token_id, start_idx=20_000_000, **(source_extra or {})
                )
            },
        ),
        loss=LossConfig(losses=[{"name": "cross_entropy", "weight": 1.0}]),
        **overrides,
    )


def spacebyte_360m_flex_en() -> Trainer.Config:
    """Bytes -> words -> bytes: the smollm2_360m backbone on words + 3+3 byte blocks.

    Equal training FLOPs to the baseline by the paper's accounting
    (scripts/spacebyte_paper_flops.py): 203M vs 217M inference FLOPs per byte, so the
    baseline's budget buys 2300 x 217/203 = 2450 steps of the same batch (6.5% more text).

    The logged loss is nats per BYTE. To compare with the BPE baseline's nats per
    token: loss_token / 4.648 (or bits-per-byte = loss_byte / ln 2).
    """
    return _en_run(
        folder="spacebyte_360m_flex_359_en_bytes_words_2.45k",
        seq_len=BYTE_SEQ_LEN,
        local_batch_size=24,
        eos_token_id=_BYTE_EOS,
        source_extra=_NO_CONTRASTIVE_MASKS,
        steps=2450,
        hf_assets_path="./tests/assets/tokenizer",  # unused by ByteTokenizer
        tokenizer=ByteTokenizer.Config(vocab_size=256, eos_id=_BYTE_EOS),
        model_spec=model_registry("spacebyte_360m"),
    )


def spacebyte_360m_paper_flex_en() -> Trainer.Config:
    """Matched to the baseline the way the paper matches models: equal TRAINING FLOPs.

    Flavor spacebyte_360m_paper follows the paper's shape rules. By the paper's FLOP
    accounting (scripts/spacebyte_paper_flops.py) it costs 211M inference FLOPs per byte
    vs 217M for smollm2_360m, so the same training-FLOP budget buys 2300 x 217/211 = 2365
    steps of the same batch: 2.8% more text than the baseline. Wall-clock is not matched.
    """
    return _en_run(
        folder="spacebyte_360m_paper_flex_361_en_bytes_words_2.4k",
        seq_len=BYTE_SEQ_LEN,
        local_batch_size=24,
        eos_token_id=_BYTE_EOS,
        source_extra=_NO_CONTRASTIVE_MASKS,
        steps=2365,
        hf_assets_path="./tests/assets/tokenizer",  # unused by ByteTokenizer
        tokenizer=ByteTokenizer.Config(vocab_size=256, eos_id=_BYTE_EOS),
        model_spec=model_registry("spacebyte_360m_paper"),
    )


def smollm2_360m_flex_en_bpe_baseline() -> Trainer.Config:
    """The plain smollm2_360m on exactly the data / schedule of spacebyte_360m_flex_en."""
    return _en_run(
        folder="smollm2_360m_flex_360_en_bpe_baseline_2.3k",
        seq_len=BPE_SEQ_LEN,
        local_batch_size=24,
        eos_token_id=0,
        hf_assets_path="/home/adamga/torchtitan/tests/assets/65k_paired",
        model_spec=llama3_model_registry("smollm2_360m"),
    )


def spacebyte_debugmodel() -> Trainer.Config:
    """Tiny 2-level model, 10 steps on C4: end-to-end smoke test of the trainer path."""
    return Trainer.Config(
        hf_assets_path="./tests/assets/tokenizer",  # unused by ByteTokenizer
        tokenizer=ByteTokenizer.Config(vocab_size=256, eos_id=_BYTE_EOS),
        model_spec=model_registry("debugmodel"),
        optimizer=OptimizersContainer.Config(lr=8e-4),
        lr_scheduler=LRSchedulersContainer.Config(
            warmup_steps=2, decay_ratio=0.8, decay_type="linear", min_lr_factor=0.0
        ),
        training=TrainingConfig(local_batch_size=8, seq_len=512, steps=10),
        dataloader=HuggingFaceTextDataLoader.Config(
            num_workers=2,
            stages=[
                {
                    "steps": 10,
                    "sources": [
                        {"name": "fineweb-edu-ar-en", "weight": 1.0, **_NO_CONTRASTIVE_MASKS}
                    ],
                }
            ],
            eos_token_id=_BYTE_EOS,
        ),
        metrics=MetricsProcessor.Config(log_freq=1),
        checkpoint=CheckpointManager.Config(enable=False),
        activation_checkpoint=ActivationCheckpointConfig(mode="none"),
        loss=LossConfig(losses=[{"name": "cross_entropy", "weight": 1.0}]),
    )


def spacebyte_debugmodel_3level() -> Trainer.Config:
    config = spacebyte_debugmodel()
    config.model_spec = model_registry("debugmodel_3level")
    return config
