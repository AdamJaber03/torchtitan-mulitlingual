# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import dataclasses

import pytest
import torch
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

from torchtitan.models.common.attention import FlexAttentionWrapper
from torchtitan.models.spacebyte import spacebyte_configs
from torchtitan.models.spacebyte.boundaries import (
    BOUNDARY_RULES,
    build_block_mask,
    build_plan,
    document_ids,
)

EOS = 255


@pytest.fixture(autouse=True)
def eager_flex(monkeypatch):
    # The wrapper holds a torch.compile'd flex_attention; run it eagerly on CPU.
    monkeypatch.setattr(FlexAttentionWrapper, "_compiled_flex_attn", flex_attention)


def _text_batch(B: int, S: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    words = ["the", "cat", "sat.", "on", "a", "mat!", "naïve", "“quoted”", "x=3;", "\n", "日本"]
    rows = []
    for _ in range(B):
        out = bytearray()
        while len(out) < S:
            w = words[torch.randint(len(words), (1,), generator=g).item()]
            out += w.encode() + b" "
            if torch.rand(1, generator=g).item() < 0.03:
                out.append(EOS)
        rows.append(list(out[:S]))
    return torch.tensor(rows)


_BLOCK_LISTS = (
    "kv_num_blocks",
    "kv_indices",
    "full_kv_num_blocks",
    "full_kv_indices",
    "q_num_blocks",  # the q_* lists drive the backward pass
    "q_indices",
    "full_q_num_blocks",
    "full_q_indices",
)


def _assert_same_block_mask(ours, ref):
    """Everything the compiled flex kernel reads from a BlockMask must be identical,
    tensor for tensor, to what torch's own create_block_mask builds from the same
    mask_mod. Then the kernel cannot behave differently for the two."""
    assert ours.seq_lengths == ref.seq_lengths
    assert tuple(ours.BLOCK_SIZE) == tuple(ref.BLOCK_SIZE)
    for name in _BLOCK_LISTS:
        a, b = getattr(ours, name), getattr(ref, name)
        assert a.dtype == b.dtype and a.shape == b.shape, name
        assert torch.equal(a, b), name


@pytest.mark.parametrize("S", [512, 700, 1664])
@pytest.mark.parametrize("window", [None, 64, 200, 256, 512])
def test_block_mask_identical_to_create_block_mask(S, window):
    tokens = _text_batch(3, S, seed=S)
    ours = build_block_mask(document_ids(tokens, EOS), window)
    ref = create_block_mask(ours.mask_mod, 3, None, S, S, device="cpu")
    _assert_same_block_mask(ours, ref)


def test_block_mask_single_document_has_full_blocks():
    doc = torch.zeros(2, 1024, dtype=torch.int32)  # no EOS: plain causal
    ours = build_block_mask(doc, None)
    ref = create_block_mask(ours.mask_mod, 2, None, 1024, 1024, device="cpu")
    assert ours.full_kv_num_blocks.sum() == 2 * 28  # 8 blocks -> 28 strictly-lower pairs
    _assert_same_block_mask(ours, ref)


def test_block_mask_with_padding_slots():
    # padding slots (unique ids above the real ones) must only see themselves
    doc = torch.tensor([[0] * 150 + [1] * 50 + list(range(600, 700))], dtype=torch.int32)
    ours = build_block_mask(doc, None)
    ref = create_block_mask(ours.mask_mod, 1, None, 300, 300, device="cpu")
    _assert_same_block_mask(ours, ref)
    q = torch.arange(300)[:, None]
    kv = torch.arange(300)[None, :]
    dense = ours.mask_mod(torch.tensor(0), torch.tensor(0), q, kv)
    assert dense[250].sum() == 1 and dense[250, 250]


def test_block_masks_of_a_real_plan():
    # the masks the model actually uses: windowed bytes + packed words with padding
    tokens = _text_batch(2, 1024, seed=5)
    plan = build_plan(
        tokens,
        eos_id=EOS,
        boundaries=[None, "spacebyte_utf8", "sentence_punct"],
        max_lens=[None, 300, 150],
        windows=[128, None, None],
    )
    assert (plan["n_units"][1] < 300).all() and (plan["n_units"][2] < 150).all()
    for mask in plan["masks"]:
        L = mask.seq_lengths[0]
        _assert_same_block_mask(mask, create_block_mask(mask.mask_mod, 2, None, L, L, device="cpu"))


@pytest.mark.parametrize("rule", ["spacebyte_utf8", "ascii_nonalnum"])
def test_plan_matches_bruteforce(rule):
    B, S, L = 4, 512, 60  # budget small enough that some rows overflow
    tokens = _text_batch(B, S, seed=1)
    plan = build_plan(
        tokens,
        eos_id=EOS,
        boundaries=[None, rule],
        max_lens=[None, L],
        windows=[64, None],
    )
    boundary = BOUNDARY_RULES[rule](tokens, EOS, None)
    index = plan["index"][1].view(B, L)
    valid = plan["valid"][1][:, :, 0]
    assert (plan["n_units"][1] > L).any(), "test should cover the overflow path"
    for b in range(B):
        pos = boundary[b].nonzero().flatten()
        assert plan["n_units"][1][b] == len(pos)
        kept = pos[:L]
        assert valid[b].sum() == len(kept)
        assert torch.equal(index[b, : len(kept)] - b * S, kept)
        assert (index[b, len(kept) :] == b * S).all()


def test_spacebyte_rule_matches_paper_example():
    # "the↓enemy!”•• he" style check: a patch ends on a spacelike byte that is not
    # preceded by another spacelike byte.
    text = "ab, cd  e"
    tokens = torch.tensor([list(text.encode())])
    got = BOUNDARY_RULES["spacebyte_utf8"](tokens, EOS, None)[0].tolist()
    #          a      b      ,     ' '    c      d     ' '    ' '    e
    assert got == [False, False, True, False, False, False, True, False, False]


def _build(flavor: str, seq_len: int = 512, roomy: bool = False):
    cfg = spacebyte_configs[flavor]
    levels = cfg.levels
    if roomy:
        # Budgets nothing overflows. With the tight debug budgets, WHICH words are lifted
        # depends on how many came earlier in the row, which is real (and intended)
        # behaviour but not what the isolation test is about.
        levels = [levels[0]] + [
            dataclasses.replace(lv, max_len=seq_len // 2) for lv in levels[1:]
        ]
    cfg = dataclasses.replace(
        cfg, levels=levels, rope=dataclasses.replace(cfg.rope, max_seq_len=seq_len)
    )
    cfg.validate(seq_len)
    model = cfg.build()
    with torch.no_grad():
        model.init_weights()
    return model.eval()


@pytest.mark.parametrize("flavor", ["debugmodel", "debugmodel_3level"])
def test_causal_and_document_isolated(flavor):
    torch.manual_seed(0)
    model = _build(flavor, roomy=True)
    tokens = _text_batch(2, 512, seed=2)
    tokens[0, 300] = EOS  # guarantee a document boundary in row 0
    t = 301 + 97

    with torch.no_grad():
        base = model(tokens)["output"]
        changed = tokens.clone()
        changed[0, t] = ord("Q") if tokens[0, t] != ord("Q") else ord("Z")
        out = model(changed)["output"]
        # document isolation: rewriting everything before the EOS at 300 must not
        # change predictions made inside the following document
        earlier = tokens.clone()
        earlier[0, :300] = _text_batch(1, 300, seed=9)[0]
        earlier[0, :300][earlier[0, :300] == EOS] = ord(" ")
        out_doc = model(earlier)["output"]

    assert torch.allclose(base[0, :t], out[0, :t], atol=1e-5), "future leaked into the past"
    assert not torch.allclose(base[0, t:], out[0, t:], atol=1e-5)
    assert torch.allclose(base[1], out[1], atol=1e-5), "rows are not independent"
    assert torch.allclose(base[0, 301:], out_doc[0, 301:], atol=1e-5), "documents leak"


def test_coarse_level_is_used_and_trains():
    torch.manual_seed(0)
    model = _build("debugmodel_3level").train()
    tokens = _text_batch(2, 512, seed=3)
    plan = model.get_attention_masks(tokens)
    assert [m.seq_lengths[0] for m in plan["masks"]] == [512, 96, 24]
    logits = model(tokens, attention_masks=plan)["output"]
    assert logits.shape == (2, 512, 256)
    torch.nn.functional.cross_entropy(logits.flatten(0, 1), tokens.flatten()).backward()
    for k, keys in enumerate(model.level_layers):
        grad = model.layers[keys[0]].feed_forward.w1.weight.grad
        assert grad is not None and grad.abs().sum() > 0, f"level {k} got no gradient"


def test_config_validation():
    cfg = spacebyte_configs["debugmodel"]
    bad = dataclasses.replace(
        cfg, levels=[cfg.levels[0], dataclasses.replace(cfg.levels[1], max_len=None)]
    )
    with pytest.raises(ValueError, match="max_len"):
        bad.validate(512)
    bad = dataclasses.replace(
        cfg, levels=[cfg.levels[0], dataclasses.replace(cfg.levels[1], boundary="nope")]
    )
    with pytest.raises(ValueError, match="unknown boundary rule"):
        bad.validate(512)
