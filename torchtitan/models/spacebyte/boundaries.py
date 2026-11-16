# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
#
# Boundary rules and the per-batch "plan" of the hierarchical model.
#
# A boundary rule marks, on the BYTE sequence, the positions that end a unit (word,
# sentence, ...). The hidden state at that byte is what gets lifted into the coarser
# level. Everything here runs once per batch, eagerly and without gradients, from
# ``SpaceByteModel.get_attention_masks`` -- the model's forward only consumes the
# fixed-shape index tensors and BlockMasks produced here, so it stays torch.compile
# friendly.

import math
from collections.abc import Callable

import torch
from torch.nn.attention.flex_attention import BlockMask

__all__ = [
    "BOUNDARY_RULES",
    "register_boundary_rule",
    "build_block_mask",
    "build_plan",
    "document_ids",
]

# rule(tokens [B, S] long, eos_id, extra_inputs) -> bool [B, S], True on the LAST byte
# of every unit. ``extra_inputs`` is the dataloader's auxiliary dict, so a future rule
# can read boundaries computed in the dataloader (e.g. BPE-over-words "super-words")
# instead of deriving them from the bytes.
BoundaryRule = Callable[[torch.Tensor, int, dict | None], torch.Tensor]
BOUNDARY_RULES: dict[str, BoundaryRule] = {}

_FLEX_BLOCK_SIZE = 128


def register_boundary_rule(name: str):
    def wrapper(fn: BoundaryRule) -> BoundaryRule:
        BOUNDARY_RULES[name] = fn
        return fn

    return wrapper


def _byte_table(predicate: Callable[[int], bool]) -> torch.Tensor:
    return torch.tensor([predicate(b) for b in range(256)], dtype=torch.bool)


def _is_ascii_alnum(b: int) -> bool:
    return (48 <= b <= 57) or (65 <= b <= 90) or (97 <= b <= 122)


_TABLES = {
    # SpaceByte (arXiv:2404.14408, sec. 2): a byte is "spacelike" if it is not a letter,
    # a digit or a UTF-8 continuation byte. Leading bytes of multi-byte characters are
    # spacelike, so every non-ASCII character opens a patch of its own.
    "spacebyte_utf8": _byte_table(
        lambda b: not _is_ascii_alnum(b) and not (0x80 <= b < 0xC0)
    ),
    # Script-agnostic variant: only ASCII non-alphanumerics are spacelike, so multi-byte
    # letters (Arabic, Cyrillic, Devanagari, ...) stay inside their word. Use this one
    # for non-Latin text; on English the two rules differ by ~1% of patches.
    "ascii_nonalnum": _byte_table(lambda b: b < 0x80 and not _is_ascii_alnum(b)),
}
_DEVICE_TABLES: dict[tuple[str, torch.device], torch.Tensor] = {}


def _spacelike_rule(name: str) -> BoundaryRule:
    def rule(
        tokens: torch.Tensor, eos_id: int, extra_inputs: dict | None = None
    ) -> torch.Tensor:
        key = (name, tokens.device)
        table = _DEVICE_TABLES.get(key)
        if table is None:
            table = _DEVICE_TABLES[key] = _TABLES[name].to(tokens.device)
        spacelike = table[tokens.clamp(max=255)]
        # A unit ends on a spacelike byte that is not preceded by another spacelike
        # byte: a run of spaces/punctuation is attached to the start of the next unit.
        boundary = spacelike.clone()
        boundary[:, 1:] &= ~spacelike[:, :-1]
        # Documents always end a unit, so the first byte of a document is predicted
        # from the coarse level (the paper does this with its BOS token).
        boundary |= tokens == eos_id
        return boundary

    return rule


for _name in _TABLES:
    register_boundary_rule(_name)(_spacelike_rule(_name))


@register_boundary_rule("sentence_punct")
def _sentence_punct(
    tokens: torch.Tensor, eos_id: int, extra_inputs: dict | None = None
) -> torch.Tensor:
    """Minimal sentence rule for a level above words: a word that ends on . ! ? or a
    newline (or the document end) ends a sentence. Deliberately naive ("3.14" splits);
    it exists to exercise 3-level models, not as a tuned segmenter."""
    ends = tokens == eos_id
    for ch in ".!?\n":
        ends |= tokens == ord(ch)
    return ends


def document_ids(tokens: torch.Tensor, eos_id: int) -> torch.Tensor:
    """Per-position document index, identical to ``get_document_mask_mod`` in
    models/common/attention.py: an EOS belongs to the document it terminates."""
    eos = tokens == eos_id
    eos[:, -1] = True
    cum = torch.cumsum(eos.to(torch.int32), dim=1)
    doc = torch.zeros_like(cum)
    doc[:, 1:] = cum[:, :-1]
    return doc


def build_block_mask(
    doc: torch.Tensor, window: int | None = None, block_size: int = _FLEX_BLOCK_SIZE
) -> BlockMask:
    """Causal + same-document (+ sliding window) BlockMask, built analytically.

    ``create_block_mask`` evaluates the mask on the dense [B, S, S] grid, which is
    ~2 GB of temporaries per step for a batch of 24 x 9.5k bytes. Because ``doc`` is
    non-decreasing along the sequence, which (query block, key block) pairs interact
    follows from each block's first/last document id alone, so the block structure is
    computed on the [B, S/128, S/128] grid instead. The result is the same partial /
    full block split ``create_block_mask`` would produce for this mask.

    Args:
        doc: [B, S] non-decreasing document ids. Positions that must attend only to
            themselves (padding slots) need ids that are unique within the row.
        window: if set, a query attends to at most ``window`` positions (itself
            included), i.e. ``q - kv < window``.
    """
    B, S = doc.shape
    nb = math.ceil(S / block_size)
    pad = nb * block_size - S
    if pad:
        tail = doc[:, -1:] + 1 + torch.arange(pad, device=doc.device, dtype=doc.dtype)
        doc_p = torch.cat([doc, tail], dim=1)
    else:
        doc_p = doc
    blocks = doc_p.view(B, nb, block_size)
    first, last = blocks[:, :, 0], blocks[:, :, -1]  # min / max doc id of each block

    idx = torch.arange(nb, device=doc.device)
    qb, kb = idx[:, None], idx[None, :]
    earlier = (kb < qb)[None]  # key block entirely before the query block
    # Some pair shares a document  <=>  the key block's last doc reaches the query
    # block's first doc; every pair does  <=>  key block's first == query block's last.
    some = earlier & (last[:, None, :] >= first[:, :, None])
    full = earlier & (first[:, None, :] == last[:, :, None])
    if window is not None:
        gap = (qb - kb)[None] * block_size
        some &= gap - block_size + 1 < window  # closest pair of the two blocks
        full &= gap + block_size - 1 < window  # farthest pair
    partial = (some | (kb == qb)[None]) & ~full  # the diagonal block is always partial

    def mask_mod(b, h, q_idx, kv_idx):
        allowed = (q_idx >= kv_idx) & (doc[b, q_idx] == doc[b, kv_idx])
        if window is not None:
            allowed = allowed & (q_idx - kv_idx < window)
        return allowed

    # Ordered block lists for the forward (per query block) and, transposed, for the
    # backward (per key block), all four in one sum + argsort. This is what
    # BlockMask.from_kv_blocks computes, minus its per-call vmap overhead.
    grids = torch.stack(
        [partial, full, partial.transpose(1, 2), full.transpose(1, 2)]
    ).to(torch.int32)
    num = grids.sum(dim=-1, dtype=torch.int32).unsqueeze(2)  # [4, B, 1(head), nb]
    order = (
        torch.argsort(grids, dim=-1, descending=True, stable=True)
        .to(torch.int32)
        .unsqueeze(2)
    )
    return BlockMask(
        seq_lengths=(S, S),
        kv_num_blocks=num[0],
        kv_indices=order[0],
        full_kv_num_blocks=num[1],
        full_kv_indices=order[1],
        q_num_blocks=num[2],
        q_indices=order[2],
        full_q_num_blocks=num[3],
        full_q_indices=order[3],
        BLOCK_SIZE=(block_size, block_size),
        mask_mod=mask_mod,
    )


@torch.no_grad()
def build_plan(
    tokens: torch.Tensor,
    *,
    eos_id: int,
    boundaries: list[str | None],
    max_lens: list[int | None],
    windows: list[int | None],
    block_causal: bool = True,
    extra_inputs: dict | None = None,
) -> dict:
    """Everything the forward needs to move between levels, for one batch.

    Level 0 is the byte sequence itself. Level k >= 1 keeps, per row, the first
    ``max_lens[k]`` positions of level k-1 that ``boundaries[k]`` marks, packed to the
    left; unused slots are padding. Units past the budget are simply not lifted: their
    bytes are still predicted (by the finer levels alone) and still counted in the
    loss, so validation loss always covers every byte.

    Returns a dict of per-level lists:
        masks[k]:   BlockMask for the blocks of level k.
        index[k]:   [B * L_k] long, flat indices into level k-1's [B * L_{k-1}] rows
                    (None for level 0). Padding slots point at a valid row and are
                    zeroed by ``valid`` when merged back.
        valid[k]:   [B, L_k, 1] bool, False on padding slots (None for level 0).
        n_units[k]: [B] long, units found per row BEFORE truncation to the budget.
    """
    B, S = tokens.shape
    device = tokens.device
    if block_causal:
        doc = document_ids(tokens, eos_id)
    else:
        doc = torch.zeros(B, S, dtype=torch.int32, device=device)

    plan = {
        "masks": [build_block_mask(doc, windows[0])],
        "index": [None],
        "valid": [None],
        "n_units": [torch.full((B,), S, device=device)],
    }
    # State of the level below: byte position of each slot, slot validity, doc ids.
    byte_pos = torch.arange(S, device=device).expand(B, S)
    valid = torch.ones(B, S, dtype=torch.bool, device=device)
    row_offset = torch.arange(B, device=device)[:, None]

    for k in range(1, len(boundaries)):
        rule = BOUNDARY_RULES[boundaries[k]]
        L_prev, L = byte_pos.shape[1], max_lens[k]
        # Nesting is structural: a level can only lift slots the level below has.
        lifted = rule(tokens, eos_id, extra_inputs).gather(1, byte_pos) & valid
        rank = lifted.cumsum(dim=1) - 1
        n_units = lifted.sum(dim=1)
        # Left-pack: the r-th lifted slot goes to slot r; everything else (not lifted,
        # or past the budget) is dumped into a scratch column that is sliced away.
        slot = torch.where(lifted & (rank < L), rank, L)
        src = torch.zeros(B, L + 1, dtype=torch.long, device=device)
        src.scatter_(1, slot, torch.arange(L_prev, device=device).expand(B, L_prev))
        valid = torch.arange(L, device=device)[None] < n_units[:, None]
        src = torch.where(valid, src[:, :L], 0)

        byte_pos = byte_pos.gather(1, src)
        # Padding slots get unique, increasing ids above every real one: each attends
        # only to itself, and ``doc`` stays non-decreasing for build_block_mask.
        pad_doc = (S + 1 + torch.arange(L, device=device, dtype=doc.dtype))[None]
        doc = torch.where(valid, doc.gather(1, src), pad_doc)

        plan["masks"].append(build_block_mask(doc, windows[k]))
        plan["index"].append((src + row_offset * L_prev).reshape(-1))
        plan["valid"].append(valid[:, :, None])
        plan["n_units"].append(n_units)
    return plan
