"""Equivalence test for the contrastive early-exit drop.

Builds a small flex-attention contrastive Llama3 model and checks that running the forward pass
WITH the early-exit drop (translation tokens dropped after the contrastive layer + batch-level
compaction) produces:

  1. EXACTLY the same contrastive_vectors as a full forward (they are pooled before any compaction).
  2. The same logits at every kept (non-translation) token position that does not sit at a repacked
     row boundary -- i.e. dropping the translation document, which is EOS-isolated under block_causal,
     does not change any kept token's representation.

Run on a GPU node (flex attention requires CUDA):

    uv run python scripts/verify_contrastive_early_exit.py
"""

import torch

from torchtitan.models.common import FeedForward, GQAttention, RoPE
from torchtitan.models.llama3.model import Llama3Model, Llama3TransformerBlock


class _Tok:
    """Minimal tokenizer stub for the flex block-causal mask builder."""
    eos_id = 0
    bos_id = None


def build_model(keep_len, target_layer=1, n_layers=4, dim=64, vocab=128, device="cuda"):
    cfg = Llama3Model.Config(
        dim=dim,
        n_layers=n_layers,
        vocab_size=vocab,
        enable_weight_tying=False,
        enable_contrastive_alignment=True,
        contrastive_proj_dim=32,
        contrastive_target_layer=target_layer,
        keep_len=keep_len,
        layer=Llama3TransformerBlock.Config(
            feed_forward=FeedForward.Config(hidden_dim=128),
            attention=GQAttention.Config(
                n_heads=4,
                n_kv_heads=2,
                attn_backend="flex",
                attn_mask_type="block_causal",
                rope_backend="complex",
            ),
        ),
        rope=RoPE.Config(dim=dim // 4, max_seq_len=256, theta=10000, backend="complex", scaling="llama"),
    )
    model = Llama3Model(cfg)
    model.init_weights(buffer_device=torch.device(device))
    model.to(device)
    model.eval()
    return model


def build_keep(contrastive_only, keep_len, inputs, eos_id):
    """Mirror of Trainer.post_dataloading_process for the early-exit gather index."""
    B, raw = inputs.shape
    device = inputs.device
    keep = (~contrastive_only.bool()).reshape(-1)
    flat = keep.nonzero(as_tuple=True)[0]
    total = int(flat.numel())
    budget = B * keep_len
    if total >= budget:
        keep_index_flat = flat[:budget]
        keep_valid_flat = torch.ones(budget, dtype=torch.bool, device=device)
    else:
        pad = budget - total
        keep_index_flat = torch.cat([flat, torch.zeros(pad, dtype=flat.dtype, device=device)])
        keep_valid_flat = torch.cat(
            [torch.ones(total, dtype=torch.bool, device=device),
             torch.zeros(pad, dtype=torch.bool, device=device)]
        )
    keep_index = keep_index_flat.view(B, keep_len)
    keep_valid = keep_valid_flat.view(B, keep_len)
    reduced_tokens = inputs.reshape(-1)[keep_index_flat].view(B, keep_len).masked_fill(~keep_valid, eos_id)
    return keep_index, keep_valid, reduced_tokens


@torch.no_grad()
def main():
    assert torch.cuda.is_available(), "flex attention requires CUDA; run on a GPU node"
    device = "cuda"
    torch.manual_seed(0)
    eos = _Tok.eos_id

    # Two rows; each = [doc A | EOS | translation doc | EOS | doc B | EOS]. The translation doc is the
    # member we drop. la/lt/lb chosen so keep_len exactly fits the kept tokens (no truncation here).
    la, lt, lb = 5, 6, 4                       # doc lengths incl. their trailing EOS handled below
    def make_row():
        a = torch.randint(1, 128, (la,)); a[-1] = eos
        t = torch.randint(1, 128, (lt,)); t[-1] = eos
        b = torch.randint(1, 128, (lb,)); b[-1] = eos
        toks = torch.cat([a, t, b])
        co = torch.zeros(toks.numel(), dtype=torch.bool)
        co[la:la + lt] = True                  # the translation doc is contrastive-only
        return toks, co
    rows = [make_row() for _ in range(2)]
    inputs = torch.stack([r[0] for r in rows]).to(device)        # [B, raw]
    contrastive_only = torch.stack([r[1] for r in rows]).to(device)
    B, raw = inputs.shape
    keep_len = int((~contrastive_only.bool()).reshape(B, raw).sum(1).max().item())  # exact fit per row

    # One contrastive pair per row: pool the first 2 tokens of doc A (positive) and of the translation
    # (negative). Only needs to be identical across both runs.
    max_seqs = 4
    cmask = torch.zeros(B, max_seqs, raw, dtype=torch.bool, device=device)
    cmask[:, 0, 0:2] = True                     # positive span (doc A)
    cmask[:, 1, la:la + 2] = True               # negative span (translation)

    model = build_model(keep_len=keep_len, device=device)

    full_mask = model.get_attention_masks(input_batch=inputs, tokenizer=_Tok)
    keep_index, keep_valid, reduced_tokens = build_keep(contrastive_only, keep_len, inputs, eos)
    reduced_mask = model.get_attention_masks(input_batch=reduced_tokens, tokenizer=_Tok)

    out_full = model(inputs, attention_masks=full_mask, contrastive_masks=cmask)
    out_ee = model(
        inputs,
        attention_masks=full_mask,
        contrastive_masks=cmask,
        reduced_attention_masks=reduced_mask,
        contrastive_keep_index=keep_index,
        contrastive_keep_valid=keep_valid,
    )

    cv_diff = (out_full["contrastive_vectors"] - out_ee["contrastive_vectors"]).abs().max().item()
    keep_pos = (~contrastive_only.bool())
    logit_diff = (out_full["output"][keep_pos] - out_ee["output"][keep_pos]).abs().max().item()

    print(f"keep_len={keep_len}  contrastive_vectors max|diff|={cv_diff:.3e}  "
          f"kept-token logits max|diff|={logit_diff:.3e}")
    ok = cv_diff < 1e-4 and logit_diff < 1e-3
    print("PASS" if ok else "FAIL")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
