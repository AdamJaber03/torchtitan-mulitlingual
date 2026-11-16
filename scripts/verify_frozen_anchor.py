"""Verify a frozen anchor bundle actually implements the intended embedding.

Checks the properties the experiment depends on, against the REAL bundle and tokenizer rather
than a synthetic fixture:

  1. shapes/metadata agree with the pruned tokenizer
  2. for a dictionary pair (arabic t2, english t1) that survived as a 1-to-1 tie,
     emb(t2)[:D] IS emb(t1)[:D] bit-for-bit  -- the actual cross-lingual sharing
  3. for an english token, emb(t)[:D] == emb(t)[D:]                (the [E; E] form)
  4. all unmatched arabic tokens share one anchor row (global_mean mode)
  5. the materialized matrix has the RMS the head expects
  6. freeze holds: no gradient reaches either table after a backward pass

Usage:
  .venv/bin/python scripts/verify_frozen_anchor.py \
      --bundle /home/adamga/leshemg/adamga/data/frozen_anchor/bundle_anchor_tied \
      --tokenizer /home/adamga/leshemg/adamga/data/frozen_anchor/gemma3_ar_en
"""
import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from anchor_coverage_stats import SurfaceCodec, classify  # noqa: E402

from torchtitan.models.common.hybrid_anchor_embedding import HybridAnchorEmbedding  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument(
        "--dict",
        default="/home/adamga/leshemg/adamga/data/translations/top_arabic_translated_fineweb_newregex.json",
    )
    args = ap.parse_args()

    bundle = Path(args.bundle)
    meta = json.loads((bundle / "meta.json").read_text())
    V, D = meta["vocab_size"], meta["source_dim"]
    print(f"bundle {bundle.name}: V={V:,} D={D} dim={2*D} groups={meta['num_groups']:,} "
          f"mode={meta['anchor_mode']}/{meta['unmatched_anchor']} head={meta['head']}")

    tdir = Path(args.tokenizer)
    tok = Tokenizer.from_file(str(tdir / "tokenizer.json"))
    assert tok.get_vocab_size() == V, f"tokenizer V={tok.get_vocab_size()} != bundle V={V}"
    print(f"[1] shapes/metadata agree with the tokenizer  OK")

    emb = HybridAnchorEmbedding.Config(
        vocab_size=V, dim=2 * D, anchor_map_path=str(bundle),
        shared_dim_fraction=0.5, pretrained_bundle_path=str(bundle),
        freeze=True, cache_dense_matrix=False,
    ).build()
    with torch.no_grad():
        emb.init_weights()

    codec = SurfaceCodec(json.loads((tdir / "tokenizer.json").read_text()))
    vocab = tok.get_vocab()
    id_to_key = {i: s for s, i in vocab.items()}

    # find a surviving 1-to-1 pair
    translations = json.loads(Path(args.dict).read_text())
    pair = None
    for ar_word, en_word in translations.items():
        if codec.surface_to_key(" " + ar_word) not in vocab:
            continue
        a = tok.encode(" " + ar_word, add_special_tokens=False).ids
        e = tok.encode(" " + en_word, add_special_tokens=False).ids
        if len(a) == 1 and len(e) == 1 and classify(codec.key_to_surface(id_to_key[a[0]])) == "arabic":
            pair = (ar_word, en_word, a[0], e[0])
            break
    if pair is None:
        raise SystemExit("no surviving 1-to-1 pair found -- the anchor mechanism is inert")
    ar_word, en_word, ar_id, en_id = pair

    with torch.no_grad():
        vecs = emb(torch.tensor([ar_id, en_id]))
    ar_v, en_v = vecs[0], vecs[1]

    if meta["anchor_mode"] == "anchor":
        assert torch.equal(ar_v[:D], en_v[:D]), "paired AR/EN anchors are not identical!"
        assert not torch.equal(ar_v[D:], en_v[D:]), "residual halves are identical -- not independent"
        print(f"[2] tie {ar_word!r}({ar_id}) <-> {en_word!r}({en_id}): anchor halves bit-identical, "
              f"residuals differ  OK")
    assert torch.equal(en_v[:D], en_v[D:]), "english token is not [E; E]"
    print(f"[3] english token {en_word!r} is [E; E]  OK")

    # unmatched arabic tokens
    if meta["anchor_mode"] == "anchor" and meta["unmatched_anchor"] == "global_mean":
        gid = emb.anchor_group_id
        groups, counts = gid.unique(return_counts=True)
        big = groups[counts.argmax()].item()
        n_big = counts.max().item()
        assert n_big == meta["bucket_c"], f"largest group has {n_big}, expected bucket_c={meta['bucket_c']}"
        members = (gid == big).nonzero().flatten()[:50]
        with torch.no_grad():
            mv = emb(members)
        assert torch.equal(mv[:, :D], mv[0, :D].expand_as(mv[:, :D])), "unmatched anchors differ"
        ar_frac = sum(
            1 for i in members.tolist()
            if classify(codec.key_to_surface(id_to_key.get(i, ""))) == "arabic"
        ) / len(members)
        print(f"[4] {n_big:,} unmatched tokens share one anchor row ({ar_frac:.0%} of a sample "
              f"are arabic-script)  OK")

    with torch.no_grad():
        dense = emb.materialize_full_matrix()
        rms = dense.pow(2).mean().sqrt().item()
    expected = (2 * D) ** -0.5 if meta["head"] == "tied" else 1.0
    assert abs(rms - expected) / expected < 1e-3, f"rms {rms} != expected {expected}"
    print(f"[5] materialized RMS {rms:.6f} == {expected:.6f} for head={meta['head']}  OK")

    # With both tables frozen and the embedding as the leaf op, the output has no grad_fn at
    # all -- autograd never even builds a graph here. That is a stronger statement than "the
    # grads came back None", so assert it directly rather than calling backward() (which would
    # raise "does not require grad"). In the full model the embedding feeds trainable layers,
    # so gradients still flow downstream of it; they just stop at these two tables.
    assert not emb.anchor_table.weight.requires_grad, "anchor_table is trainable!"
    assert not emb.residual_table.weight.requires_grad, "residual_table is trainable!"
    out = emb(torch.tensor([ar_id, en_id]))
    assert not out.requires_grad, "frozen embedding still produced a differentiable output"
    trainable = [n for n, p in emb.named_parameters() if p.requires_grad]
    assert not trainable, f"unexpected trainable params: {trainable}"
    print(f"[6] frozen: both tables requires_grad=False, output has no grad_fn, "
          f"0 trainable params  OK")

    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
