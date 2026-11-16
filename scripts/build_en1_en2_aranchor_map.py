"""Build an en1/en2 tie map over the English token set used by the Arabic anchor experiments.

The en1/en2 fulltie sweep ties the first p% of token ids via "identity_shift:65536:<frac>". That
is a FREQUENCY cut, not an arbitrary one: BPE hands out ids in merge order and merges are learned
by pair frequency, so Spearman(token id, frequency rank) = +0.68 on this tokenizer. Every arm of
that sweep therefore ties the commonest tokens and differs only in how far down the tail it goes.

This map instead ties exactly the English tokens that the Arabic experiments anchor onto -- the
1-token English translations of frequent Arabic words. Those ids are scattered across the whole
vocabulary (range 259-65529, median 17718), so the resulting set is far less frequency-
concentrated: 5,255 tokens covering ~47% of English running text, where a prefix cut of the same
SIZE (p08) covers 69% and a prefix cut of the same COVERAGE needs only ~1,080 ids.

The point is to make the tied token set identical between the cross-lingual (AR/EN) and the
same-language (en1/en2) experiment families, so "which tokens are tied" stops being a confound
when their KT scores are compared.

Direction note: the emitted id_remap is {tagged_id: untagged_id}. HybridAnchorEmbedding treats
the VALUE as the canonical anchor and the KEY as the id that piggybacks onto it, so en2's tagged
token 65536+e shares en1's token e -- which is what we want, and matches how identity_shift
builds {V+i: i}.

Note: ar_en_1to1_token_map.json (9,188 pairs) and ar_en_1to1_token_map_unique.json (5,255) have
the IDENTICAL set of distinct English anchor ids -- dedup only drops Arabic-side duplicates -- so
either source produces the same output here.

Usage:
  .venv/bin/python scripts/build_en1_en2_aranchor_map.py
"""
import argparse
import json
from pathlib import Path

TRANS = "/home/adamga/leshemg/adamga/data/translations"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-map", default=f"{TRANS}/ar_en_1to1_token_map_unique.json")
    ap.add_argument("--out", default=None,
                    help="default depends on --side")
    ap.add_argument("--side", choices=["english", "arabic"], default="english",
                    help="english: tie the map's VALUES (the english anchor ids) -- for en1/en2. "
                         "arabic: tie the map's KEYS (the arabic ids) -- for ar1/ar2, so the "
                         "Arabic same-language run ties the Arabic half of the very same "
                         "translation pairs the cross-lingual runs anchor on.")
    ap.add_argument("--vocab-shift", type=int, default=65536,
                    help="size of the untagged half; tagged (lang2) ids are this much higher")
    args = ap.parse_args()

    V = args.vocab_shift
    src = json.loads(Path(args.source_map).read_text())
    if args.side == "english":
        anchors = sorted({int(v) for v in src["id_remap"].values()})
    else:
        anchors = sorted({int(k) for k in src["id_remap"].keys()})
    if args.out is None:
        args.out = f"{TRANS}/" + ("en1_en2" if args.side == "english" else "ar1_ar2") \
                   + "_aranchor_tie_map.json"

    # A mis-shifted map would still train and still look plausible in the loss curve, so fail
    # loudly here instead: anchors must live in the untagged half, and every emitted key must
    # land in the tagged half.
    assert anchors, "source map has no english anchors"
    assert anchors[0] >= 0 and anchors[-1] < V, (
        f"english anchor ids must all be < {V} (got {anchors[0]}..{anchors[-1]})"
    )
    id_remap = {str(V + e): e for e in anchors}
    assert all(int(k) >= V for k in id_remap), "emitted keys must be in the tagged half"
    assert len(id_remap) == len(anchors)

    lang = "en" if args.side == "english" else "ar"
    out = {
        "meta": {
            "source_map": args.source_map,
            "source_num_pairs": len(src["id_remap"]),
            "side": args.side,
            "vocab_shift": V,
            "num_pairs": len(anchors),
            "anchor_id_min": anchors[0],
            "anchor_id_max": anchors[-1],
            "description": (
                f"{lang}1/{lang}2 tie map over the {args.side.upper()} token set of the AR/EN "
                "1-to-1 translation pairs. id_remap is {tagged_id: untagged_id}; the value is "
                "the canonical anchor."
            ),
        },
        "id_remap": id_remap,
    }
    Path(args.out).write_text(json.dumps(out))

    print(f"source             : {args.source_map}")
    print(f"  pairs in source  : {len(src['id_remap']):,}")
    print(f"side               : {args.side} ({'values' if args.side=='english' else 'keys'} of id_remap)")
    print(f"distinct anchors   : {len(anchors):,}   ids {anchors[0]}..{anchors[-1]}")
    print(f"wrote              : {args.out}")


if __name__ == "__main__":
    main()
