"""Build the frozen cross-lingual anchor embedding bundle from an off-the-shelf model.

The model's embedding for token t is the frozen concatenation

    emb(t) = [ anchor(t) ; E[t] ]        dim = 2 * D_src

where E is the source model's input embedding matrix (reindexed to the pruned vocab) and
anchor(t) is:

  english / other token          -> E[t]                       (so emb = [E[t]; E[t]])
  arabic, dict entry, EN side
    is exactly 1 token           -> E[en_id]                   SHARED with the english token
  arabic, dict entry, EN side
    is several tokens            -> mean(E[those en ids])
  arabic, no dict entry          -> mean(E[all english ids])   (--unmatched-anchor global_mean)
                            or   -> E[t]                       (--unmatched-anchor self)

Only the third case creates a genuinely shared row -- an arabic token and its english
translation index the IDENTICAL anchor row, so whatever the model learns about one is
structurally visible to the other and cannot drift apart.

This script owns the semantics; the model just loads what it emits. That is why the group
assignment is precomputed here rather than derived inside HybridAnchorEmbedding: the
mean-of-several and global-mean rules cannot be expressed as an {arabic_id: english_id} map.

Outputs (a "bundle" directory):
  group_id.json      {"group_id": [V ints], "num_groups": G}   -- plain JSON, read under the
                     model's meta-device init where building tensors is unsafe
  tables.safetensors anchor_table [G, D_src], residual_table [V, D_src], fp32
  meta.json          provenance + the bucket stats + the rescale that was applied

Usage:
  .venv/bin/python scripts/build_frozen_anchor_tables.py \
      --hf-model unsloth/gemma-3-270m \
      --pruned-tokenizer /path/to/gemma3_ar_en \
      --out-dir /path/to/bundle_tied --head tied
"""
import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from anchor_coverage_stats import SurfaceCodec, classify  # noqa: E402


def load_source_embedding(repo: str, revision: str | None) -> tuple[torch.Tensor, str]:
    """Fetch the source model's INPUT embedding matrix.

    Deliberately the input embedding, never lm_head.weight: for untied models the two differ,
    and the whole premise here is about input-side token representations.
    """
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    try:
        idx = json.loads(Path(hf_hub_download(repo, "model.safetensors.index.json",
                                              revision=revision)).read_text())
        shards = sorted({v for k, v in idx["weight_map"].items() if k.endswith("embed_tokens.weight")})
    except Exception:
        shards = ["model.safetensors"]

    for shard in shards:
        path = hf_hub_download(repo, shard, revision=revision)
        with safe_open(path, framework="pt", device="cpu") as f:
            for key in f.keys():
                if key.endswith("embed_tokens.weight"):
                    return f.get_tensor(key).float(), key
    raise SystemExit(f"no *embed_tokens.weight found in {repo}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-model", default="unsloth/gemma-3-270m")
    ap.add_argument("--hf-revision", default=None)
    ap.add_argument("--pruned-tokenizer", required=True, help="dir from prune_bpe_tokenizer.py")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument(
        "--dict",
        default="/home/adamga/leshemg/adamga/data/translations/top_arabic_translated_fineweb_newregex.json",
    )
    ap.add_argument("--anchor-mode", choices=["anchor", "self"], default="anchor",
                    help="'self' => anchor(t)=E[t] for EVERY token: the [E;E] control that "
                         "isolates the AR<->EN tying from the mere dim duplication")
    ap.add_argument("--unmatched-anchor", choices=["global_mean", "self"], default="global_mean",
                    help="anchor for arabic tokens with no dictionary entry")
    ap.add_argument("--head", choices=["tied", "untied"], required=True,
                    help="tied => rescale the materialized matrix to RMS dim**-0.5 (it doubles "
                         "as the unembedding, matching Decoder._init_output); untied => RMS 1.0 "
                         "(matching Decoder._init_tok_embeddings' nn.init.normal_)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    tdir = Path(args.pruned_tokenizer)
    id_map = json.loads((tdir / "id_map.json").read_text())
    old_for_new = id_map["old_id_for_new_id"]
    V = id_map["vocab_size"]
    assert len(old_for_new) == V

    tok = Tokenizer.from_file(str(tdir / "tokenizer.json"))
    spec = json.loads((tdir / "tokenizer.json").read_text())
    codec = SurfaceCodec(spec)
    vocab = tok.get_vocab()
    id_to_key = {i: s for s, i in vocab.items()}

    print(f"loading {args.hf_model} embedding ...", flush=True)
    E_src, src_key = load_source_embedding(args.hf_model, args.hf_revision)
    D = E_src.shape[1]
    print(f"  {src_key}: {tuple(E_src.shape)}")
    if max(old_for_new) >= E_src.shape[0]:
        raise SystemExit(
            f"pruned tokenizer references source id {max(old_for_new)} but the embedding has "
            f"only {E_src.shape[0]} rows"
        )
    # NOTE: Gemma multiplies embeddings by sqrt(d_model) inside its own forward. We do not
    # replicate that -- the global rescale below sets the scale we actually want.
    E = E_src[torch.tensor(old_for_new)].contiguous()  # [V, D] in OUR id order
    del E_src

    # ---------- classify + bucket ----------
    surfaces = [codec.key_to_surface(id_to_key.get(i, "")) for i in range(V)]
    script = [classify(s) for s in surfaces]
    latin_ids = [i for i in range(V) if script[i] == "latin"]
    arabic_ids = [i for i in range(V) if script[i] == "arabic"]

    translations = json.loads(Path(args.dict).read_text())
    cand = [(a, e) for a, e in translations.items() if codec.surface_to_key(" " + a) in vocab]
    ar_enc = tok.encode_batch([" " + a for a, _ in cand], add_special_tokens=False)
    en_enc = tok.encode_batch([" " + e for _, e in cand], add_special_tokens=False)
    ar_to_en: dict[int, tuple[int, ...]] = {}
    for ae, ee in zip(ar_enc, en_enc):
        if len(ae.ids) != 1 or not ee.ids:
            continue
        ar_to_en.setdefault(ae.ids[0], tuple(ee.ids))  # first entry wins

    # ---------- group assignment + anchor values ----------
    group_id = [-1] * V
    anchor_rows: list[torch.Tensor] = []

    def new_group(vec: torch.Tensor) -> int:
        anchor_rows.append(vec)
        return len(anchor_rows) - 1

    n_a = n_b = n_c = 0
    if args.anchor_mode == "self":
        for i in range(V):
            group_id[i] = new_group(E[i])
    else:
        # (a) shared groups, keyed by the english anchor id -- the english token and every
        # arabic token that translates to it land in the SAME group
        en_group: dict[int, int] = {}
        for ar_id, en_ids in ar_to_en.items():
            if len(en_ids) != 1 or script[ar_id] != "arabic":
                continue
            e = en_ids[0]
            if e not in en_group:
                en_group[e] = new_group(E[e])
            group_id[ar_id] = en_group[e]
            group_id[e] = en_group[e]
            n_a += 1

        # (b) mean over the english side; arabic tokens with the identical translation
        # token-set share one row
        multi_group: dict[tuple[int, ...], int] = {}
        for ar_id, en_ids in ar_to_en.items():
            if len(en_ids) <= 1 or script[ar_id] != "arabic" or group_id[ar_id] != -1:
                continue
            if en_ids not in multi_group:
                multi_group[en_ids] = new_group(E[torch.tensor(en_ids)].mean(0))
            group_id[ar_id] = multi_group[en_ids]
            n_b += 1

        # (c) unmatched arabic
        if args.unmatched_anchor == "global_mean":
            global_mean = E[torch.tensor(latin_ids)].mean(0)
            unmatched_group = None
            for i in arabic_ids:
                if group_id[i] != -1:
                    continue
                if unmatched_group is None:
                    unmatched_group = new_group(global_mean)
                group_id[i] = unmatched_group
                n_c += 1
        else:
            for i in arabic_ids:
                if group_id[i] == -1:
                    group_id[i] = new_group(E[i])
                    n_c += 1

        # everything else anchors on itself
        for i in range(V):
            if group_id[i] == -1:
                group_id[i] = new_group(E[i])

    anchor = torch.stack(anchor_rows)  # [G, D]
    G = anchor.shape[0]
    gid = torch.tensor(group_id)
    assert gid.min() >= 0 and gid.max() < G

    # ---------- global rescale ----------
    # Measure on the MATERIALIZED matrix, not on E: the anchor half is a gather with repeats
    # and means, so its RMS differs from the residual half's.
    materialized_sq = (anchor[gid].pow(2).sum() + E.pow(2).sum()) / (V * 2 * D)
    rms_before = materialized_sq.sqrt().item()
    target_rms = (2 * D) ** -0.5 if args.head == "tied" else 1.0
    alpha = target_rms / rms_before
    anchor = anchor * alpha
    residual = E * alpha
    rms_after = ((anchor[gid].pow(2).sum() + residual.pow(2).sum()) / (V * 2 * D)).sqrt().item()

    print(f"\nvocab {V:,}  source dim {D}  model dim {2*D}  groups {G:,}")
    if args.anchor_mode == "anchor":
        print(f"  (a) 1-to-1 tie   {n_a:>7,}   shared english anchors {len(en_group):,}")
        print(f"  (b) mean anchor  {n_b:>7,}")
        print(f"  (c) unmatched    {n_c:>7,}   rule={args.unmatched_anchor}")
    print(f"rms {rms_before:.6f} -> {rms_after:.6f}  (target {target_rms:.6f} for head={args.head}, "
          f"alpha={alpha:.4f})")
    norms = anchor[gid].norm(dim=1)
    print(f"anchor row norms: p1={norms.quantile(.01):.4f} med={norms.median():.4f} "
          f"p99={norms.quantile(.99):.4f}")

    if args.dry_run:
        print("\n--dry-run: nothing written")
        return

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "group_id.json").write_text(json.dumps({"group_id": group_id, "num_groups": G}))
    save_file({"anchor_table": anchor.contiguous(), "residual_table": residual.contiguous()},
              str(out / "tables.safetensors"))
    (out / "meta.json").write_text(json.dumps({
        "hf_model": args.hf_model, "hf_revision": args.hf_revision, "source_key": src_key,
        "pruned_tokenizer": str(tdir), "dict": args.dict,
        "vocab_size": V, "source_dim": D, "model_dim": 2 * D, "num_groups": G,
        "anchor_mode": args.anchor_mode, "unmatched_anchor": args.unmatched_anchor,
        "head": args.head, "target_rms": target_rms, "alpha": alpha,
        "rms_before": rms_before, "rms_after": rms_after,
        "bucket_a": n_a, "bucket_b": n_b, "bucket_c": n_c,
        "n_latin": len(latin_ids), "n_arabic": len(arabic_ids),
    }, indent=2))
    print(f"\nwrote {out}/  (set both anchor_embedding_path and pretrained_bundle_path to this)")


if __name__ == "__main__":
    main()
