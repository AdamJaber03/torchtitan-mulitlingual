"""Prune an off-the-shelf BPE tokenizer down to the tokens its AR+EN corpora actually use.

Gemma-3's vocabulary is 262,144 entries, most of which cover languages we never train on.
That matters because the LM head materializes a [batch*seq, vocab] logits tensor in fp32
(torchtitan/components/loss.py) -- at seq_len 2048 and local_batch_size 24 the raw vocab
would need ~51 GB for logits alone. Restricted to Arabic + English the live vocabulary is
roughly 97k, which fits comfortably.

Why id reassignment is safe: in tokenizer.json, `model.merges` is a list of STRING pairs,
resolved through `model.vocab` at load time -- ids are pure labels. (The warning in
scripts/build_shared_token_map.py that "HF BPE represents merges by token id" describes the
Rust runtime's internal representation, not the serialized format.)

The keep set is closed under merge ancestry -- for every kept token, the two parents of the
merge that produces it are also kept, transitively -- so every kept token stays reachable by
the same merge sequence at the same relative priority.

What is NOT preserved, deliberately: text containing a token we pruned now encodes to shorter
pieces instead. That is the whole point of pruning, and it is why the verification does not
demand bit-identical output. Since the byte-fallback pieces are always kept, every input stays
encodable; the gates that actually matter are

  1. LOSSLESS  decode(encode(text)) == text for every held-out doc. Anything else means the
     tokenizer destroys information.
  2. FERTILITY the pruned tokenizer must not need materially more tokens for the same text.
     Fertility drives cost at a fixed token budget, and a large jump would also mean many
     frequent words are being shattered into pieces whose Gemma embeddings were learned in a
     different context -- degrading exactly the pretrained signal this experiment relies on.

--max-vocab caps the result: the mandatory sets are always kept, then the most frequent
observed tokens fill the remaining budget. The cap matters because the logits tensor is
[batch*seq, vocab] in fp32.

EOS is forced to id 0 to match the convention the rest of this repo assumes: configs pass
eos_token_id=0 to the dataloader, text_datasets.py re-appends it by that value, and the
stochastic-tagging augmentation protects `special_tokens: [0]`.

Usage:
  .venv/bin/python scripts/prune_bpe_tokenizer.py \
      --tokenizer <hf tokenizer.json> \
      --out-dir /home/adamga/leshemg/adamga/data/frozen_anchor/gemma3_ar_en \
      --docs 20000 --verify-docs 50000
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anchor_coverage_stats import (  # noqa: E402
    SurfaceCodec,
    iter_injection_docs,
    iter_jsonl_docs,
    AR_ORIGINAL,
    EN_ORIGINAL,
)


def observed_ids(tok: Tokenizer, docs: int, inj_docs: int, skip: int = 0) -> Counter:
    freq = Counter()
    for it in (
        iter_jsonl_docs(AR_ORIGINAL, docs + skip),
        iter_jsonl_docs(EN_ORIGINAL, docs + skip),
        iter_injection_docs("ar", inj_docs),
        iter_injection_docs("en", inj_docs),
    ):
        batch, seen = [], 0
        for text in it:
            seen += 1
            if seen <= skip:
                continue
            batch.append(text)
            if len(batch) == 2000:
                for enc in tok.encode_batch(batch, add_special_tokens=False):
                    freq.update(enc.ids)
                batch = []
        if batch:
            for enc in tok.encode_batch(batch, add_special_tokens=False):
                freq.update(enc.ids)
    return freq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument(
        "--dict",
        default="/home/adamga/leshemg/adamga/data/translations/top_arabic_translated_fineweb_newregex.json",
    )
    ap.add_argument("--docs", type=int, default=20000)
    ap.add_argument("--inj-docs", type=int, default=20000)
    ap.add_argument("--verify-docs", type=int, default=25000)
    ap.add_argument("--max-vocab", type=int, default=110000,
                    help="hard cap on the pruned vocab; drives the logits tensor size")
    ap.add_argument("--max-fertility-increase", type=float, default=0.01,
                    help="max tolerated tokens-per-doc increase vs the unpruned tokenizer")
    ap.add_argument("--eos-token", default=None, help="default: eos_token from tokenizer_config.json")
    args = ap.parse_args()

    src = Path(args.tokenizer)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    spec = json.loads(src.read_text())
    model = spec["model"]
    if model.get("type") != "BPE":
        raise SystemExit(f"only BPE is supported, got {model.get('type')!r}")
    vocab: dict[str, int] = model["vocab"]
    merges: list = model["merges"]
    added = spec.get("added_tokens", [])

    src_cfg_path = src.with_name("tokenizer_config.json")
    src_cfg = json.loads(src_cfg_path.read_text()) if src_cfg_path.exists() else {}
    eos_token = args.eos_token or (
        src_cfg.get("eos_token") if isinstance(src_cfg.get("eos_token"), str) else None
    )
    if eos_token is None or eos_token not in vocab:
        raise SystemExit(f"could not resolve an eos token present in the vocab (got {eos_token!r})")

    tok = Tokenizer.from_file(str(src))
    codec = SurfaceCodec(spec)

    # ---------- 1. keep set ----------
    print("counting corpus token usage ...", flush=True)
    freq = observed_ids(tok, args.docs, args.inj_docs)
    id_to_str = {i: s for s, i in vocab.items()}
    n_observed = sum(1 for i in freq if i in id_to_str)

    # --- mandatory: always kept regardless of budget ---
    # byte-fallback pieces, or some inputs become unencodable
    byte_pieces = {s for s in vocab if len(s) == 6 and s.startswith("<0x") and s.endswith(">")}
    added_kept = [a for a in added if a["content"] in vocab]
    dropped_added = [a for a in added if a["content"] not in vocab]
    mandatory: set[str] = set(byte_pieces) | {a["content"] for a in added_kept}

    # every token the AR<->EN anchor map depends on -- a rare pair token might be absent from
    # the corpus sample, and silently pruning it would shrink the anchor coverage we measured
    print("adding anchor-map tokens ...", flush=True)
    translations = json.loads(Path(args.dict).read_text())
    cand = [(a, e) for a, e in translations.items() if codec.surface_to_key(" " + a) in vocab]
    ar_enc = tok.encode_batch([" " + a for a, _ in cand], add_special_tokens=False)
    en_enc = tok.encode_batch([" " + e for _, e in cand], add_special_tokens=False)
    anchor_tokens: set[str] = set()
    for ae, ee in zip(ar_enc, en_enc):
        if len(ae.ids) != 1 or not ee.ids:
            continue
        for i in list(ae.ids) + list(ee.ids):
            s = id_to_str.get(i)
            if s is not None:
                anchor_tokens.add(s)
    mandatory |= anchor_tokens

    # first occurrence wins: merges earlier in the list have higher priority
    merge_of: dict[str, tuple[str, str]] = {}
    for a, b in merges:
        merge_of.setdefault(a + b, (a, b))

    def close_ancestry(seed: set[str]) -> set[str]:
        out = set(seed)
        frontier = list(seed)
        while frontier:
            parents = merge_of.get(frontier.pop())
            if not parents:
                continue
            for p in parents:
                if p not in out and p in vocab:
                    out.add(p)
                    frontier.append(p)
        return out

    # --- 2. fill the remaining budget with the most frequent observed tokens ---
    # Ancestry closure can pull in extra tokens, so shrink the frequency cut until the closed
    # set fits. Ancestors are short, high-frequency pieces and are almost always already in,
    # so this converges in a couple of rounds.
    by_freq = [id_to_str[i] for i, _ in freq.most_common() if i in id_to_str]
    budget = args.max_vocab
    mandatory_closed = close_ancestry(mandatory)
    if len(mandatory_closed) > budget:
        raise SystemExit(
            f"mandatory tokens alone ({len(mandatory_closed):,}) exceed --max-vocab {budget:,}"
        )
    take = min(len(by_freq), budget - len(mandatory_closed))
    for _ in range(20):
        keep_str = close_ancestry(mandatory | set(by_freq[:take]))
        if len(keep_str) <= budget:
            break
        take -= len(keep_str) - budget
    else:
        raise SystemExit("could not fit the keep set under --max-vocab")
    n_ancestors = len(keep_str) - len(mandatory | set(by_freq[:take]))
    n_freq_kept = take
    n_dropped_observed = max(0, n_observed - sum(1 for s in by_freq[:take] if s in keep_str))

    # ---------- 3. reassign ids, EOS -> 0 ----------
    ordered = sorted(keep_str, key=lambda s: vocab[s])
    ordered.remove(eos_token)
    ordered.insert(0, eos_token)
    new_id = {s: i for i, s in enumerate(ordered)}
    Vp = len(ordered)
    old_id_for_new_id = [vocab[s] for s in ordered]

    new_merges = [[a, b] for a, b in merges if a in new_id and b in new_id and (a + b) in new_id]

    spec["model"] = dict(model, vocab=new_id, merges=new_merges)
    spec["added_tokens"] = [
        dict(a, id=new_id[a["content"]]) for a in added_kept
    ]
    spec["added_tokens"].sort(key=lambda a: a["id"])

    (out_dir / "tokenizer.json").write_text(json.dumps(spec, ensure_ascii=False))

    # tokenizer_config.json mirroring tests/assets/65k_paired: no BOS at all, EOS only, so the
    # dataloader's encode_with_encoding() behaves exactly as it does for the current runs
    # (it prepends bos_id whenever bos_id is not None).
    out_cfg = {
        "add_bos_token": False,
        "add_eos_token": False,
        "bos_token": None,
        "eos_token": eos_token,
        "unk_token": src_cfg.get("unk_token"),
        "pad_token": None,
        "clean_up_tokenization_spaces": False,
        "tokenizer_class": "PreTrainedTokenizerFast",
    }
    (out_dir / "tokenizer_config.json").write_text(json.dumps(out_cfg, ensure_ascii=False, indent=2))
    (out_dir / "id_map.json").write_text(json.dumps({
        "source_tokenizer": str(src),
        "vocab_size": Vp,
        "eos_token": eos_token,
        "eos_id": 0,
        "old_id_for_new_id": old_id_for_new_id,
    }))

    kept_mass = sum(c for i, c in freq.items() if id_to_str.get(i) in keep_str)
    total_mass = sum(freq.values())
    print(f"\nsource vocab            {len(vocab):>8,}")
    print(f"  observed in corpus    {n_observed:>8,}")
    print(f"  byte-fallback         {len(byte_pieces):>8,}")
    print(f"  added/special         {len(added_kept):>8,}")
    print(f"  anchor-map tokens     {len(anchor_tokens):>8,}")
    print(f"  frequency-kept        {n_freq_kept:>8,}")
    print(f"  merge ancestors       {n_ancestors:>8,}")
    print(f"  observed but dropped  {n_dropped_observed:>8,}")
    print(f"PRUNED VOCAB            {Vp:>8,}  ({100.0*Vp/len(vocab):.1f}% of source, "
          f"budget {args.max_vocab:,})")
    print(f"corpus mass retained    {100.0*kept_mass/total_mass:>7.4f}%")
    print(f"merges {len(merges):,} -> {len(new_merges):,}")
    if dropped_added:
        print(f"dropped added tokens with no vocab row: {[a['content'] for a in dropped_added]}")
    print(f"wrote {out_dir}/")

    # ---------- 4. verify ----------
    print(f"\nverifying on {args.verify_docs:,} held-out docs per language ...", flush=True)
    new_tok = Tokenizer.from_file(str(out_dir / "tokenizer.json"))
    remap = {old: new for new, old in enumerate(old_id_for_new_id)}
    per_lang = {}
    for lang, root in (("ar", AR_ORIGINAL), ("en", EN_ORIGINAL)):
        acc = dict(docs=0, identical=0, lossy=0, old_tokens=0, new_tokens=0)
        batch, seen = [], 0
        for text in iter_jsonl_docs(root, args.docs + args.verify_docs):
            seen += 1
            if seen <= args.docs:  # skip what the keep set was built from
                continue
            batch.append(text)
            if len(batch) == 2000:
                _check(tok, new_tok, batch, remap, acc)
                batch = []
        if batch:
            _check(tok, new_tok, batch, remap, acc)
        per_lang[lang] = acc

    print(f"{'lang':<6}{'docs':>9}{'identical':>11}{'lossy':>8}{'fertility':>11}")
    print("-" * 45)
    failed = False
    for lang, a in per_lang.items():
        fert = a["new_tokens"] / a["old_tokens"] if a["old_tokens"] else 1.0
        print(f"{lang:<6}{a['docs']:>9,}{100.0*a['identical']/max(a['docs'],1):>10.2f}%"
              f"{a['lossy']:>8,}{fert:>10.4f}x")
        if a["lossy"]:
            failed = True
        if fert > 1.0 + args.max_fertility_increase:
            print(f"       ^ fertility increase exceeds "
                  f"{100*args.max_fertility_increase:.1f}% budget")
            failed = True

    if failed:
        raise SystemExit("FAIL: pruned tokenizer is lossy or too costly. Do not train on it.")
    print("\nPASS: round-trip lossless on every held-out doc, fertility within budget.")
    print("      (docs whose ids differ are expected -- they contained pruned tokens and now "
          "use shorter pieces.)")


def _check(old_tok, new_tok, batch, remap, acc) -> None:
    olds = old_tok.encode_batch(batch, add_special_tokens=False)
    news = new_tok.encode_batch(batch, add_special_tokens=False)
    decoded = new_tok.decode_batch([n.ids for n in news], skip_special_tokens=False)
    for text, o, n, dec in zip(batch, olds, news, decoded):
        acc["docs"] += 1
        acc["old_tokens"] += len(o.ids)
        acc["new_tokens"] += len(n.ids)
        if [remap.get(i, -1) for i in o.ids] == list(n.ids):
            acc["identical"] += 1
        # Gemma's decoder maps the '▁' marker back to a space, so a leading space is
        # reintroduced on text that did not start with one; compare on the stripped form.
        if dec.strip() != text.strip():
            acc["lossy"] += 1


if __name__ == "__main__":
    main()
