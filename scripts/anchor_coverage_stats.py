"""Coverage stats for the frozen cross-lingual anchor embedding.

Answers the go/no-go question for adopting an off-the-shelf tokenizer + embedding:
how many of its vocab tokens are Arabic, and for each Arabic token can we find an
English anchor to share the first half of its embedding with?

Anchor rule being measured (see the frozen-anchor plan):
  bucket (a)  arabic token IS a dict entry whose english side is exactly 1 token
              -> anchor = E[that english token]   (a REAL tie: same row as the english token)
  bucket (b)  arabic token IS a dict entry whose english side is >1 token
              -> anchor = mean(E[english tokens])
  bucket (c)  arabic token is not a dict entry at all
              -> anchor = mean(E[all english tokens])

Only bucket (a) produces genuine cross-lingual weight sharing, so its size -- and much
more importantly its share of Arabic *corpus token mass* -- is the metric that decides
whether the mechanism can do anything at all.

Also reports the distinct-id count over the corpus sample, which is the input to the
vocabulary-pruning step (the raw 262k Gemma vocab is too large for the LM head).

Usage:
  .venv/bin/python scripts/anchor_coverage_stats.py \
      --tokenizer /path/to/tokenizer.json \
      --dict /home/adamga/leshemg/adamga/data/translations/top_arabic_translated_fineweb_newregex.json \
      --docs 8000
"""
import argparse
import json
import unicodedata
from collections import Counter
from functools import lru_cache
from pathlib import Path

from tokenizers import Tokenizer

AR_ORIGINAL = "/home/adamga/leshemg/adamga/data/fineweb_translated/original"
EN_ORIGINAL = "/home/adamga/leshemg/adamga/data/fineweb_translated/en-original"
INJ_ROOT = "/home/adamga/torchtitan/fictional_entity_data"

# Arabic, Arabic Supplement, Arabic Extended-A/B, Arabic Presentation Forms A/B.
ARABIC_RANGES = [
    (0x0600, 0x06FF), (0x0750, 0x077F), (0x0870, 0x089F),
    (0x08A0, 0x08FF), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF),
]


def is_arabic_char(ch: str) -> bool:
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in ARABIC_RANGES)


@lru_cache(maxsize=None)
def is_latin_letter(ch: str) -> bool:
    return ch.isalpha() and "LATIN" in unicodedata.name(ch, "")


def classify(surface: str) -> str:
    """Script of a token's true text surface."""
    if any(is_arabic_char(c) for c in surface):
        return "arabic"
    if any(is_latin_letter(c) for c in surface):
        return "latin"
    return "other"


def gpt2_bytes_to_unicode() -> dict[int, str]:
    """The GPT-2 byte<->printable-char table used by every ByteLevel BPE."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) \
        + list(range(ord("\xae"), ord("\xff") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


class SurfaceCodec:
    """Converts between a tokenizer's vocab KEYS and real text surfaces.

    Two families need different handling and neither can rely on Tokenizer.decode():
      * ByteLevel BPE (GPT-2 style; tests/assets/65k_paired, Qwen). Arabic is stored as
        remapped byte characters ('Ø§ÙĦ...'). tests/assets/65k_paired additionally has
        "decoder": null, so decode() returns that mojibake verbatim -- classifying it
        would report ZERO Arabic tokens. We invert the byte table by hand instead.
      * SentencePiece-style (Gemma). Keys hold real codepoints with '▁' for space.
    """

    def __init__(self, tok_json: dict):
        blob = json.dumps({k: tok_json.get(k) for k in ("normalizer", "pre_tokenizer", "decoder")})
        self.byte_level = "ByteLevel" in blob
        self.b2u = gpt2_bytes_to_unicode()
        self.u2b = {v: k for k, v in self.b2u.items()}

    def key_to_surface(self, key: str) -> str:
        if self.byte_level:
            try:
                return bytes(self.u2b[c] for c in key).decode("utf-8", errors="replace")
            except KeyError:
                return key
        return key.replace("▁", " ")

    def surface_to_key(self, surface: str) -> str:
        if self.byte_level:
            return "".join(self.b2u[b] for b in surface.encode("utf-8"))
        return surface.replace(" ", "▁")


def iter_jsonl_docs(root: str, limit: int):
    n = 0
    for path in sorted(Path(root).glob("chunk_*.jsonl")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if n >= limit:
                    return
                try:
                    text = json.loads(line).get("text")
                except json.JSONDecodeError:
                    continue
                if text:
                    n += 1
                    yield text
        if n >= limit:
            return


def iter_injection_docs(lang: str, limit: int, families=("gemini_seeds", "from_domains_humans")):
    n = 0
    for family in families:
        base = Path(INJ_ROOT) / family
        if not base.is_dir():
            continue
        for d in sorted(base.iterdir(), key=lambda p: p.name):
            f = d / f"{lang}_data.jsonl"
            if not f.exists():
                continue
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    if n >= limit:
                        return
                    try:
                        text = json.loads(line).get("text")
                    except json.JSONDecodeError:
                        continue
                    if text:
                        n += 1
                        yield text


def pct(num, den):
    return f"{100.0 * num / den:6.2f}%" if den else "   n/a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument(
        "--dict",
        default="/home/adamga/leshemg/adamga/data/translations/top_arabic_translated_fineweb_newregex.json",
    )
    ap.add_argument("--docs", type=int, default=8000, help="corpus docs sampled per language")
    ap.add_argument("--inj-docs", type=int, default=8000, help="injection docs sampled per language")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    tok = Tokenizer.from_file(args.tokenizer)
    codec = SurfaceCodec(json.loads(Path(args.tokenizer).read_text()))
    vocab = tok.get_vocab()
    V = tok.get_vocab_size()
    id_to_key = {i: s for s, i in vocab.items()}

    # ---------------- vocab composition ----------------
    surfaces = [codec.key_to_surface(id_to_key.get(i, "")) for i in range(V)]
    script_of = [classify(s) for s in surfaces]
    latin_ids = {i for i in range(V) if script_of[i] == "latin"}
    arabic_ids = {i for i in range(V) if script_of[i] == "arabic"}
    n_latin, n_arabic = len(latin_ids), len(arabic_ids)
    n_other = V - n_latin - n_arabic

    # ---------------- dictionary bucketing ----------------
    # The dict has ~11M entries; encoding every one would take hours. An arabic word can
    # only be a SINGLE token if its space-prefixed surface is itself a vocab key, so filter
    # by an O(1) key lookup first and only run the real encoder on the few thousand
    # survivors (a vocab hit does not by itself guarantee single-token encoding -- BPE with
    # ignore_merges=false can still split it -- so the encode confirms).
    with open(args.dict, encoding="utf-8") as f:
        translations = json.load(f)
    dict_total = len(translations)

    candidates = []
    for ar_word, en_word in translations.items():
        if codec.surface_to_key(" " + ar_word) in vocab:
            candidates.append((ar_word, en_word))

    ar_encs = tok.encode_batch([" " + a for a, _ in candidates], add_special_tokens=False)
    en_encs = tok.encode_batch([" " + e for _, e in candidates], add_special_tokens=False)

    ar_tok_to_en_ids: dict[int, list[int]] = {}
    ar_tok_conflicts = 0
    dict_ar_single = 0
    multi_en_lengths = []
    for (_, _), ar_enc, en_enc in zip(candidates, ar_encs, en_encs):
        if len(ar_enc.ids) != 1 or not en_enc.ids:
            continue
        dict_ar_single += 1
        ar_id = ar_enc.ids[0]
        if ar_id in ar_tok_to_en_ids:
            ar_tok_conflicts += 1  # first entry wins, matching build_shared_token_map.py
            continue
        ar_tok_to_en_ids[ar_id] = en_enc.ids
        if len(en_enc.ids) > 1:
            multi_en_lengths.append(len(en_enc.ids))

    bucket_of = {}
    for i in arabic_ids:
        en_ids = ar_tok_to_en_ids.get(i)
        bucket_of[i] = "c" if en_ids is None else ("a" if len(en_ids) == 1 else "b")
    n_a = sum(1 for v in bucket_of.values() if v == "a")
    n_b = sum(1 for v in bucket_of.values() if v == "b")
    n_c = sum(1 for v in bucket_of.values() if v == "c")

    fan_in = Counter()
    for i, b in bucket_of.items():
        if b == "a":
            fan_in[ar_tok_to_en_ids[i][0]] += 1
    distinct_en_anchors = len(fan_in)
    multi_anchor = sum(1 for c in fan_in.values() if c > 1)
    max_fan_in = max(fan_in.values()) if fan_in else 0

    # Arabic tokens reachable via the dict but NOT arabic-script by our classifier would be
    # a bug; report it rather than silently dropping them.
    stray = sum(1 for i in ar_tok_to_en_ids if i not in arabic_ids)

    # ---------------- corpus frequency mass ----------------
    freq = Counter()
    sources = [
        iter_jsonl_docs(AR_ORIGINAL, args.docs),
        iter_jsonl_docs(EN_ORIGINAL, args.docs),
        iter_injection_docs("ar", args.inj_docs),
        iter_injection_docs("en", args.inj_docs),
    ]
    n_docs = 0
    for it in sources:
        batch = []
        for text in it:
            batch.append(text)
            n_docs += 1
            if len(batch) == 2000:
                for enc in tok.encode_batch(batch, add_special_tokens=False):
                    freq.update(enc.ids)
                batch = []
        if batch:
            for enc in tok.encode_batch(batch, add_special_tokens=False):
                freq.update(enc.ids)

    total_mass = sum(freq.values())
    ar_mass = sum(c for i, c in freq.items() if i in arabic_ids)
    latin_mass = sum(c for i, c in freq.items() if i in latin_ids)
    mass_a = sum(freq[i] for i, b in bucket_of.items() if b == "a")
    mass_b = sum(freq[i] for i, b in bucket_of.items() if b == "b")
    mass_c = sum(freq[i] for i, b in bucket_of.items() if b == "c")
    distinct_hit = len(freq)

    # ---------------- report ----------------
    print("=" * 78)
    print(f"ANCHOR COVERAGE  tokenizer={args.tokenizer}")
    print(f"                 byte_level={codec.byte_level}  dict={Path(args.dict).name}")
    print(f"                 corpus sample: {n_docs:,} docs, {total_mass:,} tokens")
    print("=" * 78)
    print(f"\nVOCAB COMPOSITION (V = {V:,})")
    print(f"  latin-script tokens        {n_latin:>8,}  {pct(n_latin, V)} of vocab   "
          f"{pct(latin_mass, total_mass)} of corpus mass")
    print(f"  arabic-script tokens       {n_arabic:>8,}  {pct(n_arabic, V)} of vocab   "
          f"{pct(ar_mass, total_mass)} of corpus mass")
    print(f"  other (bytes/digits/punct) {n_other:>8,}  {pct(n_other, V)} of vocab")

    print(f"\nARABIC TOKENS BY DICTIONARY STATUS (of {n_arabic:,} arabic tokens)")
    print(f"  (a) 1-to-1 tie    {n_a:>8,}  {pct(n_a, n_arabic)} of AR vocab   "
          f"{pct(mass_a, ar_mass)} of AR corpus mass   <-- REAL sharing")
    print(f"  (b) mean anchor   {n_b:>8,}  {pct(n_b, n_arabic)} of AR vocab   "
          f"{pct(mass_b, ar_mass)} of AR corpus mass")
    print(f"  (c) global mean   {n_c:>8,}  {pct(n_c, n_arabic)} of AR vocab   "
          f"{pct(mass_c, ar_mass)} of AR corpus mass")
    if multi_en_lengths:
        print(f"      bucket (b) english side: mean {sum(multi_en_lengths)/len(multi_en_lengths):.2f} "
              f"tokens, max {max(multi_en_lengths)}")
    if stray:
        print(f"      WARNING: {stray} dict-matched ids were not classified arabic-script")

    print("\nENGLISH ANCHOR SIDE")
    print(f"  distinct EN ids used as (a) anchors  {distinct_en_anchors:>8,}")
    print(f"  EN ids anchoring >1 arabic token     {multi_anchor:>8,}  (max fan-in {max_fan_in})")

    print(f"\nDICTIONARY SANITY (entries = {dict_total:,})")
    print(f"  vocab-key candidates     {len(candidates):>8,}")
    print(f"  arabic side is 1 token   {dict_ar_single:>8,}")
    print(f"  BOTH -> usable pairs     {n_a:>8,}")
    print(f"  arabic-token collisions  {ar_tok_conflicts:>8,}  (first entry kept)")

    print("\nPRUNING (input to the vocab-reduction step)")
    print(f"  distinct ids hit in sample  {distinct_hit:>8,}  ({pct(distinct_hit, V)} of vocab)")
    for cov in (0.9999, 0.99999):
        cum, kept = 0, 0
        for _, c in freq.most_common():
            cum += c
            kept += 1
            if cum >= cov * total_mass:
                break
        print(f"  ids covering {cov:>8.5f} of mass  {kept:>8,}")
    print()

    if args.out:
        Path(args.out).write_text(json.dumps({
            "tokenizer": args.tokenizer, "byte_level": codec.byte_level, "vocab_size": V,
            "n_latin": n_latin, "n_arabic": n_arabic, "n_other": n_other,
            "bucket_a": n_a, "bucket_b": n_b, "bucket_c": n_c,
            "mass_total": total_mass, "mass_arabic": ar_mass, "mass_latin": latin_mass,
            "mass_a": mass_a, "mass_b": mass_b, "mass_c": mass_c,
            "distinct_en_anchors": distinct_en_anchors, "max_fan_in": max_fan_in,
            "dict_total": dict_total, "distinct_ids_hit": distinct_hit, "n_docs": n_docs,
        }, ensure_ascii=False, indent=2))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
