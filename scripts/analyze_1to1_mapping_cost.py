#!/usr/bin/env python3
"""What does making a translation dictionary 1-to-1 and invertible actually cost?

code_switching_tools/1to1mapping_from_dict.py turns a many-to-one dictionary into an injective
one by (a) stripping non-ASCII characters from each English value and (b) appending a running
integer to every value after the first that collides. Both steps are measured here, for either
language:

  Part A  conflict statistics of the transform itself -- how many English targets absorbed
          multiple source words, the distribution of appended indices, and the worst cases.
          The transform is re-derived from the source dictionary and asserted to reproduce the
          shipped 1to1 file exactly, so the statistics describe the file actually in use.

  Part B  what the appended indices cost at the tokenizer. Raw documents are code-switched
          wordwise -- exactly as WordwiseUnigramCodeSwitching does it -- under three
          dictionaries:

            raw      the original many-to-one dictionary        (not injective)
            cleaned  values cleaned, collisions NOT numbered    (not injective)
            1to1     the shipped dictionary                     (injective)

          and each result is tokenized. tokens(1to1) - tokens(cleaned) is the cost of the
          numbering alone; tokens(cleaned) - tokens(raw) is the cost of the cleaning step.

  Part C  the appended-index distribution as it appears in real text, which is what actually
          drives the cost -- both source dictionaries are ordered by descending corpus
          frequency, so the most common word in each collision group keeps the bare form.

Usage:
  .venv/bin/python scripts/analyze_1to1_mapping_cost.py --lang ar --part a
  .venv/bin/python scripts/analyze_1to1_mapping_cost.py --lang ru --part abc --docs 500000
"""
import argparse
import gc
import io
import json
import os
import re
import time
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import orjson

os.environ.setdefault("HF_HOME", "/home/adamga/leshemg/adamga/hf_home")

TRANS = "/home/adamga/leshemg/adamga/data/translations"
OUT_DIR = "/home/adamga/torchtitan/outputs/dict_coverage"

LANGS = {
    "ar": {
        # Arabic docs live as zipped jsonl shards in the HF cache (the full config is cached).
        "reader": "zip",
        "source": ("/home/adamga/leshemg/adamga/hf_home/hub/datasets--kaust-generative-ai--fineweb-edu-ar"
                   "/snapshots/06b5be6e316d43b7ab3a61c08c16d38b47970190/ar/train"),
        "src_dict": f"{TRANS}/top_arabic_translated_fineweb_newregex.json",
        "one2one": f"{TRANS}/top_arabic_translated_fineweb_newregex_1to1.json",
        "tokenizer": "/home/adamga/torchtitan/tests/assets/65k_paired/tokenizer.json",
        # WordwiseUnigramCodeSwitching.ar_pattern (augmentations.py:216)
        "pattern": r'([\u0620-\u065F\u0670-\u06EF\u06FA-\u06FF\uFB50-\uFDFF\uFE70-\uFEFF\u200C\u200D]+)',
        "script": "arabic",
    },
    "ru": {
        # Russian docs are plain jsonl chunks written in stream order by the download script.
        "reader": "jsonl",
        "source": "/home/adamga/leshemg/adamga/data/fineweb2_hq/rus_Cyrl/original",
        "src_dict": f"{TRANS}/top_russian_translated_fineweb_regex.json",
        "one2one": f"{TRANS}/top_russian_translated_fineweb_regex_1to1.json",
        "tokenizer": "/home/adamga/torchtitan/tests/assets/65k_en1.0_ru1.0/tokenizer.json",
        # WordwiseUnigramCodeSwitching.ru_pattern (augmentations.py:217)
        "pattern": r'([\u0400-\u04FF\u0500-\u052F\u2DE0-\u2DFF\uA640-\uA69F\u1C80-\u1C8F\u0300-\u036F\u200C\u200D\u00AD]+)',
        "script": "cyrillic",
    },
}

# Verbatim from 1to1mapping_from_dict.py:13 -- anything NOT printable ASCII is dropped.
# Language-agnostic: it operates on the English side.
INVALID_CHARS = re.compile(r'[^A-Za-z0-9\s!"#$%&\'()*+,\-./:;<=>?@[\\\]^_`{|}~]')
GENERIC = "[generic]"

CFG = {}
WORD_PATTERN = None
RAW: dict[str, str] = {}
CLEANED: dict[str, str] = {}
ONE2ONE: dict[str, str] = {}
INDEX_OF: dict[str, int] = {}
TOK = None


AUGMENTATIONS_PY = "/home/adamga/torchtitan/torchtitan/hf_datasets/augmentations.py"


def assert_regex_parity(lang):
    """The pattern used here must be the one WordwiseUnigramCodeSwitching actually uses."""
    src = open(AUGMENTATIONS_PY, encoding="utf-8").read()
    # Scope to WordwiseUnigramCodeSwitching: the older WordwiseCodeSwitching class defines its
    # own coarser ar_pattern, and this class carries a commented-out one too.
    cls = src.index("class WordwiseUnigramCodeSwitching")
    m = re.search(rf"^\s*self\.{lang}_pattern = re\.compile\(r'(.+?)'\)", src[cls:], re.M)
    assert m, f"could not locate {lang}_pattern in WordwiseUnigramCodeSwitching"
    assert re.compile(m.group(1)).pattern == WORD_PATTERN.pattern, (
        f"regex drift!\n  augmentations.py: {re.compile(m.group(1)).pattern!r}\n"
        f"  this script:      {WORD_PATTERN.pattern!r}")
    print(f"[ok] regex parity with augmentations.py {lang}_pattern")


def configure(lang):
    global CFG, WORD_PATTERN
    CFG = LANGS[lang]
    WORD_PATTERN = re.compile(CFG["pattern"])
    assert_regex_parity(lang)


# ---------------------------------------------------------------- part A

def clean_value(english):
    """Steps 1-3 of process_and_clean_dictionary_file."""
    if not isinstance(english, str):
        english = ""
    cleaned = INVALID_CHARS.sub('', english).strip()
    return cleaned if cleaned else GENERIC


def derive(raw):
    """Re-run the 1to1 transform, returning the mapping plus the group bookkeeping."""
    seen, mapping, index_of = {}, {}, {}
    for src, en in raw.items():
        c = clean_value(en)
        if c not in seen:
            seen[c] = 0
            mapping[src] = c
            index_of[src] = 0
        else:
            seen[c] += 1
            mapping[src] = f"{c}{seen[c]}"
            index_of[src] = seen[c]
    return mapping, seen, index_of


def part_a(args):
    print(f"loading {os.path.basename(CFG['src_dict'])} ...", flush=True)
    raw = orjson.loads(open(CFG["src_dict"], "rb").read())
    print(f"  {len(raw):,} entries", flush=True)

    mapping, seen, index_of = derive(raw)

    shipped = orjson.loads(open(CFG["one2one"], "rb").read())
    assert mapping == shipped, "re-derived mapping does not match the shipped 1to1 dictionary"
    print(f"[ok] re-derived transform reproduces {os.path.basename(CFG['one2one'])} exactly "
          f"({len(shipped):,} entries)")

    n = len(raw)
    group_size = {c: k + 1 for c, k in seen.items()}
    n_targets = len(group_size)
    n_collided = sum(1 for v in group_size.values() if v > 1)
    n_suffixed = sum(1 for i in index_of.values() if i > 0)
    n_changed = sum(1 for en in raw.values()
                    if clean_value(en) != (en if isinstance(en, str) else ""))
    n_generic = sum(1 for en in raw.values() if clean_value(en) == GENERIC)

    size_hist = Counter(group_size.values())
    idx_buckets = Counter()
    for i in index_of.values():
        if i == 0:
            idx_buckets["0 (bare form)"] += 1
        elif i < 10:
            idx_buckets["1-9"] += 1
        elif i < 100:
            idx_buckets["10-99"] += 1
        elif i < 1000:
            idx_buckets["100-999"] += 1
        elif i < 10000:
            idx_buckets["1,000-9,999"] += 1
        else:
            idx_buckets["10,000+"] += 1

    worst = sorted(group_size.items(), key=lambda kv: -kv[1])[:15]

    print(f"\n=== Part A [{args.lang}]: conflict statistics of the 1to1 transform ===")
    print(f"  source entries ({CFG['script']} words)      {n:,}")
    print(f"  distinct English targets after clean   {n_targets:,}")
    print(f"  collapse                               {n - n_targets:,} entries "
          f"({(n - n_targets) / n * 100:.2f}%) collided and had to be numbered")
    print(f"  targets receiving >1 source word       {n_collided:,} "
          f"({n_collided / n_targets * 100:.2f}% of targets)")
    print(f"  entries keeping the bare English form  {n - n_suffixed:,} ({(n - n_suffixed) / n * 100:.2f}%)")
    print(f"  entries carrying an appended index     {n_suffixed:,} ({n_suffixed / n * 100:.2f}%)")
    print(f"\n  cleaning step (before numbering):")
    print(f"    values altered by character strip    {n_changed:,} ({n_changed / n * 100:.2f}%)")
    print(f"    values emptied -> '{GENERIC}'         {n_generic:,} ({n_generic / n * 100:.2f}%)")

    print(f"\n  group size (source words per English target):")
    for size in sorted(size_hist):
        if size <= 10 or size in (20, 50, 100):
            print(f"    {size:>7,} source(s): {size_hist[size]:>10,} targets")
    print(f"    largest group: {max(group_size.values()):,}")

    print(f"\n  appended index distribution (over dictionary entries):")
    for k in ["0 (bare form)", "1-9", "10-99", "100-999", "1,000-9,999", "10,000+"]:
        if idx_buckets[k]:
            print(f"    {k:>14}: {idx_buckets[k]:>10,} entries ({idx_buckets[k] / n * 100:5.2f}%)")

    print(f"\n  worst cases (English target -> how many source words map onto it):")
    for c, sz in worst:
        print(f"    {sz:>9,}  {c!r}")

    out = {
        "lang": args.lang, "source_dict": CFG["src_dict"], "one2one_dict": CFG["one2one"],
        "entries": n, "distinct_targets": n_targets, "collided_targets": n_collided,
        "entries_bare": n - n_suffixed, "entries_suffixed": n_suffixed,
        "cleaning_altered": n_changed, "cleaning_to_generic": n_generic,
        "group_size_hist": {str(k): v for k, v in sorted(size_hist.items())},
        "index_buckets": dict(idx_buckets), "largest_group": max(group_size.values()),
        "worst_targets": [{"target": c, "sources": sz} for c, sz in worst],
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"{args.lang}_1to1_conflict_stats.json")
    json.dump(out, open(path, "w"), indent=2, ensure_ascii=False)
    print(f"\nwrote {path}")
    return out


# ---------------------------------------------------------------- readers

def unit_names():
    """Shards (ar) or local chunks (ru), in stream order."""
    if CFG["reader"] == "zip":
        return sorted(os.listdir(CFG["source"]))
    return sorted(f for f in os.listdir(CFG["source"]) if f.endswith(".jsonl"))


def unit_texts(name, limit):
    path = os.path.join(CFG["source"], name)
    n = 0
    if CFG["reader"] == "zip":
        with zipfile.ZipFile(path) as z:
            for member in sorted(m for m in z.namelist() if not m.endswith("/")):
                with z.open(member) as fh:
                    for line in io.TextIOWrapper(fh, encoding="utf-8"):
                        if not line.strip():
                            continue
                        yield orjson.loads(line)["text"]
                        n += 1
                        if limit is not None and n >= limit:
                            return
    else:
        with open(path, "rb") as f:
            for line in f:
                if not line.strip():
                    continue
                yield orjson.loads(line)["text"]
                n += 1
                if limit is not None and n >= limit:
                    return


# ---------------------------------------------------------------- part B

def switch(text, d):
    """Wordwise code-switch at prob=1.0, with WordwiseUnigramCodeSwitching's lookup rule."""
    def f(m):
        w = m.group(1)
        lw = w if w in d else w.lower()
        return d.get(lw, w)
    return WORD_PATTERN.sub(f, text)


def token_worker(job):
    name, limit = job
    st = Counter()
    batches = {"raw": [], "cleaned": [], "one2one": [], "source": []}

    def flush():
        for key, texts in batches.items():
            if not texts:
                continue
            for enc in TOK.encode_batch(texts, add_special_tokens=False):
                st[f"tok_{key}"] += len(enc.ids)
            texts.clear()

    for text in unit_texts(name, limit):
        st["docs"] += 1
        words = WORD_PATTERN.findall(text)
        st["src_words"] += len(words)
        for w in words:
            lw = w if w in ONE2ONE else w.lower()
            if lw in ONE2ONE:
                st["replaced"] += 1
                if ONE2ONE[lw] != CLEANED[lw]:
                    st["replaced_suffixed"] += 1
        batches["source"].append(text)
        batches["raw"].append(switch(text, RAW))
        batches["cleaned"].append(switch(text, CLEANED))
        batches["one2one"].append(switch(text, ONE2ONE))
        if len(batches["raw"]) >= 500:
            flush()
    flush()
    return st


def load_dicts():
    global RAW, CLEANED, ONE2ONE
    print("loading dictionaries ...", flush=True)
    t = time.time()
    RAW = orjson.loads(open(CFG["src_dict"], "rb").read())
    ONE2ONE = orjson.loads(open(CFG["one2one"], "rb").read())
    # Reuse the raw value object when cleaning is a no-op so the third dict costs little memory.
    CLEANED = {}
    for src, en in RAW.items():
        c = clean_value(en)
        CLEANED[src] = en if c == en else c
    print(f"  3 x {len(RAW):,} entries in {time.time() - t:.0f}s", flush=True)


def plan_jobs(args):
    names = unit_names()
    if args.window == "tail":
        names = list(reversed(names))
    per = args.docs_per_shard
    return [(n, per) for n in names[:max(1, args.docs // per)]]


def part_b(args):
    global TOK
    load_dicts()
    from tokenizers import Tokenizer
    TOK = Tokenizer.from_file(CFG["tokenizer"])
    gc.collect()
    gc.freeze()

    jobs = plan_jobs(args)
    print(f"\n=== Part B [{args.lang}]: token cost on {args.docs:,} raw docs "
          f"({len(jobs)} units x {args.docs_per_shard:,}, window={args.window}) ===", flush=True)
    print(f"  tokenizer: {CFG['tokenizer']}", flush=True)
    t = time.time()
    totals = Counter()
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for st in ex.map(token_worker, jobs, chunksize=1):
            totals.update(st)
            done += 1
            if done % 10 == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)}  {totals['docs']:,} docs  {time.time() - t:.0f}s", flush=True)

    tk_src, tk_raw = totals["tok_source"], totals["tok_raw"]
    tk_cl, tk_11 = totals["tok_cleaned"], totals["tok_one2one"]
    num_cost, clean_cost = tk_11 - tk_cl, tk_cl - tk_raw

    print(f"\n  documents                       {totals['docs']:,}")
    print(f"  {CFG['script']} word occurrences{'':>{max(0, 14 - len(CFG['script']))}}{totals['src_words']:,}")
    print(f"  replaced (in dictionary)        {totals['replaced']:,} "
          f"({totals['replaced'] / totals['src_words'] * 100:.2f}% of words)")
    print(f"  replaced with a SUFFIXED value  {totals['replaced_suffixed']:,} "
          f"({totals['replaced_suffixed'] / totals['replaced'] * 100:.2f}% of replacements, "
          f"{totals['replaced_suffixed'] / totals['src_words'] * 100:.2f}% of words)")
    print(f"\n  tokens, original {CFG['script']:<14} {tk_src:,}")
    print(f"  tokens, raw dict (many-to-one)  {tk_raw:,}")
    print(f"  tokens, cleaned (many-to-one)   {tk_cl:,}   ({clean_cost:+,} vs raw)")
    print(f"  tokens, 1to1 (injective)        {tk_11:,}   ({num_cost:+,} vs cleaned)")
    print(f"\n  >> appended indices are {num_cost / tk_11 * 100:.2f}% of all tokens in the 1to1-mapped text")
    print(f"  >> cleaning step is       {clean_cost / tk_11 * 100:.2f}% of all tokens")
    print(f"  >> total 1to1 overhead    {(tk_11 - tk_raw) / tk_11 * 100:.2f}% of all tokens "
          f"({tk_11 - tk_raw:,} tokens)")
    if totals["replaced_suffixed"]:
        print(f"  >> {num_cost / totals['replaced_suffixed']:.3f} extra tokens per suffixed replacement")

    out = {
        "lang": args.lang, "tokenizer": CFG["tokenizer"], "window": args.window, **dict(totals),
        "numbering_cost_tokens": num_cost, "cleaning_cost_tokens": clean_cost,
        "numbering_pct_of_1to1_tokens": num_cost / tk_11 * 100,
        "cleaning_pct_of_1to1_tokens": clean_cost / tk_11 * 100,
        "total_overhead_pct_of_1to1_tokens": (tk_11 - tk_raw) / tk_11 * 100,
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"{args.lang}_1to1_token_cost_{args.window}.json")
    json.dump(out, open(path, "w"), indent=2, ensure_ascii=False)
    print(f"\nwrote {path}")
    return out


# ---------------------------------------------------------------- part C

def index_worker(job):
    name, limit = job
    st = Counter()
    for text in unit_texts(name, limit):
        st["docs"] += 1
        for w in WORD_PATTERN.findall(text):
            lw = w if w in INDEX_OF else w.lower()
            i = INDEX_OF.get(lw)
            if i is None:
                st["not_in_dict"] += 1
                continue
            if i == 0:
                st["idx_0"] += 1
            elif i < 10:
                st["idx_1-9"] += 1
            elif i < 100:
                st["idx_10-99"] += 1
            elif i < 1000:
                st["idx_100-999"] += 1
            else:
                st["idx_1000+"] += 1
            st["max_idx"] = max(st["max_idx"], i)
    return st


def part_c(args):
    global INDEX_OF
    print("\nre-deriving index assignment ...", flush=True)
    raw = orjson.loads(open(CFG["src_dict"], "rb").read())
    _, _, INDEX_OF = derive(raw)
    del raw
    gc.collect()
    gc.freeze()

    jobs = plan_jobs(args)
    print(f"=== Part C [{args.lang}]: appended index distribution in real text "
          f"({args.docs:,} docs, window={args.window}) ===", flush=True)
    totals = Counter()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for st in ex.map(index_worker, jobs, chunksize=1):
            mx = st.pop("max_idx", 0)
            totals.update(st)
            totals["max_idx"] = max(totals["max_idx"], mx)

    replaced = sum(v for k, v in totals.items() if k.startswith("idx_"))
    print(f"  word occurrences replaced  {replaced:,}")
    for k in ["idx_0", "idx_1-9", "idx_10-99", "idx_100-999", "idx_1000+"]:
        lbl = "bare (no index)" if k == "idx_0" else k[4:]
        print(f"    {lbl:>15}: {totals[k]:>14,}  ({totals[k] / replaced * 100:7.4f}% of replacements)")
    print(f"  highest index seen in text: {totals['max_idx']:,}")

    out = {"lang": args.lang, "window": args.window, **dict(totals)}
    path = os.path.join(OUT_DIR, f"{args.lang}_1to1_index_in_text_{args.window}.json")
    json.dump(out, open(path, "w"), indent=2, ensure_ascii=False)
    print(f"wrote {path}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="ar", choices=sorted(LANGS))
    ap.add_argument("--part", default="ab", choices=["a", "b", "c", "ab", "bc", "abc"])
    ap.add_argument("--docs", type=int, default=200_000)
    ap.add_argument("--docs-per-shard", type=int, default=5_000)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--window", default="head", choices=["head", "tail"])
    a = ap.parse_args()
    configure(a.lang)
    if "a" in a.part:
        part_a(a)
    if "b" in a.part:
        part_b(a)
    if "c" in a.part:
        part_c(a)


if __name__ == "__main__":
    main()
