#!/usr/bin/env python3
"""Token counts on a random sample: original text vs raw-dict vs 1to1-dict code-switching.

Reports exactly three numbers per language -- tokens in the original text, tokens after wordwise
code-switching with the many-to-one dictionary, and tokens after code-switching with the injective
1to1 dictionary. Everything else (cleaning-step decomposition, conflict stats) lives in
scripts/analyze_1to1_mapping_cost.py.

Sampling differs by language because the storage does:

  ar  the window (last N docs of fineweb-edu-ar[ar]) is local zipped jsonl, so every document is
      read cheaply and a SIMPLE RANDOM SAMPLE of exactly --n-docs is drawn: each shard gets an
      exact quota by largest-remainder allocation, then a seeded random subset of its rows.

  ru  the window is remote parquet on the hub; reading it all would pull hundreds of GB. Instead a
      uniform random sample of ROW GROUPS is drawn from the window (a cluster sample -- rows inside
      a group are stream-adjacent) and only those groups are fetched. Nothing is written to disk.

Usage:
  .venv/bin/python scripts/sample_token_cost.py --lang ar --n-docs 1000000
  .venv/bin/python scripts/sample_token_cost.py --lang ru --n-docs 1000000 --ru-window-docs 2000000
"""
import argparse
import gc
import io
import json
import os
import random
import re
import time
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import orjson

os.environ.setdefault("HF_HOME", "/home/adamga/leshemg/adamga/hf_home")

OUT_DIR = "/home/adamga/torchtitan/outputs/dict_coverage"
AUGMENTATIONS_PY = "/home/adamga/torchtitan/torchtitan/hf_datasets/augmentations.py"
TRANS = "/home/adamga/leshemg/adamga/data/translations"

AR_SNAPSHOT = ("/home/adamga/leshemg/adamga/hf_home/hub/datasets--kaust-generative-ai--fineweb-edu-ar"
               "/snapshots/06b5be6e316d43b7ab3a61c08c16d38b47970190/ar/train")
AR_COUNTS = os.path.join(OUT_DIR, "ar_shard_counts.json")
RU_REPO = "epfml/FineWeb2-HQ"
RU_ROWS = os.path.join(OUT_DIR, "ru_shard_rows.json")
RU_N_SHARDS = 1205

LANGS = {
    "ar": {
        "src_dict": f"{TRANS}/top_arabic_translated_fineweb_newregex.json",
        "one2one": f"{TRANS}/top_arabic_translated_fineweb_newregex_1to1.json",
        "tokenizer": "/home/adamga/torchtitan/tests/assets/65k_paired/tokenizer.json",
        "pattern": r'([\u0620-\u065F\u0670-\u06EF\u06FA-\u06FF\uFB50-\uFDFF\uFE70-\uFEFF\u200C\u200D]+)',
    },
    "ru": {
        "src_dict": f"{TRANS}/top_russian_translated_fineweb_regex.json",
        "one2one": f"{TRANS}/top_russian_translated_fineweb_regex_1to1.json",
        "tokenizer": "/home/adamga/torchtitan/tests/assets/65k_en1.0_ru1.0/tokenizer.json",
        "pattern": r'([\u0400-\u04FF\u0500-\u052F\u2DE0-\u2DFF\uA640-\uA69F\u1C80-\u1C8F\u0300-\u036F\u200C\u200D\u00AD]+)',
    },
}

CFG = {}
WORD_PATTERN = None
RAW: dict[str, str] = {}
ONE2ONE: dict[str, str] = {}
TOK = None


def assert_regex_parity(lang):
    src = open(AUGMENTATIONS_PY, encoding="utf-8").read()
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


# ---------------------------------------------------------------- allocation

def allocate(units, total_rows, n_docs):
    """Largest-remainder allocation of n_docs across units [(name, rows), ...]."""
    exact = {n: r * n_docs / total_rows for n, r in units}
    base = {n: int(v) for n, v in exact.items()}
    short = n_docs - sum(base.values())
    for n, _ in sorted(units, key=lambda u: -(exact[u[0]] - base[u[0]]))[:short]:
        base[n] += 1
    for n, r in units:                      # never ask a unit for more rows than it has
        base[n] = min(base[n], r)
    return base


# ---------------------------------------------------------------- ar sampling

def ar_window(n_window):
    """The last n_window docs, as [(shard, skip, rows_available)] in stream order."""
    counts = json.load(open(AR_COUNTS))
    names = sorted(os.listdir(AR_SNAPSHOT))
    jobs, total = [], 0
    for name in reversed(names):
        n = counts[name]
        if total + n <= n_window:
            jobs.append((name, 0, n))
            total += n
        else:
            need = n_window - total
            jobs.append((name, n - need, need))
            total = n_window
        if total >= n_window:
            break
    return list(reversed(jobs))


def ar_shard_lines(shard):
    """Non-blank jsonl lines of a shard in stream order -- same convention as
    measure_dict_coverage_ar.shard_lines, so `skip` means the same thing in both."""
    with zipfile.ZipFile(os.path.join(AR_SNAPSHOT, shard)) as z:
        for member in sorted(m for m in z.namelist() if not m.endswith("/")):
            with z.open(member) as fh:
                for line in io.TextIOWrapper(fh, encoding="utf-8"):
                    if line.strip():
                        yield line


def ar_worker(job):
    shard, skip, avail, take, seed = job
    keep = set(random.Random(seed).sample(range(avail), take)) if take < avail else None
    texts = []
    for i, line in enumerate(ar_shard_lines(shard)):
        if i < skip:
            continue
        idx = i - skip
        if idx >= avail:
            break
        if keep is None or idx in keep:
            texts.append(orjson.loads(line)["text"])
    return count_tokens(texts)


# ---------------------------------------------------------------- ru sampling

def ru_row_groups(shards, seed, boundary_shard=None, boundary_skip=0):
    """Footer-only scan of the window -> [(shard, row_group, rows)], shuffled.

    Row groups of `boundary_shard` that fall entirely before `boundary_skip` are outside the
    window and dropped, so the sample is drawn from exactly the intended document range.
    """
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    from concurrent.futures import ThreadPoolExecutor

    fs = HfFileSystem()

    def groups(shard):
        for attempt in range(4):
            try:
                with fs.open(f"datasets/{RU_REPO}/{shard}", "rb") as fh:
                    md = pq.ParquetFile(fh).metadata
                out, off = [], 0
                for i in range(md.num_row_groups):
                    n = md.row_group(i).num_rows
                    # keep only groups that end after the window's start cut
                    if not (shard == boundary_shard and off + n <= boundary_skip):
                        out.append((shard, i, n))
                    off += n
                return out
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2 * (attempt + 1))

    out = []
    with ThreadPoolExecutor(max_workers=32) as ex:
        for res in ex.map(groups, shards):
            out.extend(res)
    random.Random(seed).shuffle(out)
    return out


def ru_worker(job):
    """job = (shard, [(row_group, take_or_None), ...])"""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    shard, groups = job
    for attempt in range(4):
        try:
            texts = []
            with HfFileSystem().open(f"datasets/{RU_REPO}/{shard}", "rb") as fh:
                pf = pq.ParquetFile(fh)
                for rg, take in groups:
                    col = pf.read_row_group(rg, columns=["text"]).column("text")
                    vals = [v.as_py() for v in col]
                    if take is not None:
                        vals = vals[:take]
                    texts.extend(t for t in vals if t)
            return count_tokens(texts)
        except Exception as e:
            if attempt == 3:
                raise RuntimeError(f"{shard}: {e}") from e
            time.sleep(3 * (attempt + 1))


# ---------------------------------------------------------------- counting

def switch(text, d):
    def f(m):
        w = m.group(1)
        lw = w if w in d else w.lower()
        return d.get(lw, w)
    return WORD_PATTERN.sub(f, text)


def count_tokens(texts):
    st = Counter()
    st["docs"] = len(texts)
    for i in range(0, len(texts), 500):
        batch = texts[i:i + 500]
        st["words"] += sum(len(WORD_PATTERN.findall(t)) for t in batch)
        for key, variant in (("original", batch),
                             ("raw", [switch(t, RAW) for t in batch]),
                             ("one2one", [switch(t, ONE2ONE) for t in batch])):
            for enc in TOK.encode_batch(variant, add_special_tokens=False):
                st[f"tok_{key}"] += len(enc.ids)
    return st


def load_state():
    global RAW, ONE2ONE, TOK
    print("loading dictionaries + tokenizer ...", flush=True)
    t = time.time()
    RAW = orjson.loads(open(CFG["src_dict"], "rb").read())
    ONE2ONE = orjson.loads(open(CFG["one2one"], "rb").read())
    from tokenizers import Tokenizer
    TOK = Tokenizer.from_file(CFG["tokenizer"])
    print(f"  {len(RAW):,} entries in {time.time() - t:.0f}s", flush=True)
    gc.collect()
    gc.freeze()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True, choices=sorted(LANGS))
    ap.add_argument("--n-docs", type=int, required=True)
    ap.add_argument("--ar-window", type=int, default=10_000_000, help="sample from the last N ar docs")
    ap.add_argument("--ru-window", default="tail", choices=["tail", "nonhead"],
                    help="tail = the last --ru-window-docs docs; nonhead = everything after the local head")
    ap.add_argument("--ru-window-docs", type=int, default=2_000_000,
                    help="size of the ru tail window to sample from")
    ap.add_argument("--ru-head-docs", type=int, default=7_000_000)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--seed", type=int, default=20260825)
    a = ap.parse_args()

    configure(a.lang)
    load_state()
    t0 = time.time()

    if a.lang == "ar":
        window = ar_window(a.ar_window)
        units = [(f"{s}|{skip}", avail) for s, skip, avail in window]
        quota = allocate(units, sum(u[1] for u in units), a.n_docs)
        jobs = [(s, skip, avail, quota[f"{s}|{skip}"], a.seed + i)
                for i, (s, skip, avail) in enumerate(window)]
        jobs = [j for j in jobs if j[3] > 0]
        print(f"\n=== ar: simple random sample of {a.n_docs:,} from the last {a.ar_window:,} docs "
              f"({len(jobs)} shards, {window[0][0]} .. {window[-1][0]}) ===", flush=True)
        fn = ar_worker
    else:
        rows = json.load(open(RU_ROWS))
        names = [f"rus_Cyrl/000_{i:05d}.parquet" for i in range(RU_N_SHARDS)]
        if a.ru_window == "tail":
            shards, tot = [], 0
            for n in reversed(names):
                shards.append(n)
                tot += rows[n]
                if tot >= a.ru_window_docs:
                    break
            shards = list(reversed(shards))
            # The oldest shard in the window overshoots; drop its rows that fall before the cut.
            boundary_skip = tot - a.ru_window_docs
            desc = (f"last {a.ru_window_docs:,} docs ({len(shards)} shards, "
                    f"{shards[0]} skipping its first {boundary_skip:,} rows)")
        else:
            cum, shards = 0, []
            for n in names:
                cum += rows[n]
                if cum > a.ru_head_docs:
                    shards.append(n)
            boundary_skip = 0
            desc = f"everything after the head {a.ru_head_docs:,} ({len(shards)} shards)"
        print(f"\n=== ru: random row-group sample of {a.n_docs:,} from {desc} ===", flush=True)
        print("  scanning parquet footers ...", flush=True)
        groups = ru_row_groups(shards, a.seed, shards[0], boundary_skip)
        picked, tot = [], 0
        for shard, rg, n in groups:
            if tot >= a.n_docs:
                break
            take = None if tot + n <= a.n_docs else a.n_docs - tot
            picked.append((shard, rg, take))
            tot += n if take is None else take
        by_shard = {}
        for shard, rg, take in picked:
            by_shard.setdefault(shard, []).append((rg, take))
        jobs = [(s, g) for s, g in by_shard.items()]
        print(f"  {len(picked):,} row groups across {len(jobs)} shards -> {tot:,} docs", flush=True)
        fn = ru_worker

    totals = Counter()
    done = 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for st in ex.map(fn, jobs, chunksize=1):
            totals.update(st)
            done += 1
            if done % 10 == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)}  {totals['docs']:,} docs  "
                      f"{time.time() - t0:.0f}s", flush=True)

    o, r, one = totals["tok_original"], totals["tok_raw"], totals["tok_one2one"]
    print(f"\n  documents sampled     {totals['docs']:,}")
    print(f"  source words          {totals['words']:,}")
    print(f"\n  original tokens       {o:,}")
    print(f"  raw dict tokens       {r:,}   ({(r / o - 1) * 100:+.2f}% vs original)")
    print(f"  1to1 tokens           {one:,}   ({(one / o - 1) * 100:+.2f}% vs original, "
          f"{(one / r - 1) * 100:+.2f}% vs raw dict)")
    print(f"\n  >> 1to1 numbering overhead vs raw dict: {one - r:,} tokens "
          f"= {(one - r) / one * 100:.2f}% of all 1to1 tokens")

    out = {"lang": a.lang, "tokenizer": CFG["tokenizer"], "seed": a.seed,
           "window": a.ar_window if a.lang == "ar" else f"{a.ru_window}:{a.ru_window_docs}", **dict(totals)}
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"{a.lang}_sample_token_cost.json")
    json.dump(out, open(path, "w"), indent=2, ensure_ascii=False)
    print(f"\nwrote {path}  ({time.time() - t0:.0f}s total)")


if __name__ == "__main__":
    main()
