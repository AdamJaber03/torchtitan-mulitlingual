#!/usr/bin/env python3
"""Russian counterpart of scripts/measure_dict_coverage_ar.py.

How much of the Cyrillic word stream does top_russian_translated_fineweb_regex_1to1.json reach?
Words are segmented exactly the way WordwiseUnigramCodeSwitching does it
(torchtitan/hf_datasets/augmentations.py:217), so the reported fraction is the ceiling on the
augmentation: at prob=1.0 it is the share of Cyrillic words that get replaced.

Two windows of epfml/FineWeb2-HQ[rus_Cyrl] (55,220,956 docs over 1205 parquet shards):

  head 2M   the first 2,000,000 docs, read from the local corpus at
            fineweb2_hq/rus_Cyrl/original -- verified doc-for-doc to be the head of the same
            stream, so no download is needed.
  tail 2M   the last 2,000,000 docs. Not held locally (the local copy stops at 7M), so these
            shards are STREAMED: only the `text` column is pulled, via parquet range reads, and
            nothing is written to disk except per-shard results in the small cache below. Exactly
            the 136 shards covering the last 2M are touched and no more.

Unlike Arabic, Cyrillic is cased, so the augmentation's `word if word in D else word.lower()`
fallback actually fires; hits via that fallback are counted separately.

Usage:
  .venv/bin/python scripts/measure_dict_coverage_ru.py --self-test
  .venv/bin/python scripts/measure_dict_coverage_ru.py --windows head
  .venv/bin/python scripts/measure_dict_coverage_ru.py --windows tail
"""
import argparse
import gc
import json
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import orjson

os.environ.setdefault("HF_HOME", "/home/adamga/leshemg/adamga/hf_home")

REPO = "epfml/FineWeb2-HQ"
CONFIG = "rus_Cyrl"
LOCAL_HEAD = "/home/adamga/leshemg/adamga/data/fineweb2_hq/rus_Cyrl/original"
LOCAL_PER_CHUNK = 25_000
DICT_PATH = "/home/adamga/leshemg/adamga/data/translations/top_russian_translated_fineweb_regex_1to1.json"
OUT_DIR = "/home/adamga/torchtitan/outputs/dict_coverage"
ROWS_CACHE = os.path.join(OUT_DIR, "ru_shard_rows.json")
SHARD_RESULTS = os.path.join(OUT_DIR, "ru_tail_shard_results.json")
AUGMENTATIONS_PY = "/home/adamga/torchtitan/torchtitan/hf_datasets/augmentations.py"
N_SHARDS = 1205

# Verbatim from WordwiseUnigramCodeSwitching.ru_pattern (augmentations.py:217), kept
# character-for-character identical so assert_regex_parity() is a literal comparison.
RU_PATTERN_SRC = r'([\u0400-\u04FF\u0500-\u052F\u2DE0-\u2DFF\uA640-\uA69F\u1C80-\u1C8F\u0300-\u036F\u200C\u200D\u00AD]+)'
RU_PATTERN = re.compile(RU_PATTERN_SRC)

# high_freq_dict_ru.py strips these before counting, but the augmentation looks up the raw
# match. Note this is strictly more aggressive than the Arabic case: it also removes every
# combining diacritic, so any stress-marked word can never match.
FORMATTING_CHARS = ("\u200C", "\u200D", "\u00AD")  # ZWNJ, ZWJ, soft hyphen
COMBINING = re.compile(r'[\u0300-\u036F]')
PURE_DIACRITIC = re.compile(r'^[\u0300-\u036F]+$')

KEYS: set[str] = set()


def clean_word(w):
    """The normalization high_freq_dict_ru.py applies at dictionary-build time."""
    for ch in FORMATTING_CHARS:
        w = w.replace(ch, "")
    return COMBINING.sub("", w)


# ---------------------------------------------------------------- readers

def local_texts(chunk_name, skip, limit):
    path = os.path.join(LOCAL_HEAD, chunk_name)
    with open(path, "rb") as f:
        for i, line in enumerate(f):
            if i < skip:
                continue
            if limit is not None and i >= skip + limit:
                return
            if line.strip():
                yield orjson.loads(line)["text"]


def parquet_texts(shard, skip, limit):
    """Stream one shard's `text` column straight from the hub -- nothing hits the disk."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    path = f"datasets/{REPO}/{shard}"
    n = 0
    yielded = 0
    with fs.open(path, "rb") as fh:
        pf = pq.ParquetFile(fh)
        for rg in range(pf.metadata.num_row_groups):
            if limit is not None and yielded >= limit:
                return
            tbl = pf.read_row_group(rg, columns=["text"])
            col = tbl.column("text")
            for v in col:
                if n >= skip:
                    t = v.as_py()
                    if t:
                        yield t
                    yielded += 1
                    if limit is not None and yielded >= limit:
                        return
                n += 1


# ---------------------------------------------------------------- measurement

def measure_texts(texts):
    st = {
        "n_docs": 0, "n_docs_with_cyrillic": 0, "n_words": 0,
        "n_covered": 0, "n_covered_via_lower": 0,
        "n_covered_after_clean": 0, "n_pure_diacritic": 0,
    }
    hit_keys = set()
    keys = KEYS
    findall = RU_PATTERN.findall

    for text in texts:
        st["n_docs"] += 1
        words = findall(text)
        if not words:
            continue
        st["n_docs_with_cyrillic"] += 1
        st["n_words"] += len(words)
        for word in words:
            # WordwiseUnigramCodeSwitching: `word if word in D else word.lower()`
            if word in keys:
                st["n_covered"] += 1
                hit_keys.add(word)
                continue
            low = word.lower()
            if low in keys:
                st["n_covered"] += 1
                st["n_covered_via_lower"] += 1
                hit_keys.add(low)
                continue
            cleaned = clean_word(word)
            if cleaned and (cleaned in keys or cleaned.lower() in keys):
                st["n_covered_after_clean"] += 1
            elif PURE_DIACRITIC.fullmatch(word):
                st["n_pure_diacritic"] += 1
    return st, hit_keys


def head_worker(job):
    name, skip, limit = job
    return measure_texts(local_texts(name, skip, limit))


def tail_worker(job):
    shard, skip, limit = job
    for attempt in range(4):
        try:
            return measure_texts(parquet_texts(shard, skip, limit))
        except Exception as e:
            if attempt == 3:
                raise RuntimeError(f"{shard}: {e}") from e
            time.sleep(3 * (attempt + 1))


def sample_types_head(job):
    name, skip, limit = job
    c = Counter()
    for t in local_texts(name, skip, limit):
        c.update(RU_PATTERN.findall(t))
    return c


def sample_types_tail(job):
    shard, skip, limit = job
    c = Counter()
    for t in parquet_texts(shard, skip, limit):
        c.update(RU_PATTERN.findall(t))
    return c


# ---------------------------------------------------------------- verification

def assert_regex_parity():
    src = open(AUGMENTATIONS_PY, encoding="utf-8").read()
    cls = src.index("class WordwiseUnigramCodeSwitching")
    m = re.search(r"^\s*self\.ru_pattern = re\.compile\(r'(.+?)'\)", src[cls:], re.M)
    assert m, "could not locate ru_pattern in WordwiseUnigramCodeSwitching"
    assert re.compile(m.group(1)).pattern == RU_PATTERN.pattern, (
        f"regex drift!\n  augmentations.py: {re.compile(m.group(1)).pattern!r}\n"
        f"  this script:      {RU_PATTERN.pattern!r}")
    print("[ok] regex parity with augmentations.py:217")


def assert_segmentation_parity(texts):
    for text in texts:
        whole = RU_PATTERN.findall(text)
        piecewise = []
        for tok in re.split(r"(\s+)", text):
            if tok.strip():
                piecewise.extend(RU_PATTERN.findall(tok))
        assert whole == piecewise, "whole-text findall differs from the augmentation's per-token sub"
    print(f"[ok] segmentation parity on {len(texts)} docs")


def assert_augmentation_parity(texts):
    sys.path.insert(0, "/home/adamga/torchtitan")
    from torchtitan.hf_datasets.augmentations import WordwiseUnigramCodeSwitching

    aug = WordwiseUnigramCodeSwitching({
        "prob": 1.0, "pattern": "ru",
        "dict_paths": {"fineweb2-hq-ru": DICT_PATH},
    })
    d = aug.dictionaries["fineweb2-hq-ru"]
    global KEYS
    KEYS = set(d.keys())

    replaced = 0
    for text in texts:
        for word in RU_PATTERN.findall(text):
            lookup = word if word in d else word.lower()
            if lookup in d:
                replaced += 1
        aug({"text": text}, "fineweb2-hq-ru")

    ours = measure_texts(texts)[0]["n_covered"]
    assert replaced == ours, f"augmentation would replace {replaced}, we counted {ours}"
    print(f"[ok] augmentation parity on {len(texts)} docs ({ours:,} replacements)")


def probe_texts(n=200):
    return list(local_texts("chunk_0001.jsonl", 0, n))


# ---------------------------------------------------------------- planning

def shard_names():
    return [f"{CONFIG}/000_{i:05d}.parquet" for i in range(N_SHARDS)]


def plan_head(n_docs):
    """Local chunks, LOCAL_PER_CHUNK docs each, written in stream order by the download script."""
    chunks = sorted(f for f in os.listdir(LOCAL_HEAD) if f.endswith(".jsonl"))
    jobs, total = [], 0
    for c in chunks:
        take = min(LOCAL_PER_CHUNK, n_docs - total)
        jobs.append((c, 0, take))
        total += take
        if total >= n_docs:
            break
    return jobs, total


def plan_tail(n_docs, rows):
    names = shard_names()
    jobs, total = [], 0
    for name in reversed(names):
        n = rows[name]
        if total + n <= n_docs:
            jobs.append((name, 0, None))
            total += n
        else:
            jobs.append((name, n - (n_docs - total), None))
            total = n_docs
        if total >= n_docs:
            break
    return list(reversed(jobs)), total


# ---------------------------------------------------------------- driver

def run_window(label, jobs, workers, fn, type_fn, type_sample):
    print(f"\n=== {label}: {len(jobs)} shards, {workers} workers ===", flush=True)
    t = time.time()
    totals, hits, done = Counter(), set(), 0
    cache = {}
    if fn is tail_worker and os.path.exists(SHARD_RESULTS):
        cache = json.load(open(SHARD_RESULTS))

    pending = [j for j in jobs if f"{j[0]}|{j[1]}" not in cache]
    for j in jobs:
        k = f"{j[0]}|{j[1]}"
        if k in cache:
            totals.update(cache[k]["stats"])
    if len(pending) < len(jobs):
        print(f"  {len(jobs) - len(pending)} shards already done (cached), {len(pending)} to go", flush=True)

    with ProcessPoolExecutor(max_workers=workers) as ex:
        for job, (st, hk) in zip(pending, ex.map(fn, pending, chunksize=1)):
            totals.update(st)
            hits |= hk
            done += 1
            if fn is tail_worker:
                cache[f"{job[0]}|{job[1]}"] = {"stats": st}
                if done % 10 == 0:
                    json.dump(cache, open(SHARD_RESULTS, "w"))
            if done % 10 == 0 or done == len(pending):
                print(f"  {done}/{len(pending)} shards  {totals['n_words']:,} words  "
                      f"{time.time() - t:.0f}s", flush=True)
    if fn is tail_worker:
        json.dump(cache, open(SHARD_RESULTS, "w"))

    res = dict(totals)
    res["dict_keys_hit"] = len(hits)
    res["shards"] = len(jobs)
    res["seconds"] = round(time.time() - t, 1)
    res["coverage"] = res["n_covered"] / res["n_words"] if res["n_words"] else 0.0
    res["coverage_with_clean"] = (
        (res["n_covered"] + res["n_covered_after_clean"]) / res["n_words"] if res["n_words"] else 0.0)
    del hits

    if type_sample:
        step = max(1, len(jobs) // type_sample)
        sample = jobs[::step][:type_sample]
        print(f"  type sample: {len(sample)} shards", flush=True)
        c = Counter()
        with ProcessPoolExecutor(max_workers=min(workers, len(sample))) as ex:
            for part in ex.map(type_fn, sample, chunksize=1):
                c.update(part)
        cov = sum(1 for w in c if w in KEYS or w.lower() in KEYS)
        res["type_sample"] = {
            "shards": len(sample), "distinct_types": len(c), "covered_types": cov,
            "type_coverage": cov / len(c) if c else 0.0,
        }
        del c
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=2_000_000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--type-sample-shards", type=int, default=5)
    ap.add_argument("--windows", default="head,tail")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "ru_coverage_head2M_tail2M.json"))
    a = ap.parse_args()

    assert_regex_parity()
    probes = probe_texts(200)
    assert_segmentation_parity(probes)
    if a.self_test:
        assert_augmentation_parity(probes)
        return

    print(f"loading dictionary keys from {os.path.basename(DICT_PATH)} ...", flush=True)
    t = time.time()
    global KEYS
    with open(DICT_PATH, "rb") as f:
        KEYS = set(orjson.loads(f.read()).keys())
    print(f"  {len(KEYS):,} keys in {time.time() - t:.0f}s", flush=True)
    gc.collect()
    gc.freeze()

    rows = json.load(open(ROWS_CACHE))
    total_docs = sum(rows.values())
    print(f"{REPO}[{CONFIG}]: {total_docs:,} docs over {N_SHARDS} shards")

    wanted = [w.strip() for w in a.windows.split(",") if w.strip()]
    results = {}
    os.makedirs(OUT_DIR, exist_ok=True)
    if os.path.exists(a.out):
        results = json.load(open(a.out)).get("results", {})

    for w in wanted:
        if w == "head":
            jobs, planned = plan_head(a.docs)
            fn, tfn = head_worker, sample_types_head
        else:
            jobs, planned = plan_tail(a.docs, rows)
            fn, tfn = tail_worker, sample_types_tail
            print(f"  tail window = final {len(jobs)} shards, "
                  f"{jobs[0][0]} (skip {jobs[0][1]:,}) .. {jobs[-1][0]}")
        assert planned == a.docs, f"{w} planned {planned} docs, wanted {a.docs}"
        label = f"{w}{a.docs // 1_000_000}M"
        r = run_window(label, jobs, a.workers, fn, tfn, a.type_sample_shards)
        r["window"] = w
        r["shard_range"] = [jobs[0][0], jobs[-1][0]]
        results[label] = r
        json.dump({"dict": DICT_PATH, "dict_entries": len(KEYS),
                   "dataset": f"{REPO}[{CONFIG}]", "dataset_docs": total_docs,
                   "regex": RU_PATTERN.pattern, "docs_per_window": a.docs,
                   "results": results}, open(a.out, "w"), indent=2, ensure_ascii=False)

    print(f"\n{'window':<9} {'docs':>11} {'cyr_words':>16} {'covered':>10} {'covered+clean':>15} {'dict keys hit':>13}")
    for label, r in results.items():
        print(f"{label:<9} {r['n_docs']:>11,} {r['n_words']:>16,} "
              f"{r['coverage'] * 100:>9.2f}% {r['coverage_with_clean'] * 100:>14.2f}% {r['dict_keys_hit']:>13,}")
    for label, r in results.items():
        if "type_sample" in r:
            ts = r["type_sample"]
            print(f"\n{label} type sample ({ts['shards']} shards): "
                  f"{ts['covered_types']:,}/{ts['distinct_types']:,} distinct types "
                  f"= {ts['type_coverage'] * 100:.2f}%")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
