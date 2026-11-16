#!/usr/bin/env python3
"""How much of the Arabic word stream does a code-switching dictionary actually reach?

Segments documents into words exactly the way WordwiseUnigramCodeSwitching does
(torchtitan/hf_datasets/augmentations.py) and reports, per window of the fineweb-edu-ar
`ar` stream, the fraction of Arabic word occurrences whose lookup hits the dictionary.
That fraction is the ceiling on the augmentation: at prob=1.0 it is exactly the share of
Arabic words that get replaced.

The HF split is 189,405,457 documents over 1813 zipped jsonl shards concatenated in
lexicographic filename order (which is why chunk_9_9.zip is last, not chunk_181_9.zip) --
same convention as prep_tail_sample.py. Head and tail are read through the same shard
reader so the two numbers are directly comparable.

Usage:
  .venv/bin/python scripts/measure_dict_coverage_ar.py                     # head 10M + tail 10M
  .venv/bin/python scripts/measure_dict_coverage_ar.py --shards 2          # smoke run
  .venv/bin/python scripts/measure_dict_coverage_ar.py --self-test         # parity checks only
"""
import argparse
import gc
import io
import json
import os
import re
import sys
import time
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import orjson

os.environ.setdefault("HF_HOME", "/home/adamga/leshemg/adamga/hf_home")

SNAPSHOT = (
    "/home/adamga/leshemg/adamga/hf_home/hub/datasets--kaust-generative-ai--fineweb-edu-ar"
    "/snapshots/06b5be6e316d43b7ab3a61c08c16d38b47970190/ar/train"
)
LOCAL_HEAD = "/home/adamga/leshemg/adamga/data/fineweb_translated/original"
DICT_PATH = "/home/adamga/leshemg/adamga/data/translations/top_arabic_translated_fineweb_newregex_1to1.json"
OUT_DIR = "/home/adamga/torchtitan/outputs/dict_coverage"
AUGMENTATIONS_PY = "/home/adamga/torchtitan/torchtitan/hf_datasets/augmentations.py"

# Verbatim copy of WordwiseUnigramCodeSwitching.ar_pattern (augmentations.py:216), kept
# character-for-character identical -- raw string, \uXXXX escapes -- so assert_regex_parity()
# can compare the two as literal text. Copied rather than imported: importing that module
# drags in torch + code_switching_tools.
AR_PATTERN_SRC = r'([\u0620-\u065F\u0670-\u06EF\u06FA-\u06FF\uFB50-\uFDFF\uFE70-\uFEFF\u200C\u200D]+)'
AR_PATTERN = re.compile(AR_PATTERN_SRC)

# high_freq_dict_ar.py strips these before counting, so no dict key contains them --
# but the augmentation looks up the raw match. This measures the resulting gap.
FORMATTING_CHARS = ("\u0640", "\u200C", "\u200D")  # tatweel, ZWNJ, ZWJ
PURE_DIACRITIC = re.compile(r'^[\u064B-\u065F]+$')

KEYS: set[str] = set()  # populated in the parent, inherited by fork


# ---------------------------------------------------------------- shard reading

def shard_names() -> list[str]:
    return sorted(os.listdir(SNAPSHOT))


def shard_lines(path):
    """Yield raw jsonl lines of a shard in stream order."""
    with zipfile.ZipFile(path) as z:
        for member in sorted(n for n in z.namelist() if not n.endswith("/")):
            with z.open(member) as fh:
                for line in io.TextIOWrapper(fh, encoding="utf-8"):
                    if line.strip():
                        yield line


def count_docs(name: str) -> tuple[str, int]:
    """Doc count for one shard, decompressing without parsing json."""
    n = 0
    with zipfile.ZipFile(os.path.join(SNAPSHOT, name)) as z:
        for member in sorted(m for m in z.namelist() if not m.endswith("/")):
            with z.open(member) as fh:
                while chunk := fh.read(1 << 22):
                    n += chunk.count(b"\n")
    return name, n


# ---------------------------------------------------------------- the measurement

def measure_texts(texts):
    """Coverage counters over an iterable of document strings. Mirrors the augmentation."""
    st = {
        "n_docs": 0, "n_docs_with_arabic": 0, "n_words": 0,
        "n_covered": 0, "n_covered_after_clean": 0, "n_pure_diacritic": 0,
    }
    hit_keys = set()
    keys = KEYS
    findall = AR_PATTERN.findall

    for text in texts:
        st["n_docs"] += 1
        words = findall(text)
        if not words:
            continue
        st["n_docs_with_arabic"] += 1
        st["n_words"] += len(words)
        for word in words:
            # WordwiseUnigramCodeSwitching: `word if word in D else word.lower()`
            lookup = word if word in keys else word.lower()
            if lookup in keys:
                st["n_covered"] += 1
                hit_keys.add(lookup)
                continue
            # miss: how much of it is the build-vs-use formatting mismatch?
            cleaned = word
            for ch in FORMATTING_CHARS:
                cleaned = cleaned.replace(ch, "")
            if cleaned and cleaned in keys:
                st["n_covered_after_clean"] += 1
            elif PURE_DIACRITIC.fullmatch(word):
                st["n_pure_diacritic"] += 1
    return st, hit_keys


def worker(job):
    """job = (shard_name, skip, limit) -> (stats, hit_keys)"""
    name, skip, limit = job
    path = os.path.join(SNAPSHOT, name)

    def texts():
        for i, line in enumerate(shard_lines(path)):
            if i < skip:
                continue
            if limit is not None and i >= skip + limit:
                break
            yield orjson.loads(line)["text"]

    return measure_texts(texts())


def local_worker(job):
    """Cross-check reader: the same head documents straight from fineweb_translated/original.

    Different container, different decoder, no zip -- if this agrees with the shard-based head
    number, the shard reader and window planning are not quietly distorting anything.
    """
    name, skip, limit = job
    path = os.path.join(LOCAL_HEAD, name)

    def texts():
        with open(path, "rb") as f:
            for i, line in enumerate(f):
                if i < skip:
                    continue
                if limit is not None and i >= skip + limit:
                    break
                if line.strip():
                    yield orjson.loads(line)["text"]

    return measure_texts(texts())


def sample_types(job):
    """Distinct-type counts for one shard (memory-heavy, used only on the subsample)."""
    name, skip, limit = job
    path = os.path.join(SNAPSHOT, name)
    c = Counter()
    for i, line in enumerate(shard_lines(path)):
        if i < skip:
            continue
        if limit is not None and i >= skip + limit:
            break
        c.update(AR_PATTERN.findall(orjson.loads(line)["text"]))
    return c


# ---------------------------------------------------------------- window planning

def plan_head(names, n_docs, counts):
    """Whole shards from the front, truncating the boundary shard."""
    jobs, total = [], 0
    for name in names:
        n = counts[name]
        take = min(n, n_docs - total)
        jobs.append((name, 0, take if take < n else None))
        total += take
        if total >= n_docs:
            break
    return jobs, total


def plan_tail(names, n_docs, counts):
    """Whole shards from the back, skipping into the boundary shard."""
    jobs, total = [], 0
    for name in reversed(names):
        n = counts[name]
        if total + n <= n_docs:
            jobs.append((name, 0, None))
            total += n
        else:
            need = n_docs - total
            jobs.append((name, n - need, None))
            total += need
        if total >= n_docs:
            break
    return list(reversed(jobs)), total


def resolve_counts(names, cache_path, workers):
    """Doc count per shard, cached across runs."""
    cache = {}
    if os.path.exists(cache_path):
        cache = json.load(open(cache_path))
    missing = [n for n in names if n not in cache]
    if missing:
        print(f"counting docs in {len(missing)} shards ...", flush=True)
        t = time.time()
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for name, n in ex.map(count_docs, missing, chunksize=1):
                cache[name] = n
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        json.dump(cache, open(cache_path, "w"), indent=0)
        print(f"  done in {time.time() - t:.0f}s", flush=True)
    return cache


# ---------------------------------------------------------------- verification

def assert_regex_parity():
    """The pattern here must be the same one the augmentation uses."""
    src = open(AUGMENTATIONS_PY, encoding="utf-8").read()
    # Scope to WordwiseUnigramCodeSwitching: the older WordwiseCodeSwitching class defines its
    # own, coarser self.ar_pattern, and the class we care about has a commented-out one too.
    cls = src.index("class WordwiseUnigramCodeSwitching")
    m = re.search(r"^\s*self\.ar_pattern = re\.compile\(r'(.+?)'\)", src[cls:], re.M)
    assert m, "could not locate ar_pattern in WordwiseUnigramCodeSwitching"
    live = m.group(1)
    assert re.compile(live).pattern == AR_PATTERN.pattern, (
        f"regex drift!\n  augmentations.py: {re.compile(live).pattern!r}\n  this script:      {AR_PATTERN.pattern!r}"
    )
    print("[ok] regex parity with augmentations.py:216")


def assert_segmentation_parity(texts):
    """findall over the whole doc == findall over each whitespace-split token."""
    for text in texts:
        whole = AR_PATTERN.findall(text)
        piecewise = []
        for tok in re.split(r"(\s+)", text):
            if tok.strip():
                piecewise.extend(AR_PATTERN.findall(tok))
        assert whole == piecewise, "whole-text findall differs from the augmentation's per-token sub"
    print(f"[ok] segmentation parity on {len(texts)} docs")


def assert_augmentation_parity(texts):
    """Run the real augmentation at prob=1.0; its replacements must equal our n_covered."""
    sys.path.insert(0, "/home/adamga/torchtitan")
    from torchtitan.hf_datasets.augmentations import WordwiseUnigramCodeSwitching

    aug = WordwiseUnigramCodeSwitching({
        "prob": 1.0, "pattern": "ar",
        "dict_paths": {"fineweb-edu-ar-ar": DICT_PATH},
    })
    d = aug.dictionaries["fineweb-edu-ar-ar"]
    global KEYS
    KEYS = set(d.keys())  # measure_texts reads the module-level key set

    replaced = 0
    for text in texts:
        for word in AR_PATTERN.findall(text):
            lookup = word if word in d else word.lower()
            if lookup in d:
                replaced += 1
        aug({"text": text}, "fineweb-edu-ar-ar")  # exercise the real path end to end

    ours = measure_texts(texts)[0]["n_covered"]
    assert replaced == ours, f"augmentation would replace {replaced}, we counted {ours}"
    print(f"[ok] augmentation parity on {len(texts)} docs ({ours:,} replacements)")


def probe_texts(n=200):
    out = []
    for line in shard_lines(os.path.join(SNAPSHOT, shard_names()[0])):
        out.append(orjson.loads(line)["text"])
        if len(out) >= n:
            break
    return out


def assert_boundaries(head_jobs, tail_jobs, counts):
    names = shard_names()
    assert head_jobs[0][0] == names[0] and head_jobs[0][1] == 0, "head does not start at the stream start"
    assert tail_jobs[-1][0] == names[-1] == "chunk_9_9.zip", "tail does not end at the stream end"
    assert tail_jobs[-1][2] is None, "last tail shard should run to its end"

    first = next(iter(shard_lines(os.path.join(SNAPSHOT, names[0]))))
    with open(os.path.join(LOCAL_HEAD, "chunk_0001.jsonl"), "rb") as f:
        local = orjson.loads(f.readline())["text"]
    assert orjson.loads(first)["text"][:400] == local[:400], "head window does not align with local corpus"
    print("[ok] window boundaries (head starts at stream doc 0, tail ends at chunk_9_9.zip)")


# ---------------------------------------------------------------- driver

def run_window(label, jobs, workers, type_sample_shards, fn=None):
    print(f"\n=== {label}: {len(jobs)} shards, {workers} workers ===", flush=True)
    t = time.time()
    totals = Counter()
    hits: set[str] = set()
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for st, hk in ex.map(fn or worker, jobs, chunksize=1):
            totals.update(st)
            hits |= hk
            done += 1
            if done % 10 == 0 or done == len(jobs):
                el = time.time() - t
                print(f"  {done}/{len(jobs)} shards  {totals['n_words']:,} words  {el:.0f}s", flush=True)

    res = dict(totals)
    res["dict_keys_hit"] = len(hits)
    res["shards"] = len(jobs)
    res["seconds"] = round(time.time() - t, 1)
    res["coverage"] = res["n_covered"] / res["n_words"] if res["n_words"] else 0.0
    res["coverage_with_clean"] = (
        (res["n_covered"] + res["n_covered_after_clean"]) / res["n_words"] if res["n_words"] else 0.0
    )
    del hits

    if type_sample_shards:
        step = max(1, len(jobs) // type_sample_shards)
        sample = jobs[::step][:type_sample_shards]
        print(f"  type sample: {len(sample)} shards", flush=True)
        c = Counter()
        with ProcessPoolExecutor(max_workers=min(workers, len(sample))) as ex:
            for part in ex.map(sample_types, sample, chunksize=1):
                c.update(part)
        covered = sum(1 for w in c if w in KEYS or w.lower() in KEYS)
        res["type_sample"] = {
            "shards": len(sample),
            "distinct_types": len(c),
            "covered_types": covered,
            "type_coverage": covered / len(c) if c else 0.0,
            "occurrence_coverage": (
                sum(n for w, n in c.items() if w in KEYS or w.lower() in KEYS) / sum(c.values())
            ) if c else 0.0,
        }
        del c
    return res


def fmt(label, r):
    cov, covc = r["coverage"], r["coverage_with_clean"]
    return (f"{label:<9} {r['n_docs']:>12,} {r['n_words']:>17,} "
            f"{cov * 100:>9.2f}% {covc * 100:>14.2f}% {r['dict_keys_hit']:>13,}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=10_000_000, help="documents per window")
    ap.add_argument("--shards", type=int, default=0, help="smoke run: cap shards per window")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--type-sample-shards", type=int, default=5, help="0 disables type sampling")
    ap.add_argument("--windows", default="head,tail")
    ap.add_argument("--self-test", action="store_true", help="run parity checks and exit")
    ap.add_argument("--local-head-crosscheck", action="store_true",
                    help="re-measure the head window from fineweb_translated/original instead of the shards")
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "ar_coverage_head10M_tail10M.json"))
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
    gc.freeze()  # keep the key set out of the GC's way so fork stays copy-on-write

    if a.local_head_crosscheck:
        # 25,000 docs per local chunk, written in stream order by data_download/
        # fineweb-edu-ar_ar&en_download.py, so the first a.docs docs are the first N chunks.
        per = 25_000
        chunks = sorted(f for f in os.listdir(LOCAL_HEAD) if f.endswith(".jsonl"))[:a.docs // per]
        jobs = [(c, 0, None) for c in chunks]
        r = run_window(f"head{a.docs // 1_000_000}M-local", jobs, a.workers, 0, fn=local_worker)
        print(f"\nlocal head: {r['n_docs']:,} docs  {r['n_words']:,} words  "
              f"coverage {r['coverage'] * 100:.4f}%  dict keys hit {r['dict_keys_hit']:,}")
        return

    names = shard_names()
    print(f"{len(names)} shards in {SNAPSHOT}")
    cache_path = os.path.join(OUT_DIR, "ar_shard_counts.json")

    wanted = [w.strip() for w in a.windows.split(",") if w.strip()]
    plans = {}
    if a.shards:  # smoke run: fixed shards, no counting pass
        counts = resolve_counts(
            (names[:a.shards] if "head" in wanted else []) + (names[-a.shards:] if "tail" in wanted else []),
            cache_path, a.workers)
        if "head" in wanted:
            plans["head"] = ([(n, 0, None) for n in names[:a.shards]], sum(counts[n] for n in names[:a.shards]))
        if "tail" in wanted:
            plans["tail"] = ([(n, 0, None) for n in names[-a.shards:]], sum(counts[n] for n in names[-a.shards:]))
    else:
        # ~108k docs/shard, so 10M needs ~93; count a generous margin from each end.
        margin = int(a.docs / 90_000) + 5
        counts = resolve_counts(names[:margin] + names[-margin:], cache_path, a.workers)
        if "head" in wanted:
            plans["head"] = plan_head(names, a.docs, counts)
        if "tail" in wanted:
            plans["tail"] = plan_tail(names, a.docs, counts)
        if len(plans) == 2:
            assert_boundaries(plans["head"][0], plans["tail"][0], counts)

    results = {}
    for w in wanted:
        jobs, planned = plans[w]
        if not a.shards:
            assert planned == a.docs, f"{w} window planned {planned} docs, wanted {a.docs}"
        label = f"{w}{a.docs // 1_000_000}M" if not a.shards else f"{w}({a.shards} shards)"
        results[label] = run_window(label, jobs, a.workers, a.type_sample_shards)
        results[label]["window"] = w
        results[label]["shard_range"] = [jobs[0][0], jobs[-1][0]]
        if not a.shards:
            assert results[label]["n_docs"] == a.docs, \
                f"{w}: read {results[label]['n_docs']} docs, expected {a.docs}"

    os.makedirs(OUT_DIR, exist_ok=True)
    payload = {
        "dict": DICT_PATH, "dict_entries": len(KEYS), "dataset": "kaust-generative-ai/fineweb-edu-ar[ar]",
        "regex": AR_PATTERN.pattern, "docs_per_window": a.docs, "results": results,
    }
    with open(a.out, "w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"\n{'window':<9} {'docs':>12} {'ar_words':>17} {'covered':>10} {'covered+clean':>15} {'dict keys hit':>13}")
    for label, r in results.items():
        print(fmt(label, r))
    for label, r in results.items():
        if "type_sample" in r:
            ts = r["type_sample"]
            print(f"\n{label} type sample ({ts['shards']} shards): "
                  f"{ts['covered_types']:,}/{ts['distinct_types']:,} distinct types "
                  f"= {ts['type_coverage'] * 100:.2f}%  "
                  f"(occurrence coverage in sample {ts['occurrence_coverage'] * 100:.2f}%)")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
