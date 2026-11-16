#!/usr/bin/env python3
"""Draw a fair sample of N documents from the LAST M documents of fineweb-edu-ar's en split.

The HF split is 189,405,457 documents spread over 1813 zipped jsonl shards, concatenated in
lexicographic filename order (which is why chunk_9_9.zip is last, not chunk_181_9.zip). The
local fineweb_translated/en-original corpus is the HEAD of that stream, not the tail, so the
tail has to come from the shards.

Sampling is stratified by shard with proportional allocation, which for equal-probability
strata is a simple random sample of the window:

  one pass per shard, in parallel -> (line count, reservoir of R raw lines + their indices)
  the reservoir is a uniform sample of its shard, so filtering it to an index range yields a
  uniform sample of that range -- which is what the boundary shard needs, since the window
  starts partway into it.

Raw lines are reservoired and only the selected ones are json-parsed, so the cost is
decompression rather than parsing.
"""
import argparse, io, json, os, random, sys, zipfile
from concurrent.futures import ProcessPoolExecutor

RESERVOIR = 2500


def scan(args):
    """-> (path, n_lines, [(global_idx_within_shard, raw_line), ...])"""
    path, seed = args
    rng = random.Random(seed)
    res, n = [], 0
    with zipfile.ZipFile(path) as z:
        for member in sorted(m for m in z.namelist() if not m.endswith("/")):
            with z.open(member) as fh:
                for line in io.TextIOWrapper(fh, encoding="utf-8"):
                    if not line.strip():
                        continue
                    if len(res) < RESERVOIR:
                        res.append((n, line))
                    else:                       # Algorithm R
                        j = rng.randint(0, n)
                        if j < RESERVOIR:
                            res[j] = (n, line)
                    n += 1
    return path, n, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards-file", required=True, help="one shard path per line, in stream order")
    ap.add_argument("--n-docs", type=int, default=100_000)
    ap.add_argument("--window", type=int, default=10_000_000, help="sample from the last M docs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20260812)
    a = ap.parse_args()

    shards = [l.strip() for l in open(a.shards_file) if l.strip()]
    print(f"{len(shards)} shards, scanning with {a.workers} workers ...", flush=True)

    results = {}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, (p, n, res) in enumerate(
                ex.map(scan, [(p, a.seed + k) for k, p in enumerate(shards)]), 1):
            results[p] = (n, res)
            if i % 12 == 0 or i == len(shards):
                print(f"  scanned {i}/{len(shards)}", flush=True)

    counts = [results[p][0] for p in shards]
    total = sum(counts)
    print(f"\ntotal documents in these shards: {total:,}")

    # Walk backwards to find where the last `window` documents begin.
    cum, start_shard, skip_in_first = 0, 0, 0
    for i in range(len(shards) - 1, -1, -1):
        if cum + counts[i] >= a.window:
            start_shard, skip_in_first = i, counts[i] - (a.window - cum)
            break
        cum += counts[i]
    in_window = [(p, (skip_in_first if k == start_shard else 0))
                 for k, p in enumerate(shards) if k >= start_shard]
    avail = {p: results[p][0] - lo for p, lo in in_window}
    win_total = sum(avail.values())
    print(f"window = last {win_total:,} docs, spanning {len(in_window)} shards "
          f"(first is {os.path.basename(in_window[0][0])}, skipping its first {skip_in_first:,})")

    # Proportional allocation across the window.
    rng = random.Random(a.seed)
    alloc, acc = {}, 0.0
    for p, _ in in_window:
        exact = a.n_docs * avail[p] / win_total
        acc += exact
        alloc[p] = int(round(acc)) - sum(alloc.values())

    out, short = [], 0
    for p, lo in in_window:
        pool = [ln for idx, ln in results[p][1] if idx >= lo]
        k = alloc[p]
        if k > len(pool):
            short += k - len(pool)
            k = len(pool)
        out += rng.sample(pool, k)
    rng.shuffle(out)
    if short:
        print(f"  WARNING: reservoir too small by {short} docs; raise RESERVOIR", flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    nch = 0
    with open(a.out, "w", encoding="utf-8") as f:
        for ln in out:
            t = json.loads(ln).get("text", "")
            nch += len(t)
            f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
    print(f"\nwrote {len(out):,} docs -> {a.out}  ({nch:,} chars, {nch/max(len(out),1):.0f} chars/doc)")


if __name__ == "__main__":
    main()
