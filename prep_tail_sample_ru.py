#!/usr/bin/env python3
"""Reservoir-sample N russian documents from the tail of the fineweb2-hq rus_Cyrl corpus.

The corpus is 280 chunks x 25,000 = 7,000,000 documents. exp318/exp319 train from document 0 and
consume roughly 1.8M documents (2300 steps x 768 x 2048 x 0.5 tokens), and the training-time
russian validator reads from document 6,000,000. Sampling the last 1,000,000 documents therefore
stays clear of everything the models were fitted on.

A reservoir sample spreads the draw over the whole tail region rather than taking one contiguous
block, so no single crawl segment or topic can dominate the estimate.

  .venv/bin/python prep_tail_sample_ru.py --n 20000
"""
import argparse
import json
import os
import random

CORPUS = "/home/adamga/leshemg/adamga/data/fineweb2_hq/rus_Cyrl/original"
DOCS_PER_CHUNK = 25_000
TOTAL_DOCS = 7_000_000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20_000, help="documents to sample")
    ap.add_argument("--from-doc", type=int, default=6_000_000,
                    help="start of the held-out tail region")
    ap.add_argument("--seed", type=int, default=43)
    ap.add_argument("--min-chars", type=int, default=1,
                    help="drop documents shorter than this")
    ap.add_argument("--out", default="/home/adamga/leshemg/adamga/data/eval_tail/tail20k_ru.jsonl")
    a = ap.parse_args()

    first_chunk = a.from_doc // DOCS_PER_CHUNK + 1     # files are 1-indexed
    last_chunk = TOTAL_DOCS // DOCS_PER_CHUNK
    chunks = [f"{CORPUS}/chunk_{c:04d}.jsonl" for c in range(first_chunk, last_chunk + 1)]
    chunks = [p for p in chunks if os.path.exists(p)]
    if not chunks:
        raise SystemExit(f"no chunks found in {CORPUS} from doc {a.from_doc:,}")
    print(f"tail region: doc {a.from_doc:,} onward -> {len(chunks)} chunks "
          f"(chunk_{first_chunk:04d} .. {os.path.basename(chunks[-1])})")

    rng = random.Random(a.seed)
    reservoir, seen, skipped = [], 0, 0
    for ci, path in enumerate(chunks):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    text = json.loads(line)["text"]
                except (json.JSONDecodeError, KeyError):
                    skipped += 1
                    continue
                if len(text.strip()) < a.min_chars:
                    skipped += 1
                    continue
                seen += 1
                if len(reservoir) < a.n:
                    reservoir.append(text)
                else:
                    j = rng.randrange(seen)
                    if j < a.n:
                        reservoir[j] = text
        if (ci + 1) % 10 == 0:
            print(f"  {ci + 1}/{len(chunks)} chunks, {seen:,} docs seen", flush=True)

    if len(reservoir) < a.n:
        print(f"!! only {len(reservoir):,} documents available, wanted {a.n:,}")
    rng.shuffle(reservoir)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for t in reservoir:
            f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")

    chars = sum(len(t) for t in reservoir)
    cyr = sum(1 for t in reservoir[:2000] for ch in t[:400] if "Ѐ" <= ch <= "ӿ")
    tot = sum(len(t[:400]) for t in reservoir[:2000])
    print(f"\nsampled {len(reservoir):,} of {seen:,} tail documents  ({skipped:,} skipped)")
    print(f"mean {chars / len(reservoir):.0f} chars/doc")
    print(f"cyrillic share of sampled text: {100 * cyr / max(tot, 1):.1f} %  (sanity check)")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
