"""Re-measure mean tokens-per-document for a new tokenizer.

config_registry.get_injection_probabilities() turns a target exposure count per entity
(the [0, 20, 100, 1000] grid) into a per-document sampling probability, and it does so via a
hardcoded `token_stats` table of mean document lengths -- explicitly "collected from an
analysis of the datasets with tokenizer 65k_paired". Those means are tokenizer-specific: under
Gemma, Arabic fragments into ~1.4x more tokens per word, so reusing the old numbers would make
the realized exposure counts drift away from the targets. Since exposure rate is the
independent variable of the whole knowledge-transfer experiment, that drift would corrupt the
result rather than just add noise.

Emits a token_stats fragment to paste into config_registry.py. Keys keep the trailing
`-en` / `-ar` suffix because get_injection_probabilities indexes P_READJUST_FACTOR with
`ds.split("-")[-1]`.

Usage:
  .venv/bin/python scripts/measure_token_stats.py \
      --tokenizer /path/to/gemma3_ar_en/tokenizer.json --prefix gemma --docs 20000
"""
import argparse
import json
import statistics
from pathlib import Path

from tokenizers import Tokenizer

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from anchor_coverage_stats import (  # noqa: E402
    AR_ORIGINAL,
    EN_ORIGINAL,
    iter_injection_docs,
    iter_jsonl_docs,
)


def mean_len(tok: Tokenizer, docs, limit: int) -> tuple[float, int, float]:
    lens = []
    batch = []
    for text in docs:
        batch.append(text)
        if len(batch) == 2000:
            lens += [len(e.ids) for e in tok.encode_batch(batch, add_special_tokens=False)]
            batch = []
        if len(lens) >= limit:
            break
    if batch:
        lens += [len(e.ids) for e in tok.encode_batch(batch, add_special_tokens=False)]
    if not lens:
        return 0.0, 0, 0.0
    return statistics.fmean(lens), len(lens), statistics.median(lens)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--prefix", default="gemma", help="prefix for the emitted token_stats keys")
    ap.add_argument("--docs", type=int, default=20000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    tok = Tokenizer.from_file(args.tokenizer)
    # The +1 mirrors encode_with_encoding(), which appends EOS to every document before the
    # dataloader packs it; the injection accounting counts that token too.
    eos_overhead = 1

    # Each injection family is measured on its OWN directory. They are not interchangeable:
    # under 65k_paired, from_domains_humans docs run ~30% longer than gemini_seeds ones
    # (26.1 vs 19.7 tokens), and get_injection_probabilities divides by these means, so
    # collapsing them would bias that family's realized exposure counts.
    sources = {
        "fineweb-edu-ar-en": lambda: iter_jsonl_docs(EN_ORIGINAL, args.docs),
        "fineweb-edu-ar-ar": lambda: iter_jsonl_docs(AR_ORIGINAL, args.docs),
        "gemini_seeds_en": lambda: iter_injection_docs("en", args.docs, ("gemini_seeds",)),
        "gemini_seeds_ar": lambda: iter_injection_docs("ar", args.docs, ("gemini_seeds",)),
        "from_domains_humans_en": lambda: iter_injection_docs("en", args.docs, ("from_domains_humans",)),
        "from_domains_humans_ar": lambda: iter_injection_docs("ar", args.docs, ("from_domains_humans",)),
    }

    results = {}
    print(f"{'source':<28} {'mean':>9} {'median':>8} {'n docs':>9}")
    print("-" * 58)
    for name, factory in sources.items():
        mean, n, med = mean_len(tok, factory(), args.docs)
        if n == 0:
            raise SystemExit(f"no documents found for {name}")
        results[name] = mean + eos_overhead
        print(f"{name:<28} {mean + eos_overhead:>9.1f} {med:>8.0f} {n:>9,}")

    prefix = args.prefix
    print(f"\n--- paste into token_stats in config_registry.py ---")
    for name, val in results.items():
        print(f'    "{prefix}-{name}": {val:.1f},')
    print("--- and use ds=/inj_ds= with those keys ---")

    if args.out:
        Path(args.out).write_text(json.dumps(
            {"tokenizer": args.tokenizer, "prefix": prefix, "token_stats": results}, indent=2))
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
