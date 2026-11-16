"""Measure mean tokens-per-document for the en/ru tokenizer, for get_injection_probabilities_ru.

Same purpose and conventions as measure_token_stats.py (which covers the en/ar side): the
`token_stats` table in config_registry is tokenizer-specific, and get_injection_probabilities
divides by those means to turn a target exposure count into a per-document sampling
probability. Reusing the 65k_paired (en/ar) numbers for a Russian run would push the realized
0/20/100/1000 exposure counts off target -- Cyrillic fragments completely differently.

The TrRu rows are produced by running the REAL training-time augmentation
(WordwiseUnigramCodeSwitching, prob=1.0, GOST fallback) over the original Russian documents,
because that is what the dataloader feeds the model -- not the precomputed
fineweb2_hq/rus_Cyrl/translated_1to1map directory.

Usage:
  .venv/bin/python scripts/measure_token_stats_ru.py --docs 20000
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

from tokenizers import Tokenizer

REPO = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, REPO)
sys.path.insert(0, str(Path(__file__).resolve().parent))

from anchor_coverage_stats import EN_ORIGINAL, iter_injection_docs, iter_jsonl_docs  # noqa: E402

RU_ORIGINAL = "/home/adamga/leshemg/adamga/data/fineweb2_hq/rus_Cyrl/original"
RU_DICT = "/home/adamga/leshemg/adamga/data/translations/top_russian_translated_fineweb_regex_1to1.json"
RU_TOKENIZER = "/home/adamga/torchtitan/tests/assets/65k_en1.0_ru1.0/tokenizer.json"


def make_trru():
    """The exact augmentation the TrRu configs apply, so the measurement matches training."""
    from torchtitan.hf_datasets.augmentations import WordwiseUnigramCodeSwitching

    aug = WordwiseUnigramCodeSwitching({
        "name": "wordwise_unigram_codeswitching",
        "prob": 1.0,
        "fallback_to_transliteration": True,
        "dict_paths": {"fineweb2-hq-ru": RU_DICT},
    })
    return lambda t: aug({"text": t}, "fineweb2-hq-ru")["text"]


def stats(tok, docs, limit):
    lens, chars, batch = [], [], []
    for text in docs:
        batch.append(text)
        chars.append(len(text))
        if len(batch) == 2000:
            lens += [len(e.ids) for e in tok.encode_batch(batch, add_special_tokens=False)]
            batch = []
        if len(lens) >= limit:
            break
    if batch:
        lens += [len(e.ids) for e in tok.encode_batch(batch, add_special_tokens=False)]
    lens = lens[:limit]
    chars = chars[:len(lens)]
    if not lens:
        return 0.0, 0, 0.0, 0.0
    return statistics.fmean(lens), len(lens), statistics.median(lens), statistics.fmean(chars)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default=RU_TOKENIZER)
    ap.add_argument("--docs", type=int, default=20000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    tok = Tokenizer.from_file(args.tokenizer)
    eos_overhead = 1  # mirrors encode_with_encoding(), which appends EOS per document
    trru = make_trru()

    def tr(gen):
        for t in gen:
            yield trru(t)

    # from_domains_humans has no ru_data.jsonl, so the Russian injection family is
    # gemini_seeds only; the English rows are measured both ways so the config can either
    # keep both families or restrict English to gemini_seeds for a matched entity set.
    sources = {
        "fineweb-edu-ar-en":                  lambda: iter_jsonl_docs(EN_ORIGINAL, args.docs),
        "fineweb2-hq-ru":                     lambda: iter_jsonl_docs(RU_ORIGINAL, args.docs),
        "fineweb2-hq-ru-translated_1to1map":  lambda: tr(iter_jsonl_docs(RU_ORIGINAL, args.docs)),
        "gemini_seeds_en":                    lambda: iter_injection_docs("en", args.docs, ("gemini_seeds",)),
        "gemini_seeds_ru":                    lambda: iter_injection_docs("ru", args.docs, ("gemini_seeds",)),
        "gemini_seeds_ru_translated_1to1map": lambda: tr(iter_injection_docs("ru", args.docs, ("gemini_seeds",))),
        "from_domains_humans_en":             lambda: iter_injection_docs("en", args.docs, ("from_domains_humans",)),
    }

    results = {}
    print(f"tokenizer: {args.tokenizer}\n")
    print(f"{'source':<38} {'mean tok':>9} {'median':>8} {'mean chars':>11} {'n docs':>9}")
    print("-" * 80)
    for name, factory in sources.items():
        mean, n, med, ch = stats(tok, factory(), args.docs)
        if n == 0:
            raise SystemExit(f"no documents found for {name}")
        results[name] = mean + eos_overhead
        print(f"{name:<38} {mean + eos_overhead:>9.1f} {med:>8.0f} {ch:>11.0f} {n:>9,}")

    print("\n--- token_stats for get_injection_probabilities_ru ---")
    for name, val in results.items():
        print(f'    "{name}": {val:.1f},')

    if args.out:
        Path(args.out).write_text(json.dumps(
            {"tokenizer": args.tokenizer, "token_stats": results}, indent=2))
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
