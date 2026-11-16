#!/usr/bin/env python3
"""Compare two LMs by the total log-likelihood they assign to whole documents.

Two tasks:

  --task ar   model A scores arabic documents, model B scores the TrAr rendering of the
              *same* documents. TrAr is produced by the training-time on-the-fly
              `wordwise_unigram_codeswitching` augmentation (prob=1.0, buckwalter OOV
              fallback), so d and f(d) carry the same information.

  --task en   both models score identical english documents. Nothing is transformed, so
              even per-token loss is directly comparable here.

Why total nats per document is the right quantity for --task ar:

    log P_A(d)        summed over all tokens of the arabic encoding of d
    log P_B(f(d))     summed over all tokens of the TrAr encoding of d

Each is a description length in nats and does not depend on how the string was segmented
into tokens. `f` is deterministic and reversible, so the two numbers compare directly with
no normalisation. Dividing by characters/bytes/words afterwards is cosmetic: the
denominator is a property of the original arabic document and is identical on both sides.
"""

import argparse
import csv
import json
import math
import os
import sys
import time

os.environ.setdefault("HF_HOME", "/home/adamga/leshemg/adamga/hf_home")

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)

import numpy as np
import torch

TRAIN_ROOT = "/home/adamga/leshemg/adamga/train/torchtitan"
DEFAULT_A = f"{TRAIN_ROOT}/smollm2_360m_flex_curriculum_180_en_ar_1xvocab_stage1_4.6k_clean_injection_0_20_100_1000_all_entities_g_s43_h_nps48/step-4600-hf"
DEFAULT_B = f"{TRAIN_ROOT}/smollm2_360m_flex_curriculum_184_en_TrAr_1xvocab_stage1_4.6k_clean_injection_0_20_100_1000_all_entities_g_s43_h_nps48/step-4600-hf"

# All these runs share one tokenizer asset (md5 d0f7c5ca403e3689d5153b0e38c848aa).
DEFAULT_TOKENIZER = "/home/adamga/torchtitan/tests/assets/65k_paired/tokenizer.json"

CORPUS = {
    "ar": "/home/adamga/leshemg/adamga/data/fineweb_translated/original",
    "en": "/home/adamga/leshemg/adamga/data/fineweb_translated/en-original",
    "ru": "/home/adamga/leshemg/adamga/data/fineweb2_hq/rus_Cyrl/original",
}
DOCS_PER_CHUNK = 25_000  # verified uniform across chunk_0001 .. chunk_1200

# The mapped tasks. `ds` is the dataset key the augmentation dispatches on: its language suffix
# picks the script regex and the transliteration fallback (-ar -> buckwalter, -ru -> GOST 7.79-2000
# System B). Both dicts and both keys are copied from the training configs -- exp291/exp317 for ar,
# exp319 for ru -- so the eval applies exactly the map the model was trained on.
MAPPED = {
    "ar": {
        "ds": "fineweb-edu-ar-ar",
        "dict": "/home/adamga/leshemg/adamga/data/translations/top_arabic_translated_fineweb_newregex_1to1.json",
        "src": "arabic",
        # Measured segmentation-ambiguity leak of the arabic map, bits per arabic char. It is the
        # amount the mapped side is flattered by, so it gets added to B when stating the verdict.
        # No equivalent has been measured for russian, so none is applied there.
        "seg_correction": 0.006386,
    },
    "ru": {
        "ds": "fineweb2-hq-ru",
        "dict": "/home/adamga/leshemg/adamga/data/translations/top_russian_translated_fineweb_regex_1to1.json",
        "src": "russian",
        "seg_correction": None,
    },
}
DICT_PATH = MAPPED["ar"]["dict"]  # kept for backwards compatibility

EOS_ID = 0  # <|endoftext|>


def build_map_fn(lang: str, fallback: str):
    """Return f(text)->mapped text using the real training-time augmentation class."""
    from torchtitan.hf_datasets import augmentations as aug_mod

    spec = MAPPED[lang]
    if lang == "ar":
        if fallback == "unidecode":
            from unidecode import unidecode

            aug_mod.arabic_to_buckwalter = unidecode
        elif fallback != "buckwalter":
            raise ValueError(fallback)
    elif fallback != "gost":
        # russian_to_gost is the only reversible russian fallback; unidecode is not invertible for
        # cyrillic, which would break the equal-information premise the comparison rests on.
        raise ValueError(f"lang=ru supports only --fallback gost, got {fallback!r}")

    augment = aug_mod.WordwiseUnigramCodeSwitching(
        {
            "name": "wordwise_unigram_codeswitching",
            "prob": 1.0,
            "fallback_to_transliteration": True,
            "dict_paths": {spec["ds"]: spec["dict"]},
        }
    )

    def to_mapped(text: str) -> str:
        return augment({"text": text}, spec["ds"])["text"]

    return to_mapped


def read_docs(corpus_dir, start_doc, n_docs):
    """Read n_docs consecutive documents starting at global index start_doc."""
    chunk = start_doc // DOCS_PER_CHUNK + 1  # files are 1-indexed
    offset = start_doc % DOCS_PER_CHUNK
    out = []
    while len(out) < n_docs:
        path = f"{corpus_dir}/chunk_{chunk:04d}.jsonl"
        if not os.path.exists(path):
            raise RuntimeError(f"ran out of corpus at {path}")
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i < offset:
                    continue
                out.append(json.loads(line)["text"])
                if len(out) >= n_docs:
                    break
        chunk += 1
        offset = 0
    return out


def _one_pass(model, chunk_ids, device, first_tgt):
    """Sum NLL (nats) of chunk_ids[first_tgt:], each predicted from its full left context."""
    x = torch.tensor([chunk_ids], device=device)
    with torch.no_grad():
        logits = model(x).logits[0]
    # logits[i] predicts chunk_ids[i+1]
    lp = torch.log_softmax(logits[first_tgt - 1 : -1].float(), dim=-1)
    tgt = x[0, first_tgt:]
    nll = -lp.gather(-1, tgt[:, None]).squeeze(-1)
    return nll.double().sum().item(), int(tgt.numel())


def score_ids(model, ids, device, max_ctx, stride):
    """Total NLL of ids[1:] in nats. ids[0] is the prepended context token."""
    n = len(ids)
    if n <= max_ctx:
        return _one_pass(model, ids, device, first_tgt=1)
    total, cnt, prev, s = 0.0, 0, 1, 0
    while True:
        e = min(s + max_ctx, n)
        first_local = max(1, prev - s)
        if first_local < e - s:
            nll, c = _one_pass(model, ids[s:e], device, first_local)
            total += nll
            cnt += c
        prev = e
        if e >= n:
            break
        s += stride
    return total, cnt


def score_all(model_path, encodings, device, dtype, max_ctx):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype).to(device).eval()
    ctx = min(max_ctx, model.config.max_position_embeddings)
    out = []
    t0 = time.time()
    for i, ids in enumerate(encodings):
        out.append(score_ids(model, ids, device, ctx, ctx // 2))
        if (i + 1) % 250 == 0:
            print(f"    {i + 1}/{len(encodings)} docs  ({time.time() - t0:.0f}s)", flush=True)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return out


def paired_stats(delta, n_boot=10000, seed=0):
    from scipy.stats import wilcoxon

    d = np.asarray(delta, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    try:
        p = float(wilcoxon(d).pvalue)
    except ValueError:
        p = float("nan")
    return float(d.mean()), float(lo), float(hi), p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-a", default=DEFAULT_A, help="the en+ar model")
    ap.add_argument("--model-b", default=DEFAULT_B, help="the en+TrAr model")
    ap.add_argument("--label-a", default="en+ar model")
    ap.add_argument("--label-b", default="en+TrAr model")
    ap.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    ap.add_argument("--task", choices=["ar", "ru", "en"], default="ar",
                    help="ar/ru: B scores the mapped rendering of the same documents. "
                         "en: both score identical text.")
    ap.add_argument("--docs-file", default=None,
                    help="jsonl of {'text': ...} to score instead of the chunked corpus")
    ap.add_argument("--start-doc", type=int, default=25_000_000)
    ap.add_argument("--n-docs", type=int, default=2000)
    ap.add_argument("--fallback", choices=["buckwalter", "unidecode", "gost"], default=None,
                    help="OOV transliteration. ar: buckwalter (default) or unidecode. "
                         "ru: gost only, and it is the default.")
    ap.add_argument("--max-ctx", type=int, default=8192)
    ap.add_argument("--dtype", choices=["float32", "bfloat16"], default="bfloat16")
    ap.add_argument("--only", choices=["a", "b"], default=None,
                    help="score just this model and write a partial csv (one GPU per model)")
    ap.add_argument("--combine", action="store_true",
                    help="build the report from two previously written partial csvs")
    ap.add_argument("--out", default="/home/adamga/leshemg/adamga/eval_results/doc_likelihood")
    ap.add_argument("--tag", default="run")
    args = ap.parse_args()

    mapped = args.task in MAPPED
    if args.fallback is None:
        args.fallback = "gost" if args.task == "ru" else "buckwalter"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = getattr(torch, args.dtype)
    src_id = (os.path.basename(args.docs_file).removesuffix(".jsonl") if args.docs_file
              else f"doc{args.start_doc}")
    tag = f"{args.tag}_{args.task}_{src_id}_{args.fallback if mapped else 'plain'}"
    os.makedirs(args.out, exist_ok=True)

    print(f"task={args.task} device={device} dtype={args.dtype} start_doc={args.start_doc:,} "
          f"n_docs={args.n_docs} max_ctx={args.max_ctx}", flush=True)
    print(f"  A = {args.model_a}\n  B = {args.model_b}", flush=True)

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(args.tokenizer)

    print("reading documents...", flush=True)
    if args.docs_file:
        docs = []
        with open(args.docs_file, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    docs.append(json.loads(line)["text"])
                if len(docs) >= args.n_docs:
                    break
    else:
        docs = read_docs(CORPUS[args.task], args.start_doc, args.n_docs)
    docs = [d for d in docs if d.strip()]

    if mapped:
        print(f"applying {args.task}->mapped transform...", flush=True)
        to_mapped = build_map_fn(args.task, args.fallback)  # loads the multi-M-entry dict once
        text_b = [to_mapped(d) for d in docs]
    else:
        text_b = docs  # both models read the identical english text

    print("tokenizing...", flush=True)
    enc_a = [e.ids + [EOS_ID] for e in tok.encode_batch(docs, add_special_tokens=False)]
    enc_b = [e.ids + [EOS_ID] for e in tok.encode_batch(text_b, add_special_tokens=False)]

    # Prepend EOS as context so every real token is scored, including each document's own
    # trailing EOS. Mirrors training, where documents are packed separated by EOS.
    ids_a = [[EOS_ID] + e for e in enc_a]
    ids_b = [[EOS_ID] + e for e in enc_b]

    def partial_path(which):
        return os.path.join(args.out, f"partial_{tag}_{which}.csv")

    if args.only:
        # Score one model and stop, so the two halves can run on separate GPUs.
        model = args.model_a if args.only == "a" else args.model_b
        ids = ids_a if args.only == "a" else ids_b
        label = args.label_a if args.only == "a" else args.label_b
        print(f"scoring {len(docs)} docs with {args.only.upper()} ({label})...", flush=True)
        res = score_all(model, ids, device, dtype, args.max_ctx)
        with open(partial_path(args.only), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["i", "nll", "ntok"])
            for i, (nll, nt) in enumerate(res):
                w.writerow([i, nll, nt])
        print(f"wrote {partial_path(args.only)}  (rerun with --combine once both exist)")
        return

    if args.combine:
        def load(which):
            rr = list(csv.DictReader(open(partial_path(which))))
            return [(float(x["nll"]), int(x["ntok"])) for x in rr]
        res_a, res_b = load("a"), load("b")
        if not (len(res_a) == len(res_b) == len(docs)):
            raise SystemExit(f"partial length mismatch: a={len(res_a)} b={len(res_b)} docs={len(docs)}")
    else:
        print(f"scoring {len(docs)} docs with A ({args.label_a})...", flush=True)
        res_a = score_all(args.model_a, ids_a, device, dtype, args.max_ctx)
        print(f"scoring {len(docs)} docs with B ({args.label_b})...", flush=True)
        res_b = score_all(args.model_b, ids_b, device, dtype, args.max_ctx)

    rows = []
    for i, d in enumerate(docs):
        rows.append(
            {
                "doc_id": args.start_doc + i,
                "n_tok_a": res_a[i][1],
                "n_tok_b": res_b[i][1],
                "nll_a": res_a[i][0],
                "nll_b": res_b[i][0],
                "n_chars": len(d),
                "n_bytes": len(d.encode("utf-8")),
                "n_words": len(d.split()),
            }
        )

    csv_path = os.path.join(args.out, f"per_doc_{tag}.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    NA = sum(r["nll_a"] for r in rows)
    NB = sum(r["nll_b"] for r in rows)
    TA = sum(r["n_tok_a"] for r in rows)
    TB = sum(r["n_tok_b"] for r in rows)
    C = sum(r["n_chars"] for r in rows)
    B = sum(r["n_bytes"] for r in rows)
    W = sum(r["n_words"] for r in rows)
    n = len(rows)
    ln2 = math.log(2)

    delta = [r["nll_b"] - r["nll_a"] for r in rows]
    mean_d, lo, hi, p = paired_stats(delta)
    a_wins = sum(1 for x in delta if x > 0) / n

    src = MAPPED[args.task]["src"] if mapped else "english"
    print()
    print("=" * 74)
    where = args.docs_file if args.docs_file else f"doc {args.start_doc:,}"
    print(f"  task={args.task}  {n} documents from {where}"
          + (f", fallback={args.fallback}" if mapped else ""))
    print("=" * 74)
    print(f"{'':<38}{args.label_a:>17}{args.label_b:>17}")
    print(f"{'HEADLINE  mean nats / document':<38}{NA / n:>17.2f}{NB / n:>17.2f}")
    print(f"{'total nats over all docs':<38}{NA:>17.0f}{NB:>17.0f}")
    print("-" * 74)
    print(f"  cosmetic rescalings (denominator = original {src} document, same both sides):")
    print(f"{f'    bits / {src} char':<38}{NA / C / ln2:>17.4f}{NB / C / ln2:>17.4f}")
    print(f"{f'    bits / {src} utf8 byte':<38}{NA / B / ln2:>17.4f}{NB / B / ln2:>17.4f}")
    print(f"{f'    bits / {src} word':<38}{NA / W / ln2:>17.4f}{NB / W / ln2:>17.4f}")
    print("-" * 74)
    if args.task == "en":
        print("  identical text and tokenization, so per-token loss is comparable as-is:")
    else:
        print("  per-token loss (NOT comparable across the two encodings, shown for reference):")
    print(f"{'    nats / token':<38}{NA / TA:>17.4f}{NB / TB:>17.4f}")
    print(f"{'    tokens / document':<38}{TA / n:>17.1f}{TB / n:>17.1f}")
    print(f"    token ratio B/A = {TB / TA:.4f}")
    print("-" * 74)
    print(f"  paired over documents, delta = nll_B - nll_A (positive => {args.label_a} wins):")
    print(f"    mean delta        {mean_d:>12.2f} nats/doc   95% CI [{lo:.2f}, {hi:.2f}]")
    print(f"    relative          {100 * mean_d / (NA / n):>12.2f} %")
    print(f"    wilcoxon p        {p:>12.3g}")
    print(f"    A wins on         {100 * a_wins:>12.1f} % of documents")
    corr = MAPPED[args.task]["seg_correction"] if mapped else None
    if corr is not None:
        a_bpc = NA / C / ln2
        b_bpc = NB / C / ln2 + corr
        print("-" * 74)
        print(f"  B is flattered by the map's residual ambiguity; adding {corr:.4f} bits/char:")
        print(f"    corrected bits/char     A {a_bpc:.4f}   B {b_bpc:.4f}   ({100 * (b_bpc / a_bpc - 1):+.2f} %)")
    elif mapped:
        print("-" * 74)
        print(f"  no segmentation-ambiguity correction measured for {src}; B's number is")
        print("  uncorrected and so is, if anything, slightly flattering to B.")
    print("=" * 74)

    summary = {
        "task": args.task,
        "model_a": args.model_a,
        "model_b": args.model_b,
        "start_doc": args.start_doc,
        "n_docs": n,
        "fallback": args.fallback if args.task == "ar" else None,
        "dtype": args.dtype,
        "max_ctx": args.max_ctx,
        "nats_per_doc": {"a": NA / n, "b": NB / n},
        "total_nats": {"a": NA, "b": NB},
        "bits_per_char": {"a": NA / C / ln2, "b": NB / C / ln2},
        "bits_per_byte": {"a": NA / B / ln2, "b": NB / B / ln2},
        "bits_per_word": {"a": NA / W / ln2, "b": NB / W / ln2},
        "nats_per_token": {"a": NA / TA, "b": NB / TB},
        "tokens_per_doc": {"a": TA / n, "b": TB / n},
        "token_ratio_b_over_a": TB / TA,
        "paired": {
            "mean_delta_nats_per_doc": mean_d,
            "ci95": [lo, hi],
            "relative_pct": 100 * mean_d / (NA / n),
            "wilcoxon_p": p,
            "a_win_rate": a_wins,
        },
        "per_doc_csv": csv_path,
    }
    with open(os.path.join(args.out, f"summary_{tag}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nwrote {csv_path}")


if __name__ == "__main__":
    main()
