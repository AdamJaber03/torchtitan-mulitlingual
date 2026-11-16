#!/usr/bin/env python3
"""Document-level likelihood / perplexity of a causal LM over a jsonl document set.

Scores one model per invocation and writes a per-document CSV plus a summary JSON. Run it once
per model, then use --compare to get the paired statistics between any two completed runs.

    # score two models (one per GPU, in parallel)
    python eval_doc_perplexity.py --model <pathA> --tag enAr   --docs <docs.jsonl>
    python eval_doc_perplexity.py --model <pathB> --tag enTrAr --docs <docs.jsonl>

    # paired comparison of the two, any time afterwards
    python eval_doc_perplexity.py --compare enAr enTrAr

Why document totals rather than per-token loss: summing log P over every token of a document
gives its description length in nats, which is invariant to how the string was segmented. That
matters when the two models see text under different tokenizations (e.g. Arabic vs TrAr). When
both read identical text, per-token loss and perplexity are directly comparable too, and both
are reported.

Scoring conventions (kept identical to compare_doc_likelihood.py so numbers stay comparable):
  * EOS is appended to each document and one EOS is prepended as context, so every real token
    including the document's own trailing EOS is scored, mirroring how training packs documents.
  * documents longer than --max-ctx are scored with a rolling window at stride max_ctx//2,
    counting each token once under the longest left context available to it.
  * log_softmax in fp32, accumulation in fp64, regardless of the weight dtype.

--max-ctx defaults to 2048 and deliberately does NOT trust config.json: these checkpoints carry
Llama-3's boilerplate max_position_embeddings=131072 while actually being trained at 2048, and
scoring past the trained length silently inflates loss.

The run is resumable and streams to disk: per-document rows are flushed as they are produced, so
an interrupted job restarts from where it stopped rather than from zero.
"""
import argparse, csv, json, math, os, sys, time

EOS_ID = 0
DEFAULT_TOKENIZER = "/home/adamga/torchtitan/tests/assets/65k_paired/tokenizer.json"
DEFAULT_DOCS = "/home/adamga/leshemg/adamga/data/eval_tail/tail100k_en.jsonl"
DEFAULT_OUT = "/home/adamga/leshemg/adamga/eval_results/doc_perplexity"


# ---------------------------------------------------------------- scoring ---
def _one_pass(model, ids, device, first_tgt):
    """Sum NLL (nats) of ids[first_tgt:], each token predicted from its full left context."""
    import torch
    x = torch.tensor([ids], device=device)
    with torch.no_grad():
        logits = model(x).logits[0]
    lp = torch.log_softmax(logits[first_tgt - 1: -1].float(), dim=-1)   # logits[i] predicts ids[i+1]
    tgt = x[0, first_tgt:]
    nll = -lp.gather(-1, tgt[:, None]).squeeze(-1)
    return nll.double().sum().item(), int(tgt.numel())


def score_ids(model, ids, device, max_ctx):
    """Total NLL of ids[1:] in nats; ids[0] is the prepended context token."""
    n = len(ids)
    if n <= max_ctx:
        return _one_pass(model, ids, device, first_tgt=1)
    stride = max_ctx // 2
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


# ------------------------------------------------------------------- data ---
def iter_docs(path, limit):
    """Yield document texts lazily -- never materialises the whole corpus."""
    n = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if n >= limit:
                return
            if not line.strip():
                continue
            t = json.loads(line).get("text", "")
            if t.strip():
                n += 1
                yield t


def stats_of(nlls, ntoks, nchars, nbytes, nwords):
    """Everything derivable from the per-document totals."""
    import numpy as np
    nll = np.asarray(nlls, float); tok = np.asarray(ntoks, float)
    ch = np.asarray(nchars, float); by = np.asarray(nbytes, float); wd = np.asarray(nwords, float)
    N, T = float(nll.sum()), float(tok.sum())
    per_tok = nll / np.maximum(tok, 1)
    L2 = math.log(2.0)
    return {
        "n_docs": int(len(nll)),
        "nats_per_doc": N / len(nll),
        "total_nats": N,
        "total_tokens": T,
        "tokens_per_doc": T / len(nll),
        # corpus-level: total nats over total tokens, then exponentiated. This is the standard
        # "perplexity" and is a token-weighted mean, so long documents count proportionally.
        "nats_per_token": N / T,
        "perplexity": math.exp(N / T),
        # macro variant: mean over documents of each document's own per-token loss, so every
        # document counts equally regardless of length. Reported because the two diverge when
        # document lengths are skewed, and it is easy to quote one while meaning the other.
        "nats_per_token_macro": float(per_tok.mean()),
        "perplexity_macro": math.exp(float(per_tok.mean())),
        "bits_per_char": N / L2 / float(ch.sum()),
        "bits_per_byte": N / L2 / float(by.sum()),
        "bits_per_word": N / L2 / float(wd.sum()),
        "nats_per_doc_median": float(np.median(nll)),
        "nats_per_doc_p5": float(np.percentile(nll, 5)),
        "nats_per_doc_p95": float(np.percentile(nll, 95)),
        "nats_per_token_p5": float(np.percentile(per_tok, 5)),
        "nats_per_token_p95": float(np.percentile(per_tok, 95)),
        "chars_per_doc": float(ch.mean()),
        "docs_over_max_ctx": None,   # filled in by the caller
    }


# -------------------------------------------------------------- one model ---
def run_score(a):
    import torch
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM
    from transformers.utils import logging as hf_logging
    hf_logging.disable_progress_bar()      # weight-loading bars otherwise flood the slurm log

    if not os.path.exists(a.docs):
        raise SystemExit(f"docs file not found: {a.docs}\n"
                         "(if running under slurm, it must be on a shared filesystem)")
    os.makedirs(a.out, exist_ok=True)
    sharded = a.num_shards > 1
    if sharded:
        os.makedirs(os.path.join(a.out, "shards"), exist_ok=True)
    csv_path = (shard_path(a.out, a.tag, a.shard, a.num_shards) if sharded
                else os.path.join(a.out, f"perdoc_{a.tag}.csv"))
    sum_path = os.path.join(a.out, f"summary_{a.tag}.json")
    if sharded:
        # Provenance for the merge step, which otherwise has no idea which checkpoint produced
        # these shards. Every shard writes it; they agree, so last-writer-wins is fine.
        json.dump({"model": a.model, "tokenizer": a.tokenizer, "docs_file": a.docs,
                   "max_ctx": a.max_ctx, "dtype": a.dtype, "n_docs": a.n_docs},
                  open(meta_path(a.out, a.tag), "w"), indent=2)

    done = 0
    if os.path.exists(csv_path) and not a.overwrite:
        with open(csv_path) as f:
            done = max(0, sum(1 for _ in f) - 1)
        if done:
            print(f"resuming: {done:,} documents already scored in {csv_path}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = getattr(torch, a.dtype)
    print(f"model     {a.model}\ndocs      {a.docs}\ntokenizer {a.tokenizer}", flush=True)
    print(f"device={device} dtype={a.dtype} max_ctx={a.max_ctx} n_docs={a.n_docs}", flush=True)

    tok = Tokenizer.from_file(a.tokenizer)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, dtype=dtype, low_cpu_mem_usage=True).to(device).eval()
    trained = model.config.max_position_embeddings
    if a.max_ctx > trained:
        print(f"  NOTE: --max-ctx {a.max_ctx} exceeds config max_position_embeddings {trained}")
    if trained > 32768 and a.max_ctx < trained:
        print(f"  (config claims {trained}; scoring at {a.max_ctx} as instructed)", flush=True)

    f = open(csv_path, "a" if done else "w", newline="")
    w = csv.writer(f)
    if not done:
        w.writerow(["i", "nll", "ntok", "nchar", "nbyte", "nword"])

    if sharded:
        print(f"shard {a.shard} of {a.num_shards}: taking documents where i % "
              f"{a.num_shards} == {a.shard}", flush=True)
    t0, i, mine, over, batch = time.time(), 0, 0, 0, []

    def flush(batch):
        """Tokenise and score a batch, appending rows keyed by GLOBAL document index. Batching
        only the tokeniser call keeps peak memory flat -- encode_batch over the whole corpus is
        what makes this blow up at 100k documents."""
        nonlocal over
        encs = tok.encode_batch([t for t, _ in batch], add_special_tokens=False)
        for enc, (text, gi) in zip(encs, batch):
            ids = [EOS_ID] + enc.ids + [EOS_ID]
            if len(ids) > a.max_ctx:
                over += 1
            nll, nt = score_ids(model, ids, device, a.max_ctx)
            w.writerow([gi, f"{nll:.6f}", nt, len(text),
                        len(text.encode("utf-8")), len(text.split())])
        f.flush()

    # Documents are assigned to shards round-robin (i % num_shards) rather than in contiguous
    # blocks, so long documents spread evenly and the shards finish at about the same time.
    total_mine = 0
    for text in iter_docs(a.docs, a.n_docs):
        gi = i
        i += 1
        if sharded and gi % a.num_shards != a.shard:
            continue
        total_mine += 1
        if mine < done:                   # already on disk from a previous run
            mine += 1
            continue
        batch.append((text, gi))
        if len(batch) >= a.batch:
            flush(batch); batch = []
            n = total_mine - done
            if n:
                el = time.time() - t0
                rate = n / el
                exp = (a.n_docs // max(a.num_shards, 1)) if sharded else a.n_docs
                left = max(exp - total_mine, 0) / rate if rate else 0
                print(f"    {total_mine:,} of ~{exp:,} docs  ({el:.0f}s, {rate:.1f} doc/s, "
                      f"eta {left/60:.0f}m)", flush=True)
    if batch:
        flush(batch)
    f.close()
    print(f"scored {total_mine:,} documents in {time.time()-t0:.0f}s", flush=True)

    if sharded:
        print(f"wrote {csv_path}\nmerge with:  --merge {a.tag} --num-shards {a.num_shards}")
        return

    rows = list(csv.DictReader(open(csv_path)))
    s = stats_of([float(r["nll"]) for r in rows], [int(r["ntok"]) for r in rows],
                 [int(r["nchar"]) for r in rows], [int(r["nbyte"]) for r in rows],
                 [int(r["nword"]) for r in rows])
    s["docs_over_max_ctx"] = over
    s.update(model=a.model, tag=a.tag, docs_file=a.docs, tokenizer=a.tokenizer,
             max_ctx=a.max_ctx, dtype=a.dtype, per_doc_csv=csv_path,
             run_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    finish(s, a.out)


def finish(s, out):
    """Write the three artifacts for one model and print the report.

    <tag>.md      the one document per model -- everything, human readable
    summary_<tag>.json  same numbers, machine readable
    perdoc_<tag>.csv    per-document rows, needed by --compare
    """
    tag = s["tag"]
    js = os.path.join(out, f"summary_{tag}.json")
    md = os.path.join(out, f"{tag}.md")
    json.dump(s, open(js, "w"), indent=2)
    with open(md, "w") as f:
        f.write(markdown_report(s))
    report(s)
    print(f"\nwrote {md}\nwrote {js}\nwrote {s.get('per_doc_csv')}")


def markdown_report(s):
    def g(k, d="-"):
        v = s.get(k, d)
        return v if v is not None else d
    return f"""# {s['tag']}

**Perplexity {g('perplexity'):.4f}**  ·  {g('n_docs'):,} documents  ·  {g('run_at')}

## Provenance

| | |
|---|---|
| model | `{g('model')}` |
| documents | `{g('docs_file')}` |
| tokenizer | `{g('tokenizer')}` |
| context scored | {g('max_ctx')} |
| weight dtype | {g('dtype')} |
| documents scored | {g('n_docs'):,} |
| GPUs (shards) | {g('merged_from_shards', 1)} |

## Headline

| metric | value |
|---|---|
| **perplexity** (corpus, token-weighted) | **{g('perplexity'):.4f}** |
| nats / token | {g('nats_per_token'):.4f} |
| perplexity (per-document mean) | {g('perplexity_macro'):.4f} |
| nats / token (per-document mean) | {g('nats_per_token_macro'):.4f} |

Corpus perplexity weights every token equally; the per-document mean weights every document
equally. They differ whenever document lengths are skewed, as they are here.

## Totals

| metric | value |
|---|---|
| nats / document | {g('nats_per_doc'):.2f} |
| total nats | {g('total_nats'):,.0f} |
| tokens / document | {g('tokens_per_doc'):.1f} |
| total tokens | {g('total_tokens'):,.0f} |
| chars / document | {g('chars_per_doc'):.0f} |

## Tokenisation-independent

Denominators are properties of the source text, so these stay comparable across models that
tokenise differently.

| metric | value |
|---|---|
| bits / char | {g('bits_per_char'):.4f} |
| bits / utf8 byte | {g('bits_per_byte'):.4f} |
| bits / word | {g('bits_per_word'):.4f} |

## Distribution

| metric | p5 | median | p95 |
|---|---|---|---|
| nats / document | {g('nats_per_doc_p5'):.2f} | {g('nats_per_doc_median'):.2f} | {g('nats_per_doc_p95'):.2f} |
| nats / token | {g('nats_per_token_p5'):.4f} | - | {g('nats_per_token_p95'):.4f} |

Documents longer than the scored context, handled with a rolling window: {g('docs_over_max_ctx', 0)}

Per-document data: `{os.path.basename(str(g('per_doc_csv')))}`
"""


def report(s):
    W = 74
    print("\n" + "=" * W)
    print(f"  {s['tag']}   {s['n_docs']:,} documents")
    print("=" * W)
    print(f"  {'PERPLEXITY (corpus)':<34}{s['perplexity']:>14.4f}")
    print(f"  {'nats / token':<34}{s['nats_per_token']:>14.4f}")
    print(f"  {'perplexity (per-doc mean)':<34}{s['perplexity_macro']:>14.4f}")
    print(f"  {'nats / token (per-doc mean)':<34}{s['nats_per_token_macro']:>14.4f}")
    print("-" * W)
    print(f"  {'nats / document':<34}{s['nats_per_doc']:>14.2f}")
    print(f"  {'total nats':<34}{s['total_nats']:>14,.0f}")
    print(f"  {'tokens / document':<34}{s['tokens_per_doc']:>14.1f}")
    print(f"  {'total tokens':<34}{s['total_tokens']:>14,.0f}")
    print("-" * W)
    print(f"  {'bits / char':<34}{s['bits_per_char']:>14.4f}")
    print(f"  {'bits / utf8 byte':<34}{s['bits_per_byte']:>14.4f}")
    print(f"  {'bits / word':<34}{s['bits_per_word']:>14.4f}")
    print("-" * W)
    print(f"  {'nats/doc  median':<34}{s['nats_per_doc_median']:>14.2f}")
    print(f"  {'nats/doc  p5 .. p95':<20}{s['nats_per_doc_p5']:>13.2f} ..{s['nats_per_doc_p95']:>13.2f}")
    print(f"  {'nats/tok  p5 .. p95':<20}{s['nats_per_token_p5']:>13.4f} ..{s['nats_per_token_p95']:>13.4f}")
    if s.get("docs_over_max_ctx"):
        print(f"  {'docs needing rolling windows':<34}{s['docs_over_max_ctx']:>14,}")
    print("=" * W)


# ------------------------------------------------------------------ merge ---
def shard_path(out, tag, k, n, legacy=False):
    """Shard csvs live in a shards/ subdirectory to keep the results directory readable.
    `legacy` returns the old flat location, still honoured when merging older runs."""
    if legacy:
        return os.path.join(out, f"perdoc_{tag}__s{k}of{n}.csv")
    return os.path.join(out, "shards", f"perdoc_{tag}__s{k}of{n}.csv")


def meta_path(out, tag):
    return os.path.join(out, "shards", f"meta_{tag}.json")


def run_merge(a):
    """Stitch a sharded run's per-shard csvs back into one document-ordered csv + summary."""
    tag, n = a.merge, a.num_shards
    rows = []
    for k in range(n):
        p = shard_path(a.out, tag, k, n)
        if not os.path.exists(p):                       # runs written before shards/ existed
            p = shard_path(a.out, tag, k, n, legacy=True)
        if not os.path.exists(p):
            raise SystemExit(f"missing shard csv: {shard_path(a.out, tag, k, n)}")
        r = list(csv.DictReader(open(p)))
        print(f"  shard {k}: {len(r):,} rows")
        rows += r
    rows.sort(key=lambda r: int(r["i"]))
    idx = [int(r["i"]) for r in rows]
    if len(set(idx)) != len(idx):
        raise SystemExit("duplicate document indices across shards -- refusing to merge")
    gaps = [b for x, b in zip(idx, idx[1:]) if b != x + 1]
    if gaps:
        print(f"  WARNING: {len(gaps)} discontinuity(ies) in document index; "
              f"shards may be incomplete (first at i={gaps[0]})")

    csv_path = os.path.join(a.out, f"perdoc_{tag}.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["i", "nll", "ntok", "nchar", "nbyte", "nword"])
        for r in rows:
            w.writerow([r["i"], r["nll"], r["ntok"], r["nchar"], r["nbyte"], r["nword"]])

    s = stats_of([float(r["nll"]) for r in rows], [int(r["ntok"]) for r in rows],
                 [int(r["nchar"]) for r in rows], [int(r["nbyte"]) for r in rows],
                 [int(r["nword"]) for r in rows])
    mp = meta_path(a.out, tag)
    meta = json.load(open(mp)) if os.path.exists(mp) else {}
    s.update(tag=tag, per_doc_csv=csv_path, merged_from_shards=n,
             run_at=time.strftime("%Y-%m-%d %H:%M:%S"),
             model=meta.get("model", "(unknown -- no shard metadata)"),
             tokenizer=meta.get("tokenizer", a.tokenizer),
             docs_file=meta.get("docs_file", a.docs),
             max_ctx=meta.get("max_ctx", a.max_ctx),
             dtype=meta.get("dtype", a.dtype))
    finish(s, a.out)


# ---------------------------------------------------------------- compare ---
def run_compare(a):
    import numpy as np
    from scipy.stats import wilcoxon

    pa = os.path.join(a.out, f"perdoc_{a.compare[0]}.csv")
    pb = os.path.join(a.out, f"perdoc_{a.compare[1]}.csv")
    for p in (pa, pb):
        if not os.path.exists(p):
            raise SystemExit(f"no per-document csv at {p} -- score that tag first")
    ra = list(csv.DictReader(open(pa)))
    rb = list(csv.DictReader(open(pb)))
    n = min(len(ra), len(rb))
    if n == 0:
        raise SystemExit(f"nothing to compare: {len(ra):,} rows in {pa}, {len(rb):,} in {pb}")
    if len(ra) != len(rb):
        print(f"NOTE: lengths differ ({len(ra):,} vs {len(rb):,}); comparing the first {n:,}")
    ra, rb = ra[:n], rb[:n]

    A = np.array([float(r["nll"]) for r in ra]); B = np.array([float(r["nll"]) for r in rb])
    TA = np.array([int(r["ntok"]) for r in ra], float); TB = np.array([int(r["ntok"]) for r in rb], float)
    d = B - A

    rng = np.random.default_rng(0)
    boot = np.array([d[rng.integers(0, n, n)].mean() for _ in range(a.n_boot)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0

    sa, sb = (json.load(open(os.path.join(a.out, f"summary_{t}.json")))
              if os.path.exists(os.path.join(a.out, f"summary_{t}.json")) else None
              for t in a.compare)
    W = 84
    print("=" * W)
    print(f"  PAIRED COMPARISON over {n:,} documents      delta = B - A  (negative => B better)")
    print(f"    A = {a.compare[0]}\n    B = {a.compare[1]}")
    print("=" * W)
    print(f"  {'':<30}{'A':>16}{'B':>16}{'B - A':>16}")
    print(f"  {'perplexity':<30}{math.exp(A.sum()/TA.sum()):>16.4f}"
          f"{math.exp(B.sum()/TB.sum()):>16.4f}"
          f"{math.exp(B.sum()/TB.sum())-math.exp(A.sum()/TA.sum()):>+16.4f}")
    print(f"  {'nats / token':<30}{A.sum()/TA.sum():>16.4f}{B.sum()/TB.sum():>16.4f}"
          f"{B.sum()/TB.sum()-A.sum()/TA.sum():>+16.4f}")
    print(f"  {'nats / document':<30}{A.mean():>16.2f}{B.mean():>16.2f}{B.mean()-A.mean():>+16.2f}")
    print(f"  {'tokens / document':<30}{TA.mean():>16.1f}{TB.mean():>16.1f}"
          f"{TB.mean()/max(TA.mean(),1e-9):>15.4f}x")
    print("-" * W)
    print(f"  mean delta          {d.mean():+.3f} nats/doc     95% CI [{lo:+.3f}, {hi:+.3f}]")
    print(f"  relative            {100*d.sum()/A.sum():+.3f} %")
    print(f"  wilcoxon p          {p:.3g}")
    print(f"  A wins on           {100*(d>0).mean():.2f} % of documents")
    print("=" * W)
    if TA.sum() != TB.sum():
        print("  NOTE: token counts differ between the two sides, so per-token loss and")
        print("  perplexity are NOT comparable here -- use nats/document, which is")
        print("  tokenisation-invariant. (Equal counts => identical text, all metrics valid.)")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="HF model dir or hub id")
    ap.add_argument("--tag", help="short name; output files are keyed by it")
    ap.add_argument("--docs", default=DEFAULT_DOCS, help="jsonl with a 'text' field per line")
    ap.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    ap.add_argument("--n-docs", type=int, default=100_000)
    ap.add_argument("--max-ctx", type=int, default=2048,
                    help="context to score at; do NOT raise to config.json's value blindly")
    ap.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    ap.add_argument("--batch", type=int, default=250, help="documents per tokeniser batch")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--overwrite", action="store_true", help="ignore an existing partial csv")
    ap.add_argument("--compare", nargs=2, metavar=("TAG_A", "TAG_B"),
                    help="paired stats between two finished runs; no GPU needed")
    ap.add_argument("--n-boot", type=int, default=10_000)
    # Multi-GPU: run --num-shards processes, one per GPU (CUDA_VISIBLE_DEVICES=k), each with a
    # different --shard, then combine them with --merge TAG --num-shards N.
    ap.add_argument("--shard", type=int, default=0, help="which shard this process scores")
    ap.add_argument("--num-shards", type=int, default=1, help="total shards (GPUs) for this model")
    ap.add_argument("--merge", metavar="TAG", help="merge that tag's per-shard csvs, then report")
    a = ap.parse_args()

    if not 0 <= a.shard < a.num_shards:
        ap.error(f"--shard must be in [0, {a.num_shards})")
    if a.merge:
        run_merge(a)
    elif a.compare:
        run_compare(a)
    elif a.model and a.tag:
        run_score(a)
    else:
        ap.error("need --model and --tag to score, --merge TAG, or --compare TAG_A TAG_B")


if __name__ == "__main__":
    main()
