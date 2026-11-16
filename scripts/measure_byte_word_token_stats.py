"""Byte / word-patch / BPE-token statistics for calibrating the hierarchical byte-word model.

Measures, on a sample of the English FineWeb-Edu shards used for training:
  * bytes, characters, whitespace words and 65k-BPE tokens per document, and their ratios;
  * the number of patches the two boundary rules in torchtitan/models/spacebyte/boundaries.py
    produce, and the distribution of patches per fixed-length byte window (this is what sets
    the per-level length budget ``max_len``).

Windows are built exactly like the dataloader: documents are byte-encoded, an EOS byte (255)
is appended, everything is concatenated and cut into ``--window`` byte rows.

    uv run python scripts/measure_byte_word_token_stats.py --shards 12 --window 8192
"""

import argparse
import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

EN_DIR = "/home/adamga/leshemg/adamga/data/fineweb_translated/en-original"
TOKENIZER = "/home/adamga/torchtitan/tests/assets/65k_paired/tokenizer.json"
EOS = 255


def _rule_tables():
    b = np.arange(256)
    alnum = (
        ((b >= ord("0")) & (b <= ord("9")))
        | ((b >= ord("A")) & (b <= ord("Z")))
        | ((b >= ord("a")) & (b <= ord("z")))
    )
    cont = (b >= 0x80) & (b < 0xC0)
    # SpaceByte paper rule: not a letter, digit or UTF-8 continuation byte.
    utf8 = ~alnum & ~cont
    # Script-agnostic variant: only ASCII non-alphanumerics (so multi-byte letters stay inside
    # a word instead of every non-Latin character opening its own patch).
    ascii_ = ~alnum & (b < 0x80)
    ascii_[EOS] = True
    return {"spacebyte_utf8": utf8, "ascii_nonalnum": ascii_}


def _boundaries(buf: np.ndarray, table: np.ndarray) -> np.ndarray:
    sl = table[buf]
    bd = sl.copy()
    bd[1:] &= ~sl[:-1]
    bd |= buf == EOS
    return bd


def process_shard(args):
    path, window, max_docs = args
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(TOKENIZER)
    texts = []
    with open(path) as f:
        for line in f:
            t = json.loads(line)["text"]
            if t.strip():
                texts.append(t)
            if max_docs and len(texts) >= max_docs:
                break
    n_chars = sum(len(t) for t in texts)
    n_words = sum(len(t.split()) for t in texts)
    n_tokens = 0
    for i in range(0, len(texts), 512):
        n_tokens += sum(
            len(e.ids) + 1  # + EOS, as in the dataloader
            for e in tok.encode_batch(texts[i : i + 512], add_special_tokens=False)
        )
    buf = np.frombuffer(
        b"".join(t.encode("utf-8") + bytes([EOS]) for t in texts), dtype=np.uint8
    )
    out = {
        "docs": len(texts),
        "chars": n_chars,
        "words": n_words,
        "tokens": n_tokens,
        "bytes": int(buf.size),
        "non_ascii_bytes": int(((buf >= 0x80) & (buf != EOS)).sum()),
    }
    n_win = buf.size // window
    for name, table in _rule_tables().items():
        bd = _boundaries(buf, table)
        out[f"patches/{name}"] = int(bd.sum())
        out[f"per_window/{name}"] = (
            bd[: n_win * window].reshape(n_win, window).sum(1).astype(np.int32)
        )
        # patch lengths (bytes between consecutive boundaries)
        pos = np.flatnonzero(bd)
        out[f"patch_len/{name}"] = np.bincount(np.diff(pos).clip(max=64), minlength=65)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, default=12)
    ap.add_argument("--window", type=int, default=8192)
    ap.add_argument("--max-docs", type=int, default=0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--budget", type=int, nargs="*", default=[], help="extra per-row slot budgets to evaluate")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(EN_DIR, "*.jsonl")))
    # spread the sample over the corpus instead of taking the head
    step = max(1, len(files) // a.shards)
    files = files[::step][: a.shards]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(process_shard, [(f, a.window, a.max_docs) for f in files]))

    tot = {k: sum(r[k] for r in res) for k in ("docs", "chars", "words", "tokens", "bytes", "non_ascii_bytes")}
    print(f"shards={len(files)} docs={tot['docs']:,} bytes={tot['bytes']:,}")
    print(f"  bytes/doc   {tot['bytes'] / tot['docs']:.0f}   tokens/doc {tot['tokens'] / tot['docs']:.0f}")
    print(f"  bytes/char  {tot['bytes'] / tot['chars']:.4f}   non-ascii bytes {tot['non_ascii_bytes'] / tot['bytes']:.3%}")
    print(f"  bytes/token {tot['bytes'] / tot['tokens']:.3f}   (65k BPE, incl. EOS)")
    print(f"  bytes/word  {tot['bytes'] / tot['words']:.3f}   (whitespace words)")
    print(f"  tokens/word {tot['tokens'] / tot['words']:.3f}")
    for name in _rule_tables():
        n = sum(r[f"patches/{name}"] for r in res)
        pw = np.concatenate([r[f"per_window/{name}"] for r in res])
        pl = sum(r[f"patch_len/{name}"] for r in res)
        cdf = np.cumsum(pl) / pl.sum()
        print(f"\nrule={name}")
        print(f"  bytes/patch {tot['bytes'] / n:.3f}   patches/token {n / tot['tokens']:.3f}   patches/word {n / tot['words']:.3f}")
        print(f"  patch length: median {int(np.searchsorted(cdf, 0.5))}  p90 {int(np.searchsorted(cdf, 0.9))}  p99 {int(np.searchsorted(cdf, 0.99))}  frac>=64 {pl[64] / pl.sum():.4%}")
        print(f"  patches per {a.window}-byte window over {pw.size:,} windows:")
        print(f"    mean {pw.mean():.1f}  std {pw.std():.1f}  min {pw.min()}  max {pw.max()}")
        for q in (50, 90, 95, 99, 99.9):
            print(f"    p{q:<5} {np.percentile(pw, q):.0f}")
        for L in [int(a.window / d) for d in (5.0, 5.5, 6.0)] + a.budget:
            over = np.clip(pw - L, 0, None)
            print(
                f"    budget {L} (window/{a.window / L:.2f}): rows over {np.mean(pw > L):.2%}, "
                f"patches dropped {over.sum() / pw.sum():.3%}, slots unused {np.clip(L - pw, 0, None).sum() / (L * pw.size):.2%}"
            )
        # batch-level (flat) packing: budget shared across a local batch of rows
        for bs in (8, 24):
            m = pw[: pw.size // bs * bs].reshape(-1, bs).sum(1) / bs
            print(f"    mean over batches of {bs}: std {m.std():.1f}  p99 {np.percentile(m, 99):.0f}  max {m.max():.0f}")


if __name__ == "__main__":
    main()
