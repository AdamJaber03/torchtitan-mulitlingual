"""Measure how far the en1 and en2 embedding halves drift apart over training.

For a 2xvocab run trained with `en1en2_shared_embeddings_init=True`, row i of the first half and
row V+i of the second half start life IDENTICAL and see statistically identical token frequencies
(same corpus, different shard). Any divergence is drift, and this script tracks it per checkpoint.

Three things shape the metric choice:

  * The embedding norm itself grows substantially during training (0.99 -> 1.21 on exp256), so a
    raw L2 distance conflates "the halves moved apart" with "everything got bigger". Scale-free
    measures (relative L2, cosine distance) are reported alongside the raw L2.
  * A distance is meaningless without a scale, so every statistic is also computed over RANDOM
    UNRELATED en1 pairs. That is the "fully decoupled" reference: if en1/en2 drift ever
    approaches it, the two halves have stopped being related at all.
  * "Frequency dependence" is asked as "the first 8% of token ids", but id order is only a proxy
    for frequency (BPE assigns ids in merge order; Spearman(id, freq rank) = +0.68 here) and the
    first 8% of ids already covers ~69% of running text. So drift is ALSO bucketed by measured
    corpus frequency deciles, and correlated against Adam's exp_avg_sq -- the accumulated squared
    gradient per row, i.e. how much each embedding was actually updated.

Interpretation caveat: with weight tying and a full 2V-way softmax, EVERY row gets a gradient on
every step from the softmax denominator, whether or not its token appears in the batch. Rare and
even unseen tokens therefore drift too, driven by push-down gradient. The informative signal is
the drift RATE across deciles, not the fact that rare tokens move at all.

Usage:
  .venv/bin/python scripts/analyze_en1_en2_drift.py \
      --ckpt-dir /path/to/smollm2_360m_flex_curriculum_256_..._sameinit_... \
      --out-dir  /home/adamga/leshemg/adamga/eval_results/en1_en2_drift_exp256
"""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
import torch.nn.functional as F
from torch.distributed.checkpoint import FileSystemReader

sys.path.insert(0, str(Path(__file__).resolve().parent))

EMB_KEY = "tok_embeddings.weight"
EXP_AVG_SQ_KEY = "optimizer.state.tok_embeddings.weight.exp_avg_sq"


def load_tensor(step_dir: Path, key: str, shape, dtype=torch.float32) -> torch.Tensor:
    sd = {key: torch.empty(*shape, dtype=dtype)}
    dcp.load(sd, storage_reader=FileSystemReader(str(step_dir)), no_dist=True)
    return sd[key]


def has_key(step_dir: Path, key: str) -> bool:
    """Probe the checkpoint metadata rather than try/except around dcp.load.

    Necessary because dcp raises CheckpointException, which derives from BaseException, NOT
    Exception -- so `except Exception` silently fails to catch it and the whole run dies. The
    final checkpoint of a run is typically saved without optimizer state, so exp_avg_sq is
    genuinely absent at the last step.
    """
    return key in FileSystemReader(str(step_dir)).read_metadata().state_dict_metadata


def discover_steps(ckpt_dir: Path) -> list[int]:
    steps = []
    for d in ckpt_dir.glob("step-*"):
        tail = d.name[len("step-"):]
        if tail.isdigit() and d.is_dir():
            steps.append(int(tail))
    return sorted(steps)


def corpus_frequencies(tokenizer_path: str, n_docs: int, V: int) -> torch.Tensor:
    """Per-token corpus counts over the en1 half. Both halves see the same corpus, so this is the
    frequency of token i in en1 AND of token V+i in en2."""
    from tokenizers import Tokenizer
    from anchor_coverage_stats import iter_jsonl_docs, EN_ORIGINAL

    tok = Tokenizer.from_file(tokenizer_path)
    freq = Counter()
    batch = []
    for text in iter_jsonl_docs(EN_ORIGINAL, n_docs):
        batch.append(text)
        if len(batch) == 2000:
            for e in tok.encode_batch(batch, add_special_tokens=False):
                freq.update(e.ids)
            batch = []
    if batch:
        for e in tok.encode_batch(batch, add_special_tokens=False):
            freq.update(e.ids)
    counts = torch.zeros(V, dtype=torch.float64)
    for i, c in freq.items():
        if i < V:
            counts[i] = c
    return counts


def spearman(x: torch.Tensor, y: torch.Tensor) -> float:
    def rank(t):
        order = t.argsort()
        r = torch.empty_like(order, dtype=torch.float64)
        r[order] = torch.arange(len(t), dtype=torch.float64)
        return r
    rx, ry = rank(x.double()), rank(y.double())
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    return float((rx @ ry) / (rx.norm() * ry.norm()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--vocab-half", type=int, default=65536)
    ap.add_argument("--dim", type=int, default=960)
    ap.add_argument("--steps", type=int, nargs="*", default=None)
    ap.add_argument("--tokenizer", default="tests/assets/65k_paired/tokenizer.json")
    ap.add_argument("--freq-docs", type=int, default=12000)
    ap.add_argument("--first-pct", type=float, default=8.0, help="the 'first N%% of ids' bucket")
    ap.add_argument("--n-deciles", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()

    V, D = args.vocab_half, args.dim
    ckpt = Path(args.ckpt_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    steps = args.steps or discover_steps(ckpt)
    if not steps:
        raise SystemExit(f"no step-* directories under {ckpt}")
    print(f"checkpoints: {steps}")

    # --- frequency deciles over the en1 half ---
    print(f"counting corpus frequencies over {args.freq_docs:,} docs ...", flush=True)
    counts = corpus_frequencies(args.tokenizer, args.freq_docs, V)
    order = counts.argsort(descending=True)            # rank 0 = most frequent
    decile = torch.empty(V, dtype=torch.long)
    chunks = torch.chunk(order, args.n_deciles)
    for d, idx in enumerate(chunks):
        decile[idx] = d
    n_first = int(round(V * args.first_pct / 100))
    first_mask = torch.zeros(V, dtype=torch.bool)
    first_mask[:n_first] = True
    print(f"  decile 0 (most frequent) holds {(decile==0).sum().item():,} tokens covering "
          f"{100*counts[decile==0].sum()/counts.sum():.2f}% of corpus tokens")
    print(f"  first {args.first_pct}% of ids = {n_first:,} tokens covering "
          f"{100*counts[first_mask].sum()/counts.sum():.2f}% of corpus tokens")

    # unrelated-pair reference: a fixed random permutation, held constant across checkpoints
    g = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(V, generator=g)

    rows, decile_rows = [], []
    a0 = b0 = None
    for step in steps:
        print(f"\n--- step {step} ---", flush=True)
        emb = load_tensor(ckpt / f"step-{step}", EMB_KEY, (2 * V, D))
        assert emb.shape == (2 * V, D), emb.shape
        a, b = emb[:V], emb[V:]

        d_l2 = (a - b).norm(dim=1)
        na, nb = a.norm(dim=1), b.norm(dim=1)
        d_rel = d_l2 / (0.5 * (na + nb)).clamp(min=1e-12)
        d_cos = 1.0 - F.cosine_similarity(a, b, dim=1)

        # unrelated en1 pairs: same statistics, "fully decoupled" scale
        ref_l2 = (a - a[perm]).norm(dim=1)
        ref_cos = 1.0 - F.cosine_similarity(a, a[perm], dim=1)

        if a0 is None:
            a0, b0 = a.clone(), b.clone()
        move_a = (a - a0).norm(dim=1).mean().item()
        move_b = (b - b0).norm(dim=1).mean().item()

        if has_key(ckpt / f"step-{step}", EXP_AVG_SQ_KEY):
            eas = load_tensor(ckpt / f"step-{step}", EXP_AVG_SQ_KEY, (2 * V, D))
            upd = eas[:V].sum(dim=1).sqrt()
            rho_upd = spearman(d_l2, upd)
            del eas
        else:
            # The final checkpoint of a run is saved without optimizer state.
            print("  (no exp_avg_sq in this checkpoint -- final save omits optimizer state)")
            rho_upd = float("nan")

        rows.append({
            "step": step,
            "l2_mean": d_l2.mean().item(),
            "l2_max": d_l2.max().item(),
            "l2_median": d_l2.median().item(),
            f"l2_mean_first{int(args.first_pct)}pct": d_l2[first_mask].mean().item(),
            f"l2_mean_rest": d_l2[~first_mask].mean().item(),
            "l2_rel_mean": d_rel.mean().item(),
            "cos_dist_mean": d_cos.mean().item(),
            "cos_dist_max": d_cos.max().item(),
            "ref_l2_mean": ref_l2.mean().item(),
            "ref_cos_dist_mean": ref_cos.mean().item(),
            "norm_a_mean": na.mean().item(),
            "norm_b_mean": nb.mean().item(),
            "move_a_from_init": move_a,
            "move_b_from_init": move_b,
            "spearman_drift_vs_update": rho_upd,
            "spearman_drift_vs_freq": spearman(d_l2, counts.float()),
        })
        r = rows[-1]
        print(f"  l2 mean {r['l2_mean']:.4f} max {r['l2_max']:.4f} | rel {r['l2_rel_mean']:.4f} "
              f"| cos {r['cos_dist_mean']:.4f} | ref cos {r['ref_cos_dist_mean']:.4f}")

        for d in range(args.n_deciles):
            m = decile == d
            decile_rows.append({
                "step": step, "decile": d,
                "n_tokens": int(m.sum()),
                "pct_corpus": float(100 * counts[m].sum() / counts.sum()),
                "l2_mean": d_l2[m].mean().item(),
                "l2_rel_mean": d_rel[m].mean().item(),
                "cos_dist_mean": d_cos[m].mean().item(),
            })
        del emb, a, b

    with open(out / "drift_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(out / "drift_by_freq_decile.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(decile_rows[0]))
        w.writeheader()
        w.writerows(decile_rows)

    # --- markdown table (the deliverable) ---
    fp = f"l2_mean_first{int(args.first_pct)}pct"
    hdr = ["step", "l2_mean", "l2_max", fp, "l2_mean_rest", "l2_rel_mean",
           "cos_dist_mean", "ref_cos_dist_mean", "norm_a_mean", "spearman_drift_vs_freq"]
    md = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for r in rows:
        md.append("| " + " | ".join(
            f"{r[h]:.6g}" if isinstance(r[h], float) else str(r[h]) for h in hdr) + " |")
    table = "\n".join(md)
    print("\n" + table)
    (out / "drift_table.md").write_text(table + "\n")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        for d in range(args.n_deciles):
            xs = [r["step"] for r in decile_rows if r["decile"] == d]
            ys = [r["l2_rel_mean"] for r in decile_rows if r["decile"] == d]
            ax[0].plot(xs, ys, label=f"decile {d}", alpha=.85)
        ax[0].set_xlabel("step"); ax[0].set_ylabel("relative L2 drift")
        ax[0].set_title("en1/en2 drift by corpus-frequency decile (0 = most frequent)")
        ax[0].legend(fontsize=7, ncol=2)
        ax[1].plot([r["step"] for r in rows], [r["cos_dist_mean"] for r in rows], marker="o", label="en1 vs en2")
        ax[1].plot([r["step"] for r in rows], [r["ref_cos_dist_mean"] for r in rows], "--", label="unrelated pairs (ref)")
        ax[1].set_xlabel("step"); ax[1].set_ylabel("cosine distance"); ax[1].legend()
        ax[1].set_title("drift vs the fully-decoupled reference")
        fig.tight_layout(); fig.savefig(out / "drift.png", dpi=140)
        print(f"wrote {out/'drift.png'}")

    json.dump({"ckpt_dir": str(ckpt), "steps": steps, "vocab_half": V,
               "first_pct": args.first_pct, "freq_docs": args.freq_docs},
              open(out / "meta.json", "w"), indent=2)
    print(f"\nwrote {out}/drift_table.csv, drift_by_freq_decile.csv, drift_table.md")


if __name__ == "__main__":
    main()
