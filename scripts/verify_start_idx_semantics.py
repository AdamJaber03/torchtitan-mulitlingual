"""Settle what `start_idx` actually means, using the REAL dataloader under REAL ranks.

Builds a synthetic corpus of uniquely-identifiable documents, registers it in DATASETS, then
runs the production HuggingFaceTextDataLoader under torchrun with dp_world_size=8 and
num_workers=3 -- the same shape the 360M configs use. Every rank records which documents it
actually saw; rank 0 aggregates and reports how many of the low-id documents were skipped.

The competing hypotheses for `start_idx = S` with 24 shards (8 ranks x 3 workers):

  A  total skipped = S // 24        (the divide-then-distribute reading)
  B  total skipped = S              (start_idx means literal document count)

Documents are skipped BEFORE the shuffle, so the skipped set is a prefix in file order,
i.e. the lowest ids. Counting missing ids in [0, S) separates A from B cleanly.

Run:
  torchrun --nproc_per_node=8 scripts/verify_start_idx_semantics.py --start-idx 2400
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

import torch
import torch.distributed as dist

REPO = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, REPO)

from datasets import load_dataset  # noqa: E402

from torchtitan.components.tokenizer import HuggingFaceTokenizer  # noqa: E402
from torchtitan.hf_datasets import text_datasets as td  # noqa: E402

CORPUS = "/home/adamga/leshemg/adamga/data/eval_tail/skipverify"
TOKENIZER = "/home/adamga/torchtitan/tests/assets/65k_en1.0_ru1.0"
N_FILES, PER_FILE = 24, 500
N_DOCS = N_FILES * PER_FILE
MARK = re.compile(r"MK(\d{6})")


def build_corpus():
    Path(CORPUS).mkdir(parents=True, exist_ok=True)
    if len(list(Path(CORPUS).glob("*.jsonl"))) == N_FILES:
        return
    filler = " ".join(["lorem ipsum dolor sit amet consectetur"] * 3)
    for f in range(N_FILES):
        with open(f"{CORPUS}/chunk_{f:04d}.jsonl", "w") as fh:
            for i in range(PER_FILE):
                fh.write(json.dumps({"text": f"MK{f * PER_FILE + i:06d} {filler}"}) + "\n")


def _synth_loader(path, start_idx, split="train"):
    """Mirrors the fineweb2-hq branch of _load_dataset exactly: skip, then shuffle."""
    ld = load_dataset("json", data_dir=path, split="train", streaming=True)
    ld = ld.skip(start_idx) if start_idx > 0 else ld
    return ld.shuffle(seed=42, buffer_size=20_000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-idx", type=int, default=2400)
    ap.add_argument("--num-workers", type=int, default=3)
    ap.add_argument("--max-batches", type=int, default=400)
    ap.add_argument("--out", default="/home/adamga/leshemg/adamga/eval_results/skipverify")
    args = ap.parse_args()

    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    if rank == 0:
        build_corpus()
        Path(args.out).mkdir(parents=True, exist_ok=True)
    dist.barrier()

    td.DATASETS["synthetic-skipverify"] = td.DatasetConfig(
        path=CORPUS, loader=_synth_loader, sample_processor=td._process_c4_text,
    )

    tok = HuggingFaceTokenizer.Config().build(tokenizer_path=TOKENIZER)
    # infinite=True + a fixed batch budget: relying on exhaustion hangs, and looping is
    # harmless here since a rank can only ever re-see documents from its own shard, which is
    # exactly the set we want to enumerate. The budget is ~12x the per-rank data, so coverage
    # is complete well before it runs out.
    cfg = td.HuggingFaceTextDataLoader.Config(
        num_workers=args.num_workers,
        infinite=True,
        eos_token_id=0,
        stages=[{"steps": 10_000, "sources": [
            {"name": "synthetic-skipverify", "weight": 1.0, "start_idx": args.start_idx}]}],
    )
    dl = cfg.build(dp_world_size=world, dp_rank=rank, tokenizer=tok,
                   seq_len=2048, local_batch_size=1)

    seen, n_batches, stable = set(), 0, 0
    for batch in dl:
        ids = batch[0]["input"] if isinstance(batch, (list, tuple)) else batch["input"]
        # This tokenizer.json carries no byte-level decoder, so .decode() returns tokens
        # joined by spaces with Ġ word-boundary markers ("M K 000 123 Ġl ore m"). Undo that
        # to recover the literal text before matching markers.
        raw = tok.tokenizer.decode(ids.flatten().tolist())
        text = raw.replace(" ", "").replace("Ġ", " ")
        before = len(seen)
        seen.update(int(m) for m in MARK.findall(text))
        n_batches += 1
        stable = stable + 1 if len(seen) == before else 0
        if n_batches % 25 == 0:
            print(f"[rank {rank}] batch {n_batches} seen={len(seen)}", flush=True)
        if stable >= 60 or n_batches >= args.max_batches:   # coverage saturated
            break
    Path(f"{args.out}/rank{rank}.json").write_text(json.dumps(sorted(seen)))
    print(f"[rank {rank}] DONE batches={n_batches} distinct_docs={len(seen)}", flush=True)
    dist.barrier()

    if rank == 0:
        allseen = set()
        for r in range(world):
            allseen.update(json.loads(Path(f"{args.out}/rank{r}.json").read_text()))
        S = args.start_idx
        shards = world * args.num_workers
        missing_lo = [i for i in range(S) if i not in allseen]
        print("\n" + "=" * 74)
        print(f"  REAL dataloader | dp_world_size={world} num_workers={args.num_workers} "
              f"-> {shards} shards | start_idx={S}")
        print("=" * 74)
        print(f"  corpus documents                     {N_DOCS}")
        print(f"  distinct documents actually seen      {len(allseen)}")
        print(f"  documents NOT seen                    {N_DOCS - len(allseen)}")
        print(f"  of ids [0,{S}) missing (the skipped prefix)  {len(missing_lo)}")
        print("-" * 74)
        print(f"  hypothesis A  total skipped = S//{shards} = {S // shards}")
        print(f"  hypothesis B  total skipped = S       = {S}")
        print("-" * 74)
        if missing_lo:
            print(f"  highest missing low id: {max(missing_lo)}   lowest: {min(missing_lo)}")
        print("=" * 74)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
