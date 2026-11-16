import os
# IMPORTANT: /home is 100% full on this cluster, so redirect ALL HuggingFace caches to the
# group filesystem (768TB free) BEFORE importing anything HF. Override by exporting HF_HOME yourself.
os.environ.setdefault("HF_HOME", "/home/adamga/leshemg/adamga/hf_home")
os.makedirs(os.environ["HF_HOME"], exist_ok=True)

import time
import math
import shutil
import argparse
import concurrent.futures
import orjson
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, list_repo_files

# ==========================================
# CONFIGURATION
# ==========================================
REPO = "KathirKs/fineweb-edu-hindi"
LANG_CODE = "hi"
DECLARED_DOCS = 164_489_837          # from dataset metadata
AVG_DOCS_PER_SHARD = 451_895         # 164.49M / 364 shards

OUTPUT_BASE_DIR = "/home/adamga/leshemg/adamga/data/fineweb_hindi/"
SAVE_DIR = os.path.join(OUTPUT_BASE_DIR, "original")
# Transient parquet downloads. On Slurm, point this at the node-local SSD ($TMPDIR, ~557G, fast)
# via HINDI_STAGING_DIR to avoid hammering NFS during download; falls back to the group FS.
STAGING_DIR = os.environ.get("HINDI_STAGING_DIR", os.path.join(OUTPUT_BASE_DIR, "_parquet_staging"))

# ==========================================
# WORKER: download one parquet shard -> JSONL, then delete the parquet
# ==========================================

def _convert_parquet_to_jsonl(local, out_path):
    """Stream row-groups (bounded memory) -> JSONL, atomically. Returns #docs written."""
    n = 0
    tmp_path = out_path + ".tmp"
    try:
        pf = pq.ParquetFile(local)
        cols = [c for c in ("text", "uuid") if c in pf.schema_arrow.names]
        with open(tmp_path, "wb") as f:
            for batch in pf.iter_batches(batch_size=10_000, columns=cols):
                d = batch.to_pydict()
                texts = d.get("text", [])
                uuids = d.get("uuid", [""] * len(texts))
                for t, u in zip(texts, uuids):
                    if not t:
                        continue
                    f.write(orjson.dumps({"id": u or "", "url": "", "text": t, "language": LANG_CODE}) + b"\n")
                    n += 1
        os.replace(tmp_path, out_path)  # atomic: only a complete file lands in SAVE_DIR
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    return n


def process_shard(args):
    shard_idx, shard_path = args
    out_path = os.path.join(SAVE_DIR, f"shard_{shard_idx:04d}.jsonl")

    # Resume-safe: skip shards already converted.
    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        return shard_idx, shard_path, -1  # -1 => skipped (already present)

    # Robust against transient HF rate-limits/network blips: retry with backoff so ONE bad shard
    # never aborts the whole run. A persistent failure returns -2 and is reported (rerun resumes it).
    last_err = None
    for attempt in range(6):
        local = None
        try:
            local = hf_hub_download(REPO, shard_path, repo_type="dataset", local_dir=STAGING_DIR)
            n = _convert_parquet_to_jsonl(local, out_path)
            return shard_idx, shard_path, n
        except Exception as e:  # noqa: BLE001 - we deliberately keep going
            last_err = e
            time.sleep(min(90, 10 * (attempt + 1)))
        finally:
            if local and os.path.exists(local):
                try:
                    os.remove(local)  # keep footprint ~1x the JSONL, not 2x
                except OSError:
                    pass

    print(f"  !! FAILED shard {shard_idx} ({shard_path}) after retries: {type(last_err).__name__}: {last_err}",
          flush=True)
    return shard_idx, shard_path, -2  # -2 => failed

# ==========================================
# MAIN
# ==========================================

def main():
    parser = argparse.ArgumentParser(description="Parallel sharded download of KathirKs/fineweb-edu-hindi -> JSONL.")
    parser.add_argument("--target-docs", type=int, default=80_000_000)
    parser.add_argument("--workers", type=int, default=24,
                        help="Parallel shard downloaders. Network-bound; each holds ~1 shard in flight.")
    args = parser.parse_args()

    os.makedirs(SAVE_DIR, exist_ok=True)
    os.makedirs(STAGING_DIR, exist_ok=True)

    print("Listing parquet shards...", flush=True)
    files = [f for f in list_repo_files(REPO, repo_type="dataset") if f.endswith(".parquet")]
    files.sort()  # deterministic "first N" order (by CC snapshot)

    n_shards = min(len(files), math.ceil(args.target_docs / AVG_DOCS_PER_SHARD))
    shards = list(enumerate(files[:n_shards]))
    print(f"Downloading first {n_shards}/{len(files)} shards (~{args.target_docs:,} docs) "
          f"with {args.workers} workers...", flush=True)

    start = time.time()
    total_docs = 0
    done = 0
    failed = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for shard_idx, shard_path, n in ex.map(process_shard, shards):
            done += 1
            if n == -1:
                tag = "skip(exists)"
            elif n == -2:
                tag = "FAILED"
                failed.append((shard_idx, shard_path))
            else:
                tag = f"{n:,} docs"
                total_docs += n
            elapsed = time.time() - start
            rate = total_docs / elapsed if elapsed > 0 else 0
            print(f"[{done:>3}/{n_shards}] {os.path.basename(shard_path):40s} {tag:>14}  "
                  f"| cumulative {total_docs:,} docs, {rate:,.0f} docs/s, {elapsed/60:.1f} min",
                  flush=True)

    # Clean the (now-empty) staging dir.
    shutil.rmtree(STAGING_DIR, ignore_errors=True)

    mins = (time.time() - start) / 60
    print(f"\n✅ COMPLETE! {total_docs:,} documents saved across {n_shards - len(failed)} shard files in {mins:.1f} min.")
    print(f"Data saved to: {SAVE_DIR}")
    if failed:
        print(f"\n⚠️  {len(failed)} shards FAILED (re-run this script to resume them):")
        for idx, path in failed:
            print(f"   shard {idx}: {path}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
