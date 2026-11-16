"""
Resume EN download from chunk 1116 (first 27,875,000 docs already saved).
AR is fully complete -- this only touches the en-original directory.

Loads only the tail zip shards so we skip ~130 files instead of 27.8M docs.
"""
import os
import re
import time
import zipfile
import concurrent.futures
import orjson
from huggingface_hub import list_repo_files, hf_hub_download

CHUNK_SIZE          = 25_000
ALREADY_SAVED_DOCS  = 1115 * CHUNK_SIZE   # 27,875,000
TOTAL_DOCS          = 30_000_000
REMAINING_DOCS      = TOTAL_DOCS - ALREADY_SAVED_DOCS  # 2,125,000
START_CHUNK         = 1116
REPO_ID             = "kaust-generative-ai/fineweb-edu-ar"
HF_HOME             = "/home/adamga/leshemg/adamga/hf_home"

EN_DIR = "/home/adamga/leshemg/adamga/data/fineweb_translated/en-original"
os.makedirs(EN_DIR, exist_ok=True)

# --- Resolve tail shard list ---
print("Listing EN zip files from HF hub (metadata only)...")
all_en_files = [
    f for f in list_repo_files(REPO_ID, repo_type="dataset")
    if re.match(r"en/train/chunk_\d+_\d+\.zip", f)
]

def sort_key(path):
    m = re.match(r"en/train/chunk_(\d+)_(\d+)\.zip", path)
    return (int(m.group(1)), int(m.group(2)))

all_en_files.sort(key=sort_key)
n_files = len(all_en_files)
print(f"Found {n_files} EN zip files")

approx_docs_per_file = TOTAL_DOCS // n_files
# Start 10 files before naive estimate so we only do a small in-memory skip
start_file_idx = max(0, ALREADY_SAVED_DOCS // approx_docs_per_file - 10)
within_file_skip = max(0, ALREADY_SAVED_DOCS - start_file_idx * approx_docs_per_file)

tail_files = all_en_files[start_file_idx:]
print(f"Will download {len(tail_files)} shards (index {start_file_idx}-{n_files-1}), "
      f"then skip {within_file_skip:,} docs within first shard")


def iter_shard(repo_file_path):
    """Download one zip shard and yield its docs."""
    local = hf_hub_download(
        REPO_ID, filename=repo_file_path, repo_type="dataset",
        cache_dir=os.path.join(HF_HOME, "hub"),
    )
    with zipfile.ZipFile(local) as zf:
        for name in sorted(zf.namelist()):
            with zf.open(name) as fp:
                for line in fp:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        yield orjson.loads(line)
                    except Exception:
                        continue


def stream_from_shards(shard_paths, skip_first_n=0):
    """Stream docs from an ordered list of shard paths, skipping the first skip_first_n."""
    skipped = 0
    for shard_path in shard_paths:
        for doc in iter_shard(shard_path):
            if skipped < skip_first_n:
                skipped += 1
                continue
            yield doc


def process_and_save_chunk(chunk_id, docs_chunk, save_dir):
    filepath = os.path.join(save_dir, f"chunk_{chunk_id:04d}.jsonl")
    with open(filepath, "wb") as f:
        for doc in docs_chunk:
            text = doc.get("text", "")
            if not text:
                continue
            obj = {"id": doc.get("id", ""), "url": doc.get("url", ""), "text": text}
            f.write(orjson.dumps(obj) + b"\n")
    return chunk_id, len(docs_chunk)


def main():
    cpu_cores = 32
    print(f"Resuming from chunk {START_CHUNK}, {REMAINING_DOCS:,} docs left, {cpu_cores} cores.")
    start = time.time()

    doc_stream = stream_from_shards(tail_files, skip_first_n=within_file_skip)

    with concurrent.futures.ProcessPoolExecutor(max_workers=cpu_cores) as executor:
        futures       = []
        current_chunk = []
        docs_read     = 0
        chunk_counter = START_CHUNK

        for doc in doc_stream:
            if docs_read >= REMAINING_DOCS:
                break
            current_chunk.append(doc)
            docs_read += 1

            if len(current_chunk) >= CHUNK_SIZE:
                futures.append(executor.submit(
                    process_and_save_chunk, chunk_counter, current_chunk, EN_DIR
                ))
                if (chunk_counter - START_CHUNK + 1) % 10 == 0:
                    print(f"Dispatched {docs_read:,} / {REMAINING_DOCS:,} documents...")
                current_chunk = []
                chunk_counter += 1

        if current_chunk:
            futures.append(executor.submit(
                process_and_save_chunk, chunk_counter, current_chunk, EN_DIR
            ))

        print(f"\nFinished reading {docs_read:,} docs. Waiting for workers...")
        completed = 0
        for future in concurrent.futures.as_completed(futures):
            _, n = future.result()
            completed += n
            if completed % 250_000 == 0:
                print(f"Saved {completed:,} / {REMAINING_DOCS:,} ...")

    mins = (time.time() - start) / 60
    print(f"\nDone! {completed:,} docs saved in {mins:.1f} min.")
    print(f"EN dir now has chunks 0001 - {chunk_counter:04d}")


if __name__ == "__main__":
    main()
