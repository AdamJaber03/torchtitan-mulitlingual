import os
import re
import time
import argparse
import concurrent.futures
import glob
import orjson

# ==========================================
# 1. GLOBALS (loaded once in the parent; Linux 'fork' shares them to workers copy-on-write)
# ==========================================

TRANSLATION_DICT = {}

# Devanagari word block. EXCLUDES danda (।) / double-danda (॥) -> left as punctuation.
HI_PATTERN = re.compile(r'([ऀ-ॣ०-ॿ꣠-ꣿ‌‍]+)')


def get_num_workers(default=32):
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or default

# ==========================================
# 2. CORE TRANSLATION LOGIC
# ==========================================

def translate_match(match):
    """Called for EVERY Devanagari match in a document."""
    raw_word = match.group(1)
    # Canonicalize exactly as during dictionary extraction (‌=ZWNJ, ‍=ZWJ)
    clean_word = raw_word.replace('‌', '').replace('‍', '')
    # Dict hit -> English; miss (rare/unseen word) -> keep the raw original word.
    return TRANSLATION_DICT.get(clean_word, raw_word)


def translate_file(in_filepath, out_dir):
    """Worker: read one chunk file, translate every doc, write same-named file to out_dir."""
    out_filepath = os.path.join(out_dir, os.path.basename(in_filepath))
    sub = HI_PATTERN.sub  # localize hot attribute lookups
    n = 0
    with open(in_filepath, 'rb') as f_in, open(out_filepath, 'wb') as f_out:
        for line in f_in:
            line = line.strip()
            if not line:
                continue
            try:
                doc = orjson.loads(line)
            except orjson.JSONDecodeError:
                continue
            original_text = doc.get("text", "")
            if not original_text:
                continue
            translated_text = sub(translate_match, original_text)
            trans_json = {"id": doc.get("id", ""), "url": doc.get("url", ""), "text": translated_text}
            f_out.write(orjson.dumps(trans_json) + b'\n')
            n += 1
    return os.path.basename(in_filepath), n

# ==========================================
# 3. MAIN
# ==========================================

def main():
    parser = argparse.ArgumentParser(description="Word-by-word Hindi->English translation via a 1-to-1 dictionary.")
    parser.add_argument("--in-dir", default="/home/adamga/leshemg/adamga/data/fineweb_hindi/original",
                        help="Always read the ORIGINAL corpus; re-run with a larger dict each refinement iter.")
    parser.add_argument("--out-dir", default="/home/adamga/leshemg/adamga/data/fineweb_hindi/translated_1to1map_wip")
    parser.add_argument("--dict", default="/home/adamga/leshemg/adamga/data/translations/top_hindi_translated_fineweb_1to1.json")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Loading dictionary from {args.dict}...")
    global TRANSLATION_DICT
    with open(args.dict, 'rb') as f:
        TRANSLATION_DICT = orjson.loads(f.read())
    print(f"Loaded {len(TRANSLATION_DICT):,} words into memory.")

    files = sorted(glob.glob(f"{args.in_dir}/*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No .jsonl chunks found in {args.in_dir}")

    workers = get_num_workers()
    print(f"Translating {len(files):,} chunk files across {workers} CPU cores...")

    start_time = time.time()
    total_docs = 0
    done = 0
    # Default 'fork' start method => workers inherit TRANSLATION_DICT via copy-on-write (no re-pickling).
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(translate_file, f, args.out_dir): f for f in files}
        for future in concurrent.futures.as_completed(futures):
            _, n = future.result()
            total_docs += n
            done += 1
            if done % 50 == 0:
                print(f"  {done:,}/{len(files):,} files done, {total_docs:,} docs translated...")

    mins = (time.time() - start_time) / 60
    print(f"\n✅ COMPLETE! {total_docs:,} documents translated in {mins:.2f} minutes.")
    print(f"Translated saved to: {args.out_dir}")


if __name__ == "__main__":
    main()
