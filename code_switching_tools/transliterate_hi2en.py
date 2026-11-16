import os
import glob
import re
import orjson
import concurrent.futures
import argparse
from unidecode import unidecode

# 1. The Hindi (Devanagari) matcher. EXCLUDES danda (।) / double-danda (॥) -> converted to '.' below.
HI_PATTERN = re.compile(r'([ऀ-ॣ०-ॿ꣠-ꣿ‌‍]+)')

# 2. Strict English matcher: anything that is NOT standard ASCII. After we convert Devanagari
#    words via unidecode and map danda->'.', nothing non-ASCII is worth keeping.
NON_ENGLISH_PATTERN = re.compile(r'[^\x00-\x7F]+')


def get_num_workers(default=32):
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or default


def transliterate_match(match):
    """Takes a Devanagari match and forces it into ASCII (preserves numbers: २०२०->2020)."""
    raw_word = match.group(1)
    clean_word = raw_word.replace('‌', '').replace('‍', '')  # ZWNJ / ZWJ
    return unidecode(clean_word)


def clean_file(filepath, out_dir, strict_english):
    """Read a chunk, transliterate any leftover Devanagari, apply strict mode, save."""
    out_filepath = os.path.join(out_dir, os.path.basename(filepath))
    processed_docs = 0
    sub = HI_PATTERN.sub

    with open(filepath, 'rb') as f_in, open(out_filepath, 'wb') as f_out:
        for line in f_in:
            line = line.strip()
            if not line:
                continue
            try:
                doc = orjson.loads(line)
            except orjson.JSONDecodeError:
                continue

            text = doc.get("text", "")
            if not text:
                continue

            # STEP 1: Transliterate any remaining Hindi words to ASCII
            cleaned_text = sub(transliterate_match, text)

            # STEP 1.5: Convert Devanagari punctuation to English equivalents
            cleaned_text = cleaned_text.replace('।', '.').replace('॥', '.').replace('॰', '.')

            # STEP 2: Optional scorched-earth mode -> delete any surviving non-ASCII char
            if strict_english:
                cleaned_text = NON_ENGLISH_PATTERN.sub(' ', cleaned_text)
                cleaned_text = re.sub(r'\s+', ' ', cleaned_text).strip()

            doc["text"] = cleaned_text
            f_out.write(orjson.dumps(doc) + b'\n')
            processed_docs += 1

    return processed_docs


def main():
    parser = argparse.ArgumentParser(description="Final cleanup + transliteration of translated Hindi documents.")
    parser.add_argument("--in-dir", default="/home/adamga/leshemg/adamga/data/fineweb_hindi/translated_1to1map_wip")
    parser.add_argument("--out-dir", default="/home/adamga/leshemg/adamga/data/fineweb_hindi/translated_1to1map")
    parser.add_argument("--strict-english", action="store_true",
                        help="Physically delete ANY remaining non-ASCII characters from the final text.")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    files = sorted(glob.glob(f"{args.in_dir}/*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No .jsonl chunks found in {args.in_dir}")

    print(f"Found {len(files)} files to clean.")
    if args.strict_english:
        print("⚠️  STRICT ENGLISH MODE ACTIVE: All non-ASCII characters will be deleted.")

    workers = get_num_workers()
    print(f"Spinning up {workers} CPU cores...")

    total_docs = 0
    done = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(clean_file, f, args.out_dir, args.strict_english): f for f in files}
        for future in concurrent.futures.as_completed(futures):
            total_docs += future.result()
            done += 1
            if done % 50 == 0:
                print(f"  {done:,}/{len(files):,} files done, {total_docs:,} docs cleaned...")

    print(f"\n✅ COMPLETE! {total_docs:,} documents finalized.")
    print(f"Output saved to: {args.out_dir}")


if __name__ == "__main__":
    main()
