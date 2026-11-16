import os
# /home is 100% full on this cluster: redirect HuggingFace caches (incl. the ~64GB Qwen model
# download) to the group filesystem. Runs in every spawned worker too. Override via HF_HOME export.
os.environ.setdefault("HF_HOME", "/home/adamga/leshemg/adamga/hf_home")
os.makedirs(os.environ["HF_HOME"], exist_ok=True)

import json
import re
import math
import argparse
import multiprocessing as mp
from collections import Counter
import concurrent.futures
import glob
import orjson

# ==========================================
# 0. HINDI (DEVANAGARI) REGEX
# ==========================================
# Captures a Devanagari word block. Includes letters, all matras/signs, vocalic vowels,
# Devanagari digits, Devanagari Extended, and ZWNJ/ZWJ (conjunct controls).
# DELIBERATELY EXCLUDES danda U+0964 (।) and double-danda U+0965 (॥) -> handled as punctuation.
HI_PATTERN_STR = r'([ऀ-ॣ०-ॿ꣠-ꣿ‌‍]+)'

# A token that is NOTHING but combining marks (matras / anusvara / virama / nukta etc.)
# is a phantom diacritic and must be dropped. Real words contain a base letter outside this set.
PURE_DIACRITIC_STR = r'^[ऀ-ः़ा-्॑-ॗॢॣ]+$'

DOCS_PER_FILE_ESTIMATE = 451_895  # one shard file ≈ 164.49M docs / 364 shards (download writes per-shard)


def get_num_workers(default=32):
    """Use exactly the cores allocated to this process (respects the Slurm cgroup)."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or default

# ==========================================
# 1. CPU DATA EXTRACTION  (per-file parallelism: each worker owns one whole chunk file)
# ==========================================

def count_file(filepath):
    """Worker: stream one JSONL chunk file and return a Counter of clean Hindi unigrams."""
    hi_pattern = re.compile(HI_PATTERN_STR)
    pure_diacritic_pattern = re.compile(PURE_DIACRITIC_STR)
    local_counter = Counter()

    with open(filepath, 'rb') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                text = orjson.loads(line).get("text", "")
            except orjson.JSONDecodeError:
                continue
            if not text:
                continue

            raw_words = hi_pattern.findall(text)
            clean_words = []
            for w in raw_words:
                # Strip invisible conjunct-control characters for a canonical key (‌=ZWNJ, ‍=ZWJ)
                w = w.replace('‌', '').replace('‍', '')
                if w and not pure_diacritic_pattern.fullmatch(w):
                    clean_words.append(w)
            local_counter.update(clean_words)

    return local_counter


def get_top_words_local(input_dir, num_docs=10_000_000, top_k=50_000_000):
    files = sorted(glob.glob(f"{input_dir}/*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No .jsonl chunks found in {input_dir}")

    # Respect --num-docs approximately by capping the number of chunk files scanned.
    max_files = max(1, math.ceil(num_docs / DOCS_PER_FILE_ESTIMATE))
    files = files[:max_files]

    workers = get_num_workers()
    print(f"Scanning {len(files):,} chunk files from {input_dir} across {workers} CPU cores...")

    global_counter = Counter()
    done = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
        for local_counter in executor.map(count_file, files, chunksize=1):
            global_counter.update(local_counter)
            done += 1
            if done % 100 == 0:
                print(f"  merged {done:,}/{len(files):,} files... ({len(global_counter):,} unique words so far)")

    print(f"Found {len(global_counter):,} unique Hindi unigrams. Extracting top-{top_k:,}...")
    return [w for w, c in global_counter.most_common(top_k)]

# ==========================================
# 2. DATA PARALLEL GPU TRANSLATION (vLLM, one engine per GPU)
# ==========================================

def vllm_worker(gpu_id, words_chunk, return_dict):
    """Boots a single vLLM engine on a specific GPU. NON-daemonic process."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    from vllm import LLM, SamplingParams

    print(f"[GPU {gpu_id}] Booting Qwen 32B...")
    # SPEED: prefix caching reuses the KV of the long shared system+few-shot prefix across every
    # prompt (only the final word differs); a small max_model_len frees memory for larger batches.
    llm = LLM(
        model="Qwen/Qwen2.5-32B-Instruct",
        tensor_parallel_size=1,
        enable_prefix_caching=True,
        max_model_len=1024,
        gpu_memory_utilization=0.92,
    )

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=15,
        stop=["<|im_end|>", "\n"]
    )

    print(f"[GPU {gpu_id}] Formatting {len(words_chunk)} prompts...")
    prompts = [
        f"<|im_start|>system\n"
        f"You are a strict Hindi (Devanagari) to English dictionary. Output ONLY the English equivalent. NO Chinese. NO meta-text. NO explanations.\n"
        f"RULES:\n"
        f"1. Provide the exact literal English translation.\n"
        f"2. As a last resort, only if there's absolutely no english meaning available, provide ONLY the English transliteration.\n"
        f"3. Provide ONLY ONE primary meaning, even for pronouns/conjunctions.\n"
        f"4. Output strictly the English letters. No prefixes like 'transliteration:', no Hindi letters, no punctuation.\n"
        f"<|im_end|>\n"
        # --- FEW SHOT EXAMPLES TO LOCK THE OUTPUT FORMAT ---
        f"<|im_start|>user\nऔर<|im_end|>\n<|im_start|>assistant\nand<|im_end|>\n"
        f"<|im_start|>user\nएक<|im_end|>\n<|im_start|>assistant\none<|im_end|>\n"
        f"<|im_start|>user\nकिताब<|im_end|>\n<|im_start|>assistant\nbook<|im_end|>\n"
        f"<|im_start|>user\nपानी<|im_end|>\n<|im_start|>assistant\nwater<|im_end|>\n"
        f"<|im_start|>user\nभारत<|im_end|>\n<|im_start|>assistant\nindia<|im_end|>\n"
        f"<|im_start|>user\nकंप्यूटर<|im_end|>\n<|im_start|>assistant\ncomputer<|im_end|>\n"
        f"<|im_start|>user\nरोहन<|im_end|>\n<|im_start|>assistant\nrohan<|im_end|>\n"
        # --- ACTUAL TARGET WORD ---
        f"<|im_start|>user\n{word}<|im_end|>\n<|im_start|>assistant\n"
        for word in words_chunk
    ]

    print(f"[GPU {gpu_id}] Starting batch generation...")
    outputs = llm.generate(prompts, sampling_params)

    translation_dict = {}
    for i, output in enumerate(outputs):
        orig_word = words_chunk[i]
        english_word = output.outputs[0].text.strip().lower()
        translation_dict[orig_word] = english_word

    return_dict[gpu_id] = translation_dict


def batch_translate_multigpu(word_list, num_gpus=8):
    print(f"\nDistributing {len(word_list):,} words across {num_gpus} GPUs...")
    chunk_size = math.ceil(len(word_list) / num_gpus)
    chunks = [word_list[i: i + chunk_size] for i in range(0, len(word_list), chunk_size)]

    manager = mp.Manager()
    return_dict = manager.dict()
    processes = []
    for gpu_id, chunk in enumerate(chunks):
        p = mp.Process(target=vllm_worker, args=(gpu_id, chunk, return_dict), daemon=False)
        processes.append(p)
        p.start()
    for p in processes:
        p.join()

    final_dict = {}
    for local_dict in return_dict.values():
        final_dict.update(local_dict)
    return final_dict

# ==========================================
# 3. MAIN EXECUTION
# ==========================================

def main():
    parser = argparse.ArgumentParser(description="Build a high-frequency Hindi->English dictionary.")
    parser.add_argument("--input-dir", default="/home/adamga/leshemg/adamga/data/fineweb_hindi/original",
                        help="Directory of JSONL chunks to mine words from. Iter 1: 'original'. "
                             "Refinement iters: the latest 'translated_1to1map_wip' to mine residual Hindi.")
    parser.add_argument("--num-docs", type=int, default=10_000_000,
                        help="Approx #docs to scan for vocabulary (capped by chunk-file count). "
                             "Frequency saturates, so this can be much smaller than the corpus you translate.")
    parser.add_argument("--top-k", type=int, default=50_000_000,
                        help="Keep the top-K most frequent unigrams.")
    parser.add_argument("--num-gpus", type=int, default=8)
    parser.add_argument("--out", default="/home/adamga/leshemg/adamga/data/translations/top_hindi_translated_fineweb.json",
                        help="Where to write the raw (non-deduped) Hindi->English dictionary.")
    parser.add_argument("--merge-into", default=None,
                        help="Optional existing raw dict to accumulate into (refinement iterations). "
                             "New translations are unioned on top of it before saving to --out.")
    args = parser.parse_args()

    # 1. CPU Phase: per-file streaming & regex extraction
    top_hi_phrases = get_top_words_local(
        input_dir=args.input_dir,
        num_docs=args.num_docs,
        top_k=args.top_k,
    )
    print(f"\nExtracted {len(top_hi_phrases):,} unique words to translate.")

    # 2. GPU Phase: Multi-GPU translation
    hi_to_en_dict = batch_translate_multigpu(top_hi_phrases, num_gpus=args.num_gpus)

    # 2.5 Optional merge with an existing cumulative dict (refinement iterations)
    if args.merge_into and os.path.exists(args.merge_into):
        print(f"Merging into existing dictionary at {args.merge_into}...")
        with open(args.merge_into, "rb") as f:
            existing = orjson.loads(f.read())
        existing.update(hi_to_en_dict)  # new (residual) words add to / refresh coverage
        hi_to_en_dict = existing
        print(f"Cumulative dictionary now has {len(hi_to_en_dict):,} entries.")

    # 3. Save
    print("\nSaving results to JSON...")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(hi_to_en_dict, f, ensure_ascii=False, indent=4)
    print(f"Process complete! Dictionary saved to {args.out}")


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
