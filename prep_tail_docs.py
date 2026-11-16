#!/usr/bin/env python3
"""Fetch the last shard of each fineweb-edu-ar config and write out the final N documents.

The local jsonl corpus under fineweb_translated/ holds 30M documents; the HF dataset holds
189,405,457. Taking documents from the very end of the HF stream therefore puts them well
outside anything the models could have trained on.

HF resolves the data files lexicographically, so the last shard is chunk_9_9.zip.
"""

import io
import json
import os
import sys
import zipfile

os.environ.setdefault("HF_HOME", "/home/adamga/leshemg/adamga/hf_home")

from huggingface_hub import hf_hub_download

REPO = "kaust-generative-ai/fineweb-edu-ar"
OUT_DIR = "/home/adamga/leshemg/adamga/data/eval_tail"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 5000


def load_records(path):
    """Yield dicts from the shard, whatever container it uses."""
    if not zipfile.is_zipfile(path):
        with open(path, encoding="utf-8") as f:
            return [json.loads(l) for l in f if l.strip()]
    recs = []
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        print(f"    zip members: {names[:5]}{' ...' if len(names) > 5 else ''}")
        for n in names:
            with z.open(n) as f:
                data = io.TextIOWrapper(f, encoding="utf-8")
                for line in data:
                    line = line.strip()
                    if line:
                        recs.append(json.loads(line))
    return recs


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for cfg in ["ar", "en"]:
        fn = f"{cfg}/train/chunk_9_9.zip"
        print(f"downloading {fn} ...", flush=True)
        path = hf_hub_download(REPO, fn, repo_type="dataset")
        print(f"  -> {path} ({os.path.getsize(path) / 1e6:.0f} MB)", flush=True)

        recs = load_records(path)
        print(f"  {len(recs):,} records in shard", flush=True)
        tail = recs[-N:]

        out = os.path.join(OUT_DIR, f"tail{N // 1000}k_{cfg}.jsonl")
        with open(out, "w", encoding="utf-8") as f:
            for r in tail:
                text = r.get("text", "")
                f.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
        nchars = sum(len(r.get("text", "")) for r in tail)
        print(f"  wrote {len(tail):,} docs -> {out}  ({nchars:,} chars, "
              f"{nchars / max(len(tail), 1):.0f} chars/doc)\n", flush=True)


if __name__ == "__main__":
    main()
