#!/usr/bin/env python3
"""Reproduce the TRAINING-TIME validation loss condition: packed 2048-token blocks.

eval_doc_perplexity.py scores each document independently, restarting context at every document.
Training validation instead concatenates documents (EOS-separated) into a continuous stream and
cuts it into seq_len blocks, so almost every token is predicted with a full seq_len of left
context. That difference inflates per-document scoring's loss, because the opening tokens of
every document are predicted nearly cold.

This script measures the packed number so it can be compared directly against
wandb's validation_metrics/<lang>/loss.

  python packed_val_loss.py --model <path> --docs <jsonl> --tokenizer <tok.json> [--seq-len 2048]
"""
import argparse, json, time

EOS_ID = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--docs", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--n-docs", type=int, default=10000)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--label", default="")
    a = ap.parse_args()

    import torch
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM
    from transformers.utils import logging as hf_logging
    hf_logging.disable_progress_bar()

    tok = Tokenizer.from_file(a.tokenizer)
    texts = []
    with open(a.docs, encoding="utf-8") as f:
        for line in f:
            if len(texts) >= a.n_docs:
                break
            t = json.loads(line).get("text", "")
            if t.strip():
                texts.append(t)

    # Pack: every document contributes its tokens followed by EOS, concatenated end to end.
    stream = []
    for i in range(0, len(texts), 1000):
        for e in tok.encode_batch(texts[i:i + 1000], add_special_tokens=False):
            stream.extend(e.ids)
            stream.append(EOS_ID)

    model = AutoModelForCausalLM.from_pretrained(
        a.model, dtype=getattr(torch, a.dtype), low_cpu_mem_usage=True).to("cuda").eval()

    L = a.seq_len
    nblocks = len(stream) // L
    tot_nll, tot_tok, t0 = 0.0, 0, time.time()
    for b in range(nblocks):
        ids = stream[b * L:(b + 1) * L]
        x = torch.tensor([ids], device="cuda")
        with torch.no_grad():
            logits = model(x).logits[0]
        # predict tokens 1..L-1 from 0..L-2, exactly as the training loss does within a block
        lp = torch.log_softmax(logits[:-1].float(), dim=-1)
        tgt = x[0, 1:]
        tot_nll += -lp.gather(-1, tgt[:, None]).squeeze(-1).double().sum().item()
        tot_tok += int(tgt.numel())
        if (b + 1) % 200 == 0:
            print(f"    {b+1}/{nblocks} blocks ({time.time()-t0:.0f}s)", flush=True)

    print(f"\n{a.label or a.model}")
    print(f"  documents packed      {len(texts):,}")
    print(f"  stream tokens         {len(stream):,}   blocks of {L}: {nblocks:,}")
    print(f"  PACKED loss (nats/token) {tot_nll/tot_tok:.4f}")
    print(f"  perplexity               {__import__('math').exp(tot_nll/tot_tok):.4f}")


if __name__ == "__main__":
    main()
