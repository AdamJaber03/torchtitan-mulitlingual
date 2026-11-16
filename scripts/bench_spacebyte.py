"""Single-GPU train-step benchmark: hierarchical byte/word flavors vs smollm2_360m.

Measures what "same speed" actually means for pretraining: bytes of corpus processed
per second in a full train step (plan/mask build + forward + backward + AdamW), with
per-block torch.compile and bf16 autocast like the trainer, on real FineWeb-Edu text.
The BPE baseline is converted to bytes/s with its measured bytes/token on that text.

    uv run python scripts/bench_spacebyte.py --rows 8 --steps 30
    uv run python scripts/bench_spacebyte.py --only spacebyte_360m --rows 16
"""

import argparse
import dataclasses
import json
import time
import types

import torch
import torch.nn.functional as F

from torchtitan.models.llama3 import llama3_configs
from torchtitan.models.spacebyte import bytes_words, spacebyte_configs
from torchtitan.models.spacebyte.model import log_plan_stats
from torchtitan.tools.logging import init_logger

SHARD = "/home/adamga/leshemg/adamga/data/fineweb_translated/en-original/chunk_0600.jsonl"
BPE = "/home/adamga/torchtitan/tests/assets/65k_paired/tokenizer.json"


def load_rows(rows: int, n_batches: int, byte_len: int, tok_len: int):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(BPE)
    need_bytes = rows * n_batches * byte_len
    need_toks = rows * n_batches * tok_len
    bbuf, tbuf, text_bytes, n_tok = [], [], 0, 0
    with open(SHARD) as f:
        for line in f:
            text = json.loads(line)["text"]
            if not text.strip():
                continue
            raw = text.encode("utf-8")
            ids = tok.encode(text, add_special_tokens=False).ids
            text_bytes += len(raw) + 1
            n_tok += len(ids) + 1
            bbuf.extend(raw)
            bbuf.append(255)
            tbuf.extend(ids)
            tbuf.append(0)
            if len(bbuf) > need_bytes and len(tbuf) > need_toks:
                break
    b = torch.tensor(bbuf[: need_bytes + 1])
    t = torch.tensor(tbuf[: need_toks + 1])
    mk = lambda x, L: (x[:-1].view(n_batches, rows, L), x[1:].view(n_batches, rows, L))
    return mk(b, byte_len), mk(t, tok_len), text_bytes / n_tok


def candidates(seq_len: int, word_len: int):
    kw = dict(seq_len=seq_len, word_len=word_len)
    c = {
        "w32_b576x3+3": bytes_words(byte_dim=576, byte_layers=(3, 3), word_dim=960, word_layers=32, **kw),
        "w28_b576x4+4": bytes_words(byte_dim=576, byte_layers=(4, 4), word_dim=960, word_layers=28, **kw),
        "w24_b576x5+5": bytes_words(byte_dim=576, byte_layers=(5, 5), word_dim=960, word_layers=24, **kw),
        "w32_b384x6+6": bytes_words(byte_dim=384, byte_layers=(6, 6), word_dim=960, word_layers=32, **kw),
        "w16_b576x8+8": bytes_words(byte_dim=576, byte_layers=(8, 8), word_dim=960, word_layers=16, **kw),
    }
    c.update({k: v for k, v in spacebyte_configs.items() if not k.startswith("debug")})
    return c


def build(cfg, seq_len: int, compile_blocks: bool):
    cfg = dataclasses.replace(cfg, rope=dataclasses.replace(cfg.rope, max_seq_len=seq_len))
    if hasattr(cfg, "validate"):
        cfg.validate(seq_len)
    model = cfg.build().cuda()
    with torch.no_grad():
        model.init_weights(buffer_device=torch.device("cuda"))
    if compile_blocks:
        for key, block in model.layers.named_children():
            model.layers.register_module(key, torch.compile(block, fullgraph=True))
    return cfg, model


def run(name, cfg, data, seq_len, eos_id, steps, warmup, bytes_per_pos, compile_blocks):
    inputs, labels = data
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    cfg, model = build(cfg, seq_len, compile_blocks)
    nparams, flops = cfg.get_nparams_and_flops(model, seq_len)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.1, fused=True)
    tokenizer = types.SimpleNamespace(eos_id=eos_id)
    static_mem = torch.cuda.memory_allocated()
    plan_t, losses = 0.0, []
    for step in range(warmup + steps):
        if step == warmup:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0, plan_t = time.perf_counter(), 0.0
        x = inputs[step % len(inputs)].cuda(non_blocking=True)
        y = labels[step % len(labels)].cuda(non_blocking=True)
        tp = time.perf_counter()
        plan = model.get_attention_masks(x, tokenizer)
        if step >= warmup and step % 10 == 0:
            torch.cuda.synchronize()
        plan_t += time.perf_counter() - tp
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x, attention_masks=plan)["output"]
            loss = F.cross_entropy(logits.flatten(0, 1).float(), y.flatten(), reduction="sum") / y.numel()
        del logits
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(loss.detach())
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / steps
    rows = inputs.shape[1]
    if step == warmup + steps - 1 and isinstance(plan, dict) and "n_units" in plan:
        log_plan_stats(plan, [lv.max_len for lv in cfg.levels])
    res = dict(
        name=name,
        params_M=nparams / 1e6,
        flops_per_byte_M=flops / bytes_per_pos / 1e6,
        step_ms=dt * 1e3,
        plan_ms=plan_t / steps * 1e3,
        kbytes_per_s=rows * seq_len * bytes_per_pos / dt / 1e3,
        peak_GB=torch.cuda.max_memory_allocated() / 2**30,
        GB_per_row=(torch.cuda.max_memory_allocated() - static_mem) / rows / 2**30,
        loss_first=losses[0].item(),
        loss_last=losses[-1].item(),
    )
    del model, opt, plan
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=9472)
    ap.add_argument("--word-len", type=int, default=1728)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    init_logger()
    torch.set_float32_matmul_precision("high")
    byte_data, tok_data, bytes_per_token = load_rows(a.rows, 6, a.seq_len, 2048)
    print(f"gpu={torch.cuda.get_device_name()} rows={a.rows} bytes/token={bytes_per_token:.3f}", flush=True)

    jobs = [("smollm2_360m (BPE)", llama3_configs["smollm2_360m"], tok_data, 2048, 0, bytes_per_token)]
    jobs += [(n, c, byte_data, a.seq_len, 255, 1.0) for n, c in candidates(a.seq_len, a.word_len).items()]
    results = []
    for name, cfg, data, seq_len, eos, bpp in jobs:
        if a.only and not any(o in name for o in a.only):
            continue
        try:
            r = run(name, cfg, data, seq_len, eos, a.steps, a.warmup, bpp, not a.no_compile)
        except torch.OutOfMemoryError:
            print(f"{name}: OOM at rows={a.rows}", flush=True)
            torch.cuda.empty_cache()
            continue
        results.append(r)
        print(json.dumps(r), flush=True)

    base = next((r for r in results if "BPE" in r["name"]), None)
    print(f"\n{'model':<22}{'params':>8}{'MFLOP/B':>9}{'step ms':>9}{'plan ms':>9}{'kB/s':>8}{'vs base':>9}{'GB/row':>8}{'peak GB':>9}")
    for r in results:
        rel = f"{r['kbytes_per_s'] / base['kbytes_per_s']:.2f}x" if base else "-"
        print(f"{r['name']:<22}{r['params_M']:>7.0f}M{r['flops_per_byte_M']:>9.0f}{r['step_ms']:>9.0f}{r['plan_ms']:>9.1f}{r['kbytes_per_s']:>8.0f}{rel:>9}{r['GB_per_row']:>8.2f}{r['peak_GB']:>9.1f}")
    if a.out:
        json.dump(results, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
