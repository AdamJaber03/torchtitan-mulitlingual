"""Inference FLOPs per byte by the SpaceByte paper's accounting (arXiv:2404.14408,
Appendix A.1, Tables 5-6), for every spacebyte flavor and the smollm2_360m baseline.

    FLOPs/token = 2 m + 2 L (2 W D)          m: non-embedding params incl. the de-embedding
    FLOPs/byte  = FLOPs/token / bytes-per-token

A level above the bytes runs on its slots, so its FLOPs are scaled by slots / bytes
(the paper's T_global / T). Training FLOPs/byte = 3 x inference FLOPs/byte; with a fixed
training-FLOP budget, bytes trained = budget / (3 x FLOPs/byte).

    uv run python scripts/spacebyte_paper_flops.py
"""

from torchtitan.models.llama3 import llama3_configs
from torchtitan.models.spacebyte import spacebyte_configs

BYTES_PER_TOKEN = 4.648  # 65k_paired on English FineWeb-Edu, incl. EOS
BPE_SEQ_LEN = 2048
BYTE_SEQ_LEN = 9472
STEPS = 2300  # baseline training steps (spacebyte config_registry._EN_STEPS)


def _block_params(dim: int, layer) -> int:
    att, ffn = layer.attention, layer.feed_forward
    head_dim = dim // att.n_heads
    kv = att.n_kv_heads or att.n_heads
    return 2 * dim * dim + 2 * dim * kv * head_dim + 3 * dim * ffn.hidden_dim


def baseline_flops_per_byte(name: str = "smollm2_360m") -> tuple[float, int]:
    cfg = llama3_configs[name]
    m = cfg.n_layers * _block_params(cfg.dim, cfg.layer) + cfg.dim * cfg.vocab_size
    per_token = 2 * m + 2 * cfg.n_layers * 2 * BPE_SEQ_LEN * cfg.dim
    return per_token / BYTES_PER_TOKEN, m


def spacebyte_flops_per_byte(cfg, seq_len: int = BYTE_SEQ_LEN) -> tuple[float, int, list]:
    total, params, parts = 0.0, 0, []
    for k, lv in enumerate(cfg.levels):
        n = lv.n_pre + lv.n_post
        length = seq_len if k == 0 else lv.max_len
        m = n * _block_params(lv.dim, lv.layer) + (lv.dim * cfg.vocab_size if k == 0 else 0)
        window = min(lv.attn_window or length, length)
        flops = (2 * m + 2 * n * 2 * window * lv.dim) * length / seq_len
        total, params = total + flops, params + m
        parts.append(flops)
    return total, params, parts


def main() -> None:
    base, base_m = baseline_flops_per_byte()
    print(f"{'model':28s} {'FLOPs/byte':>11s} {'vs base':>8s} {'params m':>9s} "
          f"{'per-level FLOPs/byte':>24s} {'steps @ equal FLOPs':>20s}")
    print(f"{'smollm2_360m (BPE)':28s} {base / 1e6:10.0f}M {1:8.3f} {base_m / 1e6:8.0f}M "
          f"{'':>24s} {STEPS:20d}")
    for name, cfg in spacebyte_configs.items():
        if name.startswith("debug"):
            continue
        f, m, parts = spacebyte_flops_per_byte(cfg)
        levels = " + ".join(f"{p / 1e6:.0f}M" for p in parts)
        print(f"{name:28s} {f / 1e6:10.0f}M {f / base:8.3f} {m / 1e6:8.0f}M "
              f"{levels:>24s} {round(STEPS * base / f):20d}")


if __name__ == "__main__":
    main()
