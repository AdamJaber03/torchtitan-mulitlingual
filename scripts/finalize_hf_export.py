"""Make a convert_to_hf output directory actually loadable: write config.json, copy the tokenizer.

convert_to_hf.py writes only model.safetensors (its config.json block is commented out), so the
output directory cannot be loaded by transformers or lm-eval as-is. This derives config.json
from the SAME model flavor the checkpoint was trained with, so the two cannot drift apart.

The field that matters most is rope_scaling. These models train with torchtitan's
RoPE(scaling="llama"), i.e. Llama-3 low/high-frequency scaling with factor 8.0 over an
original context of 8192. Omitting it would leave HF using unscaled RoPE, so inference would
use different position encodings than training -- degrading every eval number with nothing in
the logs to indicate why. torchtitan's formula in models/common/rope.py matches transformers'
_compute_llama3_parameters exactly, so the two are interchangeable once declared.

tie_word_embeddings is False on purpose: Llama3StateDictAdapter.to_hf always emits an explicit
lm_head.weight (a clone of the embedding under tying), so both tensors are present in the file
and HF must not re-tie them.

Usage:
  .venv/bin/python scripts/finalize_hf_export.py \
      --hf-dir  .../step-4600-hf \
      --flavor  gemma1280_baseline_tied \
      --tokenizer /home/adamga/leshemg/adamga/data/frozen_anchor/gemma3_ar_en
"""
import argparse
import json
import shutil
from pathlib import Path

from torchtitan.models.llama3 import llama3_configs

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")


def build_config(flavor: str) -> dict:
    c = llama3_configs[flavor]
    attn, rope = c.layer.attention, c.rope

    cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": c.dim,
        "intermediate_size": c.layer.feed_forward.hidden_dim,
        "num_hidden_layers": c.n_layers,
        "num_attention_heads": attn.n_heads,
        "num_key_value_heads": attn.n_kv_heads,
        "vocab_size": c.vocab_size,
        "max_position_embeddings": rope.max_seq_len,
        "rope_theta": float(rope.theta),
        "rms_norm_eps": getattr(c, "norm_eps", None) or getattr(c.layer, "norm_eps", 1e-5),
        "hidden_act": "silu",
        "initializer_range": 0.02,
        # Both embed_tokens and lm_head are written explicitly by the state dict adapter.
        "tie_word_embeddings": False,
        "use_cache": True,
        "torch_dtype": "float32",
        # scripts/prune_bpe_tokenizer.py forces EOS to id 0; there is no BOS.
        "bos_token_id": None,
        "eos_token_id": 0,
        "pretraining_tp": 1,
    }

    if rope.scaling == "llama":
        cfg["rope_scaling"] = {
            "rope_type": "llama3",
            "factor": float(rope.scaling_factor),
            "low_freq_factor": float(rope.low_freq_factor),
            "high_freq_factor": float(rope.high_freq_factor),
            "original_max_position_embeddings": int(rope.original_max_position_embeddings),
        }
    elif rope.scaling != "none":
        raise SystemExit(
            f"rope scaling {rope.scaling!r} has no vetted HF equivalent here; add one before "
            "exporting, do not silently drop it"
        )

    return cfg


def verify_rope(out_dir: Path, flavor: str, atol: float = 1e-6) -> None:
    """Prove the exported config reproduces the frequencies the model actually trained with.

    transformers logs "original_max_position_embeddings must be less than
    max_position_embeddings" for these configs (8192 > 2048) because it assumes rope_scaling
    means context EXTENSION. Here it does not -- 8192 is just a constant in the Llama-3
    frequency formula, and the model genuinely trained at 2048. As of transformers 5.5.4 the
    message is advisory and the scaling is still applied, which this check confirms. If a
    future version starts enforcing it, HF would silently fall back to unscaled RoPE and every
    eval number would quietly degrade -- so fail loudly here instead of finding out later.
    """
    import torch

    try:
        from transformers import AutoConfig
        from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
    except ImportError:
        print("\n[rope] transformers not available -- skipping verification")
        return

    rope = llama3_configs[flavor].rope.build()
    # cache is complex [max_seq, dim/2]; the angle at position 1 IS the per-dim frequency
    trained = torch.angle(rope.cache[1]).float()

    hf_cfg = AutoConfig.from_pretrained(out_dir)
    rope_type = (getattr(hf_cfg, "rope_scaling", None) or {}).get("rope_type", "default")
    inv_freq, _ = ROPE_INIT_FUNCTIONS[rope_type](hf_cfg, device="cpu")
    inv_freq = inv_freq.float()

    unscaled = 1.0 / (
        float(rope.config.theta)
        ** (torch.arange(0, rope.config.dim, 2).float() / rope.config.dim)
    )

    d_trained = (inv_freq - trained).abs().max().item()
    d_unscaled = (inv_freq - unscaled).abs().max().item()
    print(f"\n[rope] rope_type={rope_type}  max|HF-trained|={d_trained:.2e}  "
          f"max|HF-unscaled|={d_unscaled:.2e}")
    if d_trained > atol:
        raise SystemExit(
            "[rope] FAIL: the exported config does NOT reproduce the training frequencies"
            + (" -- transformers fell back to unscaled RoPE" if d_unscaled <= atol else "")
        )
    print("[rope] exported config reproduces the training frequencies  OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-dir", required=True, help="a convert_to_hf output directory")
    ap.add_argument("--flavor", required=True, help="the model flavor it was trained with")
    ap.add_argument("--tokenizer", required=True, help="tokenizer asset dir (hf_assets_path)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing config.json")
    args = ap.parse_args()

    out = Path(args.hf_dir)
    if not (out / "model.safetensors").exists() and not list(out.glob("*.safetensors")):
        raise SystemExit(f"{out} has no safetensors -- is this a convert_to_hf output dir?")

    cfg = build_config(args.flavor)
    cfg_path = out / "config.json"
    if cfg_path.exists() and not args.force:
        raise SystemExit(f"{cfg_path} already exists (use --force to overwrite)")
    cfg_path.write_text(json.dumps(cfg, indent=2))
    print(f"wrote {cfg_path}")
    print(json.dumps(cfg, indent=2))

    src = Path(args.tokenizer)
    for name in TOKENIZER_FILES:
        if (src / name).exists():
            shutil.copy2(src / name, out / name)
            print(f"copied {name}")
        elif name != "special_tokens_map.json":
            raise SystemExit(f"required tokenizer file missing: {src / name}")

    # Sanity: the checkpoint's vocab must match the tokenizer's, or every eval is garbage.
    tok_spec = json.loads((src / "tokenizer.json").read_text())
    tok_v = len(tok_spec["model"]["vocab"])
    if tok_v != cfg["vocab_size"]:
        print(f"\nWARNING: tokenizer vocab {tok_v:,} != config vocab_size {cfg['vocab_size']:,}")
        print("  (added_tokens outside model.vocab can explain a small difference)")
    else:
        print(f"\nvocab check: tokenizer {tok_v:,} == config {cfg['vocab_size']:,}  OK")

    verify_rope(out, args.flavor)

    print(f"\n{out} is now loadable:")
    print(f'  lm_eval --model hf --model_args pretrained="{out}" ...')


if __name__ == "__main__":
    main()
