#!/usr/bin/env python3
"""English validation-loss curves for the The-CoLab 7B models -> /home/adamga/figures.

The translated-ar runs log TWO English validation series at the same steps (they
diverge by ~0.13 nats), so those are split out and drawn as solid/dashed in one hue.
"""

import collections
import csv
import os

os.environ.setdefault("HF_HOME", "/home/adamga/leshemg/adamga/hf_home")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from huggingface_hub import hf_hub_download

OUT = "/home/adamga/figures"
C = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a"}

FIGS = [
    ("figure1_en_val_loss_134k", "English validation loss - 134k runs", [
        ("The-CoLab/llama3-7b-en-ar-134k", "en-ar-134k", "blue"),
        ("The-CoLab/llama3-7b-en-translated-ar-134k", "en-translated-ar-134k", "orange"),
    ]),
    ("figure2_en_val_loss_v2", "English validation loss - v2 runs", [
        ("The-CoLab/llama3-7b-en-ar-v2", "en-ar-v2", "blue"),
        ("The-CoLab/llama3-7b-en-translated-ar-134k-v2", "en-translated-ar-134k-v2", "orange"),
        ("The-CoLab/llama3-7b-en-anchored-ar-v2", "en-anchored-ar-v2", "aqua"),
    ]),
    ("figure3_en_val_loss_ru", "English validation loss - Russian runs", [
        ("The-CoLab/llama3-7b-en-ru-v2", "en-ru-v2", "blue"),
        ("The-CoLab/llama3-7b-en-translated-ru", "en-translated-ru", "orange"),
    ]),
]


def branches(repo):
    """Return [(suffix, steps, losses)] - two entries when the file logs a doubled series."""
    p = hf_hub_download(repo, "training_curves/val_loss.csv")
    byst = collections.defaultdict(list)
    for r in csv.DictReader(open(p)):
        if r["lang"] == "en" and r["val_loss"].strip():
            byst[int(r["step"])].append(float(r["val_loss"]))
    steps = sorted(byst)
    n_dup = sum(1 for s in steps if len(byst[s]) > 1)

    if n_dup <= 5:  # incidental restart overlap, not a parallel series
        return [("", steps, [byst[s][0] for s in steps])]

    a, b = ([], []), ([], [])
    for s in steps:
        v = byst[s]
        if len(v) > 1:
            a[0].append(s); a[1].append(v[0])
            b[0].append(s); b[1].append(v[1])
        else:
            # single value: attach to whichever branch it continues
            da = abs(v[0] - a[1][-1]) if a[1] else float("inf")
            db = abs(v[0] - b[1][-1]) if b[1] else float("inf")
            (a if da <= db else b)[0].append(s)
            (a if da <= db else b)[1].append(v[0])
    return [(" (series 1)", a[0], a[1]), (" (series 2)", b[0], b[1])]


def main():
    os.makedirs(OUT, exist_ok=True)
    for fname, title, models in FIGS:
        data = []
        for repo, lbl, hue in models:
            for i, (suffix, xs, ys) in enumerate(branches(repo)):
                data.append((lbl + suffix, xs, ys, C[hue], "--" if i else "-"))

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5))
        for lbl, xs, ys, col, ls in data:
            for ax in (ax1, ax2):
                ax.plot(xs, ys, lw=1.8, ls=ls, color=col, label=lbl,
                        marker="o", ms=2.5, mew=0, alpha=0.95)

        ax1.set_yscale("log")
        ax1.yaxis.set_major_formatter(ScalarFormatter())
        ax1.yaxis.set_minor_formatter(ScalarFormatter())
        ax1.set_title("full run", fontsize=11)
        ax1.set_ylabel("English validation loss (nats/token)")

        allx = [x for _, xs, _, _, _ in data for x in xs]
        lo = 0.4 * max(allx)
        tail = [v for _, xs, ys, _, _ in data for x, v in zip(xs, ys) if x >= lo]
        pad = 0.06 * ((max(tail) - min(tail)) or 0.1)
        ax2.set_xlim(lo, max(allx) * 1.02)
        ax2.set_ylim(min(tail) - pad, max(tail) + pad)
        ax2.set_title("converged region (zoom)", fontsize=11)

        for ax in (ax1, ax2):
            ax.set_xlabel("training step")
            ax.grid(alpha=0.25, lw=0.6)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        ax1.legend(frameon=False, fontsize=8.5, loc="upper right")

        fig.suptitle(title, fontsize=13, y=1.0)
        fig.tight_layout()
        path = os.path.join(OUT, fname + ".png")
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {path}")
        for lbl, xs, ys, _, _ in data:
            print(f"    {lbl:<34} n={len(xs):<4} final={ys[-1]:.4f}  min={min(ys):.4f}")


if __name__ == "__main__":
    main()
