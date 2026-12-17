"""Training + validation LM loss for exp203 (en1/en2, 2x vocab, 4.6k steps), exp205 (English only, 4.6k steps)
and exp207 (English only, 2.3k steps). Reads local wandb .wandb files.
Run: .venv/bin/python scripts/plot_loss_203_205_207.py  -> outputs/loss_curves/loss_203_205_207.{png,pdf}"""
import json, glob
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from wandb.sdk.internal import datastore
from wandb.proto import wandb_internal_pb2 as pb
B = "/home/adamga/leshemg/adamga/torchtitan_outputs/tb/"
RUNS = {"203": "20260712-1021/wandb/run-20260712_102116-cyznxcyz",
        "205": "20260712-0206/wandb/run-20260712_020622-ug600sxs",
        "207": "20260712-2238/wandb/run-20260712_223843-33xqvm5u"}
TOK = 768 * 2048 / 1e9  # B tokens per step
def hist(r):
    ds = datastore.DataStore(); ds.open_for_scan(glob.glob(B + r + "/*.wandb")[0]); rows = []
    while (d := ds.scan_data()) is not None:
        rec = pb.Record(); rec.ParseFromString(d)
        if rec.WhichOneof("record_type") == "history":
            rows.append({i.key or "/".join(i.nested_key): json.loads(i.value_json) for i in rec.history.item})
    return rows
def series(rows, key):
    p = sorted((r["_step"], r[key]) for r in rows if key in r)
    return np.array([a for a, _ in p]) * TOK, np.array([b for _, b in p])
H = {k: hist(v) for k, v in RUNS.items()}
C = {"203": "#257de0", "205": "#f47230", "207": "#00b894"}
LAB = {"203": "exp203  en1/en2 (2× vocab), 4.6k steps", "205": "exp205  English only, 4.6k steps", "207": "exp207  English only, 2.3k steps"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for k in RUNS:
    x, y = series(H[k], "loss_metrics/global_avg_loss")
    ema = np.empty_like(y); ema[0] = y[0]
    for i in range(1, len(y)): ema[i] = 0.9 * ema[i - 1] + 0.1 * y[i]
    axs[0].plot(x, y, color=C[k], lw=0.8, alpha=0.25); axs[0].plot(x, ema, color=C[k], lw=2, label=LAB[k])
    vk = ["validation_metrics/english1/loss", "validation_metrics/english2/loss"] if k == "203" else ["validation_metrics/english/loss"]
    for j, key in enumerate(vk):
        x, y = series(H[k], key); x, y = x[1:], y[1:]  # drop step-1 point (loss ~11)
        lab = LAB[k] + (" — english1" if key.endswith("english1/loss") else " — english2" if "english2" in key else "")
        axs[1].plot(x, y, color=C[k], lw=2, ls="--" if j else "-", marker="o", ms=4, label=lab)
        print(f"{lab:55s} final val {y[-1]:.4f} @ {x[-1]:.2f}B")
    print(f"{LAB[k]:55s} final train EMA {ema[-1]:.4f}")
for ax, t in zip(axs, ["Training loss (EMA 0.9; raw faint)", "Validation loss (English, fineweb-edu, held-out @20M)"]):
    ax.set_title(t, color=INK, fontsize=11, loc="left"); ax.set_xlabel("training tokens (B, all languages)")
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axs[0].set_ylabel("cross-entropy (nats/token)"); axs[0].set_ylim(2.75, 4.2)
axs[0].legend(frameon=False, fontsize=8.5, labelcolor=INK); axs[1].legend(frameon=False, fontsize=8.5, labelcolor=INK)
fig.tight_layout()
for ext in ("png", "pdf"): fig.savefig(f"outputs/loss_curves/loss_203_205_207.{ext}", dpi=200)
