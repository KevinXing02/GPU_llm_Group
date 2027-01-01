"""Figures of A4_Report.ipynb. Data is read from results/ (or, if not there, from the folder of this script)."""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
BLUE, ORANGE, INK, MUTED, GRID, GRAY = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6", "#a8a8a8"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": INK, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.dpi": 160})


def _data(name):
    p = HERE / "results" / name
    return p if p.exists() else HERE / name


def _done(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.show()


def _ops(name):
    o = pd.read_csv(_data(name))
    return o.groupby("op").self_ms.sum() / o.step.nunique()


def speedup():
    b = pd.read_csv(_data("bench_final.csv"))
    med = b.groupby("tag").median_ms.median()
    names = {"a1": "A1 (FP32)", "a4_cast": "A4, separate casts", "a4": "A4, fused casts"}
    fig, ax = plt.subplots(figsize=(8, 2.4))
    for i, (tag, label) in enumerate(names.items()):
        ax.barh(i, med[tag], color=GRAY if tag == "a1" else BLUE, height=0.6)
        ax.text(med[tag] + 15, i, f"{med[tag]:.1f} ms  ({med['a1'] / med[tag]:.2f}x)", va="center")
    ax.set_yticks(range(3), names.values())
    ax.invert_yaxis()
    ax.set_xlim(0, 1700)
    ax.set_xlabel("step time (ms), SM clock 585 MHz, median of 5 rounds")
    _done(fig, "fig1_speedup")


def breakdown():
    files = {"A1 (FP32)": "a1_events_ops.csv", "A4, separate casts*": "a4_cast_events_ops.csv",
             "A4, fused casts": "a4_events_ops.csv"}
    cats = [("GEMM", BLUE), ("FP32 to FP16 casts", ORANGE), ("everything else", GRAY)]
    fig, ax = plt.subplots(figsize=(8, 2.6))
    for i, (label, f) in enumerate(files.items()):
        g = _ops(f)
        gemm = g[g.index.str.contains("sgemm")].sum()
        cast = g[g.index.str.contains("a4 cast")].sum()
        left = 0
        for (cat, color), v in zip(cats, [gemm, cast, g.sum() - gemm - cast]):
            ax.barh(i, v, left=left, color=color, height=0.6, edgecolor="white", linewidth=2,
                    label=cat if i == 0 else None)
            if v > 30:
                ax.text(left + v / 2, i, f"{v:.0f}", ha="center", va="center", color="white")
            left += v
        ax.text(left + 15, i, f"{left:.0f} ms", va="center")
    ax.set_yticks(range(3), files.keys())
    ax.invert_yaxis()
    ax.set_xlim(0, 1400)
    ax.set_xlabel("GPU time per step (ms), CUDA events, clock not locked")
    ax.legend(loc="lower right")
    _done(fig, "fig2_breakdown")


def gemm_groups():
    a1, a4 = _ops("a1_events_ops.csv"), _ops("a4_events_ops.csv")

    def group(op):
        if "sgemm" not in op:
            return None
        if op.startswith("attention"):
            return "attention (causal blocks)"
        if "50304" in op:
            return "logits (vocabulary 50304)"
        if "3072" in op:
            return "MLP (768 x 3072)"
        if "2304" in op:
            return "QKV projection (768 x 2304)"
        return "output projection (768 x 768)"

    t = pd.DataFrame({"A1 FP32": a1.groupby(group).sum(), "A4 FP16": a4.groupby(group).sum()})
    t = t.sort_values("A1 FP32", ascending=False)
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.barh(y - 0.2, t["A1 FP32"], 0.36, color=GRAY, label="A1 FP32")
    ax.barh(y + 0.2, t["A4 FP16"], 0.36, color=BLUE, label="A4 FP16")
    for i, (a, b) in enumerate(t.values):
        ax.text(a + 6, i, f"{a / b:.1f}x faster", va="center")
    ax.set_yticks(y, t.index)
    ax.invert_yaxis()
    ax.set_xlim(0, t.values.max() * 1.22)
    ax.set_xlabel("GEMM time per step (ms)")
    ax.legend(loc="lower right")
    _done(fig, "fig3_gemm_groups")


def _stats(scale):
    text = _data(f"a4_accuracy_A4_STATS1_LOSS_SCALE_INIT{scale}.0f.txt").read_text()
    return [float(x) for x in re.findall(r"flushed to zero \d+ \(([\d.]+) %\)", text)]


def underflow():
    fig, ax = plt.subplots(figsize=(8, 3))
    for scale, color in [(1024, ORANGE), (65536, BLUE)]:
        v = _stats(scale)
        ax.plot(range(len(v)), v, color=color, lw=2, marker="o", ms=5, label=f"loss scale {scale}")
    ax.set_xlabel("training step (10-step accuracy test)")
    ax.set_ylabel("gradient values flushed to 0 (%)")
    ax.set_ylim(0)
    ax.grid(axis="y", color=GRID)
    ax.legend()
    _done(fig, "fig4_underflow")


def gradient_error():
    def errors(f):
        return {m[0]: float(m[1]) for m in re.findall(r"^(\w+)\s+rel_l2 ([\d.e+-]+)", _data(f).read_text(), re.M)}
    fp32, fp16 = errors("a4_accuracy_A4_FP160.txt"), errors("a4_accuracy.txt")
    names = [n for n in fp16 if n != "logits"]
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.scatter([fp32[n] for n in names], y, color=GRAY, s=40, label="FP32 control")
    ax.scatter([fp16[n] for n in names], y, color=BLUE, s=40, label="A4 FP16")
    ax.set_xscale("log")
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.grid(axis="y", color=GRID)
    ax.set_xlabel("relative L2 error of each gradient tensor against PyTorch (step 0)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=2)
    _done(fig, "fig5_gradient_error")


def loss_curves():
    runs = [("a1", "A1 FP32", GRAY, 3), ("a4_ls1024", "A4, loss scale 1024", ORANGE, 1.5),
            ("a4", "A4, loss scale 65536", BLUE, 1.5)]
    d = {}
    for tag, *_ in runs:
        s = pd.read_csv(_data(f"{tag}_clean_steps.csv"))
        d[tag] = s[s.warmup == 0].set_index("step").loss
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    for tag, label, color, lw in runs:
        ax.plot(d[tag].rolling(10).mean(), color=color, lw=lw, label=label)
        if tag != "a1":
            bx.plot((d[tag] - d["a1"]).rolling(10).mean(), color=color, lw=2, label=label)
    ax.set_ylabel("training loss\n(10-step mean)")
    ax.legend()
    bx.axhline(0, color=GRAY, lw=1)
    bx.set_ylabel("loss minus A1\n(10-step mean)")
    bx.set_xlabel("training step")
    _done(fig, "fig6_loss")
