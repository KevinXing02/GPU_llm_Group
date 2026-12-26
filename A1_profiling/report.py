"""Turn the CSV files of one profiling run into figures and a short SUMMARY. usage: report.py <dir> <tag>"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

out, tag = Path(sys.argv[1]), sys.argv[2]
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
T4_PEAK = 8.1  # TFLOPS FP32: 2560 cores x 2 FLOP x 1.59 GHz boost
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": INK, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False})

name, B, T, n = (out / f"{tag}_config.txt").read_text().split("\n")[:4]
clean = pd.read_csv(out / f"{tag}_clean_steps.csv").query("warmup == 0")
ev = pd.read_csv(out / f"{tag}_events_steps.csv").query("warmup == 0")
ops = pd.read_csv(out / f"{tag}_events_ops.csv")
clocks = pd.read_csv(out / f"{tag}_clocks.csv", skipinitialspace=True)
clocks.columns = ["mhz", "watt", "temp", "util"]
clocks = clocks.apply(pd.to_numeric, errors="coerce")
busy = clocks[clocks.util > 90]


def category(op):
    if op.startswith("matmul_forward"):
        return "GEMM: linear forward"
    if ">sgemm" in op:
        return "GEMM: linear backward" if op.startswith("matmul") else "GEMM: attention"
    return {"matmul_backward": "Bias gradient", "attention_forward": "Attention softmax + permute",
            "attention_backward": "Attention softmax + permute",
            "layernorm_forward": "LayerNorm", "layernorm_backward": "LayerNorm",
            "gelu_forward": "GELU", "gelu_backward": "GELU", "residual_forward": "Residual add",
            "encoder_forward": "Embedding", "encoder_backward": "Embedding",
            "fused_classifier3": "Softmax + loss", "gpt2_update": "AdamW"}.get(op, "Idle, copies, zero-grad")


# median over steps for every operation; shares are relative to the sum, so they add up to 100 %
med = ops.groupby("op").agg(calls=("calls", "first"), ms=("self_ms", "median"), gflop=("gflop", "first")).reset_index()
med["cat"] = med.op.map(category)
cat = med.groupby("cat").ms.sum().sort_values()
share = cat / cat.sum()
gemm = share[share.index.str.startswith("GEMM")].sum()


def barh(ax, labels, values, colors, texts):
    ax.barh(labels, values, height=0.62, color=colors)
    for i, (v, t) in enumerate(zip(values, texts)):
        ax.text(v, i, " " + t, va="center", fontsize=9)
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


# Fig 1: where the time goes
fig, ax = plt.subplots(figsize=(8, 4.4))
is_gemm = cat.index.str.startswith("GEMM")
barh(ax, cat.index, share * 100, [BLUE if g else ORANGE for g in is_gemm],
     [f"{s:.1%}  ({v:.1f} ms)" for s, v in zip(share, cat)])
ax.set_xlim(0, share.max() * 125)
ax.set_xlabel("Share of step GPU time (%)")
ax.set_title(f"GEMMs take {gemm:.0%} of a training step ({name}, B={B}, T={T}, FP32)", loc="left", fontsize=11)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, ORANGE)], labels=["GEMM", "Other"],
          frameon=False, loc="lower right")
fig.savefig(out / f"{tag}_fig1_breakdown.png", dpi=160, bbox_inches="tight")

# Fig 2: how efficient every GEMM shape is
g = med[med.gflop > 0].copy()
g["tflops"] = g.gflop / g.ms
g = g.sort_values("tflops")
is_t4 = "T4" in name
fig, ax = plt.subplots(figsize=(8, 0.36 * len(g) + 1.3))
barh(ax, g.op, g.tflops, BLUE, [f"{v:.2f}" + (f" ({v / T4_PEAK:.0%} of peak)" if is_t4 else "") for v in g.tflops])
ax.set_xlim(0, g.tflops.max() * 1.3)
ax.set_xlabel("Achieved TFLOPS" + (f" (T4 FP32 peak: {T4_PEAK})" if is_t4 else ""))
ax.set_title("GEMM throughput by caller and size (m x n x k)", loc="left", fontsize=11)
fig.savefig(out / f"{tag}_fig2_gemm.png", dpi=160, bbox_inches="tight")

# Fig 3: Amdahl bound for A4/A5
bound = 1 / (1 - gemm)
at8 = 1 / ((1 - gemm) + gemm / 8)
s = np.logspace(0, 2, 200)
fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.plot(s, 1 / ((1 - gemm) + gemm / s), color=BLUE, lw=2)
ax.axhline(bound, color=MUTED, lw=1, ls="--")
ax.text(1, bound, f"limit {bound:.2f}x", va="bottom", color=MUTED)
ax.plot(8, at8, "o", ms=8, color=BLUE, mec="white", mew=2)
ax.annotate(f"8x faster GEMM: {at8:.2f}x", (8, at8), xytext=(10, -14), textcoords="offset points")
ax.set_xscale("log")
ax.set_xticks([1, 2, 4, 8, 16, 32, 100], ["1x", "2x", "4x", "8x", "16x", "32x", "100x"])
ax.minorticks_off()
ax.set_ylim(0.9, bound * 1.12)
ax.grid(color=GRID, lw=0.8)
ax.set_xlabel("GEMM speedup")
ax.set_ylabel("Whole-step speedup")
ax.set_title("Speedup available from faster GEMMs alone (Amdahl)", loc="left", fontsize=11)
fig.savefig(out / f"{tag}_fig3_amdahl.png", dpi=160, bbox_inches="tight")

# Summary
step_ms = clean.ms.median()
overhead = ev.ms.median() / step_ms - 1
other = share[~share.index.str.startswith("GEMM")].sort_values(ascending=False)
clock_txt = (f"{busy.mhz.median():.0f} MHz, {busy.watt.median():.0f} W (median under load)" if len(busy) else "not captured")
md = f"""# A1 profiling summary: {tag}

{name}, GPT-2 124M, FP32, B={B}, T={T}. Median of {len(clean)} steps after warm-up.

| Metric | Value |
|---|---|
| Step time | {step_ms:.1f} ms (min {clean.ms.min():.1f}, max {clean.ms.max():.1f}) |
| Throughput | {int(B) * int(T) / step_ms * 1e3:.0f} tokens/s |
| Loss, first to last measured step | {clean.loss.iloc[0]:.3f} to {clean.loss.iloc[-1]:.3f} |
| SM clock and power | {clock_txt} |
| Overhead of event timing | {overhead:+.1%} |

## Where the time goes

![breakdown]({tag}_fig1_breakdown.png)

- GEMMs take **{gemm:.1%}** of GPU time.
- The largest non-GEMM parts are {", ".join(f"{k} ({v:.1%})" for k, v in other.head(3).items())}.

## GEMM efficiency

![gemm]({tag}_fig2_gemm.png)

- Slowest: `{g.op.iloc[0]}` at {g.tflops.iloc[0]:.2f} TFLOPS. Fastest: `{g.op.iloc[-1]}` at {g.tflops.iloc[-1]:.2f} TFLOPS.

## Amdahl bound for A4 and A5

![amdahl]({tag}_fig3_amdahl.png)

- With GEMMs 8x faster (the FP16 to FP32 peak ratio on T4), the step gets at most **{at8:.2f}x** faster.
- Even with infinitely fast GEMMs the limit is **{bound:.2f}x**. Going beyond it requires faster non-GEMM kernels.
"""
(out / f"{tag}_SUMMARY.md").write_text(md, encoding="utf-8")
print(md)
