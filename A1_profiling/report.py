"""Turn the CSV files of one profiling run into figures and a short SUMMARY. usage: report.py <dir> <tag>"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

out, tag = Path(sys.argv[1]), sys.argv[2]
from report_common import BLUE, GRID, INK, MUTED, ORANGE, T4_PEAK, category, style

style()
name, B, T, n = (out / f"{tag}_config.txt").read_text().split("\n")[:4]
clean = pd.read_csv(out / f"{tag}_clean_steps.csv").query("warmup == 0")
ev = pd.read_csv(out / f"{tag}_events_steps.csv").query("warmup == 0")
ops = pd.read_csv(out / f"{tag}_events_ops.csv")
clocks = pd.read_csv(out / f"{tag}_clocks.csv", skipinitialspace=True)
clocks.columns = ["mhz", "watt", "temp", "util"]
clocks = clocks.apply(pd.to_numeric, errors="coerce")
busy = clocks[clocks.util > 90]


# median over steps for every operation; shares are relative to the sum, so they add up to 100 %
med = ops.groupby("op").agg(calls=("calls", "first"), ms=("self_ms", "median"), gflop=("gflop", "first")).reset_index()
med["cat"] = med.op.map(category)
cat = med.groupby("cat").ms.sum().sort_values()
share = cat / cat.sum()
gemm = share[share.index.str.startswith("GEMM")].sum()


def place_labels(ax, items):
    """Greedy label placement: right, left, above, below; keeps the first spot free of other labels and markers."""
    fig = ax.figure
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    taken = []
    for _, x, y, size in items:  # marker boxes
        cx, cy = ax.transData.transform((x, y))
        r = (size ** 0.5) / 2 * fig.dpi / 72 + 2
        taken.append((cx - r, cy - r, cx + r, cy + r))
    pad = 6 * fig.dpi / 72
    for (text, x, y, size), m in zip(items, list(taken)):
        r = (m[2] - m[0]) / 2
        for dx, dy, ha, va in [(r + pad, 0, "left", "center"), (-r - pad, 0, "right", "center"),
                               (0, r + pad, "center", "bottom"), (0, -r - pad, "center", "top")]:
            t = ax.annotate(text, (x, y), xytext=(dx * 72 / fig.dpi, dy * 72 / fig.dpi), textcoords="offset points",
                            ha=ha, va=va, fontsize=8)
            b = t.get_window_extent(ren)
            box = (b.x0, b.y0, b.x1, b.y1)
            if not any(box[0] < o[2] and o[0] < box[2] and box[1] < o[3] and o[1] < box[3] for o in taken if o != m):
                taken.append(box)
                break
            t.remove()
        else:
            taken.append(box)
            ax.annotate(text, (x, y), xytext=(dx * 72 / fig.dpi, dy * 72 / fig.dpi), textcoords="offset points",
                        ha=ha, va=va, fontsize=8)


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

# Fig 4: roofline from Nsight Compute counters (optional: only if "a1.py ncu" was run)
PEAKS = {"T4": (8.1, 320), "RTX 5070 Laptop": (18.4, 384)}  # FP32 TFLOPS, DRAM GB/s from the spec sheets
roof_md = ""
ncu_file = out / f"{tag}_ncu.csv"
if ncu_file.exists():
    k = pd.read_csv(ncu_file, skiprows=[1], thousands=",")
    stack = k[k.columns[4]].str.findall(r'"<default domain>:([^:]+):')
    k["op"] = [f"{s[-2]}>{s[-1]}" if s[-1].startswith("sgemm") else s[-1] for s in stack]
    k["kernel"] = k["Kernel Name"].str.extract(r"^(?:void )?([A-Za-z_0-9:]+)")[0].str.replace("cutlass::Kernel2", "cutlass")
    k["flop"] = (2 * k["sm__sass_thread_inst_executed_op_ffma_pred_on.sum"] + k["sm__sass_thread_inst_executed_op_fadd_pred_on.sum"]
                 + k["sm__sass_thread_inst_executed_op_fmul_pred_on.sum"])
    r = k.groupby(["op", "kernel"]).agg(ns=("gpu__time_duration.sum", "sum"), flop=("flop", "sum"),
                                       byte=("dram__bytes.sum", "sum"), n=("op", "size")).reset_index()
    r["ai"] = r.flop / r.byte.clip(lower=1)
    r["gflops"] = r.flop / r.ns
    r["gbs"] = r.byte / r.ns
    r["share"] = r.ns / r.ns.sum()
    r = r.sort_values("ns", ascending=False)
    peak = next((v for key, v in PEAKS.items() if key in name), None)
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.logspace(-2, 3, 200)
    if peak:
        ax.plot(x, np.minimum(peak[0] * 1e3, peak[1] * x), color=MUTED, lw=1.2)
        ax.text(0.012, peak[1] * 0.012 * 1.4, f"{peak[1]} GB/s", color=MUTED, rotation=0, fontsize=9)
        ax.text(400, peak[0] * 1e3 * 1.1, f"{peak[0]} TFLOPS", color=MUTED, ha="right", fontsize=9)
    # one point per category (as in Fig 1); the table below keeps the per-shape detail
    k["cat"] = k.op.map(lambda o: category(o.split(" ")[0] if not ">" in o else o))
    pts = k.groupby("cat").agg(ns=("gpu__time_duration.sum", "sum"), flop=("flop", "sum"), byte=("dram__bytes.sum", "sum"))
    pts = pts[pts.flop > 0]
    pts["ai"], pts["gflops"], pts["share"] = pts.flop / pts.byte, pts.flop / pts.ns, pts.ns / pts.ns.sum()
    pts = pts.sort_values("ai")
    for c, p in pts.iterrows():
        ax.scatter(p.ai, p.gflops, s=30 + 900 * p.share, color=BLUE if c.startswith("GEMM") else ORANGE,
                   edgecolor="white", lw=1.5, zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(0.01, 1000)
    place_labels(ax, [(f"{c} ({p.share:.0%})", p.ai, p.gflops, 30 + 900 * p.share) for c, p in pts.iterrows()])
    ax.legend(handles=[plt.Line2D([], [], ls="", marker="o", color=c) for c in (BLUE, ORANGE)], labels=["GEMM", "Other"],
              frameon=False, loc="lower right")
    ax.grid(color=GRID, lw=0.8, which="major")
    ax.set_xlabel("Arithmetic intensity (FLOP per DRAM byte)")
    ax.set_ylabel("Achieved GFLOPS")
    ax.set_title("Roofline of one training step (marker area = share of time)", loc="left", fontsize=11)
    fig.savefig(out / f"{tag}_fig4_roofline.png", dpi=160, bbox_inches="tight")
    top = r.head(10).copy()
    if peak:
        top["bound"] = np.where(top.ai < peak[0] * 1e3 / peak[1], "memory", "compute")
        top["of_roof"] = top.gflops / np.minimum(peak[0] * 1e3, peak[1] * top.ai)
    rows = "\n".join(f"| `{p.op}` | `{p.kernel}` | {p.share:.1%} | {p.ai:.1f} | {p.gflops:.0f} | {p.gbs:.0f} | "
                     + (f"{p.bound}, {p.of_roof:.0%} of roof |" if peak else "|") for _, p in top.iterrows())
    roof_md = f"""
## Roofline (S4)

![roofline]({tag}_fig4_roofline.png)

Kernel time measured by Nsight Compute ({r.ns.sum() / 1e6:.0f} ms in total; kernels run one at a time with replay, so the GPU heats less and clocks higher than in the step timing).

| Operation | Kernel | Time | FLOP/byte | GFLOPS | GB/s | Limit |
|---|---|---|---|---|---|---|
{rows}
"""
    r.to_csv(out / f"{tag}_roofline_table.csv", index=False)

    # S4+ triage (L3, L6): which limiter each top kernel hits, and the occupancy / coalescing / divergence behind it
    SOL_C, SOL_M = "sm__throughput.avg.pct_of_peak_sustained_elapsed", "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed"
    TRI = {"regs": "launch__registers_per_thread", "occ_th": "sm__maximum_warps_per_active_cycle_pct",
           "occ": "sm__warps_active.avg.pct_of_peak_sustained_active", "thr": "smsp__thread_inst_executed_per_inst_executed.ratio",
           "sol_c": SOL_C, "sol_m": SOL_M}
    if all(c in k.columns for c in TRI.values()):
        t = k.rename(columns={v: n for n, v in TRI.items()})
        t["w"] = t["gpu__time_duration.sum"]
        t["sec"] = t["l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"]
        t["req"] = t["l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum"]
        wavg = lambda df, c: (df[c] * df.w).sum() / df.w.sum()  # time-weighted mean over the calls of one kernel
        d = pd.DataFrame([{"op": op, "kernel": kn, "share": grp.w.sum() / t.w.sum(), "regs": grp.regs.max(),
                           "block": grp["launch__block_size"].max(), **{c: wavg(grp, c) for c in ("occ_th", "occ", "thr", "sol_c", "sol_m")},
                           "spr": grp.sec.sum() / max(grp.req.sum(), 1),
                           "dram": grp["dram__bytes.sum"].sum() / grp.w.sum() / peak[1] * 100 if peak else np.nan}
                          for (op, kn), grp in t.groupby(["op", "kernel"])]).sort_values("share", ascending=False).head(10)
        # Nsight triage: a unit above 60 % of its peak is the limiter; both below means latency (too few warps, stalls)
        # the memory figure is the busiest of L1/shared, L2 and DRAM: the DRAM share tells which level it is
        mem = np.where(d.dram >= 60, "DRAM", "on-chip memory")
        d["limit"] = np.where(d[["sol_c", "sol_m"]].max(axis=1) >= 60, np.where(d.sol_c >= d.sol_m, "compute", mem), "latency")
        d.to_csv(out / f"{tag}_triage.csv", index=False)
        trows = "\n".join(f"| `{p.op}` | `{p.kernel}` | {p.share:.1%} | {p.sol_c:.0f} / {p.sol_m:.0f} / {p.dram:.0f} | **{p.limit}** | "
                          f"{p.regs:.0f} x {p.block:.0f} | {p.occ_th:.0f} / {p.occ:.0f} | {p.spr:.1f} | {p.thr:.1f} |"
                          for _, p in d.iterrows())
        lat = d[d.limit == "latency"]
        roof_md += f"""
## Kernel triage (S4+)

Nsight Compute speed-of-light check of the 10 longest kernels. A unit above 60 % of its peak limits the kernel. With both SM and memory below 60 %, the kernel is latency-bound. Memory is the busiest of L1/shared, L2 and DRAM; DRAM is shown on its own.

| Operation | Kernel | Time | SM / memory / DRAM (% of peak) | Limit | Registers x threads | Occupancy, max / achieved (%) | Sectors per load | Active threads per warp |
|---|---|---|---|---|---|---|---|---|
{trows}

- A coalesced warp load needs 4 sectors (128 bytes) for `float` and 16 for `float4`. More means scattered access.
- Without divergence, a warp has 32 active threads.
- Latency-bound kernels in the top 10: {len(lat)}, together {lat.share.sum():.1%} of kernel time.
"""

# Launch gaps (L6): idle GPU time between the kernels of the last step, the most a CUDA Graph could remove
gap_md = ""
db = out / f"{tag}_nsys.sqlite"
if db.exists():
    import sqlite3
    con = sqlite3.connect(db)
    s0, s1 = con.execute("SELECT start, end FROM NVTX_EVENTS WHERE text = 'last_step'").fetchone()
    # kernels belong to the step whose CPU range launched them: the GPU runs behind the CPU
    kt = np.array(con.execute("SELECT k.start, k.end FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN CUPTI_ACTIVITY_KIND_RUNTIME r "
                              "ON k.correlationId = r.correlationId WHERE r.start >= ? AND r.start < ? ORDER BY k.start",
                              (s0, s1)).fetchall(), dtype=float)
    span, kern_ms = (kt[-1, 1] - kt[0, 0]) / 1e6, (kt[:, 1] - kt[:, 0]).sum() / 1e6
    gaps = np.clip(kt[1:, 0] - kt[:-1, 1], 0, None) / 1e3
    gap_md = f"""
## Launch gaps (S4+)

From the Nsight Systems timeline of the last step:

- {len(kt)} kernels run in {span:.1f} ms, and the GPU computes for {kern_ms:.1f} ms of it.
- It is idle for **{1 - kern_ms / span:.1%}** of the step. The median gap between two kernels is {np.median(gaps):.1f} us.
- A CUDA Graph removes launch gaps but not kernel time, so it can save at most {span - kern_ms:.1f} ms per step.
"""

# Summary
step_ms = clean.ms.median()
overhead = ev.ms.median() / step_ms - 1
other = share[~share.index.str.startswith("GEMM")].sort_values(ascending=False)
clock_peak_txt = ""
if is_t4 and len(busy):
    eff = 2560 * 2 * busy.mhz.median() / 1e6  # TFLOPS the cores can reach at the clock actually held
    clock_peak_txt = (f"- The 70 W power cap holds the SM clock at {busy.mhz.median():.0f} MHz, not the 1590 MHz boost, so the reachable "
                      f"FP32 peak is {eff:.2f} TFLOPS. The fastest GEMM reaches {g.tflops.iloc[-1] / eff:.0%} of it.")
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
{clock_peak_txt}

## Amdahl bound for A4 and A5

![amdahl]({tag}_fig3_amdahl.png)

- With GEMMs 8x faster (the FP16 to FP32 peak ratio on T4), the step gets at most **{at8:.2f}x** faster.
- Even with infinitely fast GEMMs the limit is **{bound:.2f}x**. Going beyond it requires faster non-GEMM kernels.
"""
md += roof_md + gap_md
(out / f"{tag}_SUMMARY.md").write_text(md, encoding="utf-8")
print(md)
