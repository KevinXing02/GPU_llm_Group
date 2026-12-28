"""Before/after comparison of profiled versions. usage: compare.py <dir> <tag1,tag2,...>"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from report_common import BLUE, GRID, INK, MUTED, category, style

out, tags = Path(sys.argv[1]), sys.argv[2].split(",")
name = sys.argv[3] if len(sys.argv) > 3 else "compare"  # output file prefix
style()
rows, cats = [], {}
for t in tags:
    clean = pd.read_csv(out / f"{t}_clean_steps.csv").query("warmup == 0")
    ops = pd.read_csv(out / f"{t}_events_ops.csv")
    med = ops.groupby("op").self_ms.median()
    cats[t] = med.groupby(med.index.map(category)).sum()
    rows.append((t, clean.ms.median(), clean.ms.quantile(0.25), clean.ms.quantile(0.75)))
res = pd.DataFrame(rows, columns=["tag", "ms", "q1", "q3"]).set_index("tag")
base = res.ms.iloc[0]
res["speedup"] = base / res.ms

fig, ax = plt.subplots(figsize=(7, 0.55 * len(tags) + 1.2))
ax.barh(res.index[::-1], res.ms[::-1], height=0.6, color=BLUE)
for i, (t, r) in enumerate(res[::-1].iterrows()):
    ax.text(r.ms, i, f" {r.ms:.0f} ms ({r.speedup:.2f}x)", va="center", fontsize=9, color=INK)
ax.set_xlim(0, res.ms.max() * 1.3)
ax.tick_params(length=0)
ax.spines["left"].set_visible(False)
ax.grid(axis="x", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.set_xlabel("Median step time (ms)")
ax.set_title(f"Step time per version (speedup against {tags[0]})", loc="left", fontsize=11)
fig.savefig(out / f"{name}_step.png", dpi=160, bbox_inches="tight")

tab = pd.DataFrame(cats).fillna(0)
tab["change_ms"] = tab[tags[-1]] - tab[tags[0]]
tab = tab.sort_values(tags[0], ascending=False)
md = "| Version | Step (ms) | Speedup |\n|---|---|---|\n" + "\n".join(
    f"| {t} | {r.ms:.1f} | {r.speedup:.2f}x |" for t, r in res.iterrows())
md += "\n\nGPU time per category (ms, median per step):\n\n| Category | " + " | ".join(tags) + " | change |\n"
md += "|---" * (len(tags) + 2) + "|\n"
md += "\n".join(f"| {c} | " + " | ".join(f"{r[t]:.1f}" for t in tags) + f" | {r.change_ms:+.1f} |" for c, r in tab.iterrows())
(out / f"{name}.md").write_text(md + f"\n\n![step]({name}_step.png)\n", encoding="utf-8")
print(md)
