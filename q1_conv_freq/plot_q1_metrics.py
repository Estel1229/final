import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(BASE, "..", "results", "q1", "q1_1_metrics.csv")
OUT = os.path.join(BASE, "..", "results", "q1", "q1_1_timing_chart.png")

rows = list(csv.DictReader(open(CSV, encoding="utf-8")))
by = {(int(r["K"]), r["border"]): r for r in rows}
Ks = [5, 15, 31]

direct_zero = [float(by[(k, "zero")]["direct_ms"]) for k in Ks]
sep_zero = [float(by[(k, "zero")]["sep_ms"]) for k in Ks]
speed_zero = [float(by[(k, "zero")]["speedup"]) for k in Ks]
speed_rep = [float(by[(k, "replicate")]["speedup"]) for k in Ks]
theory = [k / 2.0 for k in Ks]

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 11,
})

fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(13, 5.8), gridspec_kw={"width_ratios": [1.12, 1.0]}
)
fig.suptitle("Q1.1 直接卷积 vs 可分离卷积：耗时与加速比（K=5, 15, 31）",
             fontsize=16, fontweight="bold")

x = np.arange(len(Ks))
width = 0.34
bars1 = ax1.bar(x - width / 2, direct_zero, width, label="直接卷积", color="#2B6CB0")
bars2 = ax1.bar(x + width / 2, sep_zero, width, label="可分离卷积", color="#DD6B20")
ax1.set_yscale("log")
ax1.set_xticks(x)
ax1.set_xticklabels([f"K={k}" for k in Ks])
ax1.set_ylabel("耗时 (ms，对数坐标)")
ax1.set_title("耗时对比（补零边界）", fontsize=11)
ax1.set_ylim(1, max(direct_zero) * 1.6)
ax1.grid(axis="y", which="major", alpha=0.25)
ax1.legend(loc="upper left", frameon=True)
for bars in (bars1, bars2):
    for bar in bars:
        h = bar.get_height()
        ax1.annotate(f"{h:.1f}",
                     xy=(bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 5), textcoords="offset points",
                     ha="center", va="bottom", fontsize=10)

ax2.plot(Ks, speed_zero, marker="o", linewidth=2, label="补零边界", color="#2F855A")
ax2.plot(Ks, speed_rep, marker="s", linewidth=2, label="复制边界", color="#C53030")
ax2.plot(Ks, theory, "--", linewidth=1.5, label="理论 K/2", color="#718096")
for k, v in zip(Ks, speed_zero):
    ax2.annotate(f"{v:.2f}", (k, v), xytext=(0, 9), textcoords="offset points",
                 ha="center", va="bottom", fontsize=10, color="#2F855A")
for k, v in zip(Ks, speed_rep):
    ax2.annotate(f"{v:.2f}", (k, v), xytext=(0, -15), textcoords="offset points",
                 ha="center", va="top", fontsize=10, color="#C53030")
ax2.set_xticks(Ks)
ax2.set_xlabel("卷积核边长 K")
ax2.set_ylabel("加速比（直接 / 可分离）")
ax2.set_title("加速比对比", fontsize=11)
ax2.set_ylim(0, max(max(speed_zero), max(speed_rep)) * 1.25)
ax2.grid(alpha=0.25)
ax2.legend(loc="upper left", frameon=True)

fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(OUT, dpi=200, bbox_inches="tight")
print("wrote", OUT)
