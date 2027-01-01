import csv
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(BASE, "..", "results", "q1", "q1_1_metrics.csv")
OUT = os.path.join(BASE, "..", "results", "q1", "q1_1_timing_chart.png")

rows = list(csv.DictReader(open(CSV, encoding="utf-8")))
by = {(int(r["K"]), r["border"]): r for r in rows}
Ks = [5, 15, 31]

S = 2
W, H = 1100, 520
img = Image.new("RGB", (W * S, H * S), "white")
d = ImageDraw.Draw(img)
font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 16 * S)
fontb = ImageFont.truetype(r"C:\Windows\Fonts\msyhbd.ttc", 18 * S)
f_small = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 13 * S)

def text(x, y, s, f=font, fill=(26, 32, 44), anchor="la"):
    d.text((x * S, y * S), s, font=f, anchor=anchor, fill=fill)

text(30, 18, "Q1.1 直接卷积 vs 可分离卷积：耗时与加速比（补零边界）", fontb, (26, 54, 93))

# ---- left: grouped bar chart of times (zero border) ----
x0, y0, x1, y1 = 70, 90, 520, 420
d.rectangle([x0 * S, y0 * S, x1 * S, y1 * S], outline=(200, 208, 216), width=S)
times = [float(by[(k, "zero")]["direct_ms"]) for k in Ks], [float(by[(k, "zero")]["sep_ms"]) for k in Ks]
tmax = max(max(times[0]), max(times[1])) * 1.15
for k in Ks:
    xx = x0 + (Ks.index(k) + 0.5) * (x1 - x0) / len(Ks)
    text(xx, y1 + 12, f"K={k}", font, anchor="ma")
# y ticks
for i in range(5):
    v = tmax * i / 4
    yy = y1 - (y1 - y0) * i / 4
    d.line([x0 * S, yy * S, x1 * S, yy * S], fill=(235, 240, 245), width=S)
    text(x0 - 10, yy, f"{v:.0f}", f_small, (90, 96, 106), "rm")
group_w = (x1 - x0) / len(Ks)
bar_w = group_w * 0.28
for idx, k in enumerate(Ks):
    for j, (arr, col) in enumerate([(times[0], (43, 108, 176)), (times[1], (221, 107, 32))]):
        v = arr[idx]
        bx = x0 + idx * group_w + group_w / 2 + (j - 0.5) * bar_w
        by0 = y1
        by1 = y1 - (v / tmax) * (y1 - y0)
        d.rectangle([bx * S, by1 * S, (bx + bar_w) * S, by0 * S], fill=col)
        text(bx + bar_w / 2, by1 - 8, f"{v:.1f}", f_small, col, "ma")
text((x0 + x1) / 2, y0 - 20, "耗时 (ms)", font, anchor="ma")
text((x0 + x1) / 2, y1 + 40, "直接卷积（蓝）  可分离卷积（橙）", f_small, anchor="ma")

# ---- right: speedup vs K ----
x0, y0, x1, y1 = 650, 90, 1060, 420
d.rectangle([x0 * S, y0 * S, x1 * S, y1 * S], outline=(200, 208, 216), width=S)
smax = 20.0
def X(k):
    return x0 + (k - 3) / 32.0 * (x1 - x0)
def Y(v):
    return y1 - (v / smax) * (y1 - y0)
for i in range(5):
    v = smax * i / 4
    yy = Y(v)
    d.line([x0 * S, yy * S, x1 * S, yy * S], fill=(235, 240, 245), width=S)
    text(x0 - 10, yy, f"{v:.0f}", f_small, (90, 96, 106), "rm")
for k in Ks:
    text(X(k), y1 + 12, str(k), f_small, anchor="ma")
# theoretical K/2
pts = [(k, k / 2.0) for k in [5, 10, 15, 20, 25, 31]]
d.line([(X(k) * S, Y(v) * S) for k, v in pts], fill=(150, 160, 170), width=2 * S)
text(X(31) - 4, Y(31 / 2) - 26, "理论 K/2", f_small, (120, 128, 140), "ra")
# zero line and replicate line
for bm, col in [("zero", (31, 121, 74)), ("replicate", (197, 48, 48))]:
    pts = [(k, float(by[(k, bm)]["speedup"])) for k in Ks]
    d.line([(X(k) * S, Y(v) * S) for k, v in pts], fill=col, width=3 * S)
    for k, v in pts:
        cx, cy = X(k), Y(v)
        d.ellipse([(cx - 5) * S, (cy - 5) * S, (cx + 5) * S, (cy + 5) * S], fill=col)
        text(cx + 8, cy - 10, f"{v:.1f}", f_small, col, "la")
text((x0 + x1) / 2, y0 - 20, "加速比（绿=补零，红=复制，灰=理论 K/2）", f_small, anchor="ma")
text((x0 + x1) / 2, y1 + 40, "卷积核边长 K", f_small, anchor="ma")

img.save(OUT, dpi=(200, 200))
print("wrote", OUT)
