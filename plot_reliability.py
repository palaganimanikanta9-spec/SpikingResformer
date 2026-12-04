"""plot_reliability.py -- redraws the item-7 reliability diagrams from reliability/bins.csv (no model runs, CPU).

Bars = observed accuracy / frequency per confidence bin (at the bin centre); red outline = mean confidence in that bin;
the space between them is the calibration gap (red above the bar = over-confident). Bins with fewer than 0.1 % of the
pairs are drawn faint. Titles: ECE of the 10 seeds pooled into one diagram (the report table gives mean +- std of the
per-seed ECE, which is larger because each seed has fewer samples per bin).

USAGE:  python plot_reliability.py      (writes reliability/reliability_concepts.png and reliability_classes.png)
"""
import csv, os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(ROOT, "reliability")
MODELS = ("SNN + GRU", "ResNet-34 + MLP", "ResNet-50 linear")

B = defaultdict(list)
with open(os.path.join(D, "bins.csv"), encoding="utf-8") as f:
    for r in csv.DictReader(f):
        B[(r["model"], r["target"], r["version"])].append(r)

for target in ("concept", "class"):
    fig, ax = plt.subplots(2, 3, figsize=(12, 7.6), sharex=True, sharey=True)
    for j, m in enumerate(MODELS):
        for i, v in enumerate(("raw", "cal")):
            rows = B[(m, target, v)]
            lo = np.array([float(r["bin_low"]) for r in rows]); hi = np.array([float(r["bin_high"]) for r in rows])
            n = np.array([int(r["count"]) for r in rows], float)
            ok = n > 0
            conf = np.array([float(r["mean_confidence"]) if r["mean_confidence"] else np.nan for r in rows])
            obs = np.array([float(r["observed_frequency"]) if r["observed_frequency"] else np.nan for r in rows])
            ece = float(np.nansum(np.abs(conf - obs) * n) / n.sum())
            c, w = (lo + hi) / 2, (hi - lo) * 0.9
            faint = n < 0.001 * n.sum()
            a = ax[i, j]
            a.plot([0, 1], [0, 1], "--", color="grey", lw=1, zorder=1)
            a.bar(c[ok], obs[ok], width=w[ok], color=np.where(faint[ok], "#B8C7E0", "#4C72B0"), zorder=2,
                  label="observed" if (i, j) == (0, 0) else None)
            a.bar(c[ok], conf[ok], width=w[ok], fill=False, edgecolor="#C44E52", lw=1.2, zorder=3,
                  label="mean confidence" if (i, j) == (0, 0) else None)
            lab = "raw" if v == "raw" else ("Platt" if target == "concept" else "temperature")
            a.set_title(f"{m} - {lab}\nECE {ece:.4f} (10 seeds pooled)", fontsize=9)
            a.set_xlim(0, 1); a.set_ylim(0, 1.02)
            if i == 1:
                a.set_xlabel("confidence")
            if j == 0:
                a.set_ylabel("observed frequency" if target == "concept" else "accuracy")
    ax[0, 0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Reliability diagrams, " + ("concepts (all 112 x 5,794 image-concept pairs)" if target == "concept"
                                             else "classes (top-label, 5,794 test images)") + ", CUB test, 10 seeds")
    fig.tight_layout()
    out = os.path.join(D, f"reliability_{'concepts' if target == 'concept' else 'classes'}.png")
    fig.savefig(out, dpi=150); plt.close(fig)
    print("wrote", out)
