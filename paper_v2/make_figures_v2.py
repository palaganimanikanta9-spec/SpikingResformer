"""make_figures_v2.py -- figures of the updated paper and its supplement (vector PDF, Times via LaTeX).

Every value is read from a saved report/CSV of the project (copied into ./data) or, for the AwA2 runs made on
Kaggle by G. Govardhan Satya, typed from EXPERIMENTS.md ("AwA2 programme results", 2026-11-02); the source of each
block is named next to it. Nothing is recomputed from models.

Usage:  python make_figures_v2.py            (writes figs/*.pdf)
"""
import csv, json, os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data")
F = os.path.join(HERE, "figs")
os.makedirs(F, exist_ok=True)

plt.rcParams.update({
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{mathptmx}",
    "font.family": "serif",
    "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "legend.fontsize": 6,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.0, "lines.markersize": 3.2,
    "legend.frameon": True, "legend.framealpha": 0.88, "legend.edgecolor": "none", "legend.facecolor": "white",
    "legend.fancybox": False, "legend.borderpad": 0.25, "legend.handlelength": 1.8, "legend.borderaxespad": 0.3,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
# Okabe-Ito (colour-blind safe)
C_SNN, C_R34, C_R50 = "#0072B2", "#E69F00", "#009E73"
C_VER, C_SKY, C_PUR, C_GRY, C_YEL = "#D55E00", "#56B4E9", "#CC79A7", "#7F7F7F", "#F0E442"
FULL = 7.16                                   # IEEE text width (in)


def rd(name):
    with open(os.path.join(D, name), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def panel_label(ax, s):
    ax.set_title(s, loc="left", fontsize=7.5, pad=3)


# ============================================================================== Fig. concepts (main paper)
def fig_concepts():
    B = defaultdict(list)
    for r in rd("reliability_bins.csv"):                 # reliability/bins.csv: improved models, seeds 0-9 pooled
        B[(r["model"], r["target"], r["version"])].append(r)

    def curve(model, target, version, min_share=1e-3):
        rows = B[(model, target, version)]
        n = np.array([int(r["count"]) for r in rows], float)
        ok = (n > 0) & (n >= min_share * n.sum())
        conf = np.array([float(r["mean_confidence"]) if r["mean_confidence"] else np.nan for r in rows])
        obs = np.array([float(r["observed_frequency"]) if r["observed_frequency"] else np.nan for r in rows])
        return conf[ok], obs[ok]

    fig, axs = plt.subplots(1, 4, figsize=(FULL, 1.78), gridspec_kw={"wspace": 0.42})
    # (a) class (top-label) reliability, raw.  ECE = mean over 10 seeds (reliability/report.md)
    ax = axs[0]
    ax.plot([0, 1], [0, 1], color=C_GRY, lw=0.6, ls=":")
    for m, c, mk, lab in (("SNN + GRU", C_SNN, "o", r"SNN 0.023"),
                          ("ResNet-34 + MLP", C_R34, "s", r"ResNet-34 0.050"),
                          ("ResNet-50 linear", C_R50, "^", r"ResNet-50 0.148")):
        x, y = curve(m, "class", "raw")
        ax.plot(x, y, color=c, marker=mk, ms=2.6, label=lab)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.0)
    ax.set_xlabel("confidence (top class)"); ax.set_ylabel("accuracy")
    ax.legend(loc="lower right", handlelength=1.3, fontsize=5.6, labelspacing=0.25, title=r"ECE", title_fontsize=5.6)
    panel_label(ax, r"(a) Class probabilities, raw")

    # (b) concept reliability, raw vs per-concept Platt. pooled ECE = mean over seeds (reliability/report.md)
    ax = axs[1]
    ax.plot([0, 1], [0, 1], color=C_GRY, lw=0.6, ls=":")
    for m, c, mk, nm, e_raw, e_cal in (("SNN + GRU", C_SNN, "o", "SNN", "0.042", "0.003"),
                                       ("ResNet-34 + MLP", C_R34, "s", "ResNet-34", "0.037", "0.008")):
        x, y = curve(m, "concept", "raw")
        ax.plot(x, y, color=c, marker=mk, ms=2.4, label=rf"{nm} raw ({e_raw})")
        x, y = curve(m, "concept", "cal")
        ax.plot(x, y, color=c, marker=mk, ms=2.4, ls="--", mfc="white", label=rf"{nm} Platt ({e_cal})")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.0)
    ax.set_xlabel("predicted concept probability"); ax.set_ylabel("fraction present")
    ax.legend(loc="upper left", handlelength=1.6, fontsize=5.6, labelspacing=0.25)
    panel_label(ax, r"(b) Concept probabilities")

    # (c) corrections with PER-IMAGE labels: accuracy change vs share corrected
    ax = axs[2]
    ax.axhline(0, color=C_GRY, lw=0.6, ls=":")
    pc = defaultdict(dict)                               # perimage/report (T4): visible attributes only
    for r in rd("perimage_corrections.csv"):
        pc[(r["model"], r["trained_labels"])][(r["correction_labels"], float(r["fraction"]))] = float(r["accuracy"])
    xs = [0, 10, 25, 50]
    for (mdl, tr), c, ls, lab in ((("SNN", "class"), C_SNN, "-", r"CUB SNN"),
                                  (("ResNet-34", "class"), C_R34, "-", r"CUB ResNet-34"),
                                  (("SNN", "image"), C_SNN, "--", r"CUB SNN$^\ast$"),
                                  (("ResNet-34", "image"), C_R34, "--", r"CUB ResNet-34$^\ast$")):
        d = pc[(mdl, tr)]
        base = d[("none", 0.0)]
        ys = [0.0] + [d[("image", f)] - base for f in (0.1, 0.25, 0.5)]
        ax.plot(xs, ys, color=c, ls=ls, marker="o" if mdl == "SNN" else "s", ms=2.4, label=lab)
    S = json.load(open(os.path.join(D, "sun.json")))     # sun_cbm/report.json: mean over 5 seeds
    for k, c, mk, lab in (("learned_decoder", C_PUR, "o", r"SUN SNN"), ("ann34_mlp", C_VER, "s", r"SUN ResNet-34")):
        base = np.mean(S["models"][k]["acc"])
        ys = [0.0] + [np.mean(S["models"][k]["int"][f]) - base for f in ("0.1", "0.25", "0.5")]
        ax.plot(xs, ys, color=c, marker=mk, ms=2.4, ls=":", label=lab)
    ax.set_xticks(xs); ax.set_xlim(-2, 52); ax.set_ylim(-6.6, 5.6)
    ax.set_xlabel(r"concepts corrected (\%)"); ax.set_ylabel(r"accuracy change (points)")
    ax.legend(loc="upper center", fontsize=5.3, handlelength=1.7, labelspacing=0.2, ncol=2, columnspacing=0.8)
    panel_label(ax, r"(c) Per-image corrections")

    # (d) pointing game, tau = 0.2 (grounding/report.md)
    ax = axs[3]
    G = json.load(open(os.path.join(D, "grounding.json")))
    names = [r"SNN", r"SNN\,7$\times$7", r"ResNet-34", r"ResNet-50"]
    hit = [29.9, 28.9, 25.9, 24.0]; lo = [29.3, 28.2, 25.2, 23.4]; hi = [30.6, 29.6, 26.5, 24.7]
    other = [28.1, None, 20.5, 17.2]
    cols = [C_SNN, C_SNN, C_R34, C_R50]
    xpos = np.arange(4)
    ax.bar(xpos - 0.19, hit, width=0.36, color=cols, edgecolor="none",
           yerr=[np.array(hit) - lo, np.array(hi) - hit], error_kw={"elinewidth": 0.6, "capsize": 1.2},
           label="concept's own map")
    oth_x = [x + 0.19 for x, o in zip(xpos, other) if o is not None]
    oth_y = [o for o in other if o is not None]
    oth_c = [c for c, o in zip(cols, other) if o is not None]
    ax.bar(oth_x, oth_y, width=0.36, color="white", edgecolor=oth_c, hatch="////", lw=0.6,
           label="another concept's map")
    ax.axhline(19.2, color=C_GRY, lw=0.7, ls="--", label="box center")
    ax.axhline(12.7, color=C_GRY, lw=0.7, ls=":", label="random point in box")
    ax.set_xticks(xpos); ax.set_xticklabels(names, fontsize=5.8, rotation=22, ha="right")
    ax.set_xlim(-0.55, 3.5); ax.set_ylim(0, 44); ax.set_ylabel(r"hits on the named part (\%)")
    ax.legend(loc="upper right", fontsize=5.3, handlelength=1.6, labelspacing=0.2)
    panel_label(ax, r"(d) Grounding (CUB)")
    assert abs(G["rates_tau0.2"]["SNN + GRU"] - 29.9) < 0.06 and abs(G["rates_tau0.2"]["ResNet-34 + MLP"] - 25.9) < 0.06
    fig.savefig(os.path.join(F, "fig_concepts.pdf")); plt.close(fig)


# ============================================================================== Fig. reliability (main paper)
AWA2_EPS = [1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3]
AWA2_SNN = [0.0, 0.0, 2.8, 11.7, 14.2, 14.4, 13.9]     # EXPERIMENTS.md, T2.7 (improved models, 5 seeds, 1,000 images)
AWA2_R34 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1]
# TTA, SNN minus ResNet-34 accuracy at k copies (set A, set B), mean over 5 seeds
AWA2_TTA = {"SNN": {"A": [88.83, 89.98, 90.67, 91.16], "B": [88.66, 90.14, 90.86, 91.19]},   # EXPERIMENTS.md, T2.5
            "R34": {"A": [88.05, 89.47, 89.98, 90.48], "B": [88.35, 89.47, 90.11, 90.48]}}
CI_K8 = {("CUB", "A"): (2.47, 4.24), ("CUB", "B"): (2.46, 4.22),            # tta_confirm/report.md
         ("AwA2", "A"): (0.06, 1.29), ("AwA2", "B"): (0.04, 1.33)}          # EXPERIMENTS.md, T2.5


def fig_reliability():
    fig, axs = plt.subplots(1, 4, figsize=(FULL, 1.78), gridspec_kw={"wspace": 0.42})
    # (a) dose-response
    ax = axs[0]
    nd = defaultdict(list)
    for r in rd("noise_dose.csv"):                       # noise_dose/report: 1,000 CUB test images, 2 draws
        nd[r["model"]].append((float(r["eps"]), float(r["flip_pct"]), float(r["ci_low"]), float(r["ci_high"])))
    for m, c, ls, mk, lab in (("SNN main", C_SNN, "-", "o", r"CUB SNN base"),
                              ("SNN improved", C_SNN, "--", "D", r"CUB SNN impr."),
                              ("ResNet-34 main", C_R34, "-", "s", r"CUB ResNet-34"),):
        v = np.array(sorted(nd[m]))
        ax.fill_between(v[:, 0], v[:, 2], v[:, 3], color=c, alpha=0.15, lw=0)
        ax.plot(v[:, 0], v[:, 1], color=c, ls=ls, marker=mk, ms=2.4, mfc="white" if ls == "--" else c, label=lab)
    ax.plot(AWA2_EPS, AWA2_SNN, color=C_PUR, ls=":", marker="o", ms=2.4, label=r"AwA2 SNN")
    ax.plot(AWA2_EPS, AWA2_R34, color=C_VER, ls=":", marker="s", ms=2.4, mfc="white", label=r"AwA2 ResNet-34")
    ax.set_xscale("log"); ax.set_xticks(AWA2_EPS[::2]); ax.set_ylim(-1.5, 66); ax.set_yticks([0, 10, 20, 30, 40, 50])
    ax.set_xlabel(r"relative input noise $\epsilon$"); ax.set_ylabel(r"predictions changed (\%)")
    ax.legend(loc="upper left", fontsize=5.2, labelspacing=0.2, handlelength=1.5, ncol=2, columnspacing=0.6)
    panel_label(ax, r"(a) Noise dose--response")

    # (b) change rate by confidence (confidence_bins/report: base-recipe heads, 5 seeds)
    ax = axs[1]
    rows = rd("confidence_bins.csv")
    meas = [('precision P0 vs P1 (5,794 images)', C_SNN, r"TF32 off"),
            ('precision P0 vs P2 (5,794 images)', C_SKY, r"TF32 on"),
            ('noise eps 1e-6, >= 1 of 2 draws (1,000 images)', C_VER, r"noise $10^{-6}$")]
    bins = ["[0, 0.3)", "[0.3, 0.5)", "[0.5, 0.7)", "[0.7, 1.0]"]
    w = 0.26
    for j, (mname, c, lab) in enumerate(meas):
        rr = {r["confidence_bin"]: r for r in rows if r["measurement"] == mname}
        y = np.array([float(rr[b]["change_rate_pct"]) for b in bins])
        lo = np.array([float(rr[b]["ci_low"]) for b in bins]); hi = np.array([float(rr[b]["ci_high"]) for b in bins])
        ax.bar(np.arange(4) + (j - 1) * w, y, width=w, color=c, yerr=[y - lo, hi - y],
               error_kw={"elinewidth": 0.5, "capsize": 1.0}, label=lab)
    ax.set_xticks(np.arange(-0.5, 4.0, 1.0)); ax.set_xticklabels(["0", "0.3", "0.5", "0.7", "1"])
    ax.set_xlim(-0.5, 3.5)
    ax.set_xlabel(r"confidence of the prediction"); ax.set_ylabel(r"predictions changed (\%)")
    ax.set_ylim(0, 80); ax.legend(loc="upper right", fontsize=5.8)
    panel_label(ax, r"(b) Where the changes fall")

    # (c) per-layer divergence on the GPU (layer_chaos/layers.csv, 100 test images)
    ax = axs[2]
    L = defaultdict(list)
    for r in rd("layer_chaos.csv"):
        L[r["comparison"]].append((int(r["layer_index"]), float(r["flip_pct"])))
    for comp, c, ls, lab in (("noise eps 1e-7", C_VER, "-", r"noise $10^{-7}$"),
                             ("noise eps 1e-6", C_VER, "--", r"noise $10^{-6}$"),
                             ("fp64 vs fp32 P0 default", C_SNN, "-", r"fp64 vs fp32 default"),
                             ("fp64 vs fp32 P1 TF32 off", C_SKY, "--", r"fp64 vs fp32, TF32 off")):
        v = np.array(sorted(L[comp]), float)
        v = v[v[:, 1] > 0]
        ax.plot(v[:, 0], v[:, 1], color=c, ls=ls, lw=0.9, label=lab)
    ax.set_yscale("log"); ax.set_xlim(1, 38); ax.set_ylim(1e-5, 100)
    ax.set_xticks([1, 10, 20, 30, 38])
    ax.set_xlabel(r"spiking layer (input $\rightarrow$ CBM tap)"); ax.set_ylabel(r"spikes that differ (\%)")
    ax.legend(loc="lower right", fontsize=5.6, labelspacing=0.25)
    panel_label(ax, r"(c) Divergence through the layers")

    # (d) TTA: SNN minus ResNet-34 accuracy vs number of averaged copies
    ax = axs[3]
    ax.axhline(0, color=C_GRY, lw=0.6, ls=":")
    tc = defaultdict(dict)
    for r in rd("tta_curves.csv"):                       # tta_confirm/report: CUB improved, 5 seeds
        tc[(r["model"], r["set"])][int(r["k"])] = float(r["mean"])
    ks = [1, 2, 4, 8]
    for st, mk in (("A", "o"), ("B", "s")):
        cub = [tc[("SNN improved", st)][k] - tc[("ResNet-34 improved", st)][k] for k in ks]
        aw = [a - b for a, b in zip(AWA2_TTA["SNN"][st], AWA2_TTA["R34"][st])]
        off = -0.07 if st == "A" else 0.07
        ax.plot(np.array(ks) * (1 + off), cub, color=C_SNN, marker=mk, ms=2.4, label=rf"CUB, set {st}")
        ax.plot(np.array(ks) * (1 + off), aw, color=C_PUR, marker=mk, ms=2.4, ls="--", mfc="white", label=rf"AwA2, set {st}")
        for ds, y in (("CUB", cub[-1]), ("AwA2", aw[-1])):
            lo, hi = CI_K8[(ds, st)]
            ax.errorbar([8 * (1 + off)], [y], yerr=[[y - lo], [hi - y]], color=C_SNN if ds == "CUB" else C_PUR,
                        lw=0.6, capsize=1.2, fmt="none")
    ax.set_xscale("log", base=2); ax.set_xticks(ks); ax.set_xticklabels([str(k) for k in ks])
    ax.set_ylim(-0.5, 5.9); ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_xlabel(r"test-time copies averaged ($k$)"); ax.set_ylabel(r"SNN $-$ ResNet-34 (points)")
    ax.legend(loc="upper left", fontsize=5.4, ncol=2, labelspacing=0.2, columnspacing=0.6, handlelength=1.5)
    panel_label(ax, r"(d) Test-time averaging")
    fig.savefig(os.path.join(F, "fig_reliability.pdf")); plt.close(fig)


# ============================================================================== supplement figures
def fig_grounding_parts():
    G = json.load(open(os.path.join(D, "grounding.json")))
    pp = G["per_part"]                                   # rates: SNN, SNN 7x7, R34, R50, shuffled (SNN), bbox centre
    nice = {"back": "back", "back+nape": "upperparts", "beak": "bill", "belly": "belly",
            "belly+breast+throat": "underparts", "breast": "breast", "crown": "crown",
            "crown+forehead+leye+reye+nape": "head pattern", "forehead": "forehead", "leye+reye": "eye",
            "lleg+rleg": "leg", "lwing+rwing": "wing", "nape": "nape", "tail": "tail", "throat": "throat"}
    keys = sorted(pp, key=lambda k: -pp[k]["rates"][0])
    fig, ax = plt.subplots(figsize=(FULL, 1.9))
    x = np.arange(len(keys)); w = 0.2
    for j, (idx, c, lab) in enumerate(((0, C_SNN, "SNN"), (2, C_R34, "ResNet-34"), (3, C_R50, "ResNet-50"),
                                       (5, C_GRY, "bounding-box center"))):
        ax.bar(x + (j - 1.5) * w, [pp[k]["rates"][idx] for k in keys], width=w, color=c, label=lab)
    ax.set_xticks(x); ax.set_xticklabels([rf"{nice[k]} ({pp[k]['pairs']})" for k in keys], rotation=30, ha="right", fontsize=6)
    ax.set_ylabel(r"hits on the named part (\%), $\tau=0.2$"); ax.legend(ncol=4, loc="upper right")
    fig.savefig(os.path.join(F, "fig_grounding_parts.pdf")); plt.close(fig)


def fig_emergence():
    E = defaultdict(dict)
    for r in rd("emergence.csv"):                        # perimage/report part B
        E[r["type"]][int(r["t"])] = float(r["AUC"])
    fig, ax = plt.subplots(figsize=(3.3, 1.7))
    for (tp, c, mk) in (("color", C_VER, "o"), ("shape", C_SNN, "s"), ("pattern", C_R50, "^"), ("size/length", C_PUR, "D")):
        ax.plot([1, 2, 3, 4], [E[tp][t] for t in (1, 2, 3, 4)], color=c, marker=mk, label=tp)
    ax.set_xticks([1, 2, 3, 4]); ax.set_xlabel(r"time steps used ($t$)"); ax.set_ylabel("linear-probe concept AUC")
    ax.legend(loc="lower right")
    fig.savefig(os.path.join(F, "fig_emergence.pdf")); plt.close(fig)


def fig_tta_abs():
    tc = defaultdict(dict)
    for r in rd("tta_curves.csv"):
        tc[(r["model"], r["set"])][int(r["k"])] = (float(r["mean"]), float(r["std"]))
    fig, ax = plt.subplots(figsize=(3.3, 1.8))
    ks = [1, 2, 4, 8]
    for (m, c) in (("SNN improved", C_SNN), ("ResNet-34 improved", C_R34)):
        for st, ls in (("A", "-"), ("B", "--")):
            y = np.array([tc[(m, st)][k][0] for k in ks]); s = np.array([tc[(m, st)][k][1] for k in ks])
            ax.errorbar(ks, y, yerr=s, color=c, ls=ls, marker="o", ms=2.4, capsize=1.2, lw=0.9,
                        label=rf"{'SNN' if m.startswith('SNN') else 'ResNet-34'}, set {st}")
    ax.set_xscale("log", base=2); ax.set_xticks(ks); ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel(r"test-time copies averaged ($k$)"); ax.set_ylabel(r"CUB test accuracy (\%)"); ax.legend(loc="lower right")
    fig.savefig(os.path.join(F, "fig_tta_abs.pdf")); plt.close(fig)


if __name__ == "__main__":
    fig_concepts(); fig_reliability(); fig_grounding_parts(); fig_emergence(); fig_tta_abs()
    print("written:", sorted(os.listdir(F)))
