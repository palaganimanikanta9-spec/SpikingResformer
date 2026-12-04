"""seeds10.py -- madam item 6: more random seeds and statistically stronger SNN vs ANN comparisons (CUB, improved recipe).

The improved recipe (gonogo_step2: lambda_c = 3 + 8-head attention readout, 8 cached views, 50 epochs, epoch chosen
on held-out class accuracy) has seeds 0-4 for SNN + GRU, ResNet-34 + MLP (gonogo_step2/runs) and ResNet-50 linear
(resnet50_improved/runs). This script trains seeds 5-9 of all three with the SAME code (gonogo_step2.train, read-only
import; ResNet-50 patching from resnet50_improved), writing only to seeds10/, then reports all 10 seeds.

STATISTICS (fixed before running; EXPERIMENTS.md "Madam item 6"):
  per model: test accuracy and concept AUC, mean +- std over 10 seeds.
  SNN - ResNet-34 and SNN - ResNet-50: per-image correctness; HIERARCHICAL bootstrap (10,000 resamples, seed
  20260826): resample the 10 seeds with replacement, then the 5,794 test images with replacement; statistic = mean
  difference over the drawn seeds and images. Also per-seed differences (paired by seed) and how many are > 0.
  Allowed sentences:
    S1 "SNN and ResNet-34 are equivalent within +-1 pt"  iff the 90 % hierarchical CI lies inside (-1, +1)  (TOST)
    S2 "SNN is more accurate than ResNet-34"             iff 95 % CI lower bound > 0 AND >= 8 of 10 seeds > 0
    S3 "ResNet-50 is more accurate than the SNN"         iff 95 % CI upper bound of SNN - ResNet-50 < 0
  Also shown: the same numbers with seeds 0-4 only (to show whether 5 more seeds changed anything).

USAGE (inside New folder\\SpikingResformer-cbm; GPU; run alone):
  python seeds10.py            # trains 15 models (~30-60 min), resumable, then the report
  python seeds10.py --report   # report only
"""
import argparse, json, os, sys, time, warnings

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

import numpy as np

import resnet50_improved as r50i            # patches gonogo_step2 for ResNet-50 (in memory only)
import gonogo_step2 as g2
import run_aug_views as rav

OUT = os.path.join(ROOT, "seeds10")
g2.OUT = OUT                                  # new runs go to seeds10/runs (g2._guard allows only CACHE / OUT)
rav.OUT_ROOT = OUT
NEW_SEEDS = (5, 6, 7, 8, 9)
OLD = {"learned_decoder": os.path.join(ROOT, "gonogo_step2", "runs"), "ann34_mlp": os.path.join(ROOT, "gonogo_step2", "runs"),
       r50i.KIND: os.path.join(ROOT, "resnet50_improved", "runs")}
MODELS = ("learned_decoder", "ann34_mlp", r50i.KIND)
LABEL = {"learned_decoder": "SNN + GRU (improved)", "ann34_mlp": "ResNet-34 + MLP (improved)",
         r50i.KIND: "ResNet-50 linear (improved)"}
BOOT_SEED, N_BOOT = 20260826, 10_000


def run_path(kind, seed):
    d = OLD[kind] if seed < 5 else os.path.join(OUT, "runs")
    return os.path.join(d, f"{kind}_seed{seed}")


def train_all():
    rows_all = rav.split_rows()
    n_c = rav.n_concepts_of(rows_all["train_fit"])
    lab = rav.train_labels(rows_all["train_fit"])
    sp = {}
    for s in ("held_out", "test"):
        z = np.load(os.path.join(rav.rs.CACHE_DIR, f"{s}.npz")); sp[s] = (z["attrs"], z["cids"])
    t0 = time.time()
    for s in NEW_SEEDS:
        for k in MODELS:
            fe = g2.Feats(k)
            g2.train(k, s, lab, (fe.split("held_out"),) + sp["held_out"], (fe.split("test"),) + sp["test"], n_c)
            print(f"[seeds10] {LABEL[k]} seed {s} finished | {(time.time() - t0) / 60:.1f} min so far", flush=True)


def hboot(C, rng, n_boot=N_BOOT):
    """C: [S, N] per-seed per-image differences (-1/0/1). Hierarchical bootstrap of the mean."""
    S, N = C.shape
    out = np.empty(n_boot)
    for b in range(n_boot):
        ss = rng.integers(0, S, S)
        ii = rng.integers(0, N, N)
        out[b] = C[ss][:, ii].mean()
    return out * 100


def compare(cor, a, b, seeds):
    C = np.stack([cor[a][s] - cor[b][s] for s in seeds]).astype(np.float32)
    bs = hboot(C, np.random.default_rng(BOOT_SEED))
    per = (C.mean(1) * 100).tolist()
    return {"diff": float(C.mean() * 100), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "ci90": [float(np.percentile(bs, 5)), float(np.percentile(bs, 95))], "per_seed": per,
            "seeds_positive": int(sum(p > 0 for p in per))}


def report():
    y = np.load(os.path.join(rav.rs.CACHE_DIR, "test.npz"))["cids"]
    seeds = tuple(range(10))
    res = {k: {s: json.load(open(os.path.join(run_path(k, s), "result.json"))) for s in seeds} for k in MODELS}
    cor = {k: {s: (np.load(os.path.join(run_path(k, s), "test_outputs_acc.npz"))["pred"] == y).astype(np.float32) for s in seeds} for k in MODELS}
    ms = lambda v: f"{np.mean(v):.2f} ± {np.std(v, ddof=1):.2f}"
    md = ["# Madam item 6: 10 seeds, improved recipe (CUB test, 5,794 images)", "",
          "| Model | Accuracy % (10 seeds) | seeds 0-4 | seeds 5-9 | Concept AUC | per-seed accuracy |", "|---|---|---|---|---|---|"]
    J = {"models": {}}
    for k in MODELS:
        acc = [res[k][s]["test_acc"] for s in seeds]; auc = [res[k][s]["test_concept_auc"] for s in seeds]
        J["models"][k] = {"acc": acc, "auc": auc}
        md.append(f"| {LABEL[k]} | {ms(acc)} | {np.mean(acc[:5]):.2f} | {np.mean(acc[5:]):.2f} | {np.mean(auc):.4f} | " +
                  ", ".join(f"{a:.2f}" for a in acc) + " |")
    md += ["", "## Comparisons (hierarchical bootstrap over seeds and images, 10,000 resamples)", "",
           "| Comparison | seeds | Difference (pt) | 95 % CI | 90 % CI | seeds > 0 |", "|---|---|---|---|---|---|"]
    for a, b in (("learned_decoder", "ann34_mlp"), ("learned_decoder", r50i.KIND)):
        for tag, ss in (("0-9", seeds), ("0-4", seeds[:5])):
            r = compare(cor, a, b, ss); J[f"{a}-{b}_{tag}"] = r
            md.append(f"| SNN - {LABEL[b]} | {tag} | {r['diff']:+.2f} | [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] | "
                      f"[{r['ci90'][0]:+.2f}, {r['ci90'][1]:+.2f}] | {r['seeds_positive']}/{len(ss)} |")
    r34, r50 = J["learned_decoder-ann34_mlp_0-9"], J[f"learned_decoder-{r50i.KIND}_0-9"]
    s1 = r34["ci90"][0] > -1 and r34["ci90"][1] < 1
    s2 = r34["ci95"][0] > 0 and r34["seeds_positive"] >= 8
    s3 = r50["ci95"][1] < 0
    J.update({"S1_equivalent_r34": s1, "S2_snn_better_r34": s2, "S3_r50_better": s3})
    md += ["", "## Allowed sentences (pre-registered, 10 seeds)", "",
           f"- S1 \"SNN and ResNet-34 are equivalent within ±1 pt\": **{'ALLOWED' if s1 else 'NOT allowed'}** (90 % CI must be inside (-1, +1))",
           f"- S2 \"SNN is more accurate than ResNet-34\": **{'ALLOWED' if s2 else 'NOT allowed'}** (95 % CI > 0 and >= 8/10 seeds)",
           f"- S3 \"ResNet-50 is more accurate than the SNN\": **{'ALLOWED' if s3 else 'NOT allowed'}** (95 % CI upper bound < 0)"]
    open(rav._safe_path(os.path.join(OUT, "report.md")), "w", encoding="utf-8").write("\n".join(md) + "\n")
    json.dump(J, open(rav._safe_path(os.path.join(OUT, "report.json")), "w"), indent=1)
    print("\n".join(md))


def main(a):
    os.makedirs(OUT, exist_ok=True)
    before = rav.fingerprint_protected()
    print(f"[Guard] fingerprinted {len(before)} existing files; writes confined to {OUT}")
    if not a.report:
        train_all()
    report()
    rav._guard_report(before)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    main(ap.parse_args())
