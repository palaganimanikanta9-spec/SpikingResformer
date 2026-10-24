"""
ablation_att_lambda.py -- factorial ablation: readout (mean pooling vs attention) x concept-loss weight lambda_c.

WHY (reviewer, major concerns 1 and 6): the improved model changed TWO things at once -- lambda_c 1 -> 3 and mean
pooling -> 8-head attention readout -- so the gain cannot be attributed to either. This script fills the 2 x 4 grid
    readout in {mean, attention}  x  lambda_c in {1, 2, 3, 5}
for both the spiking CBM (SNN + GRU) and the capacity-matched ResNet-34 + MLP, seeds 0, 1, 2, with the SAME recipe.

WHAT ALREADY EXISTS (read, never retrained):
    mean,      lambda_c = 1  -> gonogo_step1 variant "base" (= aug_views/runs, the main model)
    mean,      lambda_c = 2, 3, 5 -> gonogo_step1/runs/lc2, lc3, lc5
    attention, lambda_c = 3  -> gonogo_step2/runs
WHAT IS NEW (trained here, 2 models x 3 lambda x 3 seeds = 18 runs):
    attention, lambda_c = 1, 2, 5 -> ablation_att_lambda/lc<l>/runs/<model>_seed<s>/
Every new run uses gonogo_step2's code unchanged (AttCBM, training loop, selection on held-out class accuracy,
NEC = 5 against a size-matched random-112 layer); only its LAMBDA_C and output folder are set in memory.

REPORT (ablation_att_lambda/report.md): for every cell, test accuracy, concept error rate and NEC-5 gap to
random-112 (mean of 3 seeds); attention-minus-mean gain at every lambda_c (paired bootstrap over test images,
10,000 resamples, seed 20260826); the interaction (attention gain at lambda_c = 3 minus at lambda_c = 1).

USAGE (inside New folder\\SpikingResformer-cbm, GPU; needs the spatial_cache built by gonogo_step2):
  python ablation_att_lambda.py --dry-run     # 1 epoch, 2 batches, 1 cell; writes ablation_att_lambda_dry/ only
  python ablation_att_lambda.py               # 18 runs + NEC + report, resumable (re-run after a stop)
  python ablation_att_lambda.py --report
"""
import argparse, json, os, sys, time, warnings

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

import numpy as np

import gonogo_step2 as g2
import run_aug_views as rav
import run_seeds as rs

LAMBDAS = (1.0, 2.0, 3.0, 5.0)
NEW_LAMBDAS = (1.0, 2.0, 5.0)
SEEDS = (0, 1, 2)
MODELS = g2.MODELS
LABEL = {"learned_decoder": "SNN + GRU", "ann34_mlp": "ResNet-34 + MLP"}
OUT_ROOT = os.path.join(ROOT, "ablation_att_lambda")
STEP1 = os.path.join(ROOT, "gonogo_step1")
STEP2 = os.path.join(ROOT, "gonogo_step2")
VARIANT = {1.0: "base", 2.0: "lc2", 3.0: "lc3", 5.0: "lc5"}


def tag(lc):
    return f"lc{lc:g}"


def set_lambda(lc, root):
    """Point gonogo_step2 at one lambda_c and one output folder (in memory only)."""
    g2.LAMBDA_C = lc
    g2.OUT = os.path.join(root, tag(lc))
    os.makedirs(g2.OUT, exist_ok=True)


# ---------------------------------------------------------------------------------------------- per-image outputs
def correct_att(kind, seed, lc):
    d = os.path.join(STEP2, "runs") if lc == 3.0 else os.path.join(OUT_ROOT, tag(lc), "runs")
    return os.path.join(d, f"{kind}_seed{seed}", "test_outputs_acc.npz")


def correct_mean(kind, seed, lc):
    if lc == 1.0:
        return os.path.join(rav.RUNS_DIR, f"{kind}_seed{seed}", "test_outputs_acc.npz")
    return os.path.join(STEP1, "runs", VARIANT[lc], f"{kind}_seed{seed}", "test_outputs_acc.npz")


def nec_att(kind, seed, lc):
    d = STEP2 if lc == 3.0 else os.path.join(OUT_ROOT, tag(lc))
    return json.load(open(os.path.join(d, "nec", f"{kind}_seed{seed}.json")))


def nec_mean(kind, seed, lc):
    return json.load(open(os.path.join(STEP1, "nec", f"{VARIANT[lc]}_{kind}_seed{seed}.json")))


def boot(ca, cb):
    d = (np.asarray(ca, float) - np.asarray(cb, float)).mean(0) * 100
    rng = np.random.default_rng(g2.BOOT_SEED); n = len(d)
    m = np.concatenate([d[rng.integers(0, n, size=(1000, n))].mean(1) for _ in range(g2.N_BOOT // 1000)])
    return [float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def report(cids, attrs):
    f = lambda g: f"{g[0]:+.2f} [{g[1]:+.2f}, {g[2]:+.2f}]"
    J = {"seeds": list(SEEDS), "cells": {}, "gain_att_minus_mean": {}, "interaction_lc3_minus_lc1": {}}
    md = ["# Ablation: readout (mean vs attention) x concept-loss weight lambda_c", "",
          f"Seeds {list(SEEDS)}; test accuracy and NEC = 5 gap to a size-matched random-112 layer are means over seeds; "
          "CIs are paired bootstrap over the 5,794 test images (10,000 resamples), seed-averaged within each resample.", ""]
    for k in MODELS:
        md += [f"## {LABEL[k]}", "",
               "| lambda_c | Mean: acc | Mean: concept err % | Mean: NEC-5 - random | Attention: acc | Attention: concept err % "
               "| Attention: NEC-5 - random | Attention - mean, acc (95% CI) |", "|---|---|---|---|---|---|---|---|"]
        gains = {}
        for lc in LAMBDAS:
            row = {}
            cm = [np.load(correct_mean(k, s, lc)) for s in SEEDS]
            ca = [np.load(correct_att(k, s, lc)) for s in SEEDS]
            okm = [z["pred"] == cids for z in cm]; oka = [z["pred"] == cids for z in ca]
            errm = [float(((z["cs"] > 0.5) != attrs).mean() * 100) for z in cm]
            erra = [float(((z["cs"] > 0.5) != attrs).mean() * 100) for z in ca]
            nm = [nec_mean(k, s, lc) for s in SEEDS]; na = [nec_att(k, s, lc) for s in SEEDS]
            gm = boot([u["trained"]["test_correct"] for u in nm], [u["random112"]["test_correct"] for u in nm])
            ga = boot([u["trained"]["test_correct"] for u in na], [u["random112"]["test_correct"] for u in na])
            gains[lc] = (oka, okm)
            g = boot(oka, okm)
            row = {"mean_acc": float(np.mean([o.mean() * 100 for o in okm])), "att_acc": float(np.mean([o.mean() * 100 for o in oka])),
                   "mean_concept_err": float(np.mean(errm)), "att_concept_err": float(np.mean(erra)),
                   "mean_nec5_minus_random": gm, "att_nec5_minus_random": ga, "att_minus_mean_acc": g}
            J["cells"].setdefault(k, {})[f"{lc:g}"] = row
            md.append(f"| {lc:g} | {row['mean_acc']:.2f} | {row['mean_concept_err']:.1f} | {f(gm)} | {row['att_acc']:.2f} | "
                      f"{row['att_concept_err']:.1f} | {f(ga)} | {f(g)} |")
        # interaction: (att - mean at lc 3) - (att - mean at lc 1), per image
        a3, m3 = gains[3.0]; a1, m1 = gains[1.0]
        d3 = np.asarray(a3, float) - np.asarray(m3, float); d1 = np.asarray(a1, float) - np.asarray(m1, float)
        inter = boot(d3, d1)
        J["interaction_lc3_minus_lc1"][k] = inter
        md += ["", f"Interaction (attention gain at lambda_c = 3 minus at lambda_c = 1): {f(inter)}", ""]
    # SNN - ANN in every cell
    md += ["## SNN + GRU minus ResNet-34 + MLP, same cell (accuracy, 95% CI)", "", "| lambda_c | Mean pooling | Attention |",
           "|---|---|---|"]
    J["snn_minus_ann"] = {}
    for lc in LAMBDAS:
        sm = [np.load(correct_mean("learned_decoder", s, lc))["pred"] == cids for s in SEEDS]
        am = [np.load(correct_mean("ann34_mlp", s, lc))["pred"] == cids for s in SEEDS]
        sa = [np.load(correct_att("learned_decoder", s, lc))["pred"] == cids for s in SEEDS]
        aa = [np.load(correct_att("ann34_mlp", s, lc))["pred"] == cids for s in SEEDS]
        gm, ga = boot(sm, am), boot(sa, aa)
        J["snn_minus_ann"][f"{lc:g}"] = {"mean": gm, "attention": ga}
        md.append(f"| {lc:g} | {f(gm)} | {f(ga)} |")
    md += ["", "Mean-pooling cells and attention at lambda_c = 3 are the existing runs (gonogo_step1, gonogo_step2), "
           "restricted to seeds 0-2; attention at lambda_c = 1, 2, 5 is new. Same data, views, recipe and selection rule."]
    os.makedirs(OUT_ROOT, exist_ok=True)
    open(os.path.join(OUT_ROOT, "report.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    json.dump(J, open(os.path.join(OUT_ROOT, "report.json"), "w"), indent=1)
    print("\n".join(md))


def main(a):
    global OUT_ROOT
    rows_all = rav.split_rows()
    n_concepts = rav.n_concepts_of(rows_all["train_fit"])
    splits = {}
    for s in ("train_fit", "held_out", "test"):
        z = np.load(os.path.join(rs.CACHE_DIR, f"{s}.npz")); splits[s] = (None, z["attrs"], z["cids"])
    if not a.report and not os.path.isfile(g2.cpath("test", "snn")):
        raise SystemExit("[Stop] spatial_cache/ not found: run inside New folder\\SpikingResformer-cbm "
                         "(gonogo_step2.py --build-cache must have been run).")
    if a.dry_run:
        OUT_ROOT = OUT_ROOT + "_dry"
        set_lambda(1.0, OUT_ROOT)
        lab = rav.train_labels(rows_all["train_fit"])
        fe = g2.Feats("learned_decoder")
        held = (fe.split("held_out")[:64], splits["held_out"][1][:64], splits["held_out"][2][:64])
        test = (fe.split("test")[:64], splits["test"][1][:64], splits["test"][2][:64])
        g2.DRY = True                                   # 1 view, 1 epoch
        g2.train("learned_decoder", 0, lab, held, test, n_concepts, max_batches=2)
        print(f"[Dry run] ok: one attention model at lambda_c = 1 trained for 2 batches; output only in {OUT_ROOT}/")
        return
    if not a.report:
        g2.fast_path()
        lab = rav.train_labels(rows_all["train_fit"])
        t0 = time.time()
        for lc in NEW_LAMBDAS:
            set_lambda(lc, OUT_ROOT)
            for s in SEEDS:
                for k in MODELS:
                    fe = g2.Feats(k)
                    held = (fe.split("held_out"), splits["held_out"][1], splits["held_out"][2])
                    test = (fe.split("test"), splits["test"][1], splits["test"][2])
                    print(f"\n[lambda_c {lc:g}] {LABEL[k]} seed {s}  ({(time.time() - t0) / 60:.0f} min so far)")
                    g2.train(k, s, lab, held, test, n_concepts)
                    g2.nec_unit(k, s, splits, n_concepts)
    report(splits["test"][2], splits["test"][1])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report", action="store_true")
    main(ap.parse_args())
