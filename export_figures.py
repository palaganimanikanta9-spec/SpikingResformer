"""export_figures.py -- round 2, figure data export for Bhargav (CPU only, reads existing outputs, no model runs).

Writes plain CSVs (one header row) to for_figures/ and nothing else:
  noise_dose.csv            model, eps, flip_pct, ci_low, ci_high
                            (from noise_dose/outputs: class changed vs clean in >= 1 of 2 draws, pooled over seeds,
                            Wilson 95% CI; model = "<SNN|ResNet-34> <main|improved>")
  tta_curves.csv            model, set, k, mean, std          (tta_confirm/report.json; std over 5 seeds, ddof 1)
  perimage_corrections.csv  model, trained_labels, correction_labels, fraction, accuracy
                            (perimage/report.json, mean over 3 seeds; fraction 0 = no correction)
                            NOTE: the task asked for (model, labels, fraction, accuracy); "labels" is split into the
                            labels the concepts were trained on and the labels used for the correction, because both vary.
  emergence.csv             type, t, AUC                       (perimage/report.json part B)
  (round 4 additions)
  layer_chaos.csv           layer_index, layer, comparison, flip_pct, any_image_pct          (R3-A, layer_chaos/layers.csv)
  noise_aug.csv             metric, model, value_pct, std_over_seeds, ci_low, ci_high       (R3-B, noise_aug/report.json)
  confidence_bins.csv       measurement, confidence_bin, pairs, share_pct, change_rate_pct, ci_low, ci_high  (R3-E)
  cross_hardware.csv        model, seed, acc_laptop, acc_t4, auc_laptop, auc_t4, changed_pct (R3-C)

USAGE (inside New folder\\SpikingResformer-cbm):  python export_figures.py
"""
import csv, json, os, sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "for_figures")
NAME = {"learned_decoder": "SNN", "ann34_mlp": "ResNet-34"}


def wilson(k, n):
    z = 1.96; ph = k / n; den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den; h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return 100 * (c - h), 100 * (c + h)


def write(name, header, rows):
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, name)
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    print(f"[export] {p}: {len(rows)} rows")


def noise_dose():
    d = os.path.join(ROOT, "noise_dose", "outputs")
    meta = json.load(open(os.path.join(d, "meta.json")))
    rows = []
    for st, seeds in (("main", (0, 1, 2)), ("improved", (0, 1, 2, 3, 4))):
        for k in NAME:
            for e in meta["epss"]:
                tag = f"{e:.0e}"
                anyc = []
                for s in seeds:
                    z = np.load(os.path.join(d, f"{st}_{k}_seed{s}.npz"))
                    a = np.zeros(len(z["clean"]), bool)
                    for dd in range(meta["draws"]):
                        a |= z[f"{tag}_d{dd}"] != z["clean"]
                    anyc.append(a)
                a = np.concatenate(anyc); lo, hi = wilson(int(a.sum()), len(a))
                rows.append([f"{NAME[k]} {st}", e, round(a.mean() * 100, 4), round(lo, 4), round(hi, 4)])
    write("noise_dose.csv", ["model", "eps", "flip_pct", "ci_low", "ci_high"], rows)


def tta_curves():
    J = json.load(open(os.path.join(ROOT, "tta_confirm", "report.json")))
    rows = []
    for key, d in J["acc"].items():
        k, st = key.split("/")
        for kk, v in d.items():
            rows.append([f"{NAME[k]} improved", st, int(kk[1:]), round(float(np.mean(v)), 4), round(float(np.std(v, ddof=1)), 4)])
    write("tta_curves.csv", ["model", "set", "k", "mean", "std"], rows)


def perimage():
    J = json.load(open(os.path.join(ROOT, "perimage", "report.json")))
    rows = []
    for key, runs in J["A"].items():
        if key.count("/") != 1 or not isinstance(runs, list):
            continue
        k, tr = key.split("/")
        rows.append([NAME[k], tr, "none", 0.0, round(float(np.mean([r["acc"] for r in runs])), 4)])
        for f in sorted(runs[0]["int"]):
            for corr in ("image", "class"):
                rows.append([NAME[k], tr, corr, float(f), round(float(np.mean([r["int"][f][corr] for r in runs])), 4)])
    write("perimage_corrections.csv", ["model", "trained_labels", "correction_labels", "fraction", "accuracy"], rows)
    rows = [[ty, t + 1, round(float(a), 6)] for ty, v in J["B"].items() for t, a in enumerate(v["auc"])]
    write("emergence.csv", ["type", "t", "AUC"], rows)


def layer_chaos():
    """R3-A (layer_chaos/layers.csv): long format, one row per (layer, comparison)."""
    comps = [("eps1e-07", "noise eps 1e-7"), ("eps1e-06", "noise eps 1e-6"), ("fp64_vs_P0", "fp64 vs fp32 P0 default"),
             ("fp64_vs_P1", "fp64 vs fp32 P1 TF32 off"), ("fp64_vs_P2", "fp64 vs fp32 P2 TF32 on"),
             ("fp32_pairs_mean", "fp32 vs fp32 (mean of 3 pairs)")]
    rows = []
    with open(os.path.join(ROOT, "layer_chaos", "layers.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for c, lab in comps:
                rows.append([int(r["layer_index"]), r["layer"], lab, float(r[f"flip_pct_{c}"]), float(r[f"any_img_pct_{c}"])])
    write("layer_chaos.csv", ["layer_index", "layer", "comparison", "flip_pct", "any_image_pct"], rows)


def noise_aug():
    """R3-B (noise_aug/report.json). value = mean over 5 seeds (std over seeds, ddof 1) for single models;
    for 'NOISE-AUG minus STANDARD' value = difference with the paired-bootstrap 95% CI."""
    J = json.load(open(os.path.join(ROOT, "noise_aug", "report.json")))
    lab = {"standard": "SNN STANDARD", "noiseaug": "SNN NOISE-AUG"}
    rows = []
    ms = lambda v: [round(float(np.mean(v)), 4), round(float(np.std(v, ddof=1)), 4), "", ""]
    for k in lab:
        rows.append(["E1 accuracy (clean, single pass)", lab[k]] + ms(J["E1"]["acc"][k]))
    d = J["E1"]["diff"]; rows.append(["E1 accuracy (clean, single pass)", "NOISE-AUG minus STANDARD", round(d[0], 4), "", round(d[1], 4), round(d[2], 4)])
    for k in lab:
        rows.append(["E2 flip rate eps 1e-6 (1,000 images)", lab[k], round(J["E2"]["rate"][k], 4), "", "", ""])
    rows.append(["E2 flip rate eps 1e-6 (1,000 images)", "ResNet-34 + MLP (3 seeds)", round(J["E2"]["r34"], 4), "", "", ""])
    d = J["E2"]["diff"]; rows.append(["E2 flip rate eps 1e-6 (1,000 images)", "NOISE-AUG minus STANDARD", round(d[0], 4), "", round(d[1], 4), round(d[2], 4)])
    for s in ("P1", "P2"):
        m = f"E3 predictions changed P0 vs {s}"
        for k in lab:
            rows.append([m, lab[k], round(J["E3"][s]["rate"][k], 4), "", "", ""])
        rows.append([m, "ResNet-34 + MLP (3 seeds)", round(J["E3"][s]["r34"], 4), "", "", ""])
        d = J["E3"][s]["diff"]; rows.append([m, "NOISE-AUG minus STANDARD", round(d[0], 4), "", round(d[1], 4), round(d[2], 4)])
    for k in lab:
        rows.append(["E4 accuracy k=8 TTA (set A)", lab[k]] + ms(J["E4"][k]))
    write("noise_aug.csv", ["metric", "model", "value_pct", "std_over_seeds", "ci_low", "ci_high"], rows)


def confidence_bins():
    """R3-E (confidence_bins/report.json): change rate per confidence bin, bootstrap 95% CI over images."""
    J = json.load(open(os.path.join(ROOT, "confidence_bins", "report.json")))
    rows = []
    for meas, r in J.items():
        if not isinstance(r, dict) or "rate_pct" not in r:
            continue
        for k, b in enumerate(J["bins"]):
            rows.append([meas, b, r["pairs"][k], round(r["share_pct"][k], 4), round(r["rate_pct"][k], 4),
                         round(r["ci_low"][k], 4), round(r["ci_high"][k], 4)])
    write("confidence_bins.csv", ["measurement", "confidence_bin", "pairs", "share_pct", "change_rate_pct", "ci_low", "ci_high"], rows)


def cross_hardware():
    """R3-C (cross_hardware/report.json): per head and seed, laptop RTX 3050 vs Tesla T4 features."""
    J = json.load(open(os.path.join(ROOT, "cross_hardware", "report.json")))
    rows = []
    for k, lab in (("standard", "SNN STANDARD"), ("noiseaug", "SNN NOISE-AUG")):
        h = J["per_head"][k]
        for s in range(len(h["acc_t4"])):
            rows.append([lab, s, round(h["acc_laptop"][s], 4), round(h["acc_t4"][s], 4), round(h["auc_laptop"][s], 6),
                         round(h["auc_t4"][s], 6), round(h["changed_pct"][s], 4)])
    write("cross_hardware.csv", ["model", "seed", "acc_laptop", "acc_t4", "auc_laptop", "auc_t4", "changed_pct"], rows)


if __name__ == "__main__":
    for f in (noise_dose, tta_curves, perimage, layer_chaos, noise_aug, confidence_bins, cross_hardware):
        try:
            f()
        except Exception as e:
            print(f"[export] {f.__name__} FAILED: {type(e).__name__}: {e}")
            sys.exit(1)
