"""reliability.py -- madam item 7: detailed calibration analysis (Brier score + reliability diagrams), CUB test.

Models: improved recipe (lambda_c = 3 + attention), SNN + GRU, ResNet-34 + MLP, ResNet-50 linear, seeds 0-9
(seeds 0-4: gonogo_step2/runs and resnet50_improved/runs; seeds 5-9: seeds10/runs). Read-only; writes only reliability/.

CONCEPTS (112 per image): probability = sigmoid of the concept logit (raw) and after per-concept Platt scaling fitted on
the 899 held-out images (same objective / steps / L2 as calibration_platt; vectorised, as precision_deploy.platt_fit).
  pooled reliability diagram over all 112 x 5,794 (image, concept) pairs: 15 equal-width bins; per bin mean confidence,
  observed frequency, count; pooled ECE; mean per-concept ECE (calibration_ece, 15 bins); Brier = mean (p - y)^2.
  Labels: class-level concept labels (the labels the models were trained on), as in concept_evidence.
CLASSES (200): softmax of the class logits (head applied to the concept probabilities, as the model does).
  top-label reliability diagram (confidence = max softmax, 15 bins); top-label ECE; multi-class Brier
  = mean over images of sum_k (p_k - 1[k = y])^2; NLL; raw and after temperature scaling (T fitted on held-out NLL,
  grid 0.5-5.0 step 0.01).
Descriptive only (EXPERIMENTS.md "Madam item 7"): no pass/fail sentence. Means +- std over 10 seeds; diagrams pool
the bins of all 10 seeds.

Outputs: reliability/report.md, report.json, bins.csv (for the figures), reliability_concepts.png, reliability_classes.png

USAGE (inside New folder\\SpikingResformer-cbm; GPU; ~5-15 min):  python reliability.py
"""
import csv, json, os, sys, time, warnings

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

import numpy as np
import torch

import resnet50_improved as r50i            # patches gonogo_step2 for ResNet-50 (in memory only)
import gonogo_step2 as g2
import precision_deploy as pdp              # vectorised per-concept Platt
import run_aug_views as rav
import run_seeds as rs
from calibration_ece import expected_calibration_error
from train_cbm import DEVICE

OUT = os.path.join(ROOT, "reliability")
rav.OUT_ROOT = OUT                          # (after the imports above, which set their own)
MODELS = ("learned_decoder", "ann34_mlp", r50i.KIND)
LABEL = {"learned_decoder": "SNN + GRU", "ann34_mlp": "ResNet-34 + MLP", r50i.KIND: "ResNet-50 linear"}
SEEDS = tuple(range(10))
NB = 15
EDGES = np.linspace(0, 1, NB + 1)


def safe(p):
    return rav._safe_path(p)


def run_path(kind, seed):
    if seed >= 5:
        return os.path.join(ROOT, "seeds10", "runs", f"{kind}_seed{seed}")
    return os.path.join(ROOT, "resnet50_improved" if kind == r50i.KIND else "gonogo_step2", "runs", f"{kind}_seed{seed}")


@torch.no_grad()
def outputs(kind, seed, n_c):
    ck = torch.load(os.path.join(run_path(kind, seed), "best_acc.pth"), map_location="cpu", weights_only=False)
    m = g2.AttCBM(kind, n_c).to(DEVICE); m.load_state_dict(ck["state"]); m.eval()
    fe = g2.Feats(kind)
    out = {}
    for s in ("held_out", "test"):
        Z, CL = [], []
        for _, x in g2.batches(fe, fe.split(s)):
            h = m.features(x); z = m.cbl.linear(h)
            Z.append(z.cpu().numpy()); CL.append(m.inner.head(torch.sigmoid(z)).float().cpu().numpy())
        out[s] = (np.concatenate(Z), np.concatenate(CL))
    return out, ck["result"]["test_acc"]


def bins(conf, hit):
    """15 equal-width bins (last bin closed) -> counts, sum of confidence, sum of hits."""
    b = np.clip(np.digitize(conf, EDGES[1:-1]), 0, NB - 1)
    return (np.bincount(b, minlength=NB).astype(float), np.bincount(b, conf, NB), np.bincount(b, hit.astype(float), NB))


def ece_from_bins(n, sc, sh):
    return float(np.abs(sc - sh).sum() / n.sum())          # = sum_b (n_b / N) |mean conf_b - freq_b|


def softmax(l, T=1.0):
    z = l / T; z = z - z.max(1, keepdims=True); e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_T(l, y):
    grid = np.arange(0.5, 5.0001, 0.01)
    nll = [-np.log(softmax(l, T)[np.arange(len(y)), y] + 1e-12).mean() for T in grid]
    return float(grid[int(np.argmin(nll))])


def class_metrics(p, y):
    conf, pred = p.max(1), p.argmax(1)
    oh = np.zeros_like(p); oh[np.arange(len(y)), y] = 1
    n, sc, sh = bins(conf, pred == y)
    return {"ece": ece_from_bins(n, sc, sh), "brier": float(((p - oh) ** 2).sum(1).mean()),
            "nll": float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean()), "acc": float((pred == y).mean() * 100),
            "mean_conf": float(conf.mean() * 100)}, (n, sc, sh)


def concept_metrics(p, a):
    n, sc, sh = bins(p.ravel(), a.ravel())
    return {"pooled_ece": ece_from_bins(n, sc, sh), "brier": float(((p - a) ** 2).mean()),
            "mean_concept_ece": float(np.mean([expected_calibration_error(p[:, c], a[:, c]) for c in range(a.shape[1])]))}, (n, sc, sh)


def main():
    os.makedirs(OUT, exist_ok=True)
    before = rav.fingerprint_protected()
    print(f"[Guard] fingerprinted {len(before)} existing files; writes confined to {OUT}")
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    lab = {}
    for s in ("held_out", "test"):
        z = np.load(os.path.join(rs.CACHE_DIR, f"{s}.npz")); lab[s] = (z["attrs"].astype(np.float32), z["cids"].astype(np.int64))
    n_c = lab["test"][0].shape[1]
    R = {k: {} for k in MODELS}
    B = {(k, w, v): [np.zeros(NB)] * 3 for k in MODELS for w in ("concept", "class") for v in ("raw", "cal")}
    t0 = time.time()
    for k in MODELS:
        for s in SEEDS:
            o, acc_ck = outputs(k, s, n_c)
            Zh, Lh = o["held_out"]; Zt, Lt = o["test"]
            a_h, y_h = lab["held_out"]; a_t, y_t = lab["test"]
            pa, pb = pdp.platt_fit(Zh.astype(np.float64), a_h.astype(np.float64))
            P = {"raw": 1 / (1 + np.exp(-Zt.astype(np.float64))), "cal": 1 / (1 + np.exp(-(pa[None] * Zt + pb[None])))}
            T = fit_T(Lh, y_h)
            Q = {"raw": softmax(Lt), "cal": softmax(Lt, T)}
            r = {"T": T, "checkpoint_test_acc": acc_ck}
            for v in ("raw", "cal"):
                cm, cb = concept_metrics(P[v], a_t); km, kb = class_metrics(Q[v], y_t)
                r[f"concept_{v}"], r[f"class_{v}"] = cm, km
                B[(k, "concept", v)] = [x + y for x, y in zip(B[(k, "concept", v)], cb)]
                B[(k, "class", v)] = [x + y for x, y in zip(B[(k, "class", v)], kb)]
            if abs(r["class_raw"]["acc"] - acc_ck) > 0.05:
                print(f"  WARNING {k} seed {s}: recomputed accuracy {r['class_raw']['acc']:.2f} vs checkpoint {acc_ck:.2f}")
            R[k][s] = r
            print(f"  {LABEL[k]} seed {s}: acc {r['class_raw']['acc']:.2f} | class ECE {r['class_raw']['ece']:.4f} -> "
                  f"{r['class_cal']['ece']:.4f} (T {T:.2f}) | concept pooled ECE {r['concept_raw']['pooled_ece']:.4f} -> "
                  f"{r['concept_cal']['pooled_ece']:.4f} | {(time.time() - t0) / 60:.1f} min", flush=True)
    # ---------------------------------------------------------------- report
    ms = lambda k, f: (np.mean([f(R[k][s]) for s in SEEDS]), np.std([f(R[k][s]) for s in SEEDS], ddof=1))
    fm = lambda m, d=4: f"{m[0]:.{d}f} ± {m[1]:.{d}f}"
    md = ["# Madam item 7: calibration in detail (improved models, 10 seeds, CUB test 5,794 images)", "",
          "Raw = model output; calibrated = per-concept Platt (concepts) / temperature scaling (classes), both fitted on the "
          "899 held-out images only. Mean ± std over 10 seeds. Lower is better for ECE, Brier and NLL.", "",
          "## Concepts (112 per image, class-level labels)", "",
          "| Model | Pooled ECE raw | Pooled ECE cal | Mean per-concept ECE raw -> cal | Brier raw | Brier cal |", "|---|---|---|---|---|---|"]
    for k in MODELS:
        md.append(f"| {LABEL[k]} | {fm(ms(k, lambda r: r['concept_raw']['pooled_ece']))} | {fm(ms(k, lambda r: r['concept_cal']['pooled_ece']))} | "
                  f"{ms(k, lambda r: r['concept_raw']['mean_concept_ece'])[0]:.4f} -> {ms(k, lambda r: r['concept_cal']['mean_concept_ece'])[0]:.4f} | "
                  f"{fm(ms(k, lambda r: r['concept_raw']['brier']))} | {fm(ms(k, lambda r: r['concept_cal']['brier']))} |")
    md += ["", "## Classes (200 species, top-label)", "",
           "| Model | Accuracy % | Mean confidence % raw | ECE raw | ECE after T | Brier raw | Brier after T | NLL raw -> after T | T |",
           "|---|---|---|---|---|---|---|---|---|"]
    for k in MODELS:
        md.append(f"| {LABEL[k]} | {fm(ms(k, lambda r: r['class_raw']['acc']), 2)} | {ms(k, lambda r: r['class_raw']['mean_conf'])[0]:.2f} | "
                  f"{fm(ms(k, lambda r: r['class_raw']['ece']))} | {fm(ms(k, lambda r: r['class_cal']['ece']))} | "
                  f"{fm(ms(k, lambda r: r['class_raw']['brier']))} | {fm(ms(k, lambda r: r['class_cal']['brier']))} | "
                  f"{ms(k, lambda r: r['class_raw']['nll'])[0]:.3f} -> {ms(k, lambda r: r['class_cal']['nll'])[0]:.3f} | "
                  f"{fm(ms(k, lambda r: r['T']), 2)} |")
    md += ["", "Mean confidence above accuracy = over-confident; below = under-confident. Diagrams: reliability_concepts.png, "
           "reliability_classes.png (bins of all 10 seeds pooled); numbers per bin in bins.csv.", "", "Descriptive only (no "
           "pass/fail sentence was registered for this item)."]
    rows = []
    for (k, w, v), (n, sc, sh) in B.items():
        for i in range(NB):
            rows.append([LABEL[k], w, v, f"{EDGES[i]:.4f}", f"{EDGES[i + 1]:.4f}", int(n[i]),
                         f"{sc[i] / n[i]:.6f}" if n[i] else "", f"{sh[i] / n[i]:.6f}" if n[i] else ""])
    with open(safe(os.path.join(OUT, "bins.csv")), "w", newline="", encoding="utf-8") as f:
        w_ = csv.writer(f); w_.writerow(["model", "target", "version", "bin_low", "bin_high", "count", "mean_confidence", "observed_frequency"]); w_.writerows(rows)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        for w in ("concept", "class"):
            fig, ax = plt.subplots(2, 3, figsize=(12, 7.5), sharex=True, sharey=True)
            for j, k in enumerate(MODELS):
                for i, v in enumerate(("raw", "cal")):
                    n, sc, sh = B[(k, w, v)]; m = n > 0
                    a = ax[i, j]
                    a.plot([0, 1], [0, 1], "--", color="grey", lw=1)
                    a.bar(EDGES[:-1][m] + 0.5 / NB, (sh[m] / n[m]), width=1 / NB * 0.9, color="#4C72B0", alpha=0.85, label="observed")
                    a.plot((sc[m] / n[m]), (sh[m] / n[m]), "o-", color="#C44E52", ms=3, lw=1, label="mean confidence")
                    e = ece_from_bins(n, sc, sh)
                    a.set_title(f"{LABEL[k]} - {'raw' if v == 'raw' else ('Platt' if w == 'concept' else 'temperature')}\nECE {e:.4f}", fontsize=9)
                    if i == 1: a.set_xlabel("confidence")
                    if j == 0: a.set_ylabel("observed frequency" if w == "concept" else "accuracy")
            ax[0, 0].legend(fontsize=7, loc="upper left")
            fig.suptitle(f"Reliability diagrams, {'concepts (112 x 5,794 pairs per seed)' if w == 'concept' else 'classes (top-label)'}; 10 seeds pooled")
            fig.tight_layout(); fig.savefig(safe(os.path.join(OUT, f"reliability_{w}{'s' if w == 'concept' else 'es'}.png")), dpi=150); plt.close(fig)
    except Exception as e:
        md.append(f"\n(Figures not drawn: {type(e).__name__}: {e}; bins.csv has the data.)")
    J = {k: {str(s): R[k][s] for s in SEEDS} for k in MODELS}
    open(safe(os.path.join(OUT, "report.md")), "w", encoding="utf-8").write("\n".join(md) + "\n")
    json.dump(J, open(safe(os.path.join(OUT, "report.json")), "w"), indent=1)
    print("\n".join(md))
    rav._guard_report(before)


if __name__ == "__main__":
    main()
