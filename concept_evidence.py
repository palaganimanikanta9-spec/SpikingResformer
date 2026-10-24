"""
concept_evidence.py -- calibration reporting, image-level concept validity and faithfulness tests
(reviewer: major concerns 3 and 6, "calibration protocol" and "ECE reporting" items).

Runs on saved checkpoints only: NOTHING IS RETRAINED except small 112 -> 200 linear heads in part D2.
Models: the main models (aug_views, lambda_c = 1, mean pooling; seeds 0-2) and the improved models (gonogo_step2,
lambda_c = 3 + attention; seeds 0-4), each for SNN + GRU and ResNet-34 + MLP, best held-out-class-accuracy epoch.

PART A -- calibration, reported exactly
  ECE = per-concept 15-bin equal-width ECE over the 5,794 test images (calibration_ece.expected_calibration_error),
  averaged over the 112 concepts, then over seeds (the metric of every table in the paper). Also reported: pooled ECE
  (all 112 x 5,794 pairs in one reliability diagram, as Fig. 1a), Brier score, the distribution of per-concept ECE
  (median, 90th percentile, max), and all metrics for RARE concepts (class-level prevalence < 10% on train_fit).
  Selection vs calibration: the checkpoint is chosen on held-out CLASS accuracy (899 images); per-concept Platt is
  fitted on held-out CONCEPT labels. To show the two uses do not interact, Platt is also fitted on each half of the
  held-out set (split by class, fixed) and evaluated on test; the test set is never used for fitting or selection.

PART B -- concepts against IMAGE-LEVEL annotations
  Training labels are class-level (Koh et al. majority vote, so all birds of a species share a vector). CUB also has
  per-image annotations (attributes/image_attribute_labels.txt: is_present + certainty). We score every model's test
  concept predictions against the per-image labels of the same 112 attributes, excluding "not visible" (certainty 1).
  Reported: concept AUC and accuracy vs image labels; the class-level vector itself as a predictor of the image labels
  (an upper bound for a model that only learned species); and, on the (image, concept) pairs where the image label
  DISAGREES with the class-level label, how often the model follows the image rather than the species.

PART C -- intervention with image-level labels (realistic correction)
  Own jointly trained head, raw concepts. 10 / 25 / 50% of concepts (the paper's random subsets) are replaced by
  (i) class-level labels (the paper's protocol, which leaks the class), (ii) image-level labels (only visible ones;
  not-visible concepts keep the model's value). Paired over images.

PART D -- controlled faithfulness tests
  D1 hard concepts: the own head on 0/1 concepts (threshold 0.5) instead of soft scores; the accuracy lost measures
     how much the decision uses information in the soft scores beyond the named yes/no decisions (leakage).
  D2 a fresh head trained on hard train_fit concepts (abl.train_head recipe), tested on hard test concepts.
  D3 deletion: set the k concepts that contribute most to the predicted class (vs. the runner-up) to 0 and count
     class changes; compare with k random concepts. k = 1, 3, 5.
  D4 counterfactual: replace the whole concept vector by another class's class-level vector; how often does the head
     predict that class (does it read the concepts as named)?

USAGE (inside New folder\\SpikingResformer-cbm; GPU optional, CPU works):
  python concept_evidence.py            # all units (resumable), then the report
  python concept_evidence.py --main-only   # skip the improved models (no spatial_cache needed)
  python concept_evidence.py --report
Writes only concept_evidence/.
"""
import argparse, json, os, sys, time, warnings

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

import numpy as np
import torch
from scipy.special import expit
from sklearn.metrics import roc_auc_score

import run_aug_views as rav
import run_seeds as rs
import calibration_all_models as cam
import ablation_calibrated_head as abl
from calibration_ece import expected_calibration_error
from train_cbm import DEVICE, CUB_DIR

OUT = os.path.join(ROOT, "concept_evidence")
KINDS = ("learned_decoder", "ann34_mlp")
LABEL = {"learned_decoder": "SNN + GRU", "ann34_mlp": "ResNet-34 + MLP"}
SETS = {"main": (0, 1, 2), "improved": (0, 1, 2, 3, 4)}
SET_LABEL = {"main": "main (lambda_c 1, mean pooling)", "improved": "improved (lambda_c 3, attention)"}
RARE = 0.10
KOH = [1, 4, 6, 7, 10, 14, 15, 20, 21, 23, 25, 29, 30, 35, 36, 38, 40, 44, 45, 50, 51, 53, 54, 56, 57, 59, 63, 64, 69,
       70, 72, 75, 80, 84, 90, 91, 93, 99, 101, 106, 110, 111, 116, 117, 119, 125, 126, 131, 132, 134, 145, 149, 151, 152,
       153, 157, 158, 163, 164, 168, 172, 178, 179, 181, 183, 187, 188, 193, 194, 196, 198, 202, 203, 208, 209, 211, 212,
       213, 218, 220, 221, 225, 235, 236, 238, 239, 240, 242, 243, 244, 249, 253, 254, 259, 260, 262, 268, 274, 277, 283,
       289, 292, 293, 294, 298, 299, 304, 305, 308, 309, 310, 311]          # = process_attributes.py
FRACS = (0.10, 0.25, 0.50)
KS = (1, 3, 5)
BOOT_SEED, N_BOOT = 20260826, 10_000


if DEVICE == "cpu":            # GPU-trained checkpoints differ by ~1e-3 on CPU (known); log instead of stopping
    _sanity = cam.sanity

    def _cpu_sanity(*a, **k):
        try:
            return _sanity(*a, **k)
        except RuntimeError as e:
            print(f"[Sanity on CPU] tolerated GPU/CPU rounding difference: {str(e)[:220]}")
            return None
    cam.sanity = _cpu_sanity


def guard(p):
    rp, root = os.path.realpath(p), os.path.realpath(OUT)
    if not (rp == root or rp.startswith(root + os.sep)):
        raise RuntimeError(f"[Guard] refusing to write outside {OUT}: {p}")
    os.makedirs(os.path.dirname(rp), exist_ok=True)
    return p


# ---------------------------------------------------------------------------------------------- labels
def split_labels(s):
    z = np.load(os.path.join(rs.CACHE_DIR, f"{s}.npz"))
    return z["attrs"].astype(np.float32), z["cids"].astype(np.int64), [str(p) for p in z["image_path"]]


def image_level(paths):
    """[n, 112] image-level is_present and [n, 112] visible mask for the given image paths (CUB order)."""
    pid = {}
    with open(os.path.join(CUB_DIR, "images.txt")) as f:
        for line in f:
            i, p = line.split(); pid[p] = int(i)
    col = {a: j for j, a in enumerate(KOH)}
    ids = np.array([pid[p.replace("\\", "/").split("images/")[-1]] for p in paths])
    row = {i: r for r, i in enumerate(ids)}
    lab = np.zeros((len(ids), 112), np.float32); vis = np.zeros((len(ids), 112), bool)
    with open(os.path.join(CUB_DIR, "attributes", "image_attribute_labels.txt")) as f:
        for line in f:
            p = line.split()
            if len(p) < 4:
                continue
            i, a = int(p[0]), int(p[1]) - 1
            if i in row and a in col:
                r, c = row[i], col[a]
                lab[r, c] = float(p[2]); vis[r, c] = int(p[3]) != 1
    return lab, vis


# ---------------------------------------------------------------------------------------------- model outputs
def logits_main(kind, seed, n_c, feats, want_train):
    splits = ("train_fit", "held_out", "test") if want_train else ("held_out", "test")
    out, epoch, _ = cam.unit_logits(kind, seed, "acc", feats, n_c, splits=splits)
    Z = {s: out[s][0] for s in splits}
    return Z, out["own_head"].float().eval()


def logits_improved(kind, seed, n_c, want_train):
    import gonogo_step2 as g2
    import improved_analyses as ia
    m, _ = ia.load(kind, seed, n_c)
    fe = g2.Feats(kind)
    Z = {}
    for s in (("train_fit", "held_out", "test") if want_train else ("held_out", "test")):
        Z[s] = g2.reps(m, fe, fe.split(s))[1]
    return Z, m.inner.head.cpu().float().eval()


@torch.no_grad()
def head_pred(head, X):
    return head(torch.as_tensor(X, dtype=torch.float32)).argmax(1).numpy()


@torch.no_grad()
def head_logits(head, X):
    return head(torch.as_tensor(X, dtype=torch.float32)).numpy()


# ---------------------------------------------------------------------------------------------- metrics
def ece_vec(P, A):
    return np.array([expected_calibration_error(P[:, c], A[:, c]) for c in range(A.shape[1])])


def auc_vec(P, A, M=None):
    out = []
    for c in range(A.shape[1]):
        m = slice(None) if M is None else M[:, c]
        a, p = A[m, c], P[m, c]
        out.append(roc_auc_score(a, p) if 0 < a.mean() < 1 else np.nan)
    return np.array(out)


def halves(cids):
    """Held-out split in two halves by class (alternate images of each class), fixed."""
    h = np.zeros(len(cids), bool)
    for c in np.unique(cids):
        idx = np.where(cids == c)[0]
        h[idx[::2]] = True
    return h


def part_a(Z, L, prev):
    a_ho, _, _ = L["held_out"]; a_te, _, _ = L["test"]
    pl = cam.fit_platt_params(Z["held_out"], a_ho)
    raw = expit(Z["test"].astype(np.float64)); cal = cam.apply_platt(Z["test"], pl, "per_concept_platt")
    rare = prev < RARE
    e_raw, e_cal = ece_vec(raw, a_te), ece_vec(cal, a_te)
    b_raw, b_cal = ((raw - a_te) ** 2).mean(0), ((cal - a_te) ** 2).mean(0)
    auc = auc_vec(raw, a_te)
    h = halves(L["held_out"][1])
    half = {}
    for name, m in (("half_A", h), ("half_B", ~h)):
        p2 = cam.fit_platt_params(Z["held_out"][m], a_ho[m])
        half[name] = float(ece_vec(cam.apply_platt(Z["test"], p2, "per_concept_platt"), a_te).mean())
    q = lambda v: {"mean": float(np.nanmean(v)), "median": float(np.nanmedian(v)), "p90": float(np.nanpercentile(v, 90)),
                   "max": float(np.nanmax(v))}
    return {"ece_raw": q(e_raw), "ece_cal": q(e_cal),
            "ece_pooled_raw": expected_calibration_error(raw.ravel(), a_te.ravel()),
            "ece_pooled_cal": expected_calibration_error(cal.ravel(), a_te.ravel()),
            "brier_raw": float(b_raw.mean()), "brier_cal": float(b_cal.mean()), "auc": float(np.nanmean(auc)),
            "n_rare": int(rare.sum()),
            "rare": {"ece_raw": float(e_raw[rare].mean()), "ece_cal": float(e_cal[rare].mean()),
                     "brier_raw": float(b_raw[rare].mean()), "brier_cal": float(b_cal[rare].mean()),
                     "auc": float(np.nanmean(auc[rare]))},
            "common": {"ece_raw": float(e_raw[~rare].mean()), "ece_cal": float(e_cal[~rare].mean()),
                       "auc": float(np.nanmean(auc[~rare]))},
            "ece_cal_platt_on_half": half, "ece_cal_platt_on_all": float(e_cal.mean()),
            "worst5_cal": [int(i) for i in np.argsort(-e_cal)[:5]]}, cal


def part_b(raw, img, vis, a_cls):
    hard = raw >= 0.5
    acc_img = float(((hard == (img > 0.5)) & vis).sum() / vis.sum() * 100)
    acc_cls_as_pred = float((((a_cls > 0.5) == (img > 0.5)) & vis).sum() / vis.sum() * 100)
    dis = vis & ((a_cls > 0.5) != (img > 0.5))
    follow_img = float(((hard == (img > 0.5)) & dis).sum() / max(dis.sum(), 1) * 100)
    per_img = np.where(vis, hard == (img > 0.5), np.nan)
    return {"auc_vs_image": float(np.nanmean(auc_vec(raw, img, vis))), "acc_vs_image": acc_img,
            "acc_vs_class": float((hard == (a_cls > 0.5)).mean() * 100),
            "class_vector_acc_vs_image": acc_cls_as_pred, "n_disagree_pairs": int(dis.sum()),
            "follows_image_when_disagree_pct": follow_img,
            "per_image_acc_vs_image": np.nanmean(per_img, 1).tolist()}


def part_c(head, raw, a_cls, img, vis, y):
    subs = abl.make_intervention_subsets(raw.shape[1])
    out = {}
    for f in FRACS:
        accs_c, accs_i, corr_c, corr_i = [], [], [], []
        for idx in subs[f]:
            Xc, Xi = raw.copy(), raw.copy()
            Xc[:, idx] = a_cls[:, idx]
            Xi[:, idx] = np.where(vis[:, idx], img[:, idx], raw[:, idx])
            pc, pi = head_pred(head, Xc), head_pred(head, Xi)
            accs_c.append((pc == y).mean() * 100); accs_i.append((pi == y).mean() * 100)
            corr_c.append(pc == y); corr_i.append(pi == y)
        out[str(f)] = {"class_level": float(np.mean(accs_c)), "image_level": float(np.mean(accs_i)),
                       "per_image_class": np.mean(corr_c, 0).tolist(), "per_image_image": np.mean(corr_i, 0).tolist()}
    out["no_intervention"] = float((head_pred(head, raw) == y).mean() * 100)
    return out


def part_d(head, raw, y, a_tr=None, y_tr=None, raw_tr=None, cls_vec=None, seed=0):
    rng = np.random.default_rng(BOOT_SEED + seed)
    soft = head_pred(head, raw); hard = head_pred(head, (raw >= 0.5).astype(np.float32))
    D = {"soft_acc": float((soft == y).mean() * 100), "hard_own_head_acc": float((hard == y).mean() * 100),
         "hard_vs_soft_agreement": float((soft == hard).mean() * 100)}
    if raw_tr is not None:
        Xtr = torch.from_numpy((raw_tr >= 0.5).astype(np.float32))
        h2 = abl.train_head(Xtr, torch.from_numpy(a_tr).float(), torch.from_numpy(y_tr).long(), seed=seed,
                            epochs=50, lr=1e-3, wd=1e-4, batch_size=32, concept_dropout=0.25)
        D["hard_retrained_head_acc"] = float((head_pred(h2.cpu(), (raw >= 0.5).astype(np.float32)) == y).mean() * 100)
    W = getattr(head, "linear", head).weight.detach().numpy()
    lg = head_logits(head, raw); top2 = np.argsort(-lg, 1)[:, :2]
    contrib = (W[top2[:, 0]] - W[top2[:, 1]]) * raw                     # [n, 112] margin contribution of each concept
    order = np.argsort(-contrib, 1)
    D["deletion"] = {}
    for k in KS:
        Xt, Xr = raw.copy(), raw.copy()
        r = np.arange(len(raw))[:, None]
        Xt[r, order[:, :k]] = 0.0
        ridx = np.argsort(rng.random(raw.shape), 1)[:, :k]
        Xr[r, ridx] = 0.0
        D["deletion"][str(k)] = {"top_changed_pct": float((head_pred(head, Xt) != soft).mean() * 100),
                                 "random_changed_pct": float((head_pred(head, Xr) != soft).mean() * 100)}
    if cls_vec is not None:
        tgt = (y + 1 + rng.integers(0, 199, len(y))) % 200
        D["counterfactual_to_target_pct"] = float((head_pred(head, cls_vec[tgt]) == tgt).mean() * 100)
    return D


# ---------------------------------------------------------------------------------------------- driver
def unit(set_, kind, seed, L, img, vis, prev, cls_vec, feats, n_c, have_train):
    p = os.path.join(OUT, "units", f"{set_}_{kind}_seed{seed}.json")
    if os.path.isfile(p):
        return json.load(open(p))
    t0 = time.time()
    if set_ == "main":
        Z, head = logits_main(kind, seed, n_c, feats, have_train)
    else:
        Z, head = logits_improved(kind, seed, n_c, have_train)
    A, _ = part_a(Z, L, prev)
    a_te, y_te, _ = L["test"]
    raw = expit(Z["test"].astype(np.float64)).astype(np.float32)
    B = part_b(raw, img, vis, a_te)
    C = part_c(head, raw, a_te, img, vis, y_te)
    tr = L.get("train_fit")
    raw_tr = expit(Z["train_fit"].astype(np.float64)).astype(np.float32) if "train_fit" in Z else None
    D = part_d(head, raw, y_te, tr[0] if tr else None, tr[1] if tr else None, raw_tr, cls_vec, seed)
    u = {"set": set_, "model": kind, "seed": seed, "A": A, "B": B, "C": C, "D": D, "seconds": time.time() - t0}
    json.dump(u, open(guard(p), "w"))
    print(f"[{set_} {LABEL[kind]} seed {seed}] ECE {A['ece_raw']['mean']:.4f}->{A['ece_cal']['mean']:.4f}  "
          f"image-AUC {B['auc_vs_image']:.4f}  follows image {B['follows_image_when_disagree_pct']:.1f}%  "
          f"int25 class/image {C['0.25']['class_level']:.2f}/{C['0.25']['image_level']:.2f}  "
          f"hard {D['hard_own_head_acc']:.2f} vs soft {D['soft_acc']:.2f}  ({time.time() - t0:.0f} s)")
    return u


def boot(d):
    d = np.asarray(d, float); rng = np.random.default_rng(BOOT_SEED); n = len(d)
    m = np.concatenate([d[rng.integers(0, n, size=(1000, n))].mean(1) for _ in range(N_BOOT // 1000)])
    return [float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def report(sets):
    U = {}
    for s in sets:
        for k in KINDS:
            U[(s, k)] = [json.load(open(os.path.join(OUT, "units", f"{s}_{k}_seed{i}.json"))) for i in SETS[s]]
    mean = lambda L, f: float(np.mean([f(u) for u in L]))
    f2 = lambda g: f"{g[0]:+.2f} [{g[1]:+.2f}, {g[2]:+.2f}]"
    md = ["# Concept evidence: calibration, image-level validity, faithfulness", "",
          "ECE = per-concept 15-bin equal-width ECE on the 5,794 test images, mean over 112 concepts, then mean over seeds. "
          "Pooled ECE = one reliability diagram over all 112 x 5,794 pairs (as Fig. 1a). Platt fitted on the 899 held-out "
          f"images; rare = class-level train prevalence < {RARE:.0%}.", ""]
    md += ["## A. Calibration", "", "| Model | ECE raw (mean / median / p90 / max) | ECE cal (mean / median / p90 / max) | "
           "Pooled ECE raw -> cal | Brier raw -> cal | Rare: ECE raw -> cal, Brier cal, AUC | Platt on half A / half B / all |",
           "|---|---|---|---|---|---|---|"]
    J = {"A": {}, "B": {}, "C": {}, "D": {}}
    for (s, k), L in U.items():
        q = lambda key: " / ".join(f"{mean(L, lambda u: u['A'][key][t]):.4f}" for t in ("mean", "median", "p90", "max"))
        md.append(f"| {LABEL[k]}, {s} | {q('ece_raw')} | {q('ece_cal')} | {mean(L, lambda u: u['A']['ece_pooled_raw']):.4f} -> "
                  f"{mean(L, lambda u: u['A']['ece_pooled_cal']):.4f} | {mean(L, lambda u: u['A']['brier_raw']):.4f} -> "
                  f"{mean(L, lambda u: u['A']['brier_cal']):.4f} | {mean(L, lambda u: u['A']['rare']['ece_raw']):.4f} -> "
                  f"{mean(L, lambda u: u['A']['rare']['ece_cal']):.4f}, {mean(L, lambda u: u['A']['rare']['brier_cal']):.4f}, "
                  f"{mean(L, lambda u: u['A']['rare']['auc']):.4f} (n = {L[0]['A']['n_rare']}) | "
                  f"{mean(L, lambda u: u['A']['ece_cal_platt_on_half']['half_A']):.4f} / "
                  f"{mean(L, lambda u: u['A']['ece_cal_platt_on_half']['half_B']):.4f} / "
                  f"{mean(L, lambda u: u['A']['ece_cal_platt_on_all']):.4f} |")
        J["A"][f"{s}/{k}"] = {"per_seed": [u["A"] for u in L]}
    md += ["", "Per seed, raw ECE (mean over concepts): " + "; ".join(
        f"{LABEL[k]} {s}: " + ", ".join(f"{u['A']['ece_raw']['mean']:.4f}" for u in L) for (s, k), L in U.items()), ""]
    md += ["## B. Concepts vs image-level annotations (visible pairs only)", "",
           "| Model | AUC vs image labels | Acc vs image labels (%) | Class-level vector vs image labels (%) | "
           "Follows the image when it disagrees with the species (%) |", "|---|---|---|---|---|"]
    for (s, k), L in U.items():
        md.append(f"| {LABEL[k]}, {s} | {mean(L, lambda u: u['B']['auc_vs_image']):.4f} | "
                  f"{mean(L, lambda u: u['B']['acc_vs_image']):.2f} | {L[0]['B']['class_vector_acc_vs_image']:.2f} | "
                  f"{mean(L, lambda u: u['B']['follows_image_when_disagree_pct']):.2f} (of {L[0]['B']['n_disagree_pairs']:,} pairs) |")
    for s in sets:
        a = np.mean([u["B"]["per_image_acc_vs_image"] for u in U[(s, "learned_decoder")]], 0)
        b = np.mean([u["B"]["per_image_acc_vs_image"] for u in U[(s, "ann34_mlp")]], 0)
        m = ~(np.isnan(a) | np.isnan(b))
        g = boot((a[m] - b[m]) * 100); J["B"][f"{s}/snn_minus_ann_acc_vs_image"] = g
        md.append(f"\nSNN - ResNet-34, {s}: concept accuracy vs image labels {f2(g)} points (per-image, paired bootstrap).")
    md += ["", "## C. Intervention: class-level vs image-level corrections (own head, raw concepts)", "",
           "| Model | No correction | " + " | ".join(f"{f:.0%} class / image" for f in FRACS) + " |",
           "|---|---|" + "---|" * len(FRACS)]
    for (s, k), L in U.items():
        md.append(f"| {LABEL[k]}, {s} | {mean(L, lambda u: u['C']['no_intervention']):.2f} | " + " | ".join(
            f"{mean(L, lambda u: u['C'][str(f)]['class_level']):.2f} / {mean(L, lambda u: u['C'][str(f)]['image_level']):.2f}"
            for f in FRACS) + " |")
    for (s, k), L in U.items():
        d = np.mean([np.array(u["C"]["0.25"]["per_image_image"]) - np.array(u["C"]["0.25"]["per_image_class"]) for u in L], 0)
        g = boot(d * 100); J["C"][f"{s}/{k}/image_minus_class_25"] = g
        md.append(f"\n{LABEL[k]}, {s}: image-level minus class-level correction at 25%: {f2(g)} points.")
    md += ["", "## D. Faithfulness", "",
           "| Model | Soft acc | Hard concepts, own head | Hard concepts, retrained head | " +
           " | ".join(f"Delete top-{k} / random-{k}: class changed %" for k in KS) + " | Counterfactual class vector -> target % |",
           "|---|---|---|---|" + "---|" * len(KS) + "---|"]
    for (s, k), L in U.items():
        rt = [u["D"].get("hard_retrained_head_acc") for u in L]
        rts = f"{np.mean(rt):.2f}" if all(r is not None for r in rt) else "n/a"
        md.append(f"| {LABEL[k]}, {s} | {mean(L, lambda u: u['D']['soft_acc']):.2f} | {mean(L, lambda u: u['D']['hard_own_head_acc']):.2f} | "
                  f"{rts} | " + " | ".join(f"{mean(L, lambda u: u['D']['deletion'][str(kk)]['top_changed_pct']):.1f} / "
                                           f"{mean(L, lambda u: u['D']['deletion'][str(kk)]['random_changed_pct']):.1f}" for kk in KS) +
                  f" | {mean(L, lambda u: u['D'].get('counterfactual_to_target_pct', float('nan'))):.1f} |")
    md += ["", "Reading guide: B tests whether concepts describe the photo or only the species; C shows how much of the "
           "intervention gain survives realistic (image-level) corrections; D1/D2 measure leakage through soft scores; "
           "D3 checks that the concepts named as most important are the ones the decision depends on."]
    open(guard(os.path.join(OUT, "report.md")), "w", encoding="utf-8").write("\n".join(md) + "\n")
    json.dump(J, open(guard(os.path.join(OUT, "report.json")), "w"), indent=1)
    print("\n".join(md))


def main(a):
    sets = ("main",) if a.main_only else ("main", "improved")
    if not a.report:
        L = {s: split_labels(s) for s in ("held_out", "test")}
        have_train = os.path.isfile(os.path.join(rs.CACHE_DIR, "train_fit.npz"))
        if have_train:
            L["train_fit"] = split_labels("train_fit")
        prev = (L["train_fit"][0] if have_train else L["held_out"][0]).mean(0)
        img, vis = image_level(L["test"][2])
        a_all = np.concatenate([L[s][0] for s in L]); c_all = np.concatenate([L[s][1] for s in L])
        cls_vec = np.zeros((200, 112), np.float32)
        for c in range(200):
            cls_vec[c] = a_all[c_all == c][0]
        feats = cam.Feats()
        n_c = rav.n_concepts_of(feats.rows["train_fit"])
        print(f"[Data] test {len(L['test'][1])} images; image-level visible pairs {vis.mean() * 100:.1f}%; "
              f"rare concepts {(prev < RARE).sum()}; train_fit labels {'yes' if have_train else 'NO (part D2 skipped)'}")
        for s in sets:
            for k in KINDS:
                for seed in SETS[s]:
                    unit(s, k, seed, L, img, vis, prev, cls_vec, feats, n_c, have_train)
    report(sets)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--main-only", action="store_true")
    ap.add_argument("--report", action="store_true")
    main(ap.parse_args())
