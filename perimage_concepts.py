"""perimage_concepts.py -- Track 4 (CVPR plan): concepts that describe the PHOTO, not only the species.

WHY (concept_evidence/report.md): our concepts are trained on CLASS-LEVEL labels (every bird of a species gets the same
112-vector). They match the per-image annotations only moderately (SNN main: AUC 0.744), and correcting 25% of them with
per-image labels gives ~0 accuracy gain (58.43 vs 58.60), while class-level "corrections" give +17 pt (they leak the
species). A reviewer will say the interventions are meaningless.

PART A -- T4.1 / T4.2: train on PER-IMAGE labels (main recipe otherwise)
  Same models, data, views and recipe as aug_views (lambda_c = 1, mean pooling, 8 cached views, 50 epochs, AdamW,
  concept dropout 0.25, held-out ClassAcc selection), but the concept loss uses CUB's per-image annotations
  (attributes/image_attribute_labels.txt, the same 112 attributes) with certainty weights fixed before running:
      not visible = 0 (ignored), guessing = 0.5, probably = 0.75, definitely = 1.0.
  Concept dropout replaces a concept by its per-image label only where that attribute is visible.
  Models: SNN + GRU and ResNet-34 + MLP, seeds 0-2. Compared with the existing class-level-trained runs
  (aug_views best_acc) evaluated with the SAME code.
  Reported (test): accuracy; concept AUC vs per-image labels (visible pairs); concept AUC vs class-level labels;
  per-image ECE; interventions at 10 / 25 / 50% of concepts with (a) per-image corrections (visible attributes
  only: a person cannot correct what is not visible) and (b) class-level corrections.
  RULE (EXPERIMENTS.md): reported either way. A positive per-image intervention gain upgrades the
  interpretability claim; a negative one stays in Limitations.

PART B -- T4.3: when do concepts emerge in time?
  Linear probes (1536 -> 112, BCE on class-level labels) on the cumulative spike rate of steps 1..t (t = 1..4) of the
  frozen SNN (seeds/cache features, no augmentation). Test AUC per concept, grouped by CUB attribute type
  (color / shape / pattern / size+length). RULE: an insight figure only if the pattern is clear; else supplement.

STANDALONE: imports existing modules read-only; writes only perimage/ (fingerprint check at the end).

USAGE (inside New folder\\SpikingResformer-cbm; GPU):
  python perimage_concepts.py --dry-run    # 1 epoch, 5 batches, seed 0 (writes perimage_dry/)
  python perimage_concepts.py              # full run (6 trainings + probes, est. 20-40 min)
"""
import argparse, json, os, random, sys, time, warnings

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")
DRY = "--dry-run" in sys.argv

import numpy as np
import torch
import torch.nn.functional as F

import run_aug_views as rav
import run_seeds as rs
import run_seeds_round3 as r3
from train_cbm import cosine_lr_schedule, DEVICE, CUB_DIR
from train_mlp_notime import _mean_auc

OUT = os.path.join(ROOT, "perimage_dry" if DRY else "perimage")
rav.OUT_ROOT = OUT
KINDS = ("learned_decoder", "ann34_mlp")
LABEL = {"learned_decoder": "SNN + GRU", "ann34_mlp": "ResNet-34 + MLP"}
SEEDS = (0,) if DRY else (0, 1, 2)
CERT_W = {1: 0.0, 2: 0.5, 3: 0.75, 4: 1.0}
FRACS = (0.10, 0.25, 0.50)
INT_SEED = 777
BOOT_SEED, N_BOOT = 20260826, 10_000
KOH = [1, 4, 6, 7, 10, 14, 15, 20, 21, 23, 25, 29, 30, 35, 36, 38, 40, 44, 45, 50, 51, 53, 54, 56, 57, 59, 63, 64, 69,
       70, 72, 75, 80, 84, 90, 91, 93, 99, 101, 106, 110, 111, 116, 117, 119, 125, 126, 131, 132, 134, 145, 149, 151, 152,
       153, 157, 158, 163, 164, 168, 172, 178, 179, 181, 183, 187, 188, 193, 194, 196, 198, 202, 203, 208, 209, 211, 212,
       213, 218, 220, 221, 225, 235, 236, 238, 239, 240, 242, 243, 244, 249, 253, 254, 259, 260, 262, 268, 274, 277, 283,
       289, 292, 293, 294, 298, 299, 304, 305, 308, 309, 310, 311]          # 0-based, = process_attributes.py


def safe(p):
    return rav._safe_path(p)


def wjson(o, p):
    json.dump(o, open(safe(p), "w", encoding="utf-8"), indent=1)


# ============================================================================ labels
def per_image(paths):
    """-> is_present [n, 112], certainty weight [n, 112] (0 = not visible), in the order of `paths`."""
    pid = {}
    with open(os.path.join(CUB_DIR, "images.txt")) as f:
        for line in f:
            i, p = line.split(); pid[p] = int(i)
    col = {a: j for j, a in enumerate(KOH)}
    ids = [pid[str(p).replace("\\", "/").split("images/")[-1]] for p in paths]
    row = {i: r for r, i in enumerate(ids)}
    lab = np.zeros((len(ids), 112), np.float32); w = np.zeros((len(ids), 112), np.float32)
    with open(os.path.join(CUB_DIR, "attributes", "image_attribute_labels.txt")) as f:
        for line in f:
            p = line.split()
            if len(p) < 4:
                continue
            i, a = int(p[0]), int(p[1]) - 1
            if i in row and a in col:
                r, c = row[i], col[a]
                lab[r, c] = float(p[2]); w[r, c] = CERT_W[int(p[3])]
    return lab, w


def split_npz(s):
    z = np.load(os.path.join(rs.CACHE_DIR, f"{s}.npz"))
    return z["attrs"].astype(np.float32), z["cids"].astype(np.int64), [str(p) for p in z["image_path"]]


def attribute_types():
    names = {}
    with open(os.path.join(CUB_DIR, "attributes.txt")) as f:
        for line in f:
            i, nm = line.split(maxsplit=1); names[int(i) - 1] = nm.strip()
    out = []
    for a in KOH:
        part = names[a].split("::")[0]
        t = ("color" if "color" in part else "shape" if "shape" in part else "pattern" if "pattern" in part
             else "size/length" if ("size" in part or "length" in part) else "other")
        out.append(t)
    return out


# ============================================================================ part A: training
def run_dir(kind, s):
    return os.path.join(OUT, "runs", f"{kind}_seed{s}")


def train(kind, seed, store, lab_img, w_img, cids, held, n_c):
    """rav.train_one recipe; only the concept loss / dropout targets differ (per-image, certainty-weighted)."""
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    gen = torch.Generator().manual_seed(seed)
    vgen = torch.Generator().manual_seed(seed + rav.VIEW_DRAW_OFFSET)
    model = r3.make_model(kind, n_c).to(DEVICE)
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=rav.LR, weight_decay=rav.WD)
    at = torch.from_numpy(lab_img).to(DEVICE); wt = torch.from_numpy(w_img).to(DEVICE)
    yt = torch.from_numpy(cids).long().to(DEVICE)
    hx = torch.from_numpy(np.ascontiguousarray(held[0])).float().to(DEVICE); hy = held[2]
    best, hist, t0 = {"acc": -1.0}, [], time.time()
    epochs = 1 if DRY else rav.EPOCHS
    for ep in range(1, epochs + 1):
        model.train()
        cosine_lr_schedule(opt, ep - 1, rav.EPOCHS, lr_max=rav.LR)
        v = torch.randint(store.k, (store.n,), generator=vgen).numpy()
        xt = torch.from_numpy(store.gather(v)).to(DEVICE).float()
        perm = torch.randperm(store.n, generator=gen).to(DEVICE)
        nb = min(5, store.n // rav.BATCH_SIZE) if DRY else store.n // rav.BATCH_SIZE
        for bi in range(nb):
            idx = perm[bi * rav.BATCH_SIZE:(bi + 1) * rav.BATCH_SIZE]
            a, w = at[idx], wt[idx]
            opt.zero_grad()
            cs = model.cbl(model.features(xt[idx]))
            mask = (torch.rand_like(cs) < rav.CONCEPT_DROPOUT) & (w > 0)
            lg = model.head(torch.where(mask, a, cs))
            bce = F.binary_cross_entropy(cs, a, reduction="none")
            loss = (bce * w).sum() / w.sum().clamp_min(1.0) + F.cross_entropy(lg, yt[idx])   # lambda_c = 1
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), max_norm=rav.GRAD_CLIP)
            opt.step()
        del xt
        model.eval()
        with torch.no_grad():
            pred = np.concatenate([model(hx[i:i + 512])[1].argmax(1).cpu().numpy() for i in range(0, len(hx), 512)])
        acc = float((pred == hy).mean() * 100)
        hist.append(acc)
        if acc > best["acc"]:
            best = {"acc": acc, "epoch": ep, "state": {k: x.detach().cpu().clone() for k, x in model.state_dict().items()}}
        print(f"  {kind} seed {seed} | Ep {ep:2d}/{epochs} | held-out acc {acc:.2f}% | {(time.time()-t0)/60:.1f} min")
    model.load_state_dict(best["state"])
    torch.save({"kind": kind, "seed": seed, "epoch": best["epoch"], "model_state": best["state"]},
               safe(os.path.join(run_dir(kind, seed), "best_acc.pth")))
    wjson({"held_acc": hist, "best_epoch": best["epoch"], "minutes": (time.time() - t0) / 60},
          os.path.join(run_dir(kind, seed), "history.json"))
    return model.eval()


def load_existing(kind, s, n_c):
    ck = torch.load(os.path.join(ROOT, "aug_views", "runs", f"{kind}_seed{s}", "best_acc.pth"), map_location="cpu",
                    weights_only=False)
    m = r3.make_model(kind, n_c); m.load_state_dict(ck["model_state"])
    return m.to(DEVICE).eval()


@torch.no_grad()
def concepts(model, x):
    xt = torch.from_numpy(np.ascontiguousarray(x)).float()
    return np.concatenate([model.cbl(model.features(xt[i:i + 512].to(DEVICE))).cpu().numpy() for i in range(0, len(xt), 512)])


@torch.no_grad()
def head_pred(model, c):
    return model.head(torch.from_numpy(c).float().to(DEVICE)).argmax(1).cpu().numpy()


def auc_visible(cs, lab, w):
    from sklearn.metrics import roc_auc_score
    out = []
    for k in range(cs.shape[1]):
        v = w[:, k] > 0
        if v.sum() > 10 and 0 < lab[v, k].mean() < 1:
            out.append(roc_auc_score(lab[v, k], cs[v, k]))
    return float(np.mean(out))


def ece_visible(cs, lab, w, bins=15):
    out = []
    for k in range(cs.shape[1]):
        v = w[:, k] > 0
        p, y = cs[v, k], lab[v, k]
        e = 0.0
        for b in range(bins):
            m = (p >= b / bins) & (p < (b + 1) / bins) if b < bins - 1 else (p >= b / bins)
            if m.any():
                e += m.mean() * abs(p[m].mean() - y[m].mean())
        out.append(e)
    return float(np.mean(out))


def evaluate(model, x, y, cls_attrs, lab, w):
    cs = concepts(model, x)
    pred = head_pred(model, cs)
    r = {"acc": float((pred == y).mean() * 100), "auc_image": auc_visible(cs, lab, w),
         "auc_class": float(_mean_auc(cs, cls_attrs)), "ece_image": ece_visible(cs, lab, w), "int": {}}
    rng = np.random.default_rng(INT_SEED)
    U = rng.random(cs.shape)                         # same random concept subset for every model and fraction
    correct = {}
    for f in FRACS:
        sel = U < f
        c_img = np.where(sel & (w > 0), lab, cs)     # only visible attributes can be corrected per image
        c_cls = np.where(sel, cls_attrs, cs)
        pi, pc = head_pred(model, c_img.astype(np.float32)), head_pred(model, c_cls.astype(np.float32))
        r["int"][f"{f:.2f}"] = {"image": float((pi == y).mean() * 100), "class": float((pc == y).mean() * 100)}
        correct[f] = (pi == y)
    return r, (pred == y), correct


# ============================================================================ part B: emergence probes
def emergence():
    tr = np.load(os.path.join(rs.CACHE_DIR, "train_fit.npz")); te = np.load(os.path.join(rs.CACHE_DIR, "test.npz"))
    types = attribute_types()
    res = {}
    for t in range(1, rav.T_STEPS + 1):
        xtr = torch.from_numpy(tr["snn"][:, :t].astype(np.float32).mean(1)).to(DEVICE)
        xte = te["snn"][:, :t].astype(np.float32).mean(1)
        mu, sd = xtr.mean(0, keepdim=True), xtr.std(0, keepdim=True) + 1e-6
        a = torch.from_numpy(tr["attrs"].astype(np.float32)).to(DEVICE)
        torch.manual_seed(0)
        lin = torch.nn.Linear(xtr.shape[1], 112).to(DEVICE)
        opt = torch.optim.Adam(lin.parameters(), lr=1e-3, weight_decay=1e-4)
        for _ in range(20 if DRY else 300):                                   # full-batch
            opt.zero_grad(); F.binary_cross_entropy_with_logits(lin((xtr - mu) / sd), a).backward(); opt.step()
        with torch.no_grad():
            p = torch.sigmoid(lin((torch.from_numpy(xte).to(DEVICE) - mu) / sd)).cpu().numpy()
        from sklearn.metrics import roc_auc_score
        res[t] = [float(roc_auc_score(te["attrs"][:, k], p[:, k])) if 0 < te["attrs"][:, k].mean() < 1 else float("nan")
                  for k in range(112)]
    return res, types


# ============================================================================ report
def ms(v):
    return f"{np.mean(v):.2f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.2f}"


def boot_diff(a, b):
    rng = np.random.default_rng(BOOT_SEED); n = len(a); d = a.astype(float) - b.astype(float)
    m = np.concatenate([d[rng.integers(0, n, (1000, n))].mean(1) for _ in range(N_BOOT // 1000)])
    return float(d.mean() * 100), float(np.percentile(m, 2.5) * 100), float(np.percentile(m, 97.5) * 100)


def make_report(R, E):
    md = ["# Track 4: per-image concept training and concept emergence over time", "",
          "Test set (5,794 images). Mean ± std over seeds. 'class-trained' = existing aug_views runs (class-level "
          "concept labels); 'image-trained' = this script (per-image labels, certainty-weighted). Same evaluation code.", "",
          "## A. Per-image labels (T4.1, T4.2)", "",
          "| Model | Concept labels | Acc | AUC vs image labels | AUC vs class labels | ECE vs image labels | "
          "Fix 10% (image / class) | Fix 25% (image / class) | Fix 50% (image / class) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for kind in KINDS:
        for tr in ("class", "image"):
            rows = R.get((kind, tr))
            if not rows:
                continue
            g = lambda k: [r[k] for r in rows]
            fx = lambda f: f"{np.mean([r['int'][f]['image'] for r in rows]):.2f} / {np.mean([r['int'][f]['class'] for r in rows]):.2f}"
            md.append(f"| {LABEL[kind]} | {tr}-trained | {ms(g('acc'))} | {np.mean(g('auc_image')):.4f} | "
                      f"{np.mean(g('auc_class')):.4f} | {np.mean(g('ece_image')):.4f} | {fx('0.10')} | {fx('0.25')} | {fx('0.50')} |")
    md.append("")
    J = {"A": {f"{k[0]}/{k[1]}": v for k, v in R.items() if len(k) == 2}, "B": {}}
    for kind in KINDS:
        if (kind, "image") in R and (kind, "class") in R:
            ci, cc = R[("_correct", kind, "image")], R[("_correct", kind, "class")]
            base_i, base_c = R[("_base", kind, "image")], R[("_base", kind, "class")]
            gain_i = boot_diff(ci, base_i)                       # image-trained: 25% per-image fix minus no fix
            gain_c = boot_diff(cc, base_c)
            md.append(f"- {LABEL[kind]}: 25% per-image correction gain, image-trained: {gain_i[0]:+.2f} pt "
                      f"[{gain_i[1]:+.2f}, {gain_i[2]:+.2f}]; class-trained: {gain_c[0]:+.2f} pt [{gain_c[1]:+.2f}, {gain_c[2]:+.2f}] "
                      "(paired bootstrap over images, seeds pooled)")
            J["A"][f"{kind}/gain25"] = {"image_trained": gain_i, "class_trained": gain_c}
    md += ["", "Reading: the interpretability claim is upgraded only if per-image corrections now raise accuracy "
           "(CI above 0) for the image-trained model. Accuracy cost of per-image training = row difference in Acc.", ""]
    if E:
        res, types = E
        md += ["## B. Concept emergence over time (T4.3; linear probes on cumulative spike rate, test AUC)", "",
               "| Attribute type | n | AUC t=1 | t=2 | t=3 | t=4 | t=1 as % of t=4 | t=2 as % of t=4 |", "|---|---|---|---|---|---|---|---|"]
        for ty in ("color", "shape", "pattern", "size/length", "other"):
            ix = [k for k in range(112) if types[k] == ty and not np.isnan(res[4][k])]
            if not ix:
                continue
            a = [np.nanmean([res[t][k] for k in ix]) for t in (1, 2, 3, 4)]
            rel = lambda t: 100 * (a[t - 1] - 0.5) / (a[3] - 0.5)
            md.append(f"| {ty} | {len(ix)} | {a[0]:.4f} | {a[1]:.4f} | {a[2]:.4f} | {a[3]:.4f} | {rel(1):.0f}% | {rel(2):.0f}% |")
            J["B"][ty] = {"n": len(ix), "auc": a}
        md += ["", "'% of t=4' = (AUC_t - 0.5) / (AUC_4 - 0.5): how much of the final above-chance signal is already there. "
               "Rule: an insight figure only if the groups clearly differ; otherwise supplement."]
    open(safe(os.path.join(OUT, "report.md")), "w", encoding="utf-8").write("\n".join(md) + "\n")
    wjson(J, os.path.join(OUT, "report.json"))
    print("\n".join(md))


# ============================================================================ main
def main(a):
    os.makedirs(OUT, exist_ok=True)
    sys.stdout = rav._Tee(os.path.join(OUT, "log.txt"))
    print("=" * 72 + f"\n  TRACK 4: per-image concepts + emergence  [{time.strftime('%Y-%m-%d %H:%M:%S')}]  "
          f"{'dry-run' if DRY else 'full'}  device={DEVICE}\n" + "=" * 72)
    before = rav.fingerprint_protected()
    print(f"[Guard] fingerprinted {len(before)} existing files; writes confined to {OUT}")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    rav.require_cache()
    rows_all = rav.split_rows()
    n_c = rav.n_concepts_of(rows_all["train_fit"])
    tr_attrs, tr_cids, tr_paths = split_npz("train_fit")
    if [r["image_path"] for r in rows_all["train_fit"]] != tr_paths:
        raise RuntimeError("train_fit order differs from the view cache rows")
    lab_tr, w_tr = per_image(tr_paths)
    te_attrs, te_cids, te_paths = split_npz("test")
    lab_te, w_te = per_image(te_paths)
    print(f"[Labels] per-image: train visible {100 * (w_tr > 0).mean():.1f}% of pairs; "
          f"agreement with class-level on visible pairs {100 * ((lab_tr == tr_attrs) & (w_tr > 0)).sum() / (w_tr > 0).sum():.1f}%")
    R = {}
    for kind in KINDS:
        bk = rav.FEATURE_KEY[kind]
        ev = rav.load_eval(bk, rows_all)
        held, test = ev["held_out"], ev["test"]
        store = rav.ViewStore(bk, [np.load(rav.view_path(0, bk), mmap_mode="r")] if DRY else None)
        for s in SEEDS:
            for tr in ("class", "image"):
                if tr == "class":
                    m = load_existing(kind, s, n_c)
                else:
                    print(f"\n[train] {kind} seed {s}, per-image concept labels")
                    m = train(kind, s, store, lab_tr, w_tr, tr_cids, held, n_c)
                r, corr0, corr = evaluate(m, test[0], te_cids, te_attrs, lab_te, w_te)
                R.setdefault((kind, tr), []).append(r)
                R[("_base", kind, tr)] = np.concatenate([R.get(("_base", kind, tr), np.zeros(0, bool)), corr0])
                R[("_correct", kind, tr)] = np.concatenate([R.get(("_correct", kind, tr), np.zeros(0, bool)), corr[0.25]])
                print(f"  [{tr}-trained] {kind} seed {s}: acc {r['acc']:.2f} | AUC image {r['auc_image']:.4f} | "
                      f"AUC class {r['auc_class']:.4f} | 25% fix image/class {r['int']['0.25']['image']:.2f} / "
                      f"{r['int']['0.25']['class']:.2f}")
    print("\n[Part B] concept emergence probes")
    E = emergence()
    make_report({k: v for k, v in R.items()}, E)
    rav._guard_report(before)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
