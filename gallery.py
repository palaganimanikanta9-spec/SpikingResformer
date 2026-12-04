"""gallery.py -- madam item 1: qualitative examples (CUB test), SNN vs ResNet-34, improved models, seed 0.

For each example image (one page each, plus one PDF with all pages):
  - the photo as the model sees it (EVAL_TF = Resize(224, 224), so the aspect ratio is changed), true species,
    SNN and ResNet-34 predictions with their softmax probability;
  - WHERE the model looks: the attention readout's map (mean of the 8 heads; SNN also over the 4 time steps;
    SNN 14 x 14, ResNet-34 7 x 7, upsampled to 224 x 224);
  - WHICH evidence a concept uses: gradient x input map of the concept logit on the spatial features, for the
    concept that contributes most to the SNN's predicted class (contribution = head weight x concept probability);
  - the 8 concepts that contribute most to the SNN's predicted class, with the predicted probability and the
    PER-IMAGE annotation (present / absent / not visible), so correct and wrong concept predictions are visible;
  - concept deletion: the SNN's top-1 and top-3 contributing concepts set to 0 -> new predicted class.
Selection (fixed before looking, rng seed 2026, seed-0 test predictions): 3 images each where both models are right,
only the SNN is right, only ResNet-34 is right, both are wrong = 12 pages. Qualitative only; the whole-test-set
numbers are in perimage/ (per-image labels), concept_evidence/ (deletion vs random) and reliability/.

Reads only; writes gallery/ (pages ex01.png ..., gallery.pdf, index.md, examples.json).
USAGE (inside New folder\\SpikingResformer-cbm; GPU or CPU, ~2 min):  python gallery.py   [--per-group 3]
"""
import argparse, json, os, sys, warnings

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

import numpy as np
import torch
from PIL import Image

import gonogo_step2 as g2
import concept_evidence as ce                # KOH (the 112 attribute ids) and per-image labels
import run_aug_views as rav
import run_seeds as rs
from train_cbm import DEVICE, CUB_DIR, IMAGES_DIR

OUT = os.path.join(ROOT, "gallery")
rav.OUT_ROOT = OUT
SEED = 0
KINDS = ("learned_decoder", "ann34_mlp")
NAME = {"learned_decoder": "SNN", "ann34_mlp": "ResNet-34"}
GROUPS = (("both correct", True, True), ("only SNN correct", True, False), ("only ResNet-34 correct", False, True),
          ("both wrong", False, False))


def safe(p):
    return rav._safe_path(p)


def concept_names():
    path = os.path.join(CUB_DIR, "attributes.txt")
    if not os.path.isfile(path):
        path = os.path.join(CUB_DIR, "attributes", "attributes.txt")
    if not os.path.isfile(path):
        path = os.path.join(os.path.dirname(CUB_DIR), "attributes.txt")
    nm = {}
    for line in open(path):
        i, n = line.split(maxsplit=1); nm[int(i) - 1] = n.strip()      # KOH ids are 0-based (as perimage_concepts)
    def short(n):
        a, v = n.split("::"); a = a.replace("has_", "").replace("_", " ")
        return f"{a}: {v.replace('_', ' ')}"
    return [short(nm[k]) for k in ce.KOH]


def class_names():
    nm = {}
    for line in open(os.path.join(CUB_DIR, "classes.txt")):
        i, n = line.split(); nm[int(i) - 1] = n.split(".", 1)[1].replace("_", " ")
    return nm


def load(kind):
    ck = torch.load(os.path.join(g2.run_dir(kind, SEED), "best_acc.pth"), map_location="cpu", weights_only=False)
    m = g2.AttCBM(kind, 112).to(DEVICE); m.load_state_dict(ck["state"]); m.eval()
    return m


def att_map(m, kind, x):
    with torch.no_grad():
        if kind == "learned_decoder":                                   # x [1, T, C, 196]
            a = m.att.maps(x.reshape(-1, x.shape[2], x.shape[3]))       # [T, 8, 196]
            return a.mean((0, 1)).reshape(14, 14).cpu().numpy()
        return m.att.maps(x)[0].mean(0).reshape(7, 7).cpu().numpy()    # x [1, 512, 49]


def gxi_map(m, kind, x, c):
    x = x.clone().requires_grad_(True)
    with torch.backends.cudnn.flags(enabled=False):         # cuDNN GRU has no backward in eval mode; same maths
        z = m.cbl.linear(m.features(x))[0, c]
        g, = torch.autograd.grad(z, x)
    s = (g * x).detach()
    s = s.sum((0, 1, 2)) if kind == "learned_decoder" else s.sum((0, 1))
    side = 14 if kind == "learned_decoder" else 7
    return torch.relu(s).reshape(side, side).cpu().numpy()


def up(a, size=224):
    a = (a - a.min()) / (a.max() - a.min() + 1e-12)
    return np.array(Image.fromarray((a * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR)) / 255.0


@torch.no_grad()
def predict(m, x):
    cs, cl = m(x)
    return cs[0].float().cpu().numpy(), torch.softmax(cl[0].float(), 0).cpu().numpy()


@torch.no_grad()
def head_probs(m, p):
    return torch.softmax(m.inner.head(torch.from_numpy(p[None]).float().to(DEVICE))[0].float(), 0).cpu().numpy()


def main(a):
    os.makedirs(OUT, exist_ok=True)
    before = rav.fingerprint_protected()
    print(f"[Guard] fingerprinted {len(before)} existing files; writes confined to {OUT}")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    z = np.load(os.path.join(rs.CACHE_DIR, "test.npz"))
    y, paths = z["cids"], [str(p) for p in z["image_path"]]
    img_lab, img_vis = ce.image_level(paths)
    CN, SN = concept_names(), class_names()
    pred = {k: np.load(os.path.join(g2.run_dir(k, SEED), "test_outputs_acc.npz"))["pred"] for k in KINDS}
    ok = {k: pred[k] == y for k in KINDS}
    rng = np.random.default_rng(2026)
    chosen = []
    for gname, s_ok, r_ok in GROUPS:
        pool = np.nonzero((ok["learned_decoder"] == s_ok) & (ok["ann34_mlp"] == r_ok))[0]
        chosen += [(gname, int(i)) for i in np.sort(rng.choice(pool, min(a.per_group, len(pool)), replace=False))]
    M = {k: load(k) for k in KINDS}
    F = {k: g2.Feats(k) for k in KINDS}
    test_arr = {k: F[k].split("test") for k in KINDS}
    W = M["learned_decoder"].inner.head.linear.weight.detach().float().cpu().numpy()      # [200, 112]
    pdf = PdfPages(safe(os.path.join(OUT, "gallery.pdf")))
    J, md = [], ["# Gallery: SNN vs ResNet-34 (improved models, seed 0), CUB test", "",
                 "Selection fixed before looking (rng seed 2026): 3 images per group. ✓ = per-image annotation says present, "
                 "✗ = absent, ? = part not visible. Contribution = head weight for the SNN's predicted class x concept "
                 "probability. Deletion = concept probability set to 0.", ""]
    for n_ex, (gname, i) in enumerate(chosen, 1):
        img = Image.open(os.path.join(IMAGES_DIR, paths[i])).convert("RGB").resize((224, 224), Image.BILINEAR)
        X = {k: F[k].to_dev(np.asarray(test_arr[k][i:i + 1])) for k in KINDS}
        P = {k: predict(M[k], X[k]) for k in KINDS}
        cs, prob = P["learned_decoder"]
        k_pred = int(prob.argmax())
        contrib = W[k_pred] * cs
        top = np.argsort(-contrib)[:8]
        dele = {}
        for nd in (1, 3):
            p2 = cs.copy(); p2[top[:nd]] = 0
            q = head_probs(M["learned_decoder"], p2); dele[nd] = (int(q.argmax()), float(q.max()))
        amap = {k: att_map(M[k], k, X[k]) for k in KINDS}
        gmap = gxi_map(M["learned_decoder"], "learned_decoder", X["learned_decoder"], int(top[0]))
        gmap_r = gxi_map(M["ann34_mlp"], "ann34_mlp", X["ann34_mlp"], int(top[0]))
        def mark(c):
            if not img_vis[i, c]:
                return "?"
            return "✓" if img_lab[i, c] > 0.5 else "✗"
        fig = plt.figure(figsize=(14, 6.2))
        gs = fig.add_gridspec(2, 5, height_ratios=[1, 0.62])
        tit = [("photo (as the model sees it)", None), ("SNN: where it looks\n(attention, 8 heads x 4 steps)", amap["learned_decoder"]),
               (f"SNN: evidence for\n'{CN[top[0]]}'", gmap), ("ResNet-34: where it looks\n(attention, 8 heads)", amap["ann34_mlp"]),
               (f"ResNet-34: evidence for\n'{CN[top[0]]}'", gmap_r)]
        for j, (t, mp) in enumerate(tit):
            ax = fig.add_subplot(gs[0, j]); ax.imshow(img); ax.axis("off"); ax.set_title(t, fontsize=8.5)
            if mp is not None:
                ax.imshow(up(mp), cmap="jet", alpha=0.45)
        txt = fig.add_subplot(gs[1, :]); txt.axis("off")
        sn, rn = int(P["learned_decoder"][1].argmax()), int(P["ann34_mlp"][1].argmax())
        lines = [f"[{gname}]  true: {SN[int(y[i])]}   |   SNN: {SN[sn]} ({P['learned_decoder'][1].max():.2f}) "
                 f"{'RIGHT' if sn == y[i] else 'WRONG'}   |   ResNet-34: {SN[rn]} ({P['ann34_mlp'][1].max():.2f}) "
                 f"{'RIGHT' if rn == y[i] else 'WRONG'}",
                 "SNN's top concepts for its prediction (probability, per-image annotation):"]
        cl = [f"{CN[c]} {cs[c]:.2f} {mark(c)}" for c in top]
        lines += ["   " + "   ".join(cl[:4]), "   " + "   ".join(cl[4:])]
        lines.append(f"Delete top-1 concept -> {SN[dele[1][0]]} ({dele[1][1]:.2f}){'  [class changes]' if dele[1][0] != sn else ''}"
                     f"     |     delete top-3 -> {SN[dele[3][0]]} ({dele[3][1]:.2f}){'  [class changes]' if dele[3][0] != sn else ''}")
        txt.text(0, 1, "\n".join(lines), va="top", ha="left", fontsize=9, family="DejaVu Sans")
        fig.suptitle(f"Example {n_ex}: test image {i} ({paths[i].split('/')[-1].split(chr(92))[-1]})", fontsize=10)
        fig.tight_layout()
        fn = f"ex{n_ex:02d}.png"
        fig.savefig(safe(os.path.join(OUT, fn)), dpi=130); pdf.savefig(fig); plt.close(fig)
        rec = {"example": n_ex, "group": gname, "test_index": i, "path": paths[i], "true": SN[int(y[i])],
               "snn_pred": SN[sn], "snn_prob": float(P["learned_decoder"][1].max()), "r34_pred": SN[rn],
               "r34_prob": float(P["ann34_mlp"][1].max()),
               "top_concepts": [{"concept": CN[c], "prob": float(cs[c]), "contribution": float(contrib[c]), "per_image": mark(c)} for c in top],
               "delete_top1": SN[dele[1][0]], "delete_top3": SN[dele[3][0]]}
        J.append(rec)
        md += [f"## Example {n_ex} ({gname}) ![](ex{n_ex:02d}.png)", "",
               f"True **{rec['true']}**; SNN {rec['snn_pred']} ({rec['snn_prob']:.2f}); ResNet-34 {rec['r34_pred']} ({rec['r34_prob']:.2f}). "
               f"Top concepts: " + ", ".join(f"{t['concept']} {t['prob']:.2f} {t['per_image']}" for t in rec["top_concepts"][:5]) +
               f". Delete top-1 -> {rec['delete_top1']}; top-3 -> {rec['delete_top3']}.", ""]
        print(f"  example {n_ex}/{len(chosen)} ({gname}) done", flush=True)
    pdf.close()
    marks = [t["per_image"] for r in J for t in r["top_concepts"]]
    md += ["## Summary of the shown concepts", "",
           f"Of the {len(marks)} top concepts shown: {marks.count('✓')} present in the image, {marks.count('✗')} absent, "
           f"{marks.count('?')} not visible (per-image annotation). Class changed after deleting the top-1 concept in "
           f"{sum(r['delete_top1'] != r['snn_pred'] for r in J)}/{len(J)} examples, top-3 in "
           f"{sum(r['delete_top3'] != r['snn_pred'] for r in J)}/{len(J)}. (12 randomly chosen examples: an illustration, not a statistic.)"]
    open(safe(os.path.join(OUT, "index.md")), "w", encoding="utf-8").write("\n".join(md) + "\n")
    json.dump(J, open(safe(os.path.join(OUT, "examples.json")), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("\n".join(md[-3:]))
    rav._guard_report(before)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-group", type=int, default=3)
    main(ap.parse_args())
