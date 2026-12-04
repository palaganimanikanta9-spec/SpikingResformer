"""tta_mechanism.py -- T5.10 (+ optional T5.12) (round 2): is the extra TTA gain of the SNN concentrated on
images whose single-copy prediction is unstable?

HYPOTHESIS (TASKS_2026-11-02.md; can be rejected): a single SNN pass is a noisy estimate, so images whose single-copy
prediction is unstable benefit most from averaging.

PROCEDURE (exactly as pre-registered in EXPERIMENTS.md, "Manikanta round 2")
  Improved models (lambda_c 3 + attention, gonogo_step2), SNN + GRU and ResNet-34 + MLP, seeds 0-4, all 5,794 test
  images. Augmentation set A of tta_confirm.py: TRAIN_TF copy c of image i under torch.manual_seed(20261151 +
  c * 1_000_003 + i), c = 0..15 (copies 1..8 = c 0..7 are the T5.6 set-A copies; 9..16 = c 8..15 are new).
  Each copy goes once through each frozen backbone; all 5 heads per backbone read it. Saved per head: class
  probabilities [16, N, 200] and concept logits [16, N, 112] (float16) in tta_mechanism/outputs/.
  Per image, model, seed:
    g = correct(mean of the class probabilities of copies 1..8) - correct(copy 1 alone)      in {-1, 0, +1}
    u = 1 - (share of the most frequent predicted class among the single-copy predictions of copies 9..16)
  Spearman rho(u, g), pooled over seeds (all (image, seed) pairs), paired bootstrap over test images (10,000
  resamples, all seeds of a drawn image kept), for SNN and ResNet-34, and rho_SNN - rho_ResNet34.
  Quartile table: thresholds = 25/50/75th percentiles of the pooled u of that model; bins u <= q25, (q25, q50],
  (q50, q75], > q75 (u is discrete, so bins can be unequal or empty; their sizes are reported). Mean g per bin.

RULE (pre-registered): mechanism claim ONLY if (a) rho_SNN 95% CI lower bound > 0 AND (b) rho_SNN - rho_ResNet34
95% CI lower bound > 0. Otherwise no mechanism claim; the quartile table is descriptive. u and g are not changed.

T5.12 (optional, descriptive): concept AUC and raw / Platt ECE of concept scores averaged over copies 1..8 vs copy 1,
both models, 5 seeds. Averaged score = mean over copies of sigmoid(logit) (raw) or of sigmoid(a * logit + b) (Platt).
Platt (per concept, calibration_platt settings) is fitted on the model's held-out concept logits from the existing
EVAL_TF feature cache (no new extraction).

STANDALONE: writes only tta_mechanism/ (fingerprint check). Run alone (one GPU job at a time).

USAGE (inside New folder\\SpikingResformer-cbm; GPU):
  python tta_mechanism.py --n 64     # quick check (writes tta_mechanism_dry/)
  python tta_mechanism.py            # full run, est. 50-70 min (16 copies x 5,794 images x 2 backbones)
  python tta_mechanism.py --report
"""
import argparse, json, os, sys, time, warnings

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

import numpy as np
import torch
from PIL import Image
from scipy.stats import rankdata

import stability_broad as sb
import run_aug_views as rav
import run_seeds as rs
import run_seeds_extra as rse
from train_cbm import IMAGES_DIR, DEVICE
import calibration_platt as cp
from train_mlp_notime import TRAIN_TF, _mean_auc, _mean_ece
from anec5_gap_test import build_spiking_backbone
from models.cbm import SpikingResformerCBM

QUICK = "--n" in sys.argv
OUT = os.path.join(ROOT, "tta_mechanism_dry" if QUICK else "tta_mechanism")
rav.OUT_ROOT = OUT
BASE, COPIES = 20261151, 16
SEEDS = (0, 1, 2, 3, 4)
KINDS = ("learned_decoder", "ann34_mlp")
LABEL = {"learned_decoder": "SNN + GRU (improved)", "ann34_mlp": "ResNet-34 + MLP (improved)"}
BOOT_SEED, N_BOOT = 20260826, 10_000


def safe(p):
    return rav._safe_path(p)


def aug_copy(img, c, i):
    torch.manual_seed(BASE + c * 1_000_003 + int(i))
    return TRAIN_TF(img)


@torch.no_grad()
def run(dev, n):
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    z = np.load(os.path.join(rs.CACHE_DIR, "test.npz"))
    paths = [str(p) for p in z["image_path"]]
    idx = np.arange(len(paths)) if n is None else np.sort(np.random.default_rng(2026).choice(len(paths), n, replace=False))
    M = {k: v for k, v in sb.load_models(112, dev, ("main", "improved")).items() if k[0] == "improved"}
    snn = SpikingResformerCBM(backbone=build_spiking_backbone(), n_concepts=112, n_classes=200,
                              readout_type="spike_rate", backbone_dim=1536).to(dev).eval()
    r34 = rse._resnet(34)[0].to(dev).eval()
    grab = {}
    r34.layer4.register_forward_hook(lambda m, i, o: grab.__setitem__("l4", o))
    P = {key: np.zeros((COPIES, len(idx), 200), np.float16) for key in M}
    C = {key: np.zeros((COPIES, len(idx), 112), np.float16) for key in M}
    t0, bs = time.time(), 16
    for s in range(0, len(idx), bs):
        b = idx[s:s + bs]
        imgs = [Image.open(os.path.join(IMAGES_DIR, paths[i])).convert("RGB") for i in b]
        for c in range(COPIES):
            x = torch.stack([aug_copy(im, c, i) for im, i in zip(imgs, b)]).to(dev)
            F = sb.backbone_feats(snn, r34, grab, x)
            for key, m in M.items():
                feat = F[key[1]][key[0]]
                lg = m.cbl.linear(m.features(feat))
                _, cl = m(feat)
                P[key][c, s:s + len(b)] = torch.softmax(cl.float(), 1).cpu().numpy()
                C[key][c, s:s + len(b)] = lg.float().cpu().numpy()
        if (s // bs) % 10 == 0:
            el = (time.time() - t0) / 60; done = min(s + bs, len(idx))
            print(f"  {done}/{len(idx)} images, {el:.1f} min (est. total {el * len(idx) / done:.0f} min)", flush=True)
    for key in M:
        np.savez_compressed(safe(os.path.join(OUT, "outputs", f"{key[1]}_seed{key[2]}.npz")), idx=idx, probs=P[key],
                            concept_logits=C[key])
    json.dump({"n": int(len(idx)), "base_seed": BASE, "copies": COPIES, "minutes": (time.time() - t0) / 60,
               "gpu": torch.cuda.get_device_name(0) if dev != "cpu" else None, "torch": torch.__version__},
              open(safe(os.path.join(OUT, "outputs", "meta.json")), "w"), indent=1)


def platt_fit(logits, targets):
    """Per-concept Platt, vectorised; same objective / optimiser / steps / L2 as calibration_platt.fit_platt."""
    L = torch.from_numpy(logits).double(); Y = torch.from_numpy(targets).double()
    a = torch.ones(L.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros(L.shape[1], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([a, b], lr=cp.LR)
    for _ in range(cp.N_STEPS):
        opt.zero_grad()
        p = torch.sigmoid(a * L + b).clamp(1e-7, 1 - 1e-7)
        nll = -(Y * p.log() + (1 - Y) * (1 - p).log()).mean(0)
        (nll + cp.L2_LAMBDA_PER_CONCEPT * ((a - 1) ** 2 + b ** 2) / L.shape[0]).sum().backward(); opt.step()
    single = (Y.std(0) == 0).numpy()
    a, b = a.detach().numpy(), b.detach().numpy()
    a[single], b[single] = 1.0, 0.0
    return a, b


def gu(z, y):
    p = z["probs"].astype(np.float32)                                      # [16, N, 200]
    g = (p[:8].mean(0).argmax(1) == y).astype(int) - (p[0].argmax(1) == y).astype(int)
    pr = p[8:].argmax(2)                                                   # [8, N]
    top = np.array([np.bincount(pr[:, j], minlength=200).max() for j in range(pr.shape[1])])
    u = 1.0 - top / 8.0
    return g, u


def spearman(u, g):
    ru, rg = rankdata(u), rankdata(g)
    if ru.std() == 0 or rg.std() == 0:
        return float("nan")
    return float(np.corrcoef(ru, rg)[0, 1])


def report():
    meta = json.load(open(os.path.join(OUT, "outputs", "meta.json")))
    zt = np.load(os.path.join(rs.CACHE_DIR, "test.npz"))
    G, U, A = {}, {}, {}
    for k in KINDS:
        gs, us = [], []
        for s in SEEDS:
            z = np.load(os.path.join(OUT, "outputs", f"{k}_seed{s}.npz"))
            y = zt["cids"][z["idx"]]
            g, u = gu(z, y); gs.append(g); us.append(u)
        G[k], U[k] = np.stack(gs), np.stack(us)                            # [seeds, N]
    n = G[KINDS[0]].shape[1]
    rho = {k: spearman(U[k].ravel(), G[k].ravel()) for k in KINDS}
    rng = np.random.default_rng(BOOT_SEED)
    bs = {k: [] for k in KINDS}
    for _ in range(N_BOOT):
        ii = rng.integers(0, n, n)
        for k in KINDS:
            bs[k].append(spearman(U[k][:, ii].ravel(), G[k][:, ii].ravel()))
    bs = {k: np.array(v) for k, v in bs.items()}
    ci = lambda v: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)))
    d = bs["learned_decoder"] - bs["ann34_mlp"]
    a_ok = ci(bs["learned_decoder"])[0] > 0
    b_ok = ci(d)[0] > 0
    claim = a_ok and b_ok
    md = [f"# T5.10: is the extra TTA gain concentrated on unstable images? ({meta['n']} test images, {meta.get('gpu')}, "
          f"{meta['minutes']:.0f} min)", "",
          "g = correct(mean of copies 1..8) - correct(copy 1); u = 1 - share of the modal class among single-copy "
          "predictions of copies 9..16 (disjoint from g). Improved models, seeds 0-4 pooled; set A copies.", "",
          "| Model | mean g (pt) | mean u | Spearman rho(u, g) [95% CI] |", "|---|---|---|---|"]
    J = {"rho": rho, "rho_ci": {k: ci(bs[k]) for k in KINDS}, "diff": float(rho["learned_decoder"] - rho["ann34_mlp"]),
         "diff_ci": ci(d), "claim": claim, "quartiles": {}}
    for k in KINDS:
        md.append(f"| {LABEL[k]} | {G[k].mean() * 100:+.2f} | {U[k].mean():.3f} | {rho[k]:+.3f} "
                  f"[{ci(bs[k])[0]:+.3f}, {ci(bs[k])[1]:+.3f}] |")
    md += ["", f"rho_SNN - rho_ResNet34 = {J['diff']:+.3f} [{J['diff_ci'][0]:+.3f}, {J['diff_ci'][1]:+.3f}] "
           "(paired bootstrap over images, 10,000 resamples)", "",
           f"**Rule: (a) rho_SNN lower bound > 0: {'yes' if a_ok else 'no'}; (b) difference lower bound > 0: "
           f"{'yes' if b_ok else 'no'} -> {'MECHANISM CLAIM supported' if claim else 'no mechanism claim (descriptive only)'}**",
           "", "## Mean gain g by instability quartile (descriptive)", "",
           "| Model | Bin (u range) | n (image x seed) | mean g (pt) |", "|---|---|---|---|"]
    for k in KINDS:
        u, g = U[k].ravel(), G[k].ravel()
        q = np.quantile(u, [0.25, 0.5, 0.75])
        bins = [(u <= q[0], f"u <= {q[0]:.3f}"), ((u > q[0]) & (u <= q[1]), f"{q[0]:.3f} < u <= {q[1]:.3f}"),
                ((u > q[1]) & (u <= q[2]), f"{q[1]:.3f} < u <= {q[2]:.3f}"), (u > q[2], f"u > {q[2]:.3f}")]
        J["quartiles"][k] = []
        for msk, name in bins:
            mg = float(g[msk].mean() * 100) if msk.any() else float("nan")
            J["quartiles"][k].append({"bin": name, "n": int(msk.sum()), "mean_g": mg})
            md.append(f"| {LABEL[k]} | {name} | {int(msk.sum())} | {mg:+.2f} |")
    # ---- T5.12 (descriptive)
    md += ["", "## T5.12: concepts under averaging (descriptive; copies 1..8 vs copy 1)", "",
           "| Model | AUC copy 1 / mean of 8 | ECE raw copy 1 / mean of 8 | ECE Platt copy 1 / mean of 8 |", "|---|---|---|---|"]
    try:
        import gonogo_step2 as g2
        sig = lambda x: 1.0 / (1.0 + np.exp(-x))
        zh = np.load(os.path.join(rs.CACHE_DIR, "held_out.npz"))
        J["t512"] = {}
        for k in KINDS:
            rows = {x: [] for x in ("auc1", "auc8", "e1", "e8", "p1", "p8")}
            fe = g2.Feats(k)
            for s in SEEDS:
                z = np.load(os.path.join(OUT, "outputs", f"{k}_seed{s}.npz"))
                at = zt["attrs"][z["idx"]].astype(np.float32)
                L = z["concept_logits"].astype(np.float32)
                ck = torch.load(os.path.join(g2.run_dir(k, s), "best_acc.pth"), map_location="cpu", weights_only=False)
                m = g2.AttCBM(k, 112); m.load_state_dict(ck["state"]); m = m.to(DEVICE).eval()
                with torch.no_grad():
                    hz = g2.reps(m, fe, fe.split("held_out"))[1]
                a_, b_ = platt_fit(np.asarray(hz, np.float32), zh["attrs"].astype(np.float32))
                s1, s8 = sig(L[0]), sig(L[:8]).mean(0)
                p1, p8 = sig(a_ * L[0] + b_), sig(a_ * L[:8] + b_).mean(0)
                rows["auc1"].append(_mean_auc(s1, at)); rows["auc8"].append(_mean_auc(s8, at))
                rows["e1"].append(_mean_ece(s1, at)); rows["e8"].append(_mean_ece(s8, at))
                rows["p1"].append(_mean_ece(p1, at)); rows["p8"].append(_mean_ece(p8, at))
            m_ = {x: float(np.mean(v)) for x, v in rows.items()}
            J["t512"][k] = m_
            md.append(f"| {LABEL[k]} | {m_['auc1']:.4f} / {m_['auc8']:.4f} | {m_['e1']:.4f} / {m_['e8']:.4f} | "
                      f"{m_['p1']:.4f} / {m_['p8']:.4f} |")
    except Exception as e:                                                  # optional part must not block T5.10
        md.append(f"| (T5.12 not computed: {type(e).__name__}: {str(e)[:160]}) | | | |")
    open(safe(os.path.join(OUT, "report.md")), "w", encoding="utf-8").write("\n".join(md) + "\n")
    json.dump(J, open(safe(os.path.join(OUT, "report.json")), "w"), indent=1, default=float)
    print("\n".join(md))


def main(a):
    os.makedirs(OUT, exist_ok=True)
    before = rav.fingerprint_protected()
    print(f"[Guard] fingerprinted {len(before)} existing files; writes confined to {OUT}")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if not a.report:
        run(dev, a.n)
    report()
    rav._guard_report(before)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--report", action="store_true")
    main(ap.parse_args())
