"""grounding.py -- madam item 3: are the predicted concepts VISUALLY GROUNDED? (CUB part locations, pointing game)

Data: 1,000 CUB test images (np.random.default_rng(2026).choice(5794, 1000), sorted; = the T5.7 subset), CUB's 15
annotated part keypoints (parts/part_locs.txt, visible ones only) and bounding boxes, scaled to the 224 x 224 input
(EVAL_TF = Resize(224, 224)).
Concept -> body part (fixed by attribute name, before running): bill_* -> beak; wing_* -> left/right wing;
back_* -> back; belly_* -> belly; breast_* -> breast; throat_color -> throat; crown_color -> crown; forehead_color
-> forehead; nape_color -> nape; eye_color -> left/right eye; leg_color -> left/right leg; tail_*, upper_tail_color,
under_tail_color -> tail; underparts_color -> belly/breast/throat; upperparts_color -> back/nape; head_pattern ->
crown/forehead/eyes/nape. primary_color, shape, size (whole bird) are excluded: 101 of the 112 concepts are scored.
Pairs scored: (image, concept) where the per-image annotation says the concept is PRESENT and visible and >= 1
keypoint of its part is visible. The pair set does not depend on the model (paired comparisons).

Concept map: gradient x input of the concept logit on the backbone's spatial features (SNN: binary spikes
[T=4, 1536, 14 x 14]; ResNet: layer4 [C, 7 x 7]), summed over time and channels, ReLU, bilinear upsampling to
224 x 224. Point = the map's maximum. HIT iff the distance from the point to the nearest visible keypoint of the
concept's part is <= tau * sqrt(bbox_w * bbox_h), tau = 0.2 (primary; 0.1 and 0.3 reported as sensitivity).
Models: improved recipe (lambda_c 3 + attention), SNN + GRU, ResNet-34 + MLP, ResNet-50 linear, seeds 0-4.
Baselines (same pairs): (B1) SHUFFLED CONCEPT: the same model's map of another concept of the same image whose part
set is disjoint (drawn with rng seed 2026) - tests whether the map is specific to the concept; (B2) bounding-box
centre; (B3) a uniform random point in the bounding box (expected rate, 100 draws). Resolution check: SNN map
average-pooled to 7 x 7 before upsampling (= the ResNet grid).
Statistics: hit rates pooled over seeds and pairs; 95 % CIs by bootstrap over images (10,000, seed 20260826).

RULES (EXPERIMENTS.md "Madam item 3", fixed before running):
  G1 (per model) "the concept maps are concept-specifically grounded" iff hit - B1 and hit - B2 both have 95 % CI
     lower bound > 0.
  G2 "the SNN's concepts are better grounded than ResNet-34's" iff SNN - ResNet-34 has CI lower bound > 0 BOTH at the
     native resolution and with the SNN map pooled to 7 x 7; "worse" iff CI upper bound < 0 at both; else no sentence.
  Per-part rates are descriptive.

USAGE (inside New folder\\SpikingResformer-cbm; GPU; ~15-30 min):  python grounding.py   [--report]
"""
import argparse, json, os, sys, time, warnings

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn.functional as Fn
from PIL import Image

import resnet50_improved as r50i            # patches gonogo_step2 for ResNet-50 (in memory only)
import gonogo_step2 as g2
import concept_evidence as ce
import run_aug_views as rav
import run_seeds as rs
from train_cbm import DEVICE, CUB_DIR, IMAGES_DIR

OUT = os.path.join(ROOT, "grounding")
rav.OUT_ROOT = OUT
MODELS = ("learned_decoder", "ann34_mlp", r50i.KIND)
LABEL = {"learned_decoder": "SNN + GRU", "ann34_mlp": "ResNet-34 + MLP", r50i.KIND: "ResNet-50 linear"}
SEEDS = (0, 1, 2, 3, 4)
N_IMG, BS = 1000, 50
TAUS = (0.1, 0.2, 0.3)
BOOT_SEED, N_BOOT = 20260826, 10_000
PART = {"back": 1, "beak": 2, "belly": 3, "breast": 4, "crown": 5, "forehead": 6, "leye": 7, "lleg": 8, "lwing": 9,
        "nape": 10, "reye": 11, "rleg": 12, "rwing": 13, "tail": 14, "throat": 15}
RULES = [("bill_", ["beak"]), ("wing_", ["lwing", "rwing"]), ("back_", ["back"]), ("belly_", ["belly"]),
         ("breast_", ["breast"]), ("throat_color", ["throat"]), ("crown_color", ["crown"]),
         ("forehead_color", ["forehead"]), ("nape_color", ["nape"]), ("eye_color", ["leye", "reye"]),
         ("leg_color", ["lleg", "rleg"]), ("upper_tail_color", ["tail"]), ("under_tail_color", ["tail"]),
         ("tail_", ["tail"]), ("underparts_color", ["belly", "breast", "throat"]),
         ("upperparts_color", ["back", "nape"]), ("head_pattern", ["crown", "forehead", "leye", "reye", "nape"])]


def safe(p):
    return rav._safe_path(p)


def run_path(kind, seed):
    return os.path.join(ROOT, "resnet50_improved" if kind == r50i.KIND else "gonogo_step2", "runs", f"{kind}_seed{seed}")


def concept_parts():
    nm = {}
    for line in open(os.path.join(CUB_DIR, "attributes.txt")):
        i, n = line.split(maxsplit=1); nm[int(i) - 1] = n.strip()          # KOH ids are 0-based
    names, parts, group = [], [], []
    for k in ce.KOH:
        a = nm[k].split("::")[0].replace("has_", "")
        names.append(nm[k])
        ps = next((p for pre, p in RULES if a.startswith(pre)), None)
        parts.append([PART[x] for x in ps] if ps else [])
        group.append("+".join(ps) if ps else "")
    return names, parts, group


def geometry(paths):
    """keypoints [N, 16, 2] (224 coords, NaN if not visible), bbox scale sqrt(w h), bbox centre, bbox."""
    pid = {}
    for line in open(os.path.join(CUB_DIR, "images.txt")):
        i, p = line.split(); pid[p] = int(i)
    ids = [pid[p.replace("\\", "/").split("images/")[-1]] for p in paths]
    row = {i: r for r, i in enumerate(ids)}
    kp = np.full((len(ids), 16, 2), np.nan)
    sz = np.array([Image.open(os.path.join(IMAGES_DIR, p)).size for p in paths], float)     # (W, H)
    sx, sy = 224 / sz[:, 0], 224 / sz[:, 1]
    for line in open(os.path.join(CUB_DIR, "parts", "part_locs.txt")):
        i, p, x, y, v = line.split()
        i = int(i)
        if i in row and int(v) == 1:
            r = row[i]; kp[r, int(p)] = (float(x) * sx[r], float(y) * sy[r])
    bb = np.zeros((len(ids), 4))
    for line in open(os.path.join(CUB_DIR, "bounding_boxes.txt")):
        i, x, y, w, h = line.split(); i = int(i)
        if i in row:
            r = row[i]; bb[r] = (float(x) * sx[r], float(y) * sy[r], float(w) * sx[r], float(h) * sy[r])
    scale = np.sqrt(bb[:, 2] * bb[:, 3])
    centre = np.stack([bb[:, 0] + bb[:, 2] / 2, bb[:, 1] + bb[:, 3] / 2], 1)
    return kp, scale, centre, bb


def argmax_points(maps, side):
    """maps [B, side*side] -> points [B, 2] (x, y) in 224 coords after bilinear upsampling; -1 if the map is empty."""
    m = maps.reshape(-1, 1, side, side)
    u = Fn.interpolate(m, size=(224, 224), mode="bilinear", align_corners=False).reshape(len(m), -1)
    idx = u.argmax(1)
    pts = torch.stack([(idx % 224).float() + 0.5, (idx // 224).float() + 0.5], 1)
    pts[maps.reshape(len(m), -1).max(1).values <= 0] = -1
    return pts


def extract(kind, seed, idx, n_c):
    """-> points [N, 112, 2] native, and (SNN only) pooled to 7 x 7."""
    ck = torch.load(os.path.join(run_path(kind, seed), "best_acc.pth"), map_location="cpu", weights_only=False)
    m = g2.AttCBM(kind, n_c).to(DEVICE); m.load_state_dict(ck["state"]); m.eval()
    fe = g2.Feats(kind); arr = fe.split("test")
    snn = kind == "learned_decoder"
    P = np.zeros((len(idx), n_c, 2), np.float32); P7 = np.zeros_like(P) if snn else None
    with torch.backends.cudnn.flags(enabled=False):                  # GRU backward in eval mode
        for b0 in range(0, len(idx), BS):
            bi = idx[b0:b0 + BS]
            x = fe.to_dev(np.asarray(arr[bi])).requires_grad_(True)
            z = m.cbl.linear(m.features(x))                          # [B, 112]
            for c in range(n_c):
                g, = torch.autograd.grad(z[:, c].sum(), x, retain_graph=c < n_c - 1)
                s = (g * x).detach()
                s = torch.relu(s.sum((1, 2)) if snn else s.sum(1))  # [B, P]
                if snn:
                    P[b0:b0 + len(bi), c] = argmax_points(s, 14).cpu().numpy()
                    s7 = Fn.avg_pool2d(s.reshape(-1, 1, 14, 14), 2).reshape(len(bi), 49)
                    P7[b0:b0 + len(bi), c] = argmax_points(s7, 7).cpu().numpy()
                else:
                    P[b0:b0 + len(bi), c] = argmax_points(s, 7).cpu().numpy()
            del x, z
    return P, P7


def pair_keypoints(pairs, kp, parts):
    """[n_pairs, 5, 2] visible keypoints of each pair's part set (NaN padded)."""
    K = np.full((len(pairs), 5, 2), np.nan)
    for j, (i, c) in enumerate(pairs):
        K[j, :len(parts[c])] = kp[i, parts[c]]
    return K


def hits(pts, pairs, K, scale, tau):
    """pts [N, 112, 2] (looked up per pair) or [n_pairs, 2] -> bool per pair (vectorised)."""
    i, c = pairs[:, 0], pairs[:, 1]
    q = pts[i, c] if pts.ndim == 3 else pts
    d = np.sqrt(((K - q[:, None, :]) ** 2).sum(-1))
    d = np.where(np.isnan(d), np.inf, d).min(1)
    return (d <= tau * scale[i]) & (q[:, 0] >= 0)


def boot(v, img, n_img):
    """v per pair (float), img per pair -> mean, 95 % CI (bootstrap over images)."""
    s = np.bincount(img, v, n_img); n = np.bincount(img, minlength=n_img).astype(float)
    rng = np.random.default_rng(BOOT_SEED); bs = np.empty(N_BOOT)
    for b in range(N_BOOT):
        w = np.bincount(rng.integers(0, n_img, n_img), minlength=n_img)
        bs[b] = (w * s).sum() / max((w * n).sum(), 1)
    return float(v.mean() * 100), float(np.percentile(bs, 2.5) * 100), float(np.percentile(bs, 97.5) * 100)


def main(a):
    os.makedirs(os.path.join(OUT, "points"), exist_ok=True)
    before = rav.fingerprint_protected()
    print(f"[Guard] fingerprinted {len(before)} existing files; writes confined to {OUT}")
    z = np.load(os.path.join(rs.CACHE_DIR, "test.npz"))
    paths = [str(p) for p in z["image_path"]]
    idx = np.sort(np.random.default_rng(2026).choice(len(paths), N_IMG, replace=False))
    sub = [paths[i] for i in idx]
    names, parts, group = concept_parts()
    lab, vis = ce.image_level(sub)
    kp, scale, centre, bb = geometry(sub)
    n_c = len(names)
    # ---- pairs (model independent)
    pairs = []
    for r in range(N_IMG):
        for c in range(n_c):
            if parts[c] and lab[r, c] > 0.5 and vis[r, c] and np.isfinite(kp[r, parts[c], 0]).any():
                pairs.append((r, c))
    pairs = np.array(pairs)
    rng = np.random.default_rng(2026)
    shuf = np.zeros(len(pairs), int)
    for j, (r, c) in enumerate(pairs):
        cand = [d for d in range(n_c) if parts[d] and not set(parts[d]) & set(parts[c])]
        shuf[j] = rng.choice(cand)
    print(f"[Pairs] {len(pairs)} (image, concept) pairs on {N_IMG} images, {len(set(pairs[:, 1]))} concepts")
    # ---- extraction (resumable per model/seed)
    t0 = time.time()
    if not a.report:
        torch.backends.cudnn.benchmark = False
        for k in MODELS:
            for s in SEEDS:
                f = os.path.join(OUT, "points", f"{k}_seed{s}.npz")
                if os.path.isfile(f):
                    continue
                P, P7 = extract(k, s, idx, n_c)
                np.savez_compressed(safe(f), P=P, **({"P7": P7} if P7 is not None else {}))
                print(f"  {LABEL[k]} seed {s} done | {(time.time() - t0) / 60:.1f} min", flush=True)
    # ---- scoring
    img = pairs[:, 0]
    K = pair_keypoints(pairs, kp, parts)
    J = {"n_pairs": int(len(pairs)), "n_images": N_IMG, "taus": TAUS}
    base = {}
    for tau in TAUS:
        base[("centre", tau)] = hits(centre[img], pairs, K, scale, tau).astype(float)
        rr = np.random.default_rng(BOOT_SEED)
        acc = np.zeros(len(pairs))
        for _ in range(100):
            u = np.stack([bb[img, 0] + rr.uniform(0, 1, len(pairs)) * bb[img, 2], bb[img, 1] + rr.uniform(0, 1, len(pairs)) * bb[img, 3]], 1)
            acc += hits(u, pairs, K, scale, tau)
        base[("random", tau)] = acc / 100
    H, HS, H7 = {}, {}, {}
    for k in MODELS:
        for tau in TAUS:
            hs, hss, h7 = [], [], []
            for s in SEEDS:
                zz = np.load(os.path.join(OUT, "points", f"{k}_seed{s}.npz"))
                hs.append(hits(zz["P"], pairs, K, scale, tau))
                hss.append(hits(zz["P"][img, shuf], pairs, K, scale, tau))
                if "P7" in zz:
                    h7.append(hits(zz["P7"], pairs, K, scale, tau))
            H[(k, tau)] = np.mean(hs, 0); HS[(k, tau)] = np.mean(hss, 0)
            if h7:
                H7[(k, tau)] = np.mean(h7, 0)
    md = ["# Madam item 3: are the concepts visually grounded? (pointing game on CUB part keypoints)", "",
          f"{N_IMG} test images, {len(pairs)} (image, concept) pairs (concept present + visible, part keypoint visible), "
          f"{len(set(pairs[:, 1]))} concepts, improved models, seeds 0-4 pooled. Hit = maximum of the concept's gradient x "
          "input map within tau x sqrt(bbox area) of the concept's body part. 95 % CI: bootstrap over images.", "",
          "## Hit rate % (tau = 0.2 primary)", "",
          "| Model / baseline | tau 0.1 | tau 0.2 [95 % CI] | tau 0.3 |", "|---|---|---|---|"]
    row = lambda lab_, d: md.append(f"| {lab_} | {d[0.1].mean() * 100:.1f} | " + "{:.1f} [{:.1f}, {:.1f}]".format(*boot(d[0.2], img, N_IMG)) +
                                    f" | {d[0.3].mean() * 100:.1f} |")
    for k in MODELS:
        row(LABEL[k], {t: H[(k, t)] for t in TAUS})
        if k == "learned_decoder":
            row("SNN + GRU, map pooled to 7 x 7", {t: H7[(k, t)] for t in TAUS})
        row(f"{LABEL[k]}: shuffled-concept map (B1)", {t: HS[(k, t)] for t in TAUS})
    row("bounding-box centre (B2)", {t: base[("centre", t)] for t in TAUS})
    row("random point in bounding box (B3)", {t: base[("random", t)] for t in TAUS})
    md += ["", "## Rules (pre-registered, tau = 0.2)", ""]
    for k in MODELS:
        d1 = boot(H[(k, 0.2)] - HS[(k, 0.2)], img, N_IMG); d2 = boot(H[(k, 0.2)] - base[("centre", 0.2)], img, N_IMG)
        ok = d1[1] > 0 and d2[1] > 0
        J[f"G1_{k}"] = {"minus_shuffled": d1, "minus_centre": d2, "grounded": ok}
        md.append(f"- G1 {LABEL[k]}: hit - shuffled {d1[0]:+.1f} [{d1[1]:+.1f}, {d1[2]:+.1f}]; hit - bbox centre {d2[0]:+.1f} "
                  f"[{d2[1]:+.1f}, {d2[2]:+.1f}] -> \"concept-specifically grounded\": **{'ALLOWED' if ok else 'NOT allowed'}**")
    dn = boot(H[("learned_decoder", 0.2)] - H[("ann34_mlp", 0.2)], img, N_IMG)
    dp = boot(H7[("learned_decoder", 0.2)] - H[("ann34_mlp", 0.2)], img, N_IMG)
    better, worse = dn[1] > 0 and dp[1] > 0, dn[2] < 0 and dp[2] < 0
    J["G2"] = {"native": dn, "pooled7": dp, "snn_better": better, "snn_worse": worse}
    md.append(f"- G2 SNN - ResNet-34: native {dn[0]:+.1f} [{dn[1]:+.1f}, {dn[2]:+.1f}]; SNN pooled to 7 x 7 {dp[0]:+.1f} "
              f"[{dp[1]:+.1f}, {dp[2]:+.1f}] -> " + ("**SNN better grounded (ALLOWED)**" if better else
              "**ResNet-34 better grounded (ALLOWED)**" if worse else "**no comparison sentence**"))
    d50 = boot(H[("learned_decoder", 0.2)] - H[(r50i.KIND, 0.2)], img, N_IMG)
    J["snn_minus_r50"] = d50
    md += [f"- Descriptive: SNN - ResNet-50 {d50[0]:+.1f} [{d50[1]:+.1f}, {d50[2]:+.1f}]", "",
           "## Per body part (tau 0.2, hit rate %; descriptive)", "",
           "| Part group | pairs | SNN | SNN 7x7 | ResNet-34 | ResNet-50 | shuffled (SNN) | bbox centre |", "|---|---|---|---|---|---|---|---|"]
    J["per_part"] = {}
    for gname in sorted(set(group[c] for c in pairs[:, 1])):
        msk = np.array([group[c] == gname for c in pairs[:, 1]])
        v = [H[("learned_decoder", 0.2)], H7[("learned_decoder", 0.2)], H[("ann34_mlp", 0.2)], H[(r50i.KIND, 0.2)],
             HS[("learned_decoder", 0.2)], base[("centre", 0.2)]]
        J["per_part"][gname] = {"pairs": int(msk.sum()), "rates": [float(x[msk].mean() * 100) for x in v]}
        md.append(f"| {gname} | {msk.sum()} | " + " | ".join(f"{x[msk].mean() * 100:.1f}" for x in v) + " |")
    J["rates_tau0.2"] = {LABEL[k]: float(H[(k, 0.2)].mean() * 100) for k in MODELS}
    open(safe(os.path.join(OUT, "report.md")), "w", encoding="utf-8").write("\n".join(md) + "\n")
    json.dump(J, open(safe(os.path.join(OUT, "report.json")), "w"), indent=1)
    print("\n".join(md))
    rav._guard_report(before)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    main(ap.parse_args())
