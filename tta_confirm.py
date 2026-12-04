"""tta_confirm.py -- T5.6: confirmation of the exploratory test-time-augmentation (TTA) result.

WHY: in T5.5 (tta_control/report.md) a SECONDARY comparison showed that with the same 4 augmented copies the improved
spiking CBM reached 69.25% vs ResNet-34 66.30% (+2.95 [+2.04, +3.85]). It was not the pre-registered primary test, so
it is not claimable. This script runs the confirmation whose rule was fixed in EXPERIMENTS.md (T5.6, written by
G. Govardhan Satya on 2026-11-01) BEFORE this run.

PROCEDURE (as pre-registered)
  Models: improved recipe (lambda_c 3 + attention, gonogo_step2), SNN + GRU vs ResNet-34 + MLP, seeds 0-4, no retraining.
  Every test image gets 16 NEW augmented copies with TRAIN_TF (RandomResizedCrop 0.7-1.0, flip, ColorJitter), seeded
  per copy and image with seeds never used before:  set A = 8 copies (base seed 20261151), set B = 8 copies (20261152).
  The identical augmented image is fed to both backbones. Class probabilities (softmax) are averaged over the first
  k copies of a set, k in {1, 2, 4, 8}.

PRIMARY RULE (copied from EXPERIMENTS.md T5.6; not edited after seeing results)
  At k = 8, SNN minus ResNet-34 accuracy has its 95% CI lower bound > 0 (paired bootstrap over test images,
  10,000 resamples) pooled over seeds AND for each of the 5 seeds, for BOTH augmentation seed sets.
  If it passes: claim only "at equal numbers of test-time passes the spiking CBM is more accurate on CUB (improved
  recipe)". If it fails: no claim, supplement only.
  Secondary, descriptive: accuracy-vs-k curves; difference in gains (k = 1 -> 8) between SNN and ResNet-34 with CI.
  Note (from the registry, written before running): single-pass numbers stay the paper's headline; TTA gains for both
  models probably include a train/test augmentation mismatch; compute scales with k for both models.

STANDALONE: imports existing modules read-only (stability_broad for backbones/heads); writes only tta_confirm/.

USAGE (inside New folder\\SpikingResformer-cbm; GPU):
  python tta_confirm.py --n 64     # quick check on 64 test images (writes tta_confirm_dry/)
  python tta_confirm.py            # full run (16 copies x 5,794 images through both backbones, est. 45-75 min)
  python tta_confirm.py --report
"""
import argparse, json, os, sys, time, warnings

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

import numpy as np
import torch
from PIL import Image

import stability_broad as sb
import run_aug_views as rav
import run_seeds as rs
import run_seeds_extra as rse
from train_cbm import IMAGES_DIR
from train_mlp_notime import TRAIN_TF
from anec5_gap_test import build_spiking_backbone
from models.cbm import SpikingResformerCBM

QUICK = "--n" in sys.argv
OUT = os.path.join(ROOT, "tta_confirm_dry" if QUICK else "tta_confirm")
rav.OUT_ROOT = OUT
SET_SEEDS = {"A": 20261151, "B": 20261152}
COPIES, KS = 8, (1, 2, 4, 8)
SEEDS = (0, 1, 2, 3, 4)
KINDS = ("learned_decoder", "ann34_mlp")
LABEL = {"learned_decoder": "SNN + GRU (improved)", "ann34_mlp": "ResNet-34 + MLP (improved)"}
BOOT_SEED, N_BOOT = 20260826, 10_000


def safe(p):
    return rav._safe_path(p)


def aug_copy(img, base, k, i):
    torch.manual_seed(base + k * 1_000_003 + int(i))
    return TRAIN_TF(img)


def run(dev, n):
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    z = np.load(os.path.join(rs.CACHE_DIR, "test.npz"))
    paths, cids = [str(p) for p in z["image_path"]], z["cids"]
    idx = np.arange(len(cids)) if n is None else np.sort(np.random.default_rng(2026).choice(len(cids), n, replace=False))
    n_c = z["attrs"].shape[1]
    M = {k: v for k, v in sb.load_models(n_c, dev, ("main", "improved")).items() if k[0] == "improved"}
    snn = SpikingResformerCBM(backbone=build_spiking_backbone(), n_concepts=n_c, n_classes=200,
                              readout_type="spike_rate", backbone_dim=1536).to(dev).eval()
    r34 = rse._resnet(34)[0].to(dev).eval()
    grab = {}
    r34.layer4.register_forward_hook(lambda m, i, o: grab.__setitem__("l4", o))
    res = {(key, st, k): [] for key in M for st in SET_SEEDS for k in KS}
    t0, bs = time.time(), 16
    for s in range(0, len(idx), bs):
        b = idx[s:s + bs]
        imgs = [Image.open(os.path.join(IMAGES_DIR, paths[i])).convert("RGB") for i in b]
        for st, base in SET_SEEDS.items():
            cum = {key: 0.0 for key in M}
            for c in range(COPIES):
                x = torch.stack([aug_copy(im, base, c, i) for im, i in zip(imgs, b)])
                with torch.no_grad():
                    F = sb.backbone_feats(snn, r34, grab, x.to(dev))
                    for key, m in M.items():
                        _, lg = m(F[key[1]][key[0]])
                        cum[key] = cum[key] + torch.softmax(lg.float(), 1)
                if c + 1 in KS:
                    for key in M:
                        res[(key, st, c + 1)].append(cum[key].argmax(1).cpu().numpy())
        if (s // bs) % 10 == 0:
            el = (time.time() - t0) / 60; done = min(s + bs, len(idx))
            print(f"  {done}/{len(idx)} images, {el:.1f} min (est. total {el * len(idx) / done:.0f} min)", flush=True)
    arr = {f"{key[1]}_seed{key[2]}_{st}_k{k}": np.concatenate(v) for (key, st, k), v in res.items()}
    np.savez_compressed(safe(os.path.join(OUT, "outputs", "preds.npz")), idx=idx, **arr)
    json.dump({"n": int(len(idx)), "set_seeds": SET_SEEDS, "copies": COPIES, "minutes": (time.time() - t0) / 60,
               "gpu": torch.cuda.get_device_name(0) if dev != "cpu" else None},
              open(safe(os.path.join(OUT, "outputs", "meta.json")), "w"), indent=1)


def boot(d, seed=BOOT_SEED):
    rng = np.random.default_rng(seed); n = len(d)
    m = np.concatenate([d[rng.integers(0, n, (1000, n))].mean(1) for _ in range(N_BOOT // 1000)])
    return float(d.mean() * 100), float(np.percentile(m, 2.5) * 100), float(np.percentile(m, 97.5) * 100)


def ms(v):
    return f"{np.mean(v):.2f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.2f}"


def report():
    z = np.load(os.path.join(OUT, "outputs", "preds.npz")); meta = json.load(open(os.path.join(OUT, "outputs", "meta.json")))
    y = np.load(os.path.join(rs.CACHE_DIR, "test.npz"))["cids"][z["idx"]]
    cor = lambda kind, s, st, k: (z[f"{kind}_seed{s}_{st}_k{k}"] == y).astype(float)
    md = [f"# T5.6: TTA confirmation, improved models, 5 seeds ({meta['n']} test images, {meta.get('gpu')}, "
          f"{meta['minutes']:.0f} min)", "",
          "Accuracy %, mean ± std over seeds; probabilities averaged over the first k NEW TRAIN_TF copies "
          "(set A seed 20261151, set B seed 20261152; identical copy to both backbones).", "",
          "| Model | Set | k=1 | k=2 | k=4 | k=8 |", "|---|---|---|---|---|---|"]
    J = {"acc": {}, "primary": {}, "secondary": {}}
    for kind in KINDS:
        for st in SET_SEEDS:
            row = [[cor(kind, s, st, k).mean() * 100 for s in SEEDS] for k in KS]
            J["acc"][f"{kind}/{st}"] = {f"k{k}": r for k, r in zip(KS, row)}
            md.append(f"| {LABEL[kind]} | {st} | " + " | ".join(ms(r) for r in row) + " |")
    md += ["", "## Primary rule (pre-registered T5.6): SNN minus ResNet-34 at k = 8", "",
           "| Set | Pooled over seeds: diff [95% CI] | Per seed: diff [lower bound] | Pass |", "|---|---|---|---|"]
    passes = []
    for st in SET_SEEDS:
        d_pool = np.mean([cor("learned_decoder", s, st, 8) - cor("ann34_mlp", s, st, 8) for s in SEEDS], 0)
        gp = boot(d_pool)
        per = [boot(cor("learned_decoder", s, st, 8) - cor("ann34_mlp", s, st, 8)) for s in SEEDS]
        ok = gp[1] > 0 and all(p[1] > 0 for p in per)
        passes.append(ok)
        J["primary"][st] = {"pooled": gp, "per_seed": per, "pass": ok}
        md.append(f"| {st} | {gp[0]:+.2f} [{gp[1]:+.2f}, {gp[2]:+.2f}] | " +
                  ", ".join(f"{p[0]:+.2f} [{p[1]:+.2f}]" for p in per) + f" | {'yes' if ok else 'NO'} |")
    final = all(passes)
    J["primary"]["pass"] = final
    md += ["", f"**T5.6 primary rule: {'PASS' if final else 'FAIL'}**" +
           (" -> claim (only): at equal numbers of test-time passes the spiking CBM is more accurate on CUB "
            "(improved recipe)." if final else " -> no claim; supplement only."), "",
           "## Secondary (descriptive, no claim)", ""]
    for st in SET_SEEDS:
        g = boot(np.mean([(cor("learned_decoder", s, st, 8) - cor("learned_decoder", s, st, 1))
                          - (cor("ann34_mlp", s, st, 8) - cor("ann34_mlp", s, st, 1)) for s in SEEDS], 0))
        J["secondary"][f"gain_diff_{st}"] = g
        md.append(f"- Set {st}: (SNN gain k1 -> k8) minus (ResNet-34 gain k1 -> k8): {g[0]:+.2f} pt [{g[1]:+.2f}, {g[2]:+.2f}]")
    md += ["", "Registry notes (written before running): single-pass numbers remain the headline; TTA gains for both models "
           "likely include a train/test augmentation mismatch; compute per prediction scales with k for both models; "
           "the 5,794 test images were already used to find the pattern, so an AwA2 replication is preferred before "
           "the paper states it."]
    open(safe(os.path.join(OUT, "report.md")), "w", encoding="utf-8").write("\n".join(md) + "\n")
    json.dump(J, open(safe(os.path.join(OUT, "report.json")), "w"), indent=1)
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
