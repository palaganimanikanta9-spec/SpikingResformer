"""tta_tencrop.py -- T5.11 (round 2): does the SNN advantage under test-time averaging survive a STANDARD protocol?

T5.6 used training-style augmentation (TRAIN_TF copies). Here: the standard 10-crop TTA.
  Resize(256) (shorter side) -> TenCrop(224) = 4 corners + centre and their horizontal flips; ImageNet normalisation
  as in EVAL_TF. Class probabilities averaged over the 10 crops; identical crops to both backbones.
  Baseline: Resize(256) + CenterCrop(224), single crop (= crop 5 of TenCrop).
  Improved models (lambda_c 3 + attention, gonogo_step2), SNN + GRU vs ResNet-34 + MLP, seeds 0-4, all 5,794 test
  images. Note (from the task, before running): heads were trained on random-resized crops (scale 0.7-1.0), so
  absolute numbers may differ from T5.6.

RULE (pre-registered, EXPERIMENTS.md "Manikanta round 2"): SNN minus ResNet-34 at 10 crops: pooled 95% CI lower
bound > 0 (paired bootstrap over test images, 10,000 resamples, seeds averaged) AND lower bound > 0 for each of the
5 seeds -> PASS; claim only "also under standard 10-crop TTA". Otherwise no claim.

STANDALONE: writes only tta_tencrop/ (fingerprint check). Run alone.

USAGE (inside New folder\\SpikingResformer-cbm; GPU):
  python tta_tencrop.py --n 64     # quick check (writes tta_tencrop_dry/)
  python tta_tencrop.py            # full run, est. 30-45 min
  python tta_tencrop.py --report
"""
import argparse, json, os, sys, time, warnings

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

import stability_broad as sb
import run_aug_views as rav
import run_seeds as rs
import run_seeds_extra as rse
from train_cbm import IMAGES_DIR
from train_mlp_notime import EVAL_TF
from anec5_gap_test import build_spiking_backbone
from models.cbm import SpikingResformerCBM

QUICK = "--n" in sys.argv
OUT = os.path.join(ROOT, "tta_tencrop_dry" if QUICK else "tta_tencrop")
rav.OUT_ROOT = OUT
SEEDS = (0, 1, 2, 3, 4)
KINDS = ("learned_decoder", "ann34_mlp")
LABEL = {"learned_decoder": "SNN + GRU (improved)", "ann34_mlp": "ResNet-34 + MLP (improved)"}
BOOT_SEED, N_BOOT = 20260826, 10_000
NORM = [t for t in EVAL_TF.transforms if isinstance(t, T.Normalize)][0]       # same normalisation as EVAL_TF
TEN = T.Compose([T.Resize(256), T.TenCrop(224)])
TO = T.Compose([T.ToTensor(), NORM])
CENTRE = 4                                                                    # TenCrop order: tl, tr, bl, br, centre, flips


def safe(p):
    return rav._safe_path(p)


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
    res = {key: {"centre": [], "ten": []} for key in M}
    t0, bs = time.time(), 16
    for s in range(0, len(idx), bs):
        b = idx[s:s + bs]
        crops = [TEN(Image.open(os.path.join(IMAGES_DIR, paths[i])).convert("RGB")) for i in b]
        acc = {key: 0.0 for key in M}
        for c in range(10):
            x = torch.stack([TO(cr[c]) for cr in crops]).to(dev)
            F = sb.backbone_feats(snn, r34, grab, x)
            for key, m in M.items():
                _, lg = m(F[key[1]][key[0]])
                p = torch.softmax(lg.float(), 1)
                acc[key] = acc[key] + p
                if c == CENTRE:
                    res[key]["centre"].append(p.argmax(1).cpu().numpy())
        for key in M:
            res[key]["ten"].append((acc[key] / 10).argmax(1).cpu().numpy())
        if (s // bs) % 10 == 0:
            el = (time.time() - t0) / 60; done = min(s + bs, len(idx))
            print(f"  {done}/{len(idx)} images, {el:.1f} min (est. total {el * len(idx) / done:.0f} min)", flush=True)
    arr = {f"{key[1]}_seed{key[2]}_{c}": np.concatenate(v) for key in M for c, v in res[key].items()}
    np.savez_compressed(safe(os.path.join(OUT, "outputs", "preds.npz")), idx=idx, **arr)
    json.dump({"n": int(len(idx)), "minutes": (time.time() - t0) / 60, "torch": torch.__version__,
               "gpu": torch.cuda.get_device_name(0) if dev != "cpu" else None},
              open(safe(os.path.join(OUT, "outputs", "meta.json")), "w"), indent=1)


def boot(d):
    rng = np.random.default_rng(BOOT_SEED); n = len(d)
    m = np.concatenate([d[rng.integers(0, n, (1000, n))].mean(1) for _ in range(N_BOOT // 1000)])
    return float(d.mean() * 100), float(np.percentile(m, 2.5) * 100), float(np.percentile(m, 97.5) * 100)


def ms(v):
    return f"{np.mean(v):.2f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.2f}"


def report():
    z = np.load(os.path.join(OUT, "outputs", "preds.npz")); meta = json.load(open(os.path.join(OUT, "outputs", "meta.json")))
    y = np.load(os.path.join(rs.CACHE_DIR, "test.npz"))["cids"][z["idx"]]
    cor = lambda k, s, c: (z[f"{k}_seed{s}_{c}"] == y).astype(float)
    md = [f"# T5.11: standard 10-crop TTA, improved models, 5 seeds ({meta['n']} test images, {meta.get('gpu')}, "
          f"{meta['minutes']:.0f} min)", "",
          "Resize(256) + TenCrop(224), probabilities averaged over 10 crops; baseline Resize(256) + CenterCrop(224). "
          "Accuracy %, mean ± std over seeds.", "", "| Model | centre crop | 10 crops |", "|---|---|---|"]
    J = {"acc": {}}
    for k in KINDS:
        J["acc"][k] = {c: [cor(k, s, c).mean() * 100 for s in SEEDS] for c in ("centre", "ten")}
        md.append(f"| {LABEL[k]} | {ms(J['acc'][k]['centre'])} | {ms(J['acc'][k]['ten'])} |")
    pooled = boot(np.mean([cor("learned_decoder", s, "ten") - cor("ann34_mlp", s, "ten") for s in SEEDS], 0))
    per = [boot(cor("learned_decoder", s, "ten") - cor("ann34_mlp", s, "ten")) for s in SEEDS]
    ok = pooled[1] > 0 and all(p[1] > 0 for p in per)
    J.update({"pooled": pooled, "per_seed": per, "pass": ok})
    md += ["", "## Rule (pre-registered): SNN minus ResNet-34 at 10 crops", "",
           f"Pooled: {pooled[0]:+.2f} [{pooled[1]:+.2f}, {pooled[2]:+.2f}]; per seed (diff [lower bound]): " +
           ", ".join(f"{p[0]:+.2f} [{p[1]:+.2f}]" for p in per), "",
           f"**T5.11: {'PASS -> claim only: also under standard 10-crop TTA' if ok else 'FAIL -> no claim'}**", "",
           "## Descriptive", ""]
    for k in KINDS:
        g = boot(np.mean([cor(k, s, "ten") - cor(k, s, "centre") for s in SEEDS], 0))
        J[f"gain_{k}"] = g
        md.append(f"- {LABEL[k]}: 10 crops minus centre crop {g[0]:+.2f} pt [{g[1]:+.2f}, {g[2]:+.2f}]")
    c0 = boot(np.mean([cor("learned_decoder", s, "centre") - cor("ann34_mlp", s, "centre") for s in SEEDS], 0))
    J["centre_diff"] = c0
    md.append(f"- SNN minus ResNet-34 at the centre crop: {c0[0]:+.2f} pt [{c0[1]:+.2f}, {c0[2]:+.2f}]")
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
