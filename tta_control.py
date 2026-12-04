"""tta_control.py -- Track 5 follow-up (T5.5): is the accuracy gain from noise averaging SPIKE-SPECIFIC?

WHY (stability_avg/report.md, Nov 1): averaging the class probabilities of k = 4 noisy passes (x * (1 + 1e-4 * N(0,1)))
raised SNN accuracy (main 58.60 -> 62.70, improved 61.68 -> 65.96). That was NOT a pre-registered test. A reviewer will
ask: does a ResNet-34 CBM gain as much from 4 test-time passes of its own? ANNs are (almost) insensitive to 1e-4 noise,
so the fair ANN control is standard test-time augmentation (TTA) with the SAME number of passes.

CONDITIONS (every model, every test image; all k-pass conditions average softmax probabilities over 4 passes)
  clean      1 pass, the test image (EVAL_TF)
  noise4     4 passes, x * (1 + 1e-4 * N(0, 1)), 4 independent draws (same draws for every model)
  tta4       4 passes: original, horizontal flip, centre zoom (87.5% crop, resized to 224), zoom + flip
  tta_noise4 4 passes: the 4 TTA views, each with its own 1e-4 noise draw
Models: improved CBMs (lambda_c 3 + attention, gonogo_step2), SNN + GRU and ResNet-34 + MLP, seeds 0-4 (headline);
main CBMs (aug_views), seeds 0-2 (secondary). All heads of one backbone read the same backbone outputs.

PRE-REGISTERED RULE (written 2026-11-01, before running; also in EXPERIMENTS.md, T5.5)
  Primary comparison, improved models, 5 seeds, paired bootstrap over test images (10,000 resamples, correctness
  averaged over seeds inside each resample):  SNN noise4  minus  ResNet-34 tta4.
  CLAIM "spike-specific test-time gain" only if the 95% CI is entirely above 0 AND SNN noise4 > ResNet-34 tta4 on
  every seed (paired by seed index). Otherwise: report the numbers, no spike-specific claim.
  Secondary (reported, no claim attached): each model's best 4-pass condition vs its clean accuracy; SNN tta4 and
  tta_noise4 vs ResNet-34 tta4; the same table for the main models.
  Compute note: every 4-pass condition costs 4 backbone passes per image for BOTH model types.

STANDALONE: imports existing modules read-only (stability_broad for the backbones/heads); writes only tta_control/.

USAGE (inside New folder\\SpikingResformer-cbm; GPU):
  python tta_control.py --n 64     # quick check on 64 test images (writes tta_control_dry/)
  python tta_control.py            # full run (est. 40-70 min)
  python tta_control.py --report
"""
import argparse, json, os, sys, time, warnings

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as TF

import stability_broad as sb            # read-only reuse: load_models (main 0-2 + improved 0-4), backbone_feats
import run_aug_views as rav
import run_seeds as rs
import run_seeds_extra as rse
from train_cbm import IMAGES_DIR
from train_mlp_notime import EVAL_TF
from anec5_gap_test import build_spiking_backbone
from models.cbm import SpikingResformerCBM

QUICK = "--n" in sys.argv
OUT = os.path.join(ROOT, "tta_control_dry" if QUICK else "tta_control")
rav.OUT_ROOT = OUT
EPS, K, NOISE_SEED = 1e-4, 4, 97531
CONDS = ("clean", "noise4", "tta4", "tta_noise4")
KINDS = ("learned_decoder", "ann34_mlp")
LABEL = {"learned_decoder": "SNN + GRU", "ann34_mlp": "ResNet-34 + MLP"}
SETS = {"improved": (0, 1, 2, 3, 4), "main": (0, 1, 2)}
BOOT_SEED, N_BOOT = 20260826, 10_000


def safe(p):
    return rav._safe_path(p)


def views(img):
    """The 4 fixed TTA views of a PIL image -> list of EVAL_TF tensors."""
    w, h = img.size
    z = TF.center_crop(img, [int(round(h * 0.875)), int(round(w * 0.875))])
    return [EVAL_TF(img), EVAL_TF(TF.hflip(img)), EVAL_TF(z), EVAL_TF(TF.hflip(z))]


def run(dev, n):
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    z = np.load(os.path.join(rs.CACHE_DIR, "test.npz"))
    paths, cids = [str(p) for p in z["image_path"]], z["cids"]
    idx = np.arange(len(cids)) if n is None else np.sort(np.random.default_rng(2026).choice(len(cids), n, replace=False))
    n_c = z["attrs"].shape[1]
    M = sb.load_models(n_c, dev, ("main", "improved"))
    snn = SpikingResformerCBM(backbone=build_spiking_backbone(), n_concepts=n_c, n_classes=200,
                              readout_type="spike_rate", backbone_dim=1536).to(dev).eval()
    r34 = rse._resnet(34)[0].to(dev).eval()
    grab = {}
    r34.layer4.register_forward_hook(lambda m, i, o: grab.__setitem__("l4", o))
    gen = torch.Generator().manual_seed(NOISE_SEED)
    res = {key: {c: [] for c in CONDS} for key in M}
    t0, bs = time.time(), 16
    for s in range(0, len(idx), bs):
        b = idx[s:s + bs]
        V = [views(Image.open(os.path.join(IMAGES_DIR, paths[i])).convert("RGB")) for i in b]
        X = [torch.stack([v[j] for v in V]) for j in range(4)]                  # 4 x [B, 3, 224, 224]
        x = X[0]
        noise = [torch.randn(x.shape, generator=gen) for _ in range(K)]
        inputs = {"clean": [x], "noise4": [x * (1 + EPS * noise[d]) for d in range(K)], "tta4": X,
                  "tta_noise4": [X[d] * (1 + EPS * noise[d]) for d in range(K)]}
        with torch.no_grad():
            for c in CONDS:
                acc = {key: 0.0 for key in M}
                for xin in inputs[c]:
                    F = sb.backbone_feats(snn, r34, grab, xin.to(dev))
                    for key, m in M.items():
                        _, lg = m(F[key[1]][key[0]])
                        acc[key] = acc[key] + torch.softmax(lg.float(), 1)
                for key in M:
                    res[key][c].append((acc[key] / len(inputs[c])).argmax(1).cpu().numpy())
        if (s // bs) % 10 == 0:
            el = (time.time() - t0) / 60; done = min(s + bs, len(idx))
            print(f"  {done}/{len(idx)} images, {el:.1f} min (est. total {el * len(idx) / done:.0f} min)", flush=True)
    for key in M:
        np.savez_compressed(safe(os.path.join(OUT, "outputs", f"{key[0]}_{key[1]}_seed{key[2]}.npz")), idx=idx,
                            **{c: np.concatenate(v) for c, v in res[key].items()})
    json.dump({"n": int(len(idx)), "eps": EPS, "k": K, "minutes": (time.time() - t0) / 60,
               "gpu": torch.cuda.get_device_name(0) if dev != "cpu" else None},
              open(safe(os.path.join(OUT, "outputs", "meta.json")), "w"), indent=1)


def ms(v):
    return f"{np.mean(v):.2f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.2f}"


def boot(d):
    rng = np.random.default_rng(BOOT_SEED); n = len(d)
    m = np.concatenate([d[rng.integers(0, n, (1000, n))].mean(1) for _ in range(N_BOOT // 1000)])
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def report():
    cids = np.load(os.path.join(rs.CACHE_DIR, "test.npz"))["cids"]
    meta = json.load(open(os.path.join(OUT, "outputs", "meta.json")))
    md = [f"# T5.5: test-time averaging, SNN noise vs ANN test-time augmentation ({meta['n']} test images, "
          f"{meta.get('gpu')}, {meta['minutes']:.0f} min)", "",
          f"Accuracy %, mean ± std over seeds. 4-pass conditions average softmax over 4 passes (noise eps = {EPS:g}). "
          "Every 4-pass condition costs 4 backbone passes per image.", "",
          "| Model | Seeds | clean | noise4 | tta4 | tta_noise4 |", "|---|---|---|---|---|---|"]
    C, J = {}, {"acc": {}}
    for st in ("improved", "main"):
        for k in KINDS:
            per = {c: [] for c in CONDS}
            for s in SETS[st]:
                z = np.load(os.path.join(OUT, "outputs", f"{st}_{k}_seed{s}.npz")); y = cids[z["idx"]]
                for c in CONDS:
                    cor = (z[c] == y)
                    per[c].append(cor.mean() * 100)
                    C.setdefault((st, k, c), []).append(cor.astype(float))
            J["acc"][f"{st}/{k}"] = {c: per[c] for c in CONDS}
            md.append(f"| {LABEL[k]}, {st} | {len(SETS[st])} | " + " | ".join(ms(per[c]) for c in CONDS) + " |")
    md += ["", "## Primary comparison (pre-registered): improved SNN noise4 minus improved ResNet-34 tta4", ""]
    a = np.mean(C[("improved", "learned_decoder", "noise4")], 0); b = np.mean(C[("improved", "ann34_mlp", "tta4")], 0)
    g = boot((a - b) * 100)
    sa = J["acc"]["improved/learned_decoder"]["noise4"]; sbb = J["acc"]["improved/ann34_mlp"]["tta4"]
    every = all(x > y for x, y in zip(sa, sbb))
    claim = g[1] > 0 and every
    J["primary"] = {"diff": g, "every_seed": every, "claim": claim}
    md += [f"Difference: {g[0]:+.2f} pt, 95% CI [{g[1]:+.2f}, {g[2]:+.2f}] (paired bootstrap over images, seeds averaged); "
           f"higher on every seed: {'yes' if every else 'no'}",
           "", f"**{'CLAIM: spike-specific test-time gain' if claim else 'No spike-specific claim (rule not met)'}**", "",
           "## Secondary (no claim attached)", ""]
    for st in ("improved", "main"):
        for (c1, k1, c2, k2) in (("noise4", "learned_decoder", "clean", "learned_decoder"),
                                 ("tta4", "ann34_mlp", "clean", "ann34_mlp"),
                                 ("tta4", "learned_decoder", "tta4", "ann34_mlp"),
                                 ("tta_noise4", "learned_decoder", "tta4", "ann34_mlp"),
                                 ("noise4", "ann34_mlp", "clean", "ann34_mlp")):
            d = boot((np.mean(C[(st, k1, c1)], 0) - np.mean(C[(st, k2, c2)], 0)) * 100)
            J[f"{st}/{k1}:{c1}-{k2}:{c2}"] = d
            md.append(f"- {st}: {LABEL[k1]} {c1} minus {LABEL[k2]} {c2}: {d[0]:+.2f} pt [{d[1]:+.2f}, {d[2]:+.2f}]")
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
