"""noise_dose.py -- T5.7 (queue item 5): flip rate as a function of input-noise size, spiking vs ResNet-34.

WHY: stability_broad / stability_avg measured flips at only two noise sizes (1e-6, 1e-4). This shows the whole
dose-response curve: at what relative noise does each model start to change its predicted class?

PROCEDURE
  1,000 test images (fixed random subset, seed 2026), EVAL_TF. Relative noise x * (1 + eps * N(0, 1)) with
  eps in {1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3}; 2 draws per eps; the SAME noise tensors for every model.
  Models (heads read the same backbone outputs): main CBMs seeds 0-2 and improved CBMs seeds 0-4, SNN + GRU and
  ResNet-34 + MLP (the 16 heads of stability_broad.py).
  Reported per model and eps: % of images whose class changes vs clean in >= 1 of 2 draws (Wilson 95% CI on pooled
  images x seeds), per-draw %, and the share of input values that the noise actually changed in float32
  (sanity check: 1e-9 is below float32 resolution, so most inputs are unchanged there).

READING (fixed before running, EXPERIMENTS.md T5.7)
  Descriptive item, no claim attached except this one: "the spiking CBM flips at noise levels where ResNet-34 does
  not" is stated for an eps only if the SNN Wilson CI lower bound is above the ResNet-34 CI upper bound at that eps
  (same set: main or improved). The figure is accepted for the paper only if the curves are monotone within noise
  (a non-monotone curve goes to the supplement with a note).

STANDALONE: imports stability_broad read-only; writes only noise_dose/ (fingerprint check at the end).

USAGE (inside New folder\\SpikingResformer-cbm; GPU):
  python noise_dose.py --n 64      # quick check (writes noise_dose_dry/)
  python noise_dose.py             # 1,000 images x (1 + 7 x 2) passes, est. 10-20 min
  python noise_dose.py --report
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
from train_mlp_notime import EVAL_TF
from anec5_gap_test import build_spiking_backbone
from models.cbm import SpikingResformerCBM

QUICK = "--n" in sys.argv
OUT = os.path.join(ROOT, "noise_dose_dry" if QUICK else "noise_dose")
rav.OUT_ROOT = OUT
EPSS = (1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3)
DRAWS, NOISE_SEED, N_DEFAULT = 2, 24680, 1000
KINDS = ("learned_decoder", "ann34_mlp")
LABEL = {"learned_decoder": "SNN + GRU", "ann34_mlp": "ResNet-34 + MLP"}
SETS = {"main": (0, 1, 2), "improved": (0, 1, 2, 3, 4)}


def safe(p):
    return rav._safe_path(p)


def run(dev, n):
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    z = np.load(os.path.join(rs.CACHE_DIR, "test.npz"))
    paths, cids = [str(p) for p in z["image_path"]], z["cids"]
    idx = np.sort(np.random.default_rng(2026).choice(len(cids), n, replace=False))
    n_c = z["attrs"].shape[1]
    M = sb.load_models(n_c, dev, ("main", "improved"))
    snn = SpikingResformerCBM(backbone=build_spiking_backbone(), n_concepts=n_c, n_classes=200,
                              readout_type="spike_rate", backbone_dim=1536).to(dev).eval()
    r34 = rse._resnet(34)[0].to(dev).eval()
    grab = {}
    r34.layer4.register_forward_hook(lambda m, i, o: grab.__setitem__("l4", o))
    gen = torch.Generator().manual_seed(NOISE_SEED)
    conds = ["clean"] + [f"{e:.0e}_d{d}" for e in EPSS for d in range(DRAWS)]
    res = {key: {c: [] for c in conds} for key in M}
    changed = {e: [] for e in EPSS}
    t0, bs = time.time(), 16
    for s in range(0, len(idx), bs):
        b = idx[s:s + bs]
        x = torch.stack([EVAL_TF(Image.open(os.path.join(IMAGES_DIR, paths[i])).convert("RGB")) for i in b])
        base = [torch.randn(x.shape, generator=gen) for _ in range(DRAWS)]      # same draws scaled for every eps
        inputs = {"clean": x}
        for e in EPSS:
            for d in range(DRAWS):
                xn = x * (1 + e * base[d])
                inputs[f"{e:.0e}_d{d}"] = xn
                if d == 0:
                    changed[e].append(float((xn != x).float().mean()))
        with torch.no_grad():
            for c in conds:
                F = sb.backbone_feats(snn, r34, grab, inputs[c].to(dev))
                for key, m in M.items():
                    _, lg = m(F[key[1]][key[0]])
                    res[key][c].append(lg.argmax(1).cpu().numpy())
        if (s // bs) % 10 == 0:
            el = (time.time() - t0) / 60; done = min(s + bs, len(idx))
            print(f"  {done}/{len(idx)} images, {el:.1f} min (est. total {el * len(idx) / done:.0f} min)", flush=True)
    for key in M:
        np.savez_compressed(safe(os.path.join(OUT, "outputs", f"{key[0]}_{key[1]}_seed{key[2]}.npz")), idx=idx,
                            **{c: np.concatenate(v) for c, v in res[key].items()})
    json.dump({"n": int(len(idx)), "epss": list(EPSS), "draws": DRAWS, "minutes": (time.time() - t0) / 60,
               "input_changed_share": {f"{e:.0e}": float(np.mean(v)) for e, v in changed.items()},
               "gpu": torch.cuda.get_device_name(0) if dev != "cpu" else None},
              open(safe(os.path.join(OUT, "outputs", "meta.json")), "w"), indent=1)


def report():
    meta = json.load(open(os.path.join(OUT, "outputs", "meta.json")))
    cids = np.load(os.path.join(rs.CACHE_DIR, "test.npz"))["cids"]
    md = [f"# T5.7: flip rate vs input noise ({meta['n']} test images, {DRAWS} draws per level, {meta.get('gpu')}, "
          f"{meta['minutes']:.0f} min)", "",
          "Cell = % of images whose predicted class changes vs clean in >= 1 of 2 draws, pooled over seeds, "
          "[Wilson 95% CI]. Noise: x * (1 + eps * N(0, 1)).", "",
          "| Model | " + " | ".join(f"{e:.0e}" for e in EPSS) + " |", "|---|" + "---|" * len(EPSS)]
    J, W = {"input_changed_share": meta["input_changed_share"]}, {}
    for st in ("main", "improved"):
        for k in KINDS:
            cells = []
            for e in EPSS:
                anyc = []
                for s in SETS[st]:
                    z = np.load(os.path.join(OUT, "outputs", f"{st}_{k}_seed{s}.npz"))
                    a = np.zeros(len(z["clean"]), bool)
                    for d in range(DRAWS):
                        a |= z[f"{e:.0e}_d{d}"] != z["clean"]
                    anyc.append(a)
                allc = np.concatenate(anyc)
                w = sb.wilson(int(allc.sum()), len(allc))
                W[(st, k, e)] = (allc.mean() * 100, w)
                cells.append(f"{allc.mean() * 100:.1f} [{w[0]:.1f}, {w[1]:.1f}]")
            J[f"{st}/{k}"] = {f"{e:.0e}": W[(st, k, e)][0] for e in EPSS}
            md.append(f"| {LABEL[k]}, {st} | " + " | ".join(cells) + " |")
    md += ["", "Share of input values actually changed by the noise (float32): " +
           ", ".join(f"{e}: {100 * v:.1f}%" for e, v in meta["input_changed_share"].items()), "",
           "## Reading (pre-registered)", ""]
    for st in ("main", "improved"):
        sep = [f"{e:.0e}" for e in EPSS if W[(st, "learned_decoder", e)][1][0] > W[(st, "ann34_mlp", e)][1][1]]
        mono = all(W[(st, k, EPSS[i + 1])][0] >= W[(st, k, EPSS[i])][0] - 1.0 for k in KINDS for i in range(len(EPSS) - 1))
        J[f"{st}/snn_above_ann_at"] = sep; J[f"{st}/monotone"] = mono
        md.append(f"- {st}: SNN flips more than ResNet-34 (CIs separated) at eps = {', '.join(sep) if sep else 'none'}; "
                  f"curves monotone (within 1 pt): {'yes -> figure OK' if mono else 'NO -> supplement with a note'}")
    open(safe(os.path.join(OUT, "report.md")), "w", encoding="utf-8").write("\n".join(md) + "\n")
    json.dump(J, open(safe(os.path.join(OUT, "report.json")), "w"), indent=1)
    print("\n".join(md))


def main(a):
    os.makedirs(OUT, exist_ok=True)
    before = rav.fingerprint_protected()
    print(f"[Guard] fingerprinted {len(before)} existing files; writes confined to {OUT}")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if not a.report:
        run(dev, a.n or N_DEFAULT)
    report()
    rav._guard_report(before)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--report", action="store_true")
    main(ap.parse_args())
