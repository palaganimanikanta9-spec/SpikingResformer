"""layer_chaos.py -- R3-A (round 3): where does the chaos come from? (descriptive, CUB test images)

100 fixed test images (np.random.default_rng(2026).choice(5794, 100), sorted), EVAL_TF. The frozen SpikingResformer-Ti
backbone with a forward hook on EVERY spiking neuron layer (spikingjelly BaseNode: LIF / PLIF); layer index = order of
execution in one forward pass. For each pass we keep the binary spike output of every layer and compare passes:

  noise      clean vs x * (1 + eps * N(0,1)), eps = 1e-7 and 1e-6 (same N(0,1) draw scaled for both eps; one draw per
             image from torch.Generator seed NOISE_SEED, logged). Both at default precision (P0).
  precision  float64 backbone (a double copy of the same weights, same images in float64) as the reference, vs
             (i) fp32 P0 default (as found at start-up), (ii) fp32 P1 TF32 off, (iii) fp32 P2 TF32 on (cuDNN + matmul).
             fp32-vs-fp32 curve = mean of the 3 pairs P0-P1, P0-P2, P1-P2 (note in EXPERIMENTS.md before running).
  Per layer: fraction of spike entries that differ (pooled over images) and share of images with any difference.

ALLOWED SENTENCES (pre-registered, EXPERIMENTS.md "R3-A"):
  "divergence grows with depth"  iff Spearman rho(layer index, flip fraction at eps 1e-7) >= 0.8.
  "every fp32 configuration is about equally far from the fp64 reference as from each other"  iff at the LAST layer
  each of the three fp64-distance values is within a factor of 2 of the fp32-vs-fp32 value. Otherwise curves only.

Outputs (only layer_chaos/): report.md, report.json, layers.csv (one row per layer, for the figure),
per_image.npz (differing entries per image x layer for every comparison).

USAGE (inside New folder\\SpikingResformer-cbm; GPU; run alone):
  python layer_chaos.py --quick   # 8 images (writes layer_chaos_dry/), ~1-2 min
  python layer_chaos.py           # 100 images, est. 10-25 min
  python layer_chaos.py --report  # rebuild report from saved outputs
"""
import argparse, copy, csv, json, os, sys, time, warnings

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")
QUICK = "--quick" in sys.argv

import numpy as np
import torch
from PIL import Image

import run_aug_views as rav
import run_seeds as rs
from spikingjelly.activation_based import functional, neuron
from train_cbm import IMAGES_DIR, DEVICE
from train_mlp_notime import EVAL_TF
from anec5_gap_test import build_spiking_backbone

OUT = os.path.join(ROOT, "layer_chaos_dry" if QUICK else "layer_chaos")
rav.OUT_ROOT = OUT
N_IMG = 8 if QUICK else 100
BS = 2
EPSS = (1e-7, 1e-6)
NOISE_SEED = 20261105
HOOKED = "layers.2.6.down.0"                      # the layer the CBM reads (for reference in the report)
COMPS = ("eps1e-07", "eps1e-06", "fp64_vs_P0", "fp64_vs_P1", "fp64_vs_P2", "P0_vs_P1", "P0_vs_P2", "P1_vs_P2")


def safe(p):
    return rav._safe_path(p)


class Recorder:
    def __init__(self):
        self.out, self.order, self.calls = {}, [], {}

    def hook(self, name):
        def f(mod, inp, out):
            c = self.calls.get(name, 0); self.calls[name] = c + 1
            key = name if c == 0 else f"{name}#{c}"
            if key not in self.order:
                self.order.append(key)
            self.out[key] = out.detach() > 0
        return f

    def start(self):
        self.out, self.calls = {}, {}


@torch.no_grad()
def run_pass(net, rec, x):
    rec.start()
    functional.reset_net(net)
    net(x)
    return rec.out


def set_prec(s, default):
    if s == "P0":
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = default
    else:
        torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = (s == "P2")


def diff_per_image(A, B, b):
    """-> {layer: (diff entries per image [b], entries per image)}"""
    r = {}
    for k in A:
        d = A[k] != B[k]
        assert d.shape[1] == b, (k, d.shape)                    # multi-step: [T, B, ...]
        d = d.transpose(0, 1).reshape(b, -1)
        r[k] = (d.sum(1).cpu().numpy(), d.shape[1])
    return r


def run():
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    default = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    z = np.load(os.path.join(rs.CACHE_DIR, "test.npz"))
    paths = [str(p) for p in z["image_path"]]
    idx = np.sort(np.random.default_rng(2026).choice(len(paths), N_IMG, replace=False))
    net32 = build_spiking_backbone().to(DEVICE).eval()
    dev64 = DEVICE
    net64 = copy.deepcopy(net32).double().to(dev64).eval()
    rec = Recorder()
    for net in (net32, net64):
        for name, m in net.named_modules():
            if isinstance(m, neuron.BaseNode):
                m.register_forward_hook(rec.hook(name))
    gen = torch.Generator().manual_seed(NOISE_SEED)
    acc = {c: {} for c in COMPS}                                 # comp -> layer -> list of per-image diff arrays
    ent = {}
    t0 = time.time()
    for s in range(0, len(idx), BS):
        b = idx[s:s + BS]; nb = len(b)
        x = torch.stack([EVAL_TF(Image.open(os.path.join(IMAGES_DIR, paths[i])).convert("RGB")) for i in b])
        base = torch.randn(x.shape, generator=gen)
        P = {}
        for st in ("P0", "P1", "P2"):
            set_prec(st, default)
            P[st] = run_pass(net32, rec, x.to(DEVICE))
        set_prec("P0", default)
        noisy = {e: run_pass(net32, rec, (x * (1 + e * base)).to(DEVICE)) for e in EPSS}
        R64 = run_pass(net64, rec, x.double().to(dev64))
        pairs = {"eps1e-07": (P["P0"], noisy[1e-7]), "eps1e-06": (P["P0"], noisy[1e-6]),
                 "fp64_vs_P0": (R64, P["P0"]), "fp64_vs_P1": (R64, P["P1"]), "fp64_vs_P2": (R64, P["P2"]),
                 "P0_vs_P1": (P["P0"], P["P1"]), "P0_vs_P2": (P["P0"], P["P2"]), "P1_vs_P2": (P["P1"], P["P2"])}
        for c, (A, B) in pairs.items():
            for k, (d, e) in diff_per_image(A, B, nb).items():
                acc[c].setdefault(k, []).append(d); ent[k] = e
        del P, noisy, R64
        el = (time.time() - t0) / 60; done = min(s + BS, len(idx))
        print(f"  {done}/{len(idx)} images, {el:.1f} min (est. total {el * len(idx) / done:.0f} min)", flush=True)
    order = [k for k in rec.order if k in ent]
    os.makedirs(os.path.join(OUT, "outputs"), exist_ok=True)
    np.savez_compressed(safe(os.path.join(OUT, "outputs", "per_image.npz")), idx=idx, layers=np.array(order),
                        entries=np.array([ent[k] for k in order]),
                        **{c: np.stack([np.concatenate(acc[c][k]) for k in order], 1) for c in COMPS})
    json.dump({"n": int(len(idx)), "minutes": (time.time() - t0) / 60, "noise_seed": NOISE_SEED,
               "default_tf32": {"cudnn": default[0], "matmul": default[1]}, "fp64_device": str(dev64),
               "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
              open(safe(os.path.join(OUT, "outputs", "meta.json")), "w"), indent=1)


def avg_rank(a):
    a = np.asarray(a, float); r = np.empty(len(a)); r[a.argsort(kind="mergesort")] = np.arange(len(a))
    for v in np.unique(a):
        m = a == v; r[m] = r[m].mean()
    return r


def spearman(x, y):
    if np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(avg_rank(x), avg_rank(y))[0, 1])


def report():
    z = np.load(os.path.join(OUT, "outputs", "per_image.npz"))
    meta = json.load(open(os.path.join(OUT, "outputs", "meta.json")))
    layers, entries, n = list(z["layers"]), z["entries"], len(z["idx"])
    frac = {c: z[c].sum(0) / (entries * n) * 100 for c in COMPS}            # % of spike entries differing
    anyi = {c: (z[c] > 0).mean(0) * 100 for c in COMPS}                     # % of images with any difference
    frac["fp32_pairs_mean"] = np.mean([frac[c] for c in ("P0_vs_P1", "P0_vs_P2", "P1_vs_P2")], 0)
    anyi["fp32_pairs_mean"] = np.mean([anyi[c] for c in ("P0_vs_P1", "P0_vs_P2", "P1_vs_P2")], 0)
    L = np.arange(1, len(layers) + 1)
    rho = spearman(L, frac["eps1e-07"])
    rho6 = spearman(L, frac["eps1e-06"])
    depth_ok = bool(rho >= 0.8)
    c_last = frac["fp32_pairs_mean"][-1]
    ratios = {c: (max(frac[c][-1], c_last) / min(frac[c][-1], c_last)) if min(frac[c][-1], c_last) > 0 else float("inf")
              for c in ("fp64_vs_P0", "fp64_vs_P1", "fp64_vs_P2")}
    equal_ok = bool(all(r <= 2 for r in ratios.values()))
    first = {c: next((int(i + 1) for i, v in enumerate(anyi[c]) if v > 0), None) for c in list(COMPS) + ["fp32_pairs_mean"]}
    hk = layers.index(HOOKED) if HOOKED in layers else None
    cols = ["eps1e-07", "eps1e-06", "fp64_vs_P0", "fp64_vs_P1", "fp64_vs_P2", "fp32_pairs_mean"]
    with open(safe(os.path.join(OUT, "layers.csv")), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["layer_index", "layer", "entries_per_image"] + [f"flip_pct_{c}" for c in cols] +
                   [f"any_img_pct_{c}" for c in cols] + [f"flip_pct_{c}" for c in ("P0_vs_P1", "P0_vs_P2", "P1_vs_P2")])
        for i, k in enumerate(layers):
            w.writerow([i + 1, k, int(entries[i])] + [f"{frac[c][i]:.6g}" for c in cols] +
                       [f"{anyi[c][i]:.4g}" for c in cols] + [f"{frac[c][i]:.6g}" for c in ("P0_vs_P1", "P0_vs_P2", "P1_vs_P2")])
    md = [f"# R3-A: where does the chaos come from? ({n} test images, {len(layers)} spiking layers, {meta.get('gpu')}, "
          f"torch {meta['torch']}, {meta['minutes']:.1f} min)", "",
          f"Default precision found at start (P0): cuDNN TF32 = {meta['default_tf32']['cudnn']}, matmul TF32 = "
          f"{meta['default_tf32']['matmul']}; P1 = both off, P2 = both on; fp64 reference on {meta['fp64_device']}. "
          f"Noise seed {meta['noise_seed']}.", "",
          "## Per layer: % of spike entries that differ (and % of images with any difference)", "",
          "| # | layer | eps 1e-7 | eps 1e-6 | fp64 vs P0 | fp64 vs P1 | fp64 vs P2 | fp32 pairs (mean of 3) |",
          "|---|---|---|---|---|---|---|---|"]
    for i, k in enumerate(layers):
        md.append(f"| {i + 1} | {k}{' (CBM hook)' if i == hk else ''} | " +
                  " | ".join(f"{frac[c][i]:.4f} ({anyi[c][i]:.0f})" for c in cols) + " |")
    md += ["", "## Summary", "",
           "First layer with any difference in any image: " + ", ".join(f"{c}: {first[c]}" for c in cols), "",
           f"Last layer ({layers[-1]}): " + ", ".join(f"{c} {frac[c][-1]:.4f}%" for c in cols), ""]
    if hk is not None:
        md.append(f"CBM hook layer ({HOOKED}, #{hk + 1}): " + ", ".join(f"{c} {frac[c][hk]:.4f}%" for c in cols))
        md.append("")
    md += ["## Allowed sentences (pre-registered)", "",
           f"- Spearman rho(layer index, flip % at eps 1e-7) = {rho:.3f} (at 1e-6: {rho6:.3f}; descriptive) -> "
           f"\"divergence grows with depth\": **{'ALLOWED' if depth_ok else 'NOT allowed'}** (needs >= 0.8)",
           f"- Last layer: fp32 pairs {c_last:.4f}%; ratio to it (larger/smaller): " +
           ", ".join(f"{c} {r:.2f}" for c, r in ratios.items()) +
           f" -> \"every fp32 configuration is about equally far from the fp64 reference as from each other\": "
           f"**{'ALLOWED' if equal_ok else 'NOT allowed'}** (needs all <= 2)", ""]
    J = {"n": n, "layers": layers, "frac_pct": {c: v.tolist() for c, v in frac.items()},
         "any_image_pct": {c: v.tolist() for c, v in anyi.items()}, "first_layer_with_difference": first,
         "spearman_eps1e-7": rho, "spearman_eps1e-6": rho6, "depth_sentence": depth_ok,
         "last_layer_ratios": ratios, "equal_distance_sentence": equal_ok, "hook_index": hk, "meta": meta}
    open(safe(os.path.join(OUT, "report.md")), "w", encoding="utf-8").write("\n".join(md) + "\n")
    json.dump(J, open(safe(os.path.join(OUT, "report.json")), "w"), indent=1, default=float)
    print("\n".join(md[:6] + md[-(9 if hk is not None else 7):]))
    print(f"(full per-layer table in {os.path.join(OUT, 'report.md')})")


def main(a):
    os.makedirs(OUT, exist_ok=True)
    before = rav.fingerprint_protected()
    print(f"[Guard] fingerprinted {len(before)} existing files; writes confined to {OUT}")
    if not a.report:
        run()
    report()
    rav._guard_report(before)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--report", action="store_true")
    main(ap.parse_args())
