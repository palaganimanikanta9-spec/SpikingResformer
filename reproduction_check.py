"""reproduction_check.py -- does THIS machine reproduce the stored CUB SNN features? (queue item 1, ~10 min)

WHY
  On a Kaggle Tesla T4 and on a CPU, the SNN features of 16 CUB held-out images correlate only 0.84-0.88 with the stored
  cache (seeds/cache/held_out.npz, key 'snn'), and 'run_aug_views.py --dry-run' fails its SNN wiring check (rel L2 0.449),
  while ResNet-18/34/50 pass (~5e-4). The cache was very likely built on YOUR laptop. If your machine reproduces it
  (corr ~1.0), the difference is hardware/library numerics. Toggling TF32 tells us whether TF32 convolutions explain it.

WHAT IT DOES
  Re-extracts the first N held-out images (EVAL_TF) with the same code path as the cache builder, under 4 settings, and
  prints per-image correlation with the stored features:
    A  default settings (what you normally run)
    B  A again (must be identical to A: checks determinism on your machine)
    C  TF32 OFF (cudnn.allow_tf32 = matmul.allow_tf32 = False)
    D  TF32 ON  (both True)
  and writes reproduction_check.json. No file in the repo is modified.

HOW TO RUN (repo root = the folder with train_cbm.py and seeds/cache/, project venv python, GPU machine)
  1. copy this file AND extract_features_awa2.py into the repo root
  2. python reproduction_check.py
  3. send back reproduction_check.json (or paste the printed table) + the printed environment lines
"""
import json, os, sys, warnings

warnings.filterwarnings("ignore")
import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import paths                                  # noqa: E402  (your machine's checkpoint / CUB locations)
import extract_features_awa2 as E             # noqa: E402  (build_snn, run_batch, EVAL_TF: same code as the AwA2 pipeline)

N = 16


def set_tf32(on):
    torch.backends.cudnn.allow_tf32 = on
    torch.backends.cuda.matmul.allow_tf32 = on


def features(net, x):
    return E.run_batch({"snn": net}, x, {})["snn"]


def corr_stats(f, ref):
    c = [float(np.corrcoef(f[i].ravel(), ref[i].ravel())[0, 1]) for i in range(len(f))]
    rel = float(np.linalg.norm(f - ref) / np.linalg.norm(ref))
    return {"corr_min": min(c), "corr_mean": float(np.mean(c)), "rel_L2": rel}


def main():
    z = np.load(os.path.join(ROOT, "seeds", "cache", "held_out.npz"))
    names = [str(p) for p in z["image_path"][:N]]
    ref = z["snn"][:N]
    env = {"torch": torch.__version__, "cuda_build": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
           "device": str(E.DEVICE), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
           "capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
           "default_cudnn_tf32": torch.backends.cudnn.allow_tf32, "default_matmul_tf32": torch.backends.cuda.matmul.allow_tf32}
    print("[Env]", json.dumps(env))
    x = torch.stack([E.EVAL_TF(Image.open(os.path.join(paths.CUB_DIR, "images", p)).convert("RGB")) for p in names]).to(E.DEVICE)
    net = E.build_snn(112)
    res = {}
    default = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    runs = [("A default", None), ("B default again", None), ("C TF32 off", False), ("D TF32 on", True)]
    feats = {}
    for label, tf32 in runs:
        if tf32 is None:
            torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = default
        else:
            set_tf32(tf32)
        feats[label] = features(net, x)
        res[label] = corr_stats(feats[label], ref)
    res["A vs B identical"] = bool((feats["A default"] == feats["B default again"]).all())
    print(f"\n{'setting':<18} {'corr min':>9} {'corr mean':>10} {'rel L2':>9}   (vs stored cache, {N} images)")
    for label, _ in runs:
        r = res[label]
        print(f"{label:<18} {r['corr_min']:>9.4f} {r['corr_mean']:>10.4f} {r['rel_L2']:>9.4f}")
    print("A and B bit-identical:", res["A vs B identical"])
    print("\nReading: corr ~1.0 for the setting you normally use = this machine reproduces the cache. "
          "If C (TF32 off) is clearly lower than A/D, TF32 convolutions explain the Kaggle/CPU mismatch. "
          "If all four are ~0.85, this machine does not reproduce it either (library/version difference).")
    json.dump({"env": env, "results": res}, open(os.path.join(ROOT, "reproduction_check.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
