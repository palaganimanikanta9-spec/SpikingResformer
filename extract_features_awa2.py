"""extract_features_awa2.py -- Track 2: frozen-backbone feature cache for AwA2, in the SAME format as the CUB caches.

WHAT IT PRODUCES  (all under --out, default awa2_data/cache/)
  eval_held_out.npz, eval_test.npz   image_path, attrs [N,85] float32, cids [N], snn [N,4,1536] float32 (EVAL_TF),
                                     r34 [N,512] float32 (EVAL_TF)
  train_fit_labels.npz               image_path, attrs, cids   (row order = awa2_split.json 'train_fit')
  view{k}_snn.npy  [N,4,1536] float16,  view{k}_r34.npy [N,512] float16,  for k in 0..K-1 (augmented views of the
                                     train_fit images, identical augmented image fed to both backbones)
  view{k}.done                       marker: view k finished (resumable per view and per split)
  cache_meta.json                    config, versions, timing (images/s per backbone)

  SNN feature = spatial mean over the 14x14 grid of the hooked last LIF layer 'layers.2.6.down.0', per time step
  -> [T=4, 1536] (exactly run_aug_views.extract). ResNet-34 = torchvision IMAGENET1K_V1, fc=Identity -> [512].
  Augmentation = train_mlp_notime.TRAIN_TF (same recipe as CUB); view k of image i is generated under
  torch.manual_seed(VIEW_SEED + k*1_000_003 + i), so it is reproducible for any number of workers.

STANDALONE: writes only into --out; reads the frozen checkpoint via paths.SRF_CKPT_PATH (SRF_CKPT_PATH env var).

USAGE
  python prepare_awa2.py --awa2-dir <AwA2 root> --out awa2_data
  python extract_features_awa2.py --out awa2_data --views 4 --batch-size 64
  python extract_features_awa2.py --out awa2_data --limit 16 --views 1 --backbones snn   # quick test
  python extract_features_awa2.py --wiring-check     # compare with the existing CUB cache (needs seeds/cache + CUB)
  --backbones snn,r34 (default). --r34-random is for CPU wiring tests only (random weights, loudly marked).
Timing is printed per backbone: copy images/s into docs/EXPERIMENTS.md (Compute log).
"""
import argparse, json, os, sys, time, warnings

import numpy as np
import torch
import torchvision
import torch.nn as nn
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import paths                                                    # noqa: E402  (env-overridable checkpoint path)
import models.spikingresformer                                  # noqa: E402,F401  (registers timm models)
from timm.models import create_model                            # noqa: E402
from spikingjelly.activation_based import functional            # noqa: E402
from models.cbm import SpikingResformerCBM                      # noqa: E402
from train_mlp_notime import TRAIN_TF, EVAL_TF                  # noqa: E402  (same recipe as CUB)

MODEL_NAME, T_STEPS, SNN_DIM = "spikingresformer_ti", 4, 1536
VIEW_SEED = 20261102
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_snn(n_concepts):
    m = create_model(MODEL_NAME, T=T_STEPS, num_classes=1000, img_size=224).to(DEVICE)
    ck = torch.load(paths.SRF_CKPT_PATH, map_location="cpu")
    m.load_state_dict(ck["model"] if "model" in ck else ck)
    m.eval()
    for mod in m.modules():
        if hasattr(mod, "backend"):
            mod.backend = "torch"
    return SpikingResformerCBM(backbone=m, n_concepts=n_concepts, n_classes=2, readout_type="spike_rate",
                               backbone_dim=SNN_DIM).to(DEVICE).eval()


def build_r34(random_init=False):
    if random_init:
        print("!!! --r34-random: ResNet-34 has RANDOM weights. Wiring test only; never use these features.")
        m = torchvision.models.resnet34(weights=None)
    else:
        m = torchvision.models.resnet34(weights=torchvision.models.ResNet34_Weights.IMAGENET1K_V1)
    m.fc = nn.Identity()
    for p in m.parameters():
        p.requires_grad_(False)
    return m.to(DEVICE).eval()


class AwA2Images(torch.utils.data.Dataset):
    """mode 'eval' -> EVAL_TF; mode 'view' -> TRAIN_TF seeded per (view, image index)."""

    def __init__(self, images_dir, rows, view=None):
        self.dir, self.rows, self.view = images_dir, rows, view

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        with Image.open(os.path.join(self.dir, self.rows[i]["image_path"])) as im:
            img = im.convert("RGB")
        if self.view is None:
            return EVAL_TF(img), i
        torch.manual_seed(VIEW_SEED + self.view * 1_000_003 + i)
        return TRAIN_TF(img), i


@torch.no_grad()
def run_batch(nets, imgs, timing):
    out = {}
    for bk, net in nets.items():
        t = time.time()
        if bk == "snn":
            functional.reset_net(net.backbone)
            net.backbone(imgs)
            f = net._hooked_lif._spike_seq.mean(dim=(-2, -1)).permute(1, 0, 2)      # [B, T, C]
        else:
            f = net(imgs)
        out[bk] = f.float().cpu().numpy()
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        timing[bk] = timing.get(bk, 0.0) + time.time() - t
    return out


def extract_split(nets, images_dir, rows, view, bs, workers, shapes, dtype, paths_out):
    """Fill one memmap per backbone (resumable at the file level by the caller)."""
    dl = torch.utils.data.DataLoader(AwA2Images(images_dir, rows, view), batch_size=bs, shuffle=False,
                                     num_workers=workers, pin_memory=DEVICE.type == "cuda")
    mm = {bk: np.lib.format.open_memmap(paths_out[bk], mode="w+", dtype=dtype, shape=(len(rows),) + shapes[bk])
          for bk in nets}
    timing, n_done, t0 = {}, 0, time.time()
    for imgs, idx in dl:
        f = run_batch(nets, imgs.to(DEVICE, non_blocking=True), timing)
        idx = idx.numpy()
        for bk in nets:
            mm[bk][idx] = f[bk].astype(dtype)
        n_done += len(idx)
        if (n_done // bs) % 10 == 0:
            print(f"    {n_done}/{len(rows)}  {n_done/(time.time()-t0):.1f} img/s", flush=True)
    for bk in nets:
        mm[bk].flush()
    return timing, n_done


def wiring_check(n=16):
    """Re-extract the first n CUB held-out images with THIS script's code and compare with the existing CUB cache
    (seeds/cache/held_out.npz, produced by the original pipeline). Prints correlation per image.
    Expectation: ~1.0 on the same kind of device that built the cache (GPU). On CPU it is lower (about 0.84-0.88
    seen on 2026-11-01) because SNN spikes are threshold-sensitive: a 1e-6 input perturbation alone gives ~0.91."""
    z = np.load(os.path.join(ROOT, "seeds", "cache", "held_out.npz"))
    net = build_snn(112)
    cors = []
    for i in range(0, n, 8):
        names = [str(p) for p in z["image_path"][i:i + 8]]
        x = torch.stack([EVAL_TF(Image.open(os.path.join(paths.CUB_DIR, "images", p)).convert("RGB"))
                         for p in names]).to(DEVICE)
        f = run_batch({"snn": net}, x, {})["snn"]
        for j in range(len(names)):
            cors.append(float(np.corrcoef(f[j].ravel(), z["snn"][i + j].ravel())[0, 1]))
    print(f"[WiringCheck] device={DEVICE} images={len(cors)} corr min {min(cors):.4f} mean {np.mean(cors):.4f}")
    print("  ~1.0 = same as the CUB pipeline. CPU gives ~0.85-0.9 (threshold sensitivity); on GPU expect >0.99. "
          "If a GPU run is far below that, stop and investigate before extracting AwA2.")


def main():
    if "--wiring-check" in sys.argv:
        wiring_check(); return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="awa2_data")
    ap.add_argument("--images-dir", default=None, help="override images dir stored in awa2_split.json")
    ap.add_argument("--views", type=int, default=4, help="augmented views of the train_fit images")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--backbones", default="snn,r34")
    ap.add_argument("--limit", type=int, default=0, help="use only the first N rows of each split (test run)")
    ap.add_argument("--r34-random", action="store_true", help="WIRING TEST ONLY: random ResNet-34 weights")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    sp = json.load(open(os.path.join(args.out, "awa2_split.json"), encoding="utf-8"))
    images_dir = args.images_dir or sp["images_dir"]
    mat = np.array(sp["class_attribute_matrix"], dtype=np.float32)
    n_attr = mat.shape[1]
    want = [b for b in args.backbones.split(",") if b]
    cache = os.path.join(args.out, "cache" + ("_test" if args.limit else ""))
    os.makedirs(cache, exist_ok=True)
    print(f"[Extract] device={DEVICE}  backbones={want}  views={args.views}  limit={args.limit or 'all'}  cache={cache}")

    nets = {}
    if "snn" in want:
        nets["snn"] = build_snn(n_attr)
    if "r34" in want:
        nets["r34"] = build_r34(args.r34_random)
    shapes = {"snn": (T_STEPS, SNN_DIM), "r34": (512,)}
    rows_by = {s: (sp["splits"][s][:args.limit] if args.limit else sp["splits"][s]) for s in sp["splits"]}

    def labels(rows):
        cids = np.array([r["class_id"] for r in rows], dtype=np.int64)
        return mat[cids], cids

    meta = {"config": vars(args), "device": str(DEVICE), "torch": torch.__version__,
            "torchvision": torchvision.__version__, "n_attributes": n_attr, "splits": {k: len(v) for k, v in rows_by.items()},
            "timing_img_per_s": {}}
    # ---- eval splits (EVAL_TF, float32)
    for s in ("held_out", "test"):
        f = os.path.join(cache, f"eval_{s}.npz")
        if os.path.isfile(f):
            print(f"[skip] {f} exists"); continue
        rows = rows_by[s]
        print(f"[Eval] {s}: {len(rows)} images")
        tmp = {bk: os.path.join(cache, f"_tmp_{s}_{bk}.npy") for bk in nets}
        timing, n = extract_split(nets, images_dir, rows, None, args.batch_size, args.workers, shapes, np.float32, tmp)
        a, c = labels(rows)
        np.savez_compressed(f, image_path=np.array([r["image_path"] for r in rows]), attrs=a, cids=c,
                            **{bk: np.load(tmp[bk]) for bk in nets})
        for p in tmp.values():
            os.remove(p)
        for bk, t in timing.items():
            meta["timing_img_per_s"][f"eval_{s}_{bk}"] = n / t
            print(f"  {s} {bk}: {n/t:.1f} img/s (backbone forward only)")
    a, c = labels(rows_by["train_fit"])
    np.savez_compressed(os.path.join(cache, "train_fit_labels.npz"),
                        image_path=np.array([r["image_path"] for r in rows_by["train_fit"]]), attrs=a, cids=c)
    # ---- augmented views of train_fit (float16)
    for k in range(args.views):
        done = os.path.join(cache, f"view{k}.done")
        if os.path.isfile(done):
            print(f"[skip] view {k} done"); continue
        print(f"[View {k}] {len(rows_by['train_fit'])} train_fit images")
        out_p = {bk: os.path.join(cache, f"view{k}_{bk}.npy") for bk in nets}
        timing, n = extract_split(nets, images_dir, rows_by["train_fit"], k, args.batch_size, args.workers,
                                  shapes, np.float16, out_p)
        for bk, t in timing.items():
            meta["timing_img_per_s"][f"view{k}_{bk}"] = n / t
            print(f"  view {k} {bk}: {n/t:.1f} img/s")
        open(done, "w").write(json.dumps({"view": k, "n": n}))
        json.dump(meta, open(os.path.join(cache, "cache_meta.json"), "w"), indent=1)
    json.dump(meta, open(os.path.join(cache, "cache_meta.json"), "w"), indent=1)
    print(f"[Done] features in {cache}")


if __name__ == "__main__":
    main()
