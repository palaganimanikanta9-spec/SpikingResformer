"""noise_aug.py -- R3-B (round 3): noise-augmented head training ("stability-aware training"), CUB, main recipe.

IDEA (Govardhan, EXPERIMENTS.md "Round 3 pre-registration"): the SNN features of one image behave like random draws
around a mean; a head trained on one draw per image overfits that draw. Train on several draws.

ONE COMMAND RUNS EVERYTHING, resumable at every stage (re-run the same command after any stop):
  1. extract   SNN pooled features [N, 4, 1536] of the 5,095 train_fit images x 8 cached augmented views
               (view parameters of aug_views, replayed exactly) x 3 noisy copies, x * (1 + eps * N(0, 1)),
               eps = 1e-7, 1e-6, 1e-5. Noise per (eps, view, image) from torch.Generator seeded with
               NOISE_SEED + 1_000_003 * eps_index + 10_007 * view + image_index (logged). Default precision, batch 32,
               float16 -> noise_aug/cache/. Check: the clean pass of the first batch of every view must equal the
               stored aug_views cache (corr ~1.0); printed and saved.
  2. train     STANDARD (clean cached views only) and NOISE-AUG (each epoch, per image: view v drawn exactly as
               before, then a source drawn uniformly from {clean, 1e-7, 1e-6, 1e-5} with a SEPARATE generator, so the
               view draws are identical to STANDARD), seeds 0-4, same code. Everything else = run_aug_views.train_one
               (GRU + CBL + head, AdamW 1e-3/1e-4, batch 32, 50 epochs, cosine LR, grad clip 5, concept dropout 0.25,
               same RNG streams); epoch chosen on held-out CLEAN class accuracy. STANDARD therefore reproduces the
               existing aug_views runs (printed as a check). Best checkpoints -> noise_aug/heads/ (10 files).
  3. E1        single-pass test accuracy on the stored clean test features (headline protocol).
  4. E2        flip rate at eps 1e-6: the T5.7 harness (1,000 test images, seed 2026, 2 draws, noise generator
               24680, same draws as noise_dose.py); class changed vs clean in >= 1 draw.
  5. E3        test features re-extracted at P0 default / P1 TF32 off / P2 TF32 on (backbone only, heads at default,
               as T5.8); share of test predictions that change P0 -> P1 and P0 -> P2. Features saved (for R3-C).
  6. E4        k = 8 TTA accuracy, tta_confirm set A copies (seed 20261151, copies 0..7), SNN heads only.
  ResNet-34 + MLP main heads (aug_views, seeds 0-2) are run in E2 and E3 as the reference.

RULE (pre-registered, copied from EXPERIMENTS.md; applied as noted there before running)
  METHOD CLAIM iff (a) E2 flip rate NOISE-AUG at least 30 % lower (relative) than STANDARD and the paired bootstrap
  95 % CI of the difference excludes 0; (b) E3 changed-prediction rate at least 30 % lower (relative) for P1 AND P2,
  CI excluding 0; (c) E1: 95 % CI lower bound of NOISE-AUG minus STANDARD > -0.5 pt. "Also more accurate" iff the
  E1 gain has CI lower bound > 0 and is positive in >= 4 of 5 seeds. Otherwise no method claim.
  Applied as: rates pooled over the 5 seeds (all image x seed pairs); paired bootstrap over test images (10,000
  resamples; all seeds of a drawn image kept); relative reduction = 1 - rate_NA / rate_STD on the pooled rates.
  Limitation (stated in advance): main (pooled) recipe only; attention recipe not covered.

STANDALONE: imports existing modules read-only; writes only noise_aug/ (fingerprint check at the end).

USAGE (inside New folder\\SpikingResformer-cbm; GPU):
  python noise_aug.py --quick     # tiny end-to-end check on few images / 1 epoch (writes noise_aug_dry/), ~3-5 min
  python noise_aug.py             # full run, resumable; est. 2-3 h (prints its own estimates)
  python noise_aug.py --report    # rebuild the report from saved outputs
"""
import argparse, json, os, random, sys, time, warnings

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")
QUICK = "--quick" in sys.argv

import numpy as np
import torch
from PIL import Image

import stability_broad as sb
import run_aug_views as rav
import run_seeds as rs
import run_seeds_extra as rse
import run_seeds_round3 as r3
from spikingjelly.activation_based import functional
from train_cbm import cosine_lr_schedule, evaluate, IMAGES_DIR, DEVICE
from train_mlp_notime import EVAL_TF, TRAIN_TF
from anec5_gap_test import build_spiking_backbone
from models.cbm import SpikingResformerCBM

OUT = os.path.join(ROOT, "noise_aug_dry" if QUICK else "noise_aug")
rav.OUT_ROOT = OUT
CACHE = os.path.join(OUT, "cache")
EPSS = (1e-7, 1e-6, 1e-5)
NOISE_SEED = 20261104
SEEDS = (0,) if QUICK else (0, 1, 2, 3, 4)
KINDS = ("standard", "noiseaug")
N_QUICK = 64
EXISTING_ACC = {0: 58.77, 1: 58.37, 2: 58.65}           # aug_views learned_decoder, ClassAcc-selected (demo --eval)
BOOT_SEED, N_BOOT = 20260826, 10_000


def safe(p):
    return rav._safe_path(p)


def wjson(o, p):
    json.dump(o, open(safe(p), "w", encoding="utf-8"), indent=1, default=float)


def build_snn():
    return SpikingResformerCBM(backbone=build_spiking_backbone(), n_concepts=112, n_classes=200,
                               readout_type="spike_rate", backbone_dim=1536).to(DEVICE).eval()


@torch.no_grad()
def pooled(snn, x):
    functional.reset_net(snn.backbone)
    snn.backbone(x)
    return snn._hooked_lif._spike_seq.mean(dim=(-2, -1)).permute(1, 0, 2)          # [B, T, C]


def noise_for(shape, ei, k, i):
    g = torch.Generator().manual_seed(NOISE_SEED + 1_000_003 * ei + 10_007 * k + int(i))
    return torch.randn(shape, generator=g)


# ============================================================================ 1. extraction
def vpath(k, ei):
    return os.path.join(CACHE, f"view{k}_eps{ei}.npy")


def extract():
    rows = rav.split_rows()["train_fit"]
    if QUICK:
        rows = rows[:N_QUICK]
    p = rav.load_or_draw_params(rav.split_rows()["train_fit"], write=False)
    if QUICK:
        p = {k: v[:, :N_QUICK] if v.ndim > 1 else v for k, v in p.items()}
    snn = build_snn()
    n, t0 = len(rows), time.time()
    views = 2 if QUICK else rav.K_VIEWS
    for k in range(views):
        done = os.path.join(CACHE, f"view{k}.done.json")
        if os.path.isfile(done):
            print(f"[extract] view {k}: done earlier, skipped"); continue
        mm = [np.lib.format.open_memmap(safe(vpath(k, ei)), mode="w+", dtype=np.float16, shape=(n, 4, 1536))
              for ei in range(len(EPSS))]
        loader = torch.utils.data.DataLoader(rav.ViewDataset(rows, p, k), batch_size=rav.BATCH_SIZE, shuffle=False,
                                             num_workers=0)
        check, tv = None, time.time()
        for bi, (imgs, idx) in enumerate(loader):
            idx = idx.numpy()
            if bi == 0:
                clean = pooled(snn, imgs.to(DEVICE)).float().cpu().numpy()
                ref = np.load(rav.view_path(k, "snn"), mmap_mode="r")[idx].astype(np.float32)
                c = [np.corrcoef(a.ravel(), b.ravel())[0, 1] for a, b in zip(clean, ref)]
                check = {"corr_min": float(np.min(c)), "corr_mean": float(np.mean(c))}
            for ei, e in enumerate(EPSS):
                nz = torch.stack([noise_for(imgs.shape[1:], ei, k, i) for i in idx])
                mm[ei][idx[0]:idx[-1] + 1] = pooled(snn, (imgs * (1 + e * nz)).to(DEVICE)).half().cpu().numpy()
            if bi % 20 == 0:
                el = (time.time() - t0) / 60
                frac = (k + (bi + 1) * rav.BATCH_SIZE / n) / views
                print(f"  [extract] view {k}: {min((bi + 1) * rav.BATCH_SIZE, n)}/{n} images | {el:.1f} min "
                      f"(est. total {el / max(frac, 1e-6):.0f} min)", flush=True)
        for m in mm:
            m.flush()
        wjson({"view": k, "n": n, "seconds": time.time() - tv, "clean_check_vs_cache": check,
               "noise_seed": NOISE_SEED, "epss": EPSS}, done)
        print(f"[extract] view {k} done in {(time.time() - tv) / 60:.1f} min; clean check vs cache: {check}"
              + ("" if check["corr_min"] > 0.999 else "  <-- WARNING: clean features differ from the cache"))


class Store:
    """sources: 0 = clean (stored aug_views cache), 1..3 = eps index 0..2 (this script's cache)."""

    def __init__(self, n):
        views = 2 if QUICK else rav.K_VIEWS
        self.k, self.n = views, n
        self.src = [[np.load(rav.view_path(k, "snn"), mmap_mode="r")] +
                    [np.load(vpath(k, ei), mmap_mode="r") for ei in range(len(EPSS))] for k in range(views)]

    def gather(self, v, s):
        out = np.empty((self.n, 4, 1536), np.float16)
        for k in range(self.k):
            for j in range(4):
                ii = np.nonzero((v == k) & (s == j))[0]
                if len(ii):
                    out[ii] = self.src[k][j][ii]
        return out


# ============================================================================ 2. training
def head_path(kind, seed):
    return os.path.join(OUT, "heads", f"{kind}_seed{seed}.pth")


def train(kind, seed, store, lab, held):
    """Mirror of rav.train_one (same RNG streams and order); NOISE-AUG adds a separate source generator."""
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    gen = torch.Generator().manual_seed(seed)
    tgen = torch.Generator().manual_seed(seed + r3.TIME_PERM_OFFSET)        # created as in train_one (unused)
    vgen = torch.Generator().manual_seed(seed + rav.VIEW_DRAW_OFFSET)
    sgen = torch.Generator().manual_seed(seed + 5_000_011)                  # source draw (NOISE-AUG only)
    model = r3.make_model("learned_decoder", 112).to(DEVICE)
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=rav.LR, weight_decay=rav.WD)
    at = torch.from_numpy(lab[0]).float().to(DEVICE); yt = torch.from_numpy(lab[1]).long().to(DEVICE)
    val_batches = rs._batches(*rav._dev(*held))
    best, t0 = {"acc": -1.0}, time.time()
    epochs = 1 if QUICK else rav.EPOCHS
    for epoch in range(1, epochs + 1):
        model.train()
        cosine_lr_schedule(opt, epoch - 1, rav.EPOCHS, lr_max=rav.LR)
        v = torch.randint(store.k, (store.n,), generator=vgen).numpy()
        s = torch.randint(4, (store.n,), generator=sgen).numpy() if kind == "noiseaug" else np.zeros(store.n, int)
        xt = torch.from_numpy(store.gather(v, s)).to(DEVICE).float()
        perm = torch.randperm(store.n, generator=gen).to(DEVICE)
        nb = store.n // rav.BATCH_SIZE
        for bi in range(nb):
            idx = perm[bi * rav.BATCH_SIZE:(bi + 1) * rav.BATCH_SIZE]
            opt.zero_grad()
            cs, cl = model(xt[idx], concept_targets=at[idx], concept_dropout_prob=rav.CONCEPT_DROPOUT)
            loss, _, _ = model.compute_loss(cs, cl, at[idx], yt[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), max_norm=rav.GRAD_CLIP)
            opt.step()
        del xt
        val_auc, val_acc, _ = evaluate(model, val_batches, DEVICE)
        if val_acc > best["acc"]:
            best = {"acc": val_acc, "epoch": epoch, "state": rs._cpu_state(model)}
        if epoch % 10 == 0 or epoch == epochs:
            print(f"  [train] {kind} seed {seed} | ep {epoch}/{epochs} | held-out acc {val_acc:.2f} "
                  f"(best {best['acc']:.2f} @ {best['epoch']}) | {(time.time() - t0) / 60:.1f} min", flush=True)
    torch.save({"kind": kind, "seed": seed, "epoch": best["epoch"], "held_out_acc": best["acc"],
                "model_state": best["state"], "minutes": (time.time() - t0) / 60}, safe(head_path(kind, seed)))


def load_head(kind, seed):
    ck = torch.load(head_path(kind, seed), map_location="cpu", weights_only=False)
    m = r3.make_model("learned_decoder", 112); m.load_state_dict(ck["model_state"])
    return m.to(DEVICE).eval()


def load_r34(seed):
    ck = torch.load(os.path.join(rav.run_dir("ann34_mlp", seed), "best_acc.pth"), map_location="cpu", weights_only=False)
    m = r3.make_model("ann34_mlp", 112); m.load_state_dict(ck["model_state"])
    return m.to(DEVICE).eval()


@torch.no_grad()
def predict(m, x, bs=512):
    out = []
    for i in range(0, len(x), bs):
        xb = torch.from_numpy(np.ascontiguousarray(x[i:i + bs])).float().to(DEVICE)
        out.append(m(xb)[1].float().softmax(1).cpu().numpy())
    return np.concatenate(out)


# ============================================================================ 3-6. evaluations
def heads():
    H = {(k, s): load_head(k, s) for k in KINDS for s in SEEDS}
    R = {("r34", s): load_r34(s) for s in ((0,) if QUICK else (0, 1, 2))}
    return H, R


def e1(H):
    p = os.path.join(OUT, "eval", "e1.npz")
    if os.path.isfile(p):
        return
    z = np.load(os.path.join(rs.CACHE_DIR, "test.npz"))
    x = z["snn"] if not QUICK else z["snn"][:N_QUICK]
    np.savez_compressed(safe(p), **{f"{k}_{s}": predict(m, x).argmax(1) for (k, s), m in H.items()})
    print("[E1] done")


@torch.no_grad()
def e2(H, R):
    p = os.path.join(OUT, "eval", "e2.npz")
    if os.path.isfile(p):
        return
    z = np.load(os.path.join(rs.CACHE_DIR, "test.npz"))
    paths = [str(q) for q in z["image_path"]]
    n = N_QUICK if QUICK else 1000
    idx = np.sort(np.random.default_rng(2026).choice(len(paths), n, replace=False))   # = noise_dose.py subset
    snn = build_snn(); r34 = rse._resnet(34)[0].to(DEVICE).eval()
    gen = torch.Generator().manual_seed(24680)                                         # = noise_dose.py
    res = {key: {c: [] for c in ("clean", "d0", "d1")} for key in list(H) + list(R)}
    t0 = time.time()
    for s in range(0, len(idx), 16):
        b = idx[s:s + 16]
        x = torch.stack([EVAL_TF(Image.open(os.path.join(IMAGES_DIR, paths[i])).convert("RGB")) for i in b])
        base = [torch.randn(x.shape, generator=gen) for _ in range(2)]                # = noise_dose.py (2 per batch)
        for c, xin in (("clean", x), ("d0", x * (1 + 1e-6 * base[0])), ("d1", x * (1 + 1e-6 * base[1]))):
            xs = xin.to(DEVICE)
            fs = pooled(snn, xs)
            fr = r34(xs).float()
            for key, m in H.items():
                res[key][c].append(m(fs)[1].argmax(1).cpu().numpy())
            for key, m in R.items():
                res[key][c].append(m(fr)[1].argmax(1).cpu().numpy())
    np.savez_compressed(safe(p), idx=idx, **{f"{key[0]}_{key[1]}_{c}": np.concatenate(v)
                                             for key, d in res.items() for c, v in d.items()})
    print(f"[E2] done in {(time.time() - t0) / 60:.1f} min")


@torch.no_grad()
def e3(H, R):
    p = os.path.join(OUT, "eval", "e3.npz")
    if os.path.isfile(p):
        return
    default = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    z = np.load(os.path.join(rs.CACHE_DIR, "test.npz"))
    paths = [str(q) for q in z["image_path"]]
    n = N_QUICK if QUICK else len(paths)
    snn = build_snn(); r34 = rse._resnet(34)[0].to(DEVICE).eval()
    feats = {s: np.lib.format.open_memmap(safe(os.path.join(OUT, "eval", f"test_snn_{s}.npy")), mode="w+",
                                          dtype=np.float16, shape=(n, 4, 1536)) for s in ("P0", "P1", "P2")}
    r34f = {s: [] for s in ("P0", "P1", "P2")}
    t0 = time.time()
    for b0 in range(0, n, 16):
        x = torch.stack([EVAL_TF(Image.open(os.path.join(IMAGES_DIR, paths[i])).convert("RGB"))
                         for i in range(b0, min(b0 + 16, n))]).to(DEVICE)
        for s in ("P0", "P1", "P2"):
            if s == "P0":
                torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = default
            else:
                torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = (s == "P2")
            fs = pooled(snn, x); fr = r34(x).float()
            torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = default
            feats[s][b0:b0 + len(x)] = fs.half().cpu().numpy(); r34f[s].append(fr.cpu().numpy())
        if (b0 // 16) % 40 == 0:
            el = (time.time() - t0) / 60
            print(f"  [E3] {min(b0 + 16, n)}/{n} images, {el:.1f} min (est. total {el * n / min(b0 + 16, n):.0f} min)", flush=True)
    out = {}
    ref = z["snn"][:n].astype(np.float32)
    chk = [np.corrcoef(a.ravel(), b.ravel())[0, 1] for a, b in zip(np.asarray(feats["P0"][:64], np.float32), ref[:64])]
    for s in ("P0", "P1", "P2"):
        feats[s].flush()
        F = np.asarray(feats[s]); Fr = np.concatenate(r34f[s])
        for key, m in H.items():
            out[f"{key[0]}_{key[1]}_{s}"] = predict(m, F).argmax(1)
        for key, m in R.items():
            out[f"{key[0]}_{key[1]}_{s}"] = predict(m, Fr).argmax(1)
    np.savez_compressed(safe(p), p0_check_corr_min=float(np.min(chk)), **out)
    print(f"[E3] done in {(time.time() - t0) / 60:.1f} min; P0 vs stored cache corr min {np.min(chk):.4f}")


@torch.no_grad()
def e4(H):
    p = os.path.join(OUT, "eval", "e4.npz")
    if os.path.isfile(p):
        return
    z = np.load(os.path.join(rs.CACHE_DIR, "test.npz"))
    paths = [str(q) for q in z["image_path"]]
    n = N_QUICK if QUICK else len(paths)
    snn = build_snn()
    acc = {key: 0.0 for key in H}
    probs = {key: [] for key in H}
    t0 = time.time()
    for b0 in range(0, n, 16):
        b = list(range(b0, min(b0 + 16, n)))
        imgs = [Image.open(os.path.join(IMAGES_DIR, paths[i])).convert("RGB") for i in b]
        cum = {key: 0.0 for key in H}
        for c in range(8):
            xs = []
            for im, i in zip(imgs, b):
                torch.manual_seed(20261151 + c * 1_000_003 + i)                   # = tta_confirm.py set A
                xs.append(TRAIN_TF(im))
            fs = pooled(snn, torch.stack(xs).to(DEVICE))
            for key, m in H.items():
                cum[key] = cum[key] + m(fs)[1].float().softmax(1)
        for key in H:
            probs[key].append(cum[key].argmax(1).cpu().numpy())
        if (b0 // 16) % 40 == 0:
            el = (time.time() - t0) / 60
            print(f"  [E4] {min(b0 + 16, n)}/{n} images, {el:.1f} min (est. total {el * n / min(b0 + 16, n):.0f} min)", flush=True)
    np.savez_compressed(safe(p), **{f"{k}_{s}": np.concatenate(v) for (k, s), v in probs.items()})
    print(f"[E4] done in {(time.time() - t0) / 60:.1f} min")


# ============================================================================ report
def boot_pairs(a, b, n_img):
    """a, b: [seeds, N] 0/1 arrays (NOISE-AUG, STANDARD). Paired bootstrap over images of mean(a) - mean(b)."""
    rng = np.random.default_rng(BOOT_SEED)
    da = a.mean(0) - b.mean(0)                       # per image, averaged over seeds
    m = np.concatenate([da[rng.integers(0, n_img, (1000, n_img))].mean(1) for _ in range(N_BOOT // 1000)])
    return float(da.mean() * 100), float(np.percentile(m, 2.5) * 100), float(np.percentile(m, 97.5) * 100)


def report():
    z = np.load(os.path.join(rs.CACHE_DIR, "test.npz")); y = z["cids"]
    n_all = N_QUICK if QUICK else len(y)
    J, md = {}, ["# R3-B: noise-augmented head training (CUB, main recipe, 5 seeds)", ""]
    meta = {}
    for k in range(2 if QUICK else rav.K_VIEWS):
        d = os.path.join(CACHE, f"view{k}.done.json")
        if os.path.isfile(d):
            meta[k] = json.load(open(d))
    mins = sum(v["seconds"] for v in meta.values()) / 60
    md += [f"Extraction: {len(meta)} views x 3 eps, {mins:.0f} min; clean check vs aug_views cache (corr min per view): " +
           ", ".join(f"{v['clean_check_vs_cache']['corr_min']:.4f}" for v in meta.values()),
           f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}, torch {torch.__version__}", ""]
    hp = {(k, s): torch.load(head_path(k, s), map_location="cpu", weights_only=False) for k in KINDS for s in SEEDS}
    e1z = np.load(os.path.join(OUT, "eval", "e1.npz"))
    c1 = {k: np.stack([(e1z[f"{k}_{s}"] == y[:n_all]).astype(float) for s in SEEDS]) for k in KINDS}
    acc = {k: (c1[k].mean(1) * 100).tolist() for k in KINDS}
    g1 = boot_pairs(c1["noiseaug"], c1["standard"], n_all)
    pos = sum(a > b for a, b in zip(acc["noiseaug"], acc["standard"]))
    md += ["## E1 single-pass accuracy (clean test features)", "",
           "| Head | per seed | mean | selected epoch | train min |", "|---|---|---|---|---|"]
    for k in KINDS:
        md.append(f"| {k} | " + ", ".join(f"{a:.2f}" for a in acc[k]) + f" | {np.mean(acc[k]):.2f} | " +
                  ", ".join(str(hp[(k, s)]["epoch"]) for s in SEEDS) + " | " +
                  ", ".join(f"{hp[(k, s)]['minutes']:.1f}" for s in SEEDS) + " |")
    if not QUICK:
        md.append("")
        md.append("Reproduction check (STANDARD vs existing aug_views runs, seeds 0-2): " +
                  ", ".join(f"{acc['standard'][s]:.2f} vs {EXISTING_ACC[s]:.2f}" for s in (0, 1, 2)))
    md += ["", f"NOISE-AUG - STANDARD: {g1[0]:+.2f} pt [{g1[1]:+.2f}, {g1[2]:+.2f}]; positive in {pos} of {len(SEEDS)} seeds", ""]
    J["E1"] = {"acc": acc, "diff": g1, "positive_seeds": pos}
    # E2
    e2z = np.load(os.path.join(OUT, "eval", "e2.npz")); n2 = len(e2z["idx"])
    flip = lambda k, s: ((e2z[f"{k}_{s}_d0"] != e2z[f"{k}_{s}_clean"]) | (e2z[f"{k}_{s}_d1"] != e2z[f"{k}_{s}_clean"])).astype(float)
    f2 = {k: np.stack([flip(k, s) for s in SEEDS]) for k in KINDS}
    rseeds = (0,) if QUICK else (0, 1, 2)
    fr = np.stack([flip("r34", s) for s in rseeds])
    r2 = {k: f2[k].mean() * 100 for k in KINDS}
    d2 = boot_pairs(f2["noiseaug"], f2["standard"], n2)
    rel2 = 1 - r2["noiseaug"] / r2["standard"] if r2["standard"] > 0 else 0.0
    ok_a = rel2 >= 0.30 and d2[2] < 0
    md += [f"## E2 flip rate at eps 1e-6 ({n2} test images, 2 draws, T5.7 harness)", "",
           f"STANDARD {r2['standard']:.1f}% | NOISE-AUG {r2['noiseaug']:.1f}% | ResNet-34 {fr.mean() * 100:.1f}% | "
           f"difference {d2[0]:+.1f} pt [{d2[1]:+.1f}, {d2[2]:+.1f}] | relative reduction {rel2 * 100:.0f}% -> (a) "
           f"**{'met' if ok_a else 'NOT met'}**", ""]
    J["E2"] = {"rate": r2, "r34": float(fr.mean() * 100), "diff": d2, "relative_reduction": rel2, "a": ok_a}
    # E3
    e3z = np.load(os.path.join(OUT, "eval", "e3.npz"))
    md += ["## E3 predictions changing between precision settings (test set)", "",
           "| Setting | STANDARD % | NOISE-AUG % | ResNet-34 % | Difference [95% CI] | Relative reduction |", "|---|---|---|---|---|---|"]
    ok_b, J["E3"] = True, {"p0_check_corr_min": float(e3z["p0_check_corr_min"])}
    for s_ in ("P1", "P2"):
        ch = {k: np.stack([(e3z[f"{k}_{s}_{s_}"] != e3z[f"{k}_{s}_P0"]).astype(float) for s in SEEDS]) for k in KINDS}
        chr_ = np.stack([(e3z[f"r34_{s}_{s_}"] != e3z[f"r34_{s}_P0"]).astype(float) for s in rseeds])
        rate = {k: ch[k].mean() * 100 for k in KINDS}
        d = boot_pairs(ch["noiseaug"], ch["standard"], ch["standard"].shape[1])
        rel = 1 - rate["noiseaug"] / rate["standard"] if rate["standard"] > 0 else 0.0
        ok = rel >= 0.30 and d[2] < 0
        ok_b = ok_b and ok
        J["E3"][s_] = {"rate": rate, "r34": float(chr_.mean() * 100), "diff": d, "relative_reduction": rel, "ok": ok}
        md.append(f"| P0 vs {s_} | {rate['standard']:.1f} | {rate['noiseaug']:.1f} | {chr_.mean() * 100:.1f} | "
                  f"{d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}] | {rel * 100:.0f}% |")
    md += ["", f"P0 features vs stored cache: corr min {J['E3']['p0_check_corr_min']:.4f}. (b) **{'met' if ok_b else 'NOT met'}**", ""]
    # E4
    p4 = os.path.join(OUT, "eval", "e4.npz")
    if os.path.isfile(p4):
        e4z = np.load(p4)
        a4 = {k: [float((e4z[f"{k}_{s}"] == y[:n_all]).mean() * 100) for s in SEEDS] for k in KINDS}
        J["E4"] = a4
        md += ["## E4 k = 8 TTA accuracy (tta_confirm set A copies)", "",
               f"STANDARD {np.mean(a4['standard']):.2f} | NOISE-AUG {np.mean(a4['noiseaug']):.2f} (per seed: " +
               ", ".join(f"{a:.2f}/{b:.2f}" for a, b in zip(a4['standard'], a4['noiseaug'])) + ")", ""]
    ok_c = g1[1] > -0.5
    claim = ok_a and ok_b and ok_c
    bonus = claim and g1[1] > 0 and pos >= 4
    J.update({"a": ok_a, "b": ok_b, "c": ok_c, "method_claim": claim, "also_more_accurate": bonus})
    md += ["## Rule (pre-registered)", "",
           f"- (a) E2 flip rate >= 30% lower, CI excludes 0: {'yes' if ok_a else 'NO'}",
           f"- (b) E3 change rate >= 30% lower for P1 and P2, CI excludes 0: {'yes' if ok_b else 'NO'}",
           f"- (c) E1 non-inferior (CI lower bound {g1[1]:+.2f} > -0.5): {'yes' if ok_c else 'NO'}", "",
           f"**R3-B: {'METHOD CLAIM' if claim else 'NO METHOD CLAIM (negative result)'}**" +
           (" + also more accurate" if bonus else ""), "",
           "Limitation (stated in advance): main (pooled) recipe only."]
    open(safe(os.path.join(OUT, "report.md")), "w", encoding="utf-8").write("\n".join(md) + "\n")
    wjson(J, os.path.join(OUT, "report.json"))
    print("\n".join(md))


def main(a):
    os.makedirs(OUT, exist_ok=True)
    before = rav.fingerprint_protected()
    print(f"[Guard] fingerprinted {len(before)} existing files; writes confined to {OUT}")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    t0 = time.time()
    if not a.report:
        extract()
        rows_all = rav.split_rows()
        lab = rav.train_labels(rows_all["train_fit"])
        held = rav.load_eval("snn", rows_all)["held_out"]
        n = N_QUICK if QUICK else len(lab[1])
        lab = (lab[0][:n], lab[1][:n])
        store = Store(n)
        for kind in KINDS:
            for s in SEEDS:
                if os.path.isfile(head_path(kind, s)):
                    print(f"[train] {kind} seed {s}: done earlier, skipped"); continue
                train(kind, s, store, lab, held)
        H, R = heads()
        e1(H); e2(H, R); e3(H, R)
        try:
            e4(H)
        except Exception as e:                                   # E4 is "if time allows": never block the report
            print(f"[E4] skipped: {type(e).__name__}: {e}")
        print(f"[time] this invocation: {(time.time() - t0) / 60:.1f} min")
    report()
    rav._guard_report(before)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--report", action="store_true")
    main(ap.parse_args())
