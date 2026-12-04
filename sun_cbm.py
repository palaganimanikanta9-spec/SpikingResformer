"""sun_cbm.py -- madam item 5: a second dataset with IMAGE-LEVEL attribute labels (SUN Attribute, 14,340 scene photos).

DATA (fixed before running; EXPERIMENTS.md "Madam item 5"):
  SUN Attribute (Patterson & Hays; datasets\\SUN_Attribute): 14,340 images, 717 scene categories x 20 images,
  102 attributes voted by 3 annotators per image. Concept label = present iff >= 2 of 3 votes (value >= 0.6).
  Split per category with numpy rng seed 20261202: 12 train / 2 held-out / 6 test -> 8,604 / 1,434 / 4,302 images.
  Class = scene category (717). Concept labels are per image (unlike CUB, where training used species-level labels).
FEATURES (frozen backbones, laptop default precision): SpikingResformer-Ti spikes at layers.2.6.down.0 [T=4, 1536, 14x14]
  (bit-packed), ResNet-34 layer4 [512, 7x7] and ResNet-50 layer4 [2048, 7x7] (float16), for EVAL_TF (Resize 224) of every
  image and 4 augmented TRAIN_TF views of every train image (view v of image i: torch.manual_seed(20261202 +
  1,000,003 v + i) then TRAIN_TF). Resumable; ~20 GB on disk; written to sun_cbm/cache.
MODELS: the improved CUB recipe unchanged (gonogo_step2 code: 8-head attention readout, lambda_c = 3, AdamW 1e-3 / 1e-4,
  batch 32, 50 epochs, cosine LR, grad clip 5, concept dropout 0.25; a view drawn per image per epoch; epoch chosen on
  held-out class accuracy): SNN + GRU, ResNet-34 + MLP, ResNet-50 linear, each with a 102 -> 717 class head; seeds 0-4.
EVALUATION (test, 4,302 images): class accuracy; concept AUC against the per-image labels (mean over attributes with
  both labels present in test); concept ECE raw and after per-concept Platt (held-out); class top-label ECE;
  intervention: a random 10 / 25 / 50 % of each image's concepts (same random mask for every model, rng 20261202)
  replaced by the true per-image label -> class accuracy.
RULES (pre-registered):
  S1 (per model) "concept interventions with per-image labels are effective on SUN" iff the accuracy gain at 25 % has
     a 95 % CI lower bound > 0 (paired bootstrap over test images, 10,000 resamples, seed 20260826, seeds averaged).
  S2 accuracy: "SNN more (less) accurate than ResNet-34 / ResNet-50" iff the 95 % CI of SNN - ANN (same bootstrap)
     is above (below) 0; otherwise "no clear difference".
  S3 concept AUC: same reading, CI from a bootstrap over the 102 attributes (10,000) of the per-attribute AUC
     difference averaged over seeds.
  Calibration numbers are descriptive.

USAGE (inside New folder\\SpikingResformer-cbm; GPU; run alone):
  python sun_cbm.py --quick          # 30 categories, 1 view, 1 epoch, seed 0 (writes sun_cbm_dry/), ~3-5 min
  python sun_cbm.py --build-cache    # features, ~45-75 min, resumable
  python sun_cbm.py                  # 15 trainings (~60-90 min, resumable) + evaluation + report
  python sun_cbm.py --report         # report from saved outputs
"""
import argparse, json, os, random, sys, time, warnings

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")
QUICK = "--quick" in sys.argv

import numpy as np
import torch
from PIL import Image
from spikingjelly.activation_based import functional

import resnet50_improved as r50i            # patches gonogo_step2 for ResNet-50 (in memory only)
import gonogo_step2 as g2
import precision_deploy as pdp              # vectorised per-concept Platt
import run_aug_views as rav
import run_seeds_extra as rse
import run_seeds_round3 as r3
from models.cbm import SpikingResformerCBM, ClassificationHead
from anec5_gap_test import build_spiking_backbone
from train_cbm import DEVICE, cosine_lr_schedule
from train_mlp_notime import EVAL_TF, TRAIN_TF

SUN_DIR = os.path.join(os.path.dirname(ROOT), "SpikingResformer", "datasets", "SUN_Attribute")
OUT = os.path.join(ROOT, "sun_cbm_dry" if QUICK else "sun_cbm")
rav.OUT_ROOT = OUT
CACHE = os.path.join(OUT, "cache")
SPLIT_SEED, VIEW_SEED, INT_SEED = 20261202, 20261202, 20261202
K_VIEWS = 1 if QUICK else 4
EPOCHS = 1 if QUICK else g2.EPOCHS
SEEDS = (0,) if QUICK else (0, 1, 2, 3, 4)
MODELS = ("learned_decoder", "ann34_mlp", r50i.KIND)
LABEL = {"learned_decoder": "SNN + GRU", "ann34_mlp": "ResNet-34 + MLP", r50i.KIND: "ResNet-50 linear"}
BK = {"learned_decoder": "snn", "ann34_mlp": "r34", r50i.KIND: "r50"}
FRACS = (0.10, 0.25, 0.50)
BOOT_SEED, N_BOOT = 20260826, 10_000
T, C_SNN, P = 4, 1536, 196
PB = (P + 7) // 8


def safe(p):
    return rav._safe_path(p)


# ================================================================================================ data
def load_sun():
    import scipy.io as sio
    d = os.path.join(SUN_DIR, "SUNAttributeDB")
    names = [str(x[0][0]) for x in sio.loadmat(os.path.join(d, "images.mat"))["images"]]
    attrs = [str(x[0][0]) for x in sio.loadmat(os.path.join(d, "attributes.mat"))["attributes"]]
    lab = (sio.loadmat(os.path.join(d, "attributeLabels_continuous.mat"))["labels_cv"] >= 0.6).astype(np.float32)
    cats = sorted({os.path.dirname(n) for n in names})
    cid = np.array([cats.index(os.path.dirname(n)) for n in names])
    rng = np.random.default_rng(SPLIT_SEED)
    split = np.empty(len(names), object)
    for c in range(len(cats)):
        ii = rng.permutation(np.nonzero(cid == c)[0])
        split[ii[:12]], split[ii[12:14]], split[ii[14:]] = "train", "held_out", "test"
    keep = np.isin(cid, np.arange(30)) if QUICK else np.ones(len(names), bool)
    S = {}
    for s in ("train", "held_out", "test"):
        ii = np.nonzero((split == s) & keep)[0]
        S[s] = {"idx": ii, "paths": [names[i] for i in ii], "attrs": lab[ii], "cids": cid[ii]}
    return S, attrs, cats


class SunDS(torch.utils.data.Dataset):
    def __init__(self, paths, view=None):
        self.paths, self.view = paths, view

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(os.path.join(SUN_DIR, "images", self.paths[i])).convert("RGB")
        if self.view is None:
            return EVAL_TF(img), i
        torch.manual_seed(VIEW_SEED + 1_000_003 * self.view + i)
        return TRAIN_TF(img), i


def cpath(name, bk):
    return os.path.join(CACHE, f"{name}_{bk}.npy")


def build_cache(S):
    os.makedirs(CACHE, exist_ok=True)
    snn = SpikingResformerCBM(backbone=build_spiking_backbone(), n_concepts=112, n_classes=200,
                              readout_type="spike_rate", backbone_dim=C_SNN).to(DEVICE).eval()
    r34, r50 = rse._resnet(34)[0], r3._resnet(50)[0]
    grab = {}
    r34.layer4.register_forward_hook(lambda m, i, o: grab.__setitem__("r34", o))
    r50.layer4.register_forward_hook(lambda m, i, o: grab.__setitem__("r50", o))
    jobs = [(f"view{v}", S["train"]["paths"], v) for v in range(K_VIEWS)] + [(s, S[s]["paths"], None) for s in ("train", "held_out", "test")]
    total = sum(len(p) for _, p, _ in jobs); done_n, t_all = 0, time.time()
    for name, paths, v in jobs:
        dj = os.path.join(CACHE, f"{name}.done.json")
        if os.path.isfile(dj):
            done_n += len(paths); print(f"[Cache] {name}: done earlier, skipped"); continue
        n = len(paths)
        ms = np.lib.format.open_memmap(safe(cpath(name, "snn")), mode="w+", dtype=np.uint8, shape=(n, T, C_SNN, PB))
        m34 = np.lib.format.open_memmap(safe(cpath(name, "r34")), mode="w+", dtype=np.float16, shape=(n, 512, 49))
        m50 = np.lib.format.open_memmap(safe(cpath(name, "r50")), mode="w+", dtype=np.float16, shape=(n, 2048, 49))
        loader = torch.utils.data.DataLoader(SunDS(paths, v), batch_size=g2.BATCH, shuffle=False, num_workers=0)
        t0 = time.time()
        with torch.no_grad():
            for bi, (imgs, idx) in enumerate(loader):
                idx = idx.numpy(); imgs = imgs.to(DEVICE); b = len(idx)
                functional.reset_net(snn.backbone); snn.backbone(imgs)
                s = snn._hooked_lif._spike_seq.permute(1, 0, 2, 3, 4).reshape(b, T, C_SNN, P).to(torch.uint8).cpu().numpy()
                ms[idx[0]:idx[-1] + 1] = np.packbits(s, axis=-1)
                r34(imgs); m34[idx[0]:idx[-1] + 1] = grab["r34"].reshape(b, 512, 49).half().cpu().numpy()
                r50(imgs); m50[idx[0]:idx[-1] + 1] = grab["r50"].reshape(b, 2048, 49).half().cpu().numpy()
                if bi % 50 == 0:
                    el = (time.time() - t_all) / 60; fr = (done_n + (bi + 1) * g2.BATCH) / total
                    print(f"  [Cache] {name}: {min((bi + 1) * g2.BATCH, n)}/{n} | {el:.1f} min (est. total {el / max(fr, 1e-6):.0f} min)", flush=True)
        for m in (ms, m34, m50):
            m.flush()
        done_n += n
        json.dump({"n": n, "seconds": time.time() - t0}, open(safe(dj), "w"))
        print(f"[Cache] {name}: {n} images in {(time.time() - t0) / 60:.1f} min")


class Feats:
    def __init__(self, kind):
        self.bk = BK[kind]

    def views(self):
        return [np.load(cpath(f"view{v}", self.bk), mmap_mode="r") for v in range(K_VIEWS)]

    def split(self, s):
        return np.load(cpath(s, self.bk), mmap_mode="r")

    def to_dev(self, arr):
        t = torch.from_numpy(np.ascontiguousarray(arr)).to(DEVICE)
        return g2.unpack(t) if self.bk == "snn" else t.float()


# ================================================================================================ model / training
def make(kind, n_c, n_cls):
    m = g2.AttCBM(kind, n_c)
    m.inner.head = ClassificationHead(n_c, n_cls)
    return m.to(DEVICE)


def run_dir(kind, seed):
    return os.path.join(OUT, "runs", f"{kind}_seed{seed}")


@torch.no_grad()
def outputs(m, fe, arr):
    m.eval(); Z, L = [], []
    for i in range(0, len(arr), 64):
        x = fe.to_dev(arr[i:i + 64]); z = m.cbl.linear(m.features(x))
        Z.append(z.float().cpu().numpy()); L.append(m.inner.head(torch.sigmoid(z)).float().cpu().numpy())
    return np.concatenate(Z), np.concatenate(L)


def train(kind, seed, S, n_c, n_cls):
    rd = run_dir(kind, seed)
    if os.path.isfile(os.path.join(rd, "outputs.npz")):
        print(f"[train] {LABEL[kind]} seed {seed}: done earlier, skipped"); return
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    gen = torch.Generator().manual_seed(seed)
    vgen = torch.Generator().manual_seed(seed + rav.VIEW_DRAW_OFFSET)
    fe = Feats(kind); views = fe.views(); n = len(views[0])
    m = make(kind, n_c, n_cls)
    opt = torch.optim.AdamW(m.trainable_parameters(), lr=g2.LR, weight_decay=g2.WD)
    at = torch.from_numpy(S["train"]["attrs"]).float().to(DEVICE); yt = torch.from_numpy(S["train"]["cids"]).long().to(DEVICE)
    held = fe.split("held_out"); yh = S["held_out"]["cids"]
    best, t0 = {"acc": -1.0}, time.time()
    for ep in range(1, EPOCHS + 1):
        m.train()
        cosine_lr_schedule(opt, ep - 1, g2.EPOCHS, lr_max=g2.LR)
        v = torch.randint(len(views), (n,), generator=vgen).numpy()
        perm = torch.randperm(n, generator=gen).numpy()
        for bi in range(n // g2.BATCH):
            idx = perm[bi * g2.BATCH:(bi + 1) * g2.BATCH]
            xb = fe.to_dev(np.stack([views[v[i]][i] for i in idx]))
            it = torch.from_numpy(idx).to(DEVICE)
            cs, cl = m(xb, concept_targets=at[it], concept_dropout_prob=rav.CONCEPT_DROPOUT)
            loss = g2.loss_fn(cs, cl, at[it], yt[it])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.trainable_parameters(), max_norm=rav.GRAD_CLIP); opt.step()
        _, L = outputs(m, fe, held)
        acc = float((L.argmax(1) == yh).mean() * 100)
        if acc > best["acc"]:
            best = {"acc": acc, "epoch": ep, "state": {k: v_.detach().cpu().clone() for k, v_ in m.state_dict().items()}}
        if ep % 10 == 0 or ep == EPOCHS:
            print(f"  {LABEL[kind]} seed {seed} | ep {ep}/{EPOCHS} | held-out {acc:.2f}% (best {best['acc']:.2f} @ {best['epoch']}) "
                  f"| {(time.time() - t0) / 60:.1f} min", flush=True)
    m.load_state_dict(best["state"])
    Zh, Lh = outputs(m, fe, held); Zt, Lt = outputs(m, fe, fe.split("test"))
    torch.save({"state": best["state"], "epoch": best["epoch"], "held_out_acc": best["acc"]}, safe(os.path.join(rd, "best_acc.pth")))
    np.savez_compressed(safe(os.path.join(rd, "outputs.npz")), Zh=Zh, Lh=Lh, Zt=Zt, Lt=Lt, epoch=best["epoch"],
                        minutes=(time.time() - t0) / 60)
    print(f"[train] {LABEL[kind]} seed {seed}: epoch {best['epoch']}, test {(Lt.argmax(1) == S['test']['cids']).mean() * 100:.2f}% "
          f"| {(time.time() - t0) / 60:.1f} min")


# ================================================================================================ evaluation
def auc_per_attr(p, a):
    from sklearn.metrics import roc_auc_score
    return np.array([roc_auc_score(a[:, k], p[:, k]) if 0 < a[:, k].mean() < 1 else np.nan for k in range(a.shape[1])])


def ece_concepts(p, a, nb=15):
    out = []
    for k in range(a.shape[1]):
        e = 0.0
        for b in range(nb):
            msk = (p[:, k] >= b / nb) & ((p[:, k] < (b + 1) / nb) if b < nb - 1 else (p[:, k] <= 1))
            if msk.any():
                e += msk.mean() * abs(p[msk, k].mean() - a[msk, k].mean())
        out.append(e)
    return float(np.mean(out))


def ece_top(L, y, nb=15):
    z = L - L.max(1, keepdims=True); pr = np.exp(z); pr /= pr.sum(1, keepdims=True)
    c, ok = pr.max(1), pr.argmax(1) == y
    e = 0.0
    for b in range(nb):
        msk = (c >= b / nb) & ((c < (b + 1) / nb) if b < nb - 1 else (c <= 1))
        if msk.any():
            e += msk.mean() * abs(c[msk].mean() - ok[msk].mean())
    return float(e)


@torch.no_grad()
def head_acc(kind, seed, P_, y, n_c, n_cls):
    m = make(kind, n_c, n_cls)
    m.load_state_dict(torch.load(os.path.join(run_dir(kind, seed), "best_acc.pth"), map_location="cpu", weights_only=False)["state"])
    m.eval()
    return (m.inner.head(torch.from_numpy(P_.astype(np.float32)).to(DEVICE)).argmax(1).cpu().numpy() == y)


def boot(d):
    rng = np.random.default_rng(BOOT_SEED); n = len(d)
    bs = np.concatenate([d[rng.integers(0, n, (1000, n))].mean(1) for _ in range(N_BOOT // 1000)])
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def report(S, attrs, n_c, n_cls):
    yt, at, ah = S["test"]["cids"], S["test"]["attrs"], S["held_out"]["attrs"]
    U = np.random.default_rng(INT_SEED).random(at.shape)
    R, COR, AUC = {}, {}, {}
    for k in MODELS:
        for s in SEEDS:
            z = np.load(os.path.join(run_dir(k, s), "outputs.npz"))
            pt = 1 / (1 + np.exp(-z["Zt"].astype(np.float64)))
            a_, b_ = pdp.platt_fit(z["Zh"].astype(np.float64), ah.astype(np.float64))
            pc = 1 / (1 + np.exp(-(a_[None] * z["Zt"] + b_[None])))
            cor = (z["Lt"].argmax(1) == yt)
            r = {"acc": float(cor.mean() * 100), "auc_attr": auc_per_attr(pt, at), "ece_raw": ece_concepts(pt, at),
                 "ece_platt": ece_concepts(pc, at), "class_ece": ece_top(z["Lt"], yt), "epoch": int(z["epoch"]),
                 "minutes": float(z["minutes"]), "int": {}}
            r["auc"] = float(np.nanmean(r["auc_attr"]))
            ci = {}
            for f in FRACS:
                c_ = head_acc(k, s, np.where(U < f, at, pt), yt, n_c, n_cls)
                r["int"][f] = float(c_.mean() * 100); ci[f] = c_
            R[(k, s)], COR[(k, s)], AUC[(k, s)] = r, (cor, ci), r["auc_attr"]
    ms = lambda v: f"{np.mean(v):.2f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.2f}"
    md = [f"# Madam item 5: SUN Attribute (second dataset, per-image attribute labels){' [QUICK CHECK]' if QUICK else ''}", "",
          f"{len(S['train']['idx'])} train / {len(S['held_out']['idx'])} held-out / {len(S['test']['idx'])} test images, "
          f"{n_cls} scene classes, {n_c} attributes (present iff >= 2 of 3 votes), improved recipe, seeds {SEEDS[0]}-{SEEDS[-1]}.", "",
          "| Model | Accuracy % | Concept AUC (per-image labels) | Concept ECE raw -> Platt | Class ECE | Intervention 10 / 25 / 50 % |",
          "|---|---|---|---|---|---|"]
    J = {"models": {}}
    for k in MODELS:
        g = lambda f: [f(R[(k, s)]) for s in SEEDS]
        md.append(f"| {LABEL[k]} | {ms(g(lambda r: r['acc']))} | {np.mean(g(lambda r: r['auc'])):.4f} | "
                  f"{np.mean(g(lambda r: r['ece_raw'])):.4f} -> {np.mean(g(lambda r: r['ece_platt'])):.4f} | "
                  f"{np.mean(g(lambda r: r['class_ece'])):.4f} | " +
                  " / ".join(f"{np.mean(g(lambda r, f=f: r['int'][f])):.2f}" for f in FRACS) + " |")
        J["models"][k] = {f_: g(lambda r, f_=f_: r[f_]) for f_ in ("acc", "auc", "ece_raw", "ece_platt", "class_ece", "epoch", "minutes")}
        J["models"][k]["int"] = {str(f): g(lambda r, f=f: r["int"][f]) for f in FRACS}
    md += ["", "## Rules (pre-registered)", ""]
    for k in MODELS:
        d = boot(np.mean([COR[(k, s)][1][0.25].astype(float) - COR[(k, s)][0].astype(float) for s in SEEDS], 0) * 100)
        J[f"S1_{k}"] = {"gain_25": d, "effective": d[1] > 0}
        md.append(f"- S1 {LABEL[k]}: 25 % per-image correction gain {d[0]:+.2f} pt [{d[1]:+.2f}, {d[2]:+.2f}] -> "
                  f"**{'intervention-effective' if d[1] > 0 else 'NOT shown effective'}**")
    for b in ("ann34_mlp", r50i.KIND):
        d = boot(np.mean([COR[("learned_decoder", s)][0].astype(float) - COR[(b, s)][0].astype(float) for s in SEEDS], 0) * 100)
        da = np.nanmean([AUC[("learned_decoder", s)] - AUC[(b, s)] for s in SEEDS], 0); da = da[~np.isnan(da)]
        rng = np.random.default_rng(BOOT_SEED)
        bs = np.array([da[rng.integers(0, len(da), len(da))].mean() for _ in range(N_BOOT)])
        dau = (float(da.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
        word = lambda t: "SNN higher" if t[1] > 0 else "SNN lower" if t[2] < 0 else "no clear difference"
        J[f"S2_{b}"], J[f"S3_{b}"] = d, dau
        md.append(f"- S2 accuracy SNN - {LABEL[b]}: {d[0]:+.2f} pt [{d[1]:+.2f}, {d[2]:+.2f}] -> **{word(d)}**")
        md.append(f"- S3 concept AUC SNN - {LABEL[b]}: {dau[0]:+.4f} [{dau[1]:+.4f}, {dau[2]:+.4f}] (bootstrap over attributes) -> **{word(dau)}**")
    md += ["", "Calibration columns are descriptive. Interventions replace a random share of each image's 102 concept "
           "probabilities by its true per-image label (same mask for every model)."]
    open(safe(os.path.join(OUT, "report.md")), "w", encoding="utf-8").write("\n".join(md) + "\n")
    json.dump(J, open(safe(os.path.join(OUT, "report.json")), "w"), indent=1, default=float)
    print("\n".join(md))


def main(a):
    os.makedirs(OUT, exist_ok=True)
    before = rav.fingerprint_protected()
    print(f"[Guard] fingerprinted {len(before)} existing files; writes confined to {OUT}")
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    S, attrs, cats = load_sun()
    n_c, n_cls = len(attrs), len(cats)
    print(f"[SUN] {n_c} attributes, {n_cls} classes; train {len(S['train']['idx'])}, held-out {len(S['held_out']['idx'])}, "
          f"test {len(S['test']['idx'])}; mean attributes present per image {S['train']['attrs'].sum(1).mean():.1f}")
    if a.build_cache or QUICK:
        build_cache(S)
        if not QUICK:
            rav._guard_report(before); return
    if not a.report:
        for k in MODELS:
            for s in SEEDS:
                train(k, s, S, n_c, n_cls)
    report(S, attrs, n_c, n_cls)
    rav._guard_report(before)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--build-cache", action="store_true")
    ap.add_argument("--report", action="store_true")
    main(ap.parse_args())
