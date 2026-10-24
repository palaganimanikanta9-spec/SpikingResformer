"""
stability_broad.py -- the per-image stability test, broadened (reviewer, major concern 5).

The paper's stability test used ONE spiking model (seed 0) on ONE GPU. This script repeats it for
    main models     (lambda_c 1, mean pooling):  SNN + GRU seeds 0-2,  ResNet-34 + MLP seeds 0-2
    improved models (lambda_c 3, attention):     SNN + GRU seeds 0-4,  ResNet-34 + MLP seeds 0-4
under one protocol, and separates numerical NON-DETERMINISM from SENSITIVITY TO THE INPUT:
    clean          the test image (EVAL_TF)
    clean_repeat   the identical image run again (same device): any change here is non-determinism, not input
    noise1, noise2 x * (1 + eps * N(0, 1)), eps = 1e-6, two fixed draws (same noise for every model)
Both frozen backbones are run once per condition and batch; all 16 heads read the same features, so every model sees
the same perturbed images. Optional --device cpu --n 300 runs the same images on the CPU; the report then gives
CPU-vs-GPU class agreement for every model (hardware dependence).

Reported per model (mean over seeds, Wilson 95% CI on pooled images): class changed under >= 1 noise draw, per draw,
in the clean repeat; concept decisions changed (raw score >= 0.5, of 112); accuracy per condition; change rate for
confident (top-class probability >= 0.5) vs uncertain images. Paired SNN-vs-ANN difference of the change rate
(bootstrap over images).

USAGE (inside New folder\\SpikingResformer-cbm; GPU; improved models need spatial_cache/ weights only, not the cache):
  python stability_broad.py                       # all 5,794 test images, GPU (~30-60 min)
  python stability_broad.py --device cpu --n 300  # optional hardware comparison on 300 images (run after the GPU run)
  python stability_broad.py --report
Writes only stability_broad/.
"""
import argparse, json, os, sys, time, warnings

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

import numpy as np
import torch
from PIL import Image

try:
    import cupy  # noqa: F401
except ImportError:
    import spikingjelly.activation_based.base as _sj_base
    _sj_base.check_backend_library = lambda backend: None
from spikingjelly.activation_based import functional

import run_aug_views as rav
import run_seeds as rs
import run_seeds_extra as rse
import run_seeds_round3 as r3
import calibration_all_models as cam
from train_cbm import IMAGES_DIR
from train_mlp_notime import EVAL_TF
from anec5_gap_test import build_spiking_backbone
from models.cbm import SpikingResformerCBM

OUT = os.path.join(ROOT, "stability_broad")
EPS, DRAWS, NOISE_SEED = 1e-6, 2, 12345
CONDS = ["clean", "clean_repeat"] + [f"noise{k + 1}" for k in range(DRAWS)]
SETS = {"main": (0, 1, 2), "improved": (0, 1, 2, 3, 4)}
KINDS = ("learned_decoder", "ann34_mlp")
LABEL = {"learned_decoder": "SNN + GRU", "ann34_mlp": "ResNet-34 + MLP"}
BOOT_SEED, N_BOOT = 20260826, 10_000


def load_models(n_c, dev, sets):
    M = {}
    for k in KINDS:
        for s in SETS["main"]:
            ck = torch.load(os.path.join(rav.run_dir(k, s), "best_acc.pth"), map_location="cpu", weights_only=False)
            m = r3.make_model(k, n_c)
            m.load_state_dict(ck["model_state"]); M[("main", k, s)] = m.to(dev).eval()
    if "improved" in sets:
        import gonogo_step2 as g2
        for k in KINDS:
            for s in SETS["improved"]:
                ck = torch.load(os.path.join(g2.run_dir(k, s), "best_acc.pth"), map_location="cpu", weights_only=False)
                m = g2.AttCBM(k, n_c); m.load_state_dict(ck["state"]); M[("improved", k, s)] = m.to(dev).eval()
    return M


@torch.no_grad()
def backbone_feats(snn, r34, grab, x):
    functional.reset_net(snn.backbone)
    snn.backbone(x)
    sp = snn._hooked_lif._spike_seq.permute(1, 0, 2, 3, 4).float()          # [B, T, C, 14, 14]
    b, t, c = sp.shape[:3]
    snn_spatial = sp.reshape(b, t, c, -1)                                     # [B, T, C, 196]
    snn_pooled = snn_spatial.mean(-1)                                         # [B, T, C]
    r34_pooled = r34(x).float()                                               # [B, 512]
    r34_spatial = grab["l4"].reshape(b, 512, 49).float()
    return {"learned_decoder": {"main": snn_pooled, "improved": snn_spatial},
            "ann34_mlp": {"main": r34_pooled, "improved": r34_spatial}}


def run(dev, n, sets):
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    z = np.load(os.path.join(rs.CACHE_DIR, "test.npz"))
    paths, cids = [str(p) for p in z["image_path"]], z["cids"]
    idx = np.arange(len(cids)) if n is None else np.sort(np.random.default_rng(2026).choice(len(cids), n, replace=False))
    n_c = z["attrs"].shape[1]
    M = load_models(n_c, dev, sets)
    snn = SpikingResformerCBM(backbone=build_spiking_backbone(), n_concepts=n_c, n_classes=200,
                              readout_type="spike_rate", backbone_dim=1536).to(dev).eval()
    r34 = rse._resnet(34)[0].to(dev).eval()
    grab = {}
    r34.layer4.register_forward_hook(lambda m, i, o: grab.__setitem__("l4", o))
    gen = torch.Generator().manual_seed(NOISE_SEED)
    res = {key: {c: {"pred": [], "conf": [], "cdec": []} for c in CONDS} for key in M}
    t0 = time.time()
    for s in range(0, len(idx), 16):
        b = idx[s:s + 16]
        x = torch.stack([EVAL_TF(Image.open(os.path.join(IMAGES_DIR, paths[i])).convert("RGB")) for i in b])
        noise = [torch.randn(x.shape, generator=gen) for _ in range(DRAWS)]
        inputs = {"clean": x, "clean_repeat": x.clone()}
        for k in range(DRAWS):
            inputs[f"noise{k + 1}"] = x * (1 + EPS * noise[k])
        with torch.no_grad():
            for c in CONDS:
                F = backbone_feats(snn, r34, grab, inputs[c].to(dev))
                for key, m in M.items():
                    cs, lg = m(F[key[1]][key[0]])
                    p = torch.softmax(lg.float(), 1)
                    res[key][c]["pred"].append(lg.argmax(1).cpu().numpy())
                    res[key][c]["conf"].append(p.max(1).values.cpu().numpy())
                    res[key][c]["cdec"].append(np.packbits((cs >= 0.5).cpu().numpy(), axis=1))
        if (s // 16) % 20 == 0:
            print(f"  {min(s + 16, len(idx))}/{len(idx)} images, {(time.time() - t0) / 60:.1f} min", flush=True)
    d = os.path.join(OUT, dev if dev == "cpu" else "gpu")
    os.makedirs(d, exist_ok=True)
    for key in M:
        arr = {f"{c}_{f}": np.concatenate(res[key][c][f]) for c in CONDS for f in ("pred", "conf", "cdec")}
        np.savez_compressed(os.path.join(d, f"{key[0]}_{key[1]}_seed{key[2]}.npz"), idx=idx, **arr)
    json.dump({"device": dev, "n": int(len(idx)), "eps": EPS, "draws": DRAWS, "minutes": (time.time() - t0) / 60,
               "torch": torch.__version__, "cuda": torch.version.cuda,
               "gpu": torch.cuda.get_device_name(0) if dev != "cpu" else None},
              open(os.path.join(d, "meta.json"), "w"), indent=1)


def wilson(k, n):
    z = 1.96; ph = k / n; den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den; h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return [100 * (c - h), 100 * (c + h)]


def boot(dd):
    rng = np.random.default_rng(BOOT_SEED); n = len(dd)
    m = np.concatenate([dd[rng.integers(0, n, size=(1000, n))].mean(1) for _ in range(N_BOOT // 1000)])
    return [float(dd.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def report(sets):
    cids = np.load(os.path.join(rs.CACHE_DIR, "test.npz"))["cids"]
    gdir, cdir = os.path.join(OUT, "gpu"), os.path.join(OUT, "cpu")
    meta = json.load(open(os.path.join(gdir, "meta.json")))
    f = lambda g: f"{g[0]:.1f} [{g[1]:.1f}, {g[2]:.1f}]"
    md = [f"# Stability under tiny input noise, broadened (eps = {EPS:g}, {DRAWS} draws, {meta['n']} test images, "
          f"{meta.get('gpu')})", "",
          "Clean repeat = the identical input run twice (non-determinism). Concept decisions: raw score >= 0.5.", "",
          "| Model | Seeds | Clean repeat: class changed % | Class changed, per draw % | Class changed, >= 1 draw % [95% CI] | "
          "Concepts changed (of 112) | Changed if conf >= 0.5 / < 0.5 % | Accuracy clean / noise1 |",
          "|---|---|---|---|---|---|---|---|"]
    J, chg = {}, {}
    for st in sets:
        for k in KINDS:
            rows = []
            for s in SETS[st]:
                z = np.load(os.path.join(gdir, f"{st}_{k}_seed{s}.npz"))
                idx = z["idx"]; y = cids[idx]
                clean = z["clean_pred"]
                rep = (z["clean_repeat_pred"] != clean)
                per = [(z[f"noise{d + 1}_pred"] != clean).mean() * 100 for d in range(DRAWS)]
                anyc = np.zeros(len(idx), bool)
                for d in range(DRAWS):
                    anyc |= z[f"noise{d + 1}_pred"] != clean
                cd = np.unpackbits(z["clean_cdec"], axis=1)[:, :112]
                n1 = np.unpackbits(z["noise1_cdec"], axis=1)[:, :112]
                conf = z["clean_conf"]
                rows.append({"repeat": rep.mean() * 100, "per_draw": float(np.mean(per)), "any": anyc, "concepts": float((cd != n1).sum(1).mean()),
                             "hi": anyc[conf >= 0.5].mean() * 100, "lo": anyc[conf < 0.5].mean() * 100,
                             "acc_clean": (clean == y).mean() * 100, "acc_n1": (z["noise1_pred"] == y).mean() * 100})
            anyall = np.concatenate([r["any"] for r in rows])
            m = lambda key: float(np.mean([r[key] for r in rows]))
            pooled = anyall.mean() * 100
            J[f"{st}/{k}"] = {"repeat_changed_pct": m("repeat"), "per_draw_pct": m("per_draw"), "any_pct": pooled,
                              "any_wilson95": wilson(int(anyall.sum()), len(anyall)), "concepts_changed": m("concepts"),
                              "changed_conf_ge_05": m("hi"), "changed_conf_lt_05": m("lo"),
                              "per_seed_any_pct": [float(r["any"].mean() * 100) for r in rows]}
            chg[(st, k)] = np.mean([r["any"].astype(float) for r in rows], 0)
            w = J[f"{st}/{k}"]["any_wilson95"]
            md.append(f"| {LABEL[k]}, {st} | {len(rows)} | {m('repeat'):.2f} | {m('per_draw'):.1f} | {pooled:.1f} [{w[0]:.1f}, {w[1]:.1f}] "
                      f"(seeds: {', '.join(f'{v:.1f}' for v in J[f'{st}/{k}']['per_seed_any_pct'])}) | {m('concepts'):.2f} | "
                      f"{m('hi'):.1f} / {m('lo'):.1f} | {m('acc_clean'):.2f} / {m('acc_n1'):.2f} |")
    md.append("")
    for st in sets:
        g = boot((chg[(st, "learned_decoder")] - chg[(st, "ann34_mlp")]) * 100)
        J[f"{st}/snn_minus_ann_any_pct"] = g
        md.append(f"SNN - ResNet-34 ({st}), images whose class changed under >= 1 draw: {f(g)} points (paired bootstrap).")
    if "improved" in sets:
        g = boot((chg[("improved", "learned_decoder")] - chg[("main", "learned_decoder")][:len(chg[("improved", "learned_decoder")])]) * 100)
        J["snn_improved_minus_main_any_pct"] = g
        md.append(f"SNN improved - SNN main: {f(g)} points.")
    if os.path.isfile(os.path.join(cdir, "meta.json")):
        md += ["", "## CPU vs GPU, clean images", "", "| Model | Class agreement CPU vs GPU % | Concepts differing (of 112) |", "|---|---|---|"]
        for st in sets:
            for k in KINDS:
                ag, cc = [], []
                for s in SETS[st]:
                    zc = np.load(os.path.join(cdir, f"{st}_{k}_seed{s}.npz")); zg = np.load(os.path.join(gdir, f"{st}_{k}_seed{s}.npz"))
                    pos = np.searchsorted(zg["idx"], zc["idx"])
                    ag.append((zc["clean_pred"] == zg["clean_pred"][pos]).mean() * 100)
                    cc.append((np.unpackbits(zc["clean_cdec"], axis=1)[:, :112] != np.unpackbits(zg["clean_cdec"], axis=1)[pos, :112]).sum(1).mean())
                J[f"cpu_vs_gpu/{st}/{k}"] = {"class_agreement": float(np.mean(ag)), "concepts_differ": float(np.mean(cc))}
                md.append(f"| {LABEL[k]}, {st} | {np.mean(ag):.1f} | {np.mean(cc):.2f} |")
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, "report.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    json.dump(J, open(os.path.join(OUT, "report.json"), "w"), indent=1)
    print("\n".join(md))


def main(a):
    sets = ("main",) if a.main_only else ("main", "improved")
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if not a.report:
        run(dev, a.n, sets)
    if os.path.isfile(os.path.join(OUT, "gpu", "meta.json")):
        report(sets)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=None)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--main-only", action="store_true")
    ap.add_argument("--report", action="store_true")
    main(ap.parse_args())
