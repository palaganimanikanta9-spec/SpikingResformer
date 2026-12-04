"""precision_deploy.py -- T5.8 (round 2): cross-precision deployment test.

QUESTION (TASKS_2026-11-02.md): the stored CUB features are reproduced exactly (corr 1.0000) only at the default
precision of this laptop (cuDNN TF32 on, matmul TF32 off). If a trained head is run on features computed at another
precision (what deployment on other hardware does), how much do accuracy, concepts, calibration and per-image
predictions move? ResNet-34 is the control.

PROCEDURE
  Held-out (899) and test (5,794) images, EVAL_TF, both frozen backbones, three settings for the BACKBONE forward:
    P0 default (as found at start-up)   P1 TF32 off (cudnn + matmul)   P2 TF32 on (cudnn + matmul)
  Interpretation stated before running: the precision setting applies to the backbone (feature extraction); the
  trained heads are always run at the default setting, so the test isolates the feature change.
  Check: P0 pooled SNN / ResNet-34 features vs the stored caches (seeds/cache, seeds_extra/cache) -> corr ~1.0.
  Heads (existing, no retraining): main recipe (aug_views best_acc, seeds 0-2) and improved recipe (gonogo_step2,
  seeds 0-4), SNN + GRU and ResNet-34 + MLP.
  Platt: per-concept Platt (same objective and settings as calibration_platt.py, L2 to (1, 0) with
  L2_LAMBDA_PER_CONCEPT), fitted on the P0 held-out concept logits of each head, applied unchanged to P1 and P2.

READING (pre-registered in EXPERIMENTS.md, "Manikanta round 2", before running)
  aggregate stable          accuracy change within +-1.0 pt for every seed and both settings (P1, P2 vs P0)
  per-image unstable        more than 10% of test images change class vs P0 (pooled over seeds, either setting)
  calibration does not transfer   Platt-calibrated concept ECE rises by more than 0.01 over P0 (mean over seeds)
  Reported for SNN and ResNet-34 side by side; no other claim.

STANDALONE: imports existing modules read-only; writes only precision_deploy/ (fingerprint check at the end).

USAGE (inside New folder\\SpikingResformer-cbm; GPU):
  python precision_deploy.py --n 64     # quick check on 64 held-out + 64 test images (writes precision_deploy_dry/)
  python precision_deploy.py            # full run, est. 10-20 min
  python precision_deploy.py --report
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
import calibration_platt as cp
from train_cbm import IMAGES_DIR
from train_mlp_notime import EVAL_TF, _mean_auc, _mean_ece
from anec5_gap_test import build_spiking_backbone
from models.cbm import SpikingResformerCBM

QUICK = "--n" in sys.argv
OUT = os.path.join(ROOT, "precision_deploy_dry" if QUICK else "precision_deploy")
rav.OUT_ROOT = OUT
SETTINGS = ("P0", "P1", "P2")
KINDS = ("learned_decoder", "ann34_mlp")
LABEL = {"learned_decoder": "SNN + GRU", "ann34_mlp": "ResNet-34 + MLP"}
SETS = {"main": (0, 1, 2), "improved": (0, 1, 2, 3, 4)}


def safe(p):
    return rav._safe_path(p)


DEFAULT = None


def set_precision(s):
    if s == "P0":
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = DEFAULT
    else:
        on = s == "P2"
        torch.backends.cudnn.allow_tf32 = on
        torch.backends.cuda.matmul.allow_tf32 = on


def corr_rows(a, b):
    a = a.reshape(len(a), -1).astype(np.float64); b = b.reshape(len(b), -1).astype(np.float64)
    c = [np.corrcoef(x, y)[0, 1] for x, y in zip(a, b)]
    return float(np.min(c)), float(np.mean(c)), float(np.linalg.norm(a - b) / np.linalg.norm(b))


@torch.no_grad()
def run(dev, n):
    global DEFAULT
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    DEFAULT = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    n_c = 112
    M = sb.load_models(n_c, dev, ("main", "improved"))
    snn = SpikingResformerCBM(backbone=build_spiking_backbone(), n_concepts=n_c, n_classes=200,
                              readout_type="spike_rate", backbone_dim=1536).to(dev).eval()
    r34 = rse._resnet(34)[0].to(dev).eval()
    grab = {}
    r34.layer4.register_forward_hook(lambda m, i, o: grab.__setitem__("l4", o))
    meta = {"default_tf32": {"cudnn": DEFAULT[0], "matmul": DEFAULT[1]}, "n": {}, "checks": {}}
    t0 = time.time()
    for split in ("held_out", "test"):
        z = np.load(os.path.join(rs.CACHE_DIR, f"{split}.npz"))
        paths = [str(p) for p in z["image_path"]]
        idx = np.arange(len(paths)) if n is None else np.arange(min(n, len(paths)))
        meta["n"][split] = int(len(idx))
        ref_snn = z["snn"][idx]
        ref_r34 = np.load(os.path.join(rav.EVAL_SRC["r34"][0], f"{split}.npz"))[rav.EVAL_SRC["r34"][1]][idx]
        out = {(key, s): {"logit": [], "pred": []} for key in M for s in SETTINGS}
        pooled = {s: {"snn": [], "r34": []} for s in SETTINGS}
        for b0 in range(0, len(idx), 16):
            b = idx[b0:b0 + 16]
            x = torch.stack([EVAL_TF(Image.open(os.path.join(IMAGES_DIR, paths[i])).convert("RGB")) for i in b]).to(dev)
            for s in SETTINGS:
                set_precision(s)
                F = sb.backbone_feats(snn, r34, grab, x)
                set_precision("P0")                                          # heads always at default
                pooled[s]["snn"].append(F["learned_decoder"]["main"].cpu().numpy())
                pooled[s]["r34"].append(F["ann34_mlp"]["main"].cpu().numpy())
                for key, m in M.items():
                    feat = F[key[1]][key[0]]
                    lg = m.cbl.linear(m.features(feat))
                    _, cl = m(feat)
                    out[(key, s)]["logit"].append(lg.float().cpu().numpy())
                    out[(key, s)]["pred"].append(cl.argmax(1).cpu().numpy())
            if (b0 // 16) % 20 == 0:
                print(f"  {split}: {min(b0 + 16, len(idx))}/{len(idx)} images, {(time.time() - t0) / 60:.1f} min", flush=True)
        for s in SETTINGS:
            ps = np.concatenate(pooled[s]["snn"]); pr = np.concatenate(pooled[s]["r34"])
            meta["checks"][f"{split}/{s}"] = {"snn_vs_cache": corr_rows(ps, ref_snn), "r34_vs_cache": corr_rows(pr, ref_r34)}
        for (key, s), v in out.items():
            np.savez_compressed(safe(os.path.join(OUT, "outputs", f"{split}_{key[0]}_{key[1]}_seed{key[2]}_{s}.npz")),
                                idx=idx, logit=np.concatenate(v["logit"]).astype(np.float32), pred=np.concatenate(v["pred"]))
    meta["minutes"] = (time.time() - t0) / 60
    meta["gpu"] = torch.cuda.get_device_name(0) if dev != "cpu" else None
    meta["torch"] = torch.__version__
    json.dump(meta, open(safe(os.path.join(OUT, "outputs", "meta.json")), "w"), indent=1)
    print("[Check] P0 vs stored cache (corr min / mean / rel L2):", json.dumps(meta["checks"]))


def platt_fit(logits, targets):
    """Vectorised per-concept Platt: same objective, optimiser, steps and L2 as calibration_platt.fit_platt
    (Adam on a, b; NLL + L2_LAMBDA_PER_CONCEPT * ((a-1)^2 + b^2) / n), all concepts at once (losses are separable
    and Adam is element-wise, so this equals 112 separate fits)."""
    L = torch.from_numpy(logits).double(); Y = torch.from_numpy(targets).double()
    a = torch.ones(L.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros(L.shape[1], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([a, b], lr=cp.LR)
    for _ in range(cp.N_STEPS):
        opt.zero_grad()
        p = torch.sigmoid(a * L + b).clamp(1e-7, 1 - 1e-7)
        nll = -(Y * p.log() + (1 - Y) * (1 - p).log()).mean(0)
        loss = (nll + cp.L2_LAMBDA_PER_CONCEPT * ((a - 1) ** 2 + b ** 2) / L.shape[0]).sum()
        loss.backward(); opt.step()
    single = (Y.std(0) == 0).numpy()                      # one-class concept -> no-op, as fit_platt
    a, b = a.detach().numpy(), b.detach().numpy()
    a[single], b[single] = 1.0, 0.0
    return a, b


def report():
    meta = json.load(open(os.path.join(OUT, "outputs", "meta.json")))
    lab = {}
    for split in ("held_out", "test"):
        z = np.load(os.path.join(rs.CACHE_DIR, f"{split}.npz"))
        lab[split] = (z["attrs"].astype(np.float32), z["cids"])
    sig = lambda x: 1.0 / (1.0 + np.exp(-x))
    J, md = {"checks": meta["checks"], "models": {}}, []
    md += [f"# T5.8: cross-precision deployment (held-out {meta['n']['held_out']}, test {meta['n']['test']} images, "
           f"{meta.get('gpu')}, torch {meta.get('torch')}, {meta['minutes']:.0f} min)", "",
           f"Default precision found at start (P0): cuDNN TF32 = {meta['default_tf32']['cudnn']}, matmul TF32 = "
           f"{meta['default_tf32']['matmul']}. P1 = both off, P2 = both on (backbone only; heads at P0).", "",
           "## Feature check vs stored caches (corr min / mean, rel L2)", "",
           "| Split | Setting | SNN | ResNet-34 |", "|---|---|---|---|"]
    for k, v in meta["checks"].items():
        sp, s = k.split("/")
        f = lambda t: f"{t[0]:.4f} / {t[1]:.4f}, {t[2]:.3f}"
        md.append(f"| {sp} | {s} | {f(v['snn_vs_cache'])} | {f(v['r34_vs_cache'])} |")
    md += ["", "## Effect on the trained heads (test set; mean over seeds)", "",
           "| Model | Seeds | Acc P0 | Acc P1 - P0 (per seed) | Acc P2 - P0 (per seed) | Class differs from P0 %: P1 / P2 [Wilson 95% CI] | "
           "AUC P0 / ΔP1 / ΔP2 | ECE raw P0 / P1 / P2 | ECE Platt P0 / P1 / P2 |", "|---|---|---|---|---|---|---|---|---|"]
    verdict = {}
    for st in ("main", "improved"):
        for k in KINDS:
            acc, auc, er, ep, chg = {s: [] for s in SETTINGS}, {s: [] for s in SETTINGS}, {s: [] for s in SETTINGS}, \
                {s: [] for s in SETTINGS}, {s: [] for s in ("P1", "P2")}
            for seed in SETS[st]:
                L = {sp: {s: np.load(os.path.join(OUT, "outputs", f"{sp}_{st}_{k}_seed{seed}_{s}.npz")) for s in SETTINGS}
                     for sp in ("held_out", "test")}
                ih = L["held_out"]["P0"]["idx"]; it = L["test"]["P0"]["idx"]
                ah, at, yt = lab["held_out"][0][ih], lab["test"][0][it], lab["test"][1][it]
                a_, b_ = platt_fit(L["held_out"]["P0"]["logit"], ah)
                for s in SETTINGS:
                    lg, pr = L["test"][s]["logit"], L["test"][s]["pred"]
                    acc[s].append((pr == yt).mean() * 100)
                    auc[s].append(_mean_auc(sig(lg), at)); er[s].append(_mean_ece(sig(lg), at))
                    ep[s].append(_mean_ece(sig(a_ * lg + b_), at))
                for s in ("P1", "P2"):
                    chg[s].append(L["test"][s]["pred"] != L["test"]["P0"]["pred"])
            d1 = [x - y for x, y in zip(acc["P1"], acc["P0"])]; d2 = [x - y for x, y in zip(acc["P2"], acc["P0"])]
            ch = {s: np.concatenate(chg[s]) for s in chg}
            w = {s: sb.wilson(int(ch[s].sum()), len(ch[s])) for s in ch}
            m = lambda d, s: float(np.mean(d[s]))
            stable = all(abs(x) <= 1.0 for x in d1 + d2)
            unstable = max(ch["P1"].mean(), ch["P2"].mean()) * 100 > 10.0
            no_transfer = max(m(ep, "P1"), m(ep, "P2")) - m(ep, "P0") > 0.01
            key = f"{st}/{k}"
            verdict[key] = (stable, unstable, no_transfer)
            J["models"][key] = {"acc": acc, "d_p1": d1, "d_p2": d2, "changed_pct": {s: float(ch[s].mean() * 100) for s in ch},
                                "changed_wilson": w, "auc": {s: m(auc, s) for s in SETTINGS},
                                "ece_raw": {s: m(er, s) for s in SETTINGS}, "ece_platt": {s: m(ep, s) for s in SETTINGS},
                                "aggregate_stable": stable, "per_image_unstable": unstable, "calibration_does_not_transfer": no_transfer}
            md.append(f"| {LABEL[k]}, {st} | {len(SETS[st])} | {m(acc, 'P0'):.2f} | " + ", ".join(f"{x:+.2f}" for x in d1) +
                      " | " + ", ".join(f"{x:+.2f}" for x in d2) +
                      f" | {ch['P1'].mean() * 100:.1f} [{w['P1'][0]:.1f}, {w['P1'][1]:.1f}] / {ch['P2'].mean() * 100:.1f} "
                      f"[{w['P2'][0]:.1f}, {w['P2'][1]:.1f}] | {m(auc, 'P0'):.4f} / {m(auc, 'P1') - m(auc, 'P0'):+.4f} / "
                      f"{m(auc, 'P2') - m(auc, 'P0'):+.4f} | {m(er, 'P0'):.4f} / {m(er, 'P1'):.4f} / {m(er, 'P2'):.4f} | "
                      f"{m(ep, 'P0'):.4f} / {m(ep, 'P1'):.4f} / {m(ep, 'P2'):.4f} |")
    md += ["", "## Reading (pre-registered)", "",
           "| Model | Aggregate stable (|Δacc| <= 1.0 every seed, P1 and P2) | Per-image unstable (> 10% change class) | "
           "Calibration does not transfer (Platt ECE + > 0.01) |", "|---|---|---|---|"]
    for key, (a, b, c) in verdict.items():
        st, k = key.split("/")
        md.append(f"| {LABEL[k]}, {st} | {'yes' if a else 'NO'} | {'YES' if b else 'no'} | {'YES' if c else 'no'} |")
    md += ["", "No other claim (rule)."]
    open(safe(os.path.join(OUT, "report.md")), "w", encoding="utf-8").write("\n".join(md) + "\n")
    json.dump(J, open(safe(os.path.join(OUT, "report.json")), "w"), indent=1, default=float)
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
