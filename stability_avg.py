"""stability_avg.py -- Track 5 (CVPR plan): can we FIX the per-image instability, and can time give a free
uncertainty signal?

WHY (stability_broad/report.md): under tiny input noise (x * (1 + 1e-6 * N(0, 1))) the spiking CBM changes its class
for 31.4% (main) / 35.4% (improved) of test images in >= 1 of 2 draws; ResNet-34 0.1%. The clean repeat changes
nothing (0.00%), so this is sensitivity to the input, not GPU non-determinism.

PART A -- T5.1 noise averaging (needs the GPU; frozen SpikingResformer-Ti run live on all 5,794 test images)
  Each image is run clean once, then with D independent noise draws:  eps = 1e-6: D = 16;  eps = 1e-4: D = 8.
  For k in {1, 4, 8} the class probabilities of k draws are averaged. Two DISJOINT groups of k draws give two
  independent "averaged" predictions A and B. Reported per model (mean over seeds):
    disagree(A, B) %      the instability of a k-averaged prediction (the number we want to drive down)
    changed vs clean %    averaged prediction != the single clean prediction
    accuracy % of A
  Cost note: averaging k draws costs k backbone passes per image (stated in the report).
  Heads (all read the SAME backbone outputs): main SNN + GRU (seeds 0-2, aug_views best_acc), improved SNN
  (lambda_c 3 + attention, seeds 0-2, gonogo_step2), anytime SNN (uniform per-step loss, seeds 0-2, anytime/).

PART B -- T5.3 temporal uncertainty (anytime model only: its steps 1..4 are all trained)
  Confidence scores for selective prediction (higher = more trusted), all from ONE clean pass:
    maxprob      max class probability at t = 4                         (baseline)
    temporal     mean over t = 1..4 of p_t(final predicted class)      (pre-registered temporal score 1)
    agreement    #steps whose argmax equals the t = 4 class, ties by maxprob (pre-registered temporal score 2)
  Metric: AURC (area under the risk-coverage curve; lower = better). Paired bootstrap over test images (10,000
  resamples, seeds averaged inside each resample) for (AURC_temporal - AURC_maxprob).
  RULE (fixed before running, EXPERIMENTS.md T5.3): a temporal score is a claim only if its AURC is lower than
  maxprob's with the 95% CI entirely below 0 AND lower on every seed; otherwise reported as "no gain".
  Also: AUROC of each score for predicting which images flip under eps = 1e-6 noise (single draws, part A).

STANDALONE: imports existing modules read-only; writes only stability_avg/ (fingerprint check at the end).

USAGE (inside New folder\\SpikingResformer-cbm, after anytime_cbm.py has finished):
  python stability_avg.py --n 64      # quick check on 64 images (writes stability_avg_dry/)
  python stability_avg.py             # full run (GPU; about 25 SNN passes over the test set, est. 45-75 min)
  python stability_avg.py --report    # rebuild the report from saved outputs
"""
import argparse, json, os, sys, time, warnings

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

try:
    import cupy  # noqa: F401
except ImportError:
    import spikingjelly.activation_based.base as _sj_base
    _sj_base.check_backend_library = lambda backend: None
from spikingjelly.activation_based import functional

import run_aug_views as rav
import run_seeds as rs
import run_seeds_round3 as r3
from train_cbm import IMAGES_DIR
from train_mlp_notime import EVAL_TF
from anec5_gap_test import build_spiking_backbone
from models.cbm import SpikingResformerCBM

QUICK = "--n" in sys.argv
OUT = os.path.join(ROOT, "stability_avg_dry" if QUICK else "stability_avg")
rav.OUT_ROOT = OUT                     # write guard + fingerprint exclusion point at OUT (in memory only)
LEVELS = {"1e-06": (1e-6, 16, (1, 4, 8)), "1e-04": (1e-4, 8, (1, 4))}
NOISE_SEED = 54321
SEEDS = (0, 1, 2)
T = rav.T_STEPS
BOOT_SEED, N_BOOT = 20260826, 10_000
LABEL = {"main": "SNN + GRU, main", "improved": "SNN, improved (lc3 + attention)", "anytime": "SNN, anytime (uniform)"}


def safe(p):
    return rav._safe_path(p)


# ============================================================================ models
class AnytimeCBM(nn.Module):
    """Same as anytime_cbm.AnytimeCBM (copied so that importing anytime_cbm does not redirect its paths)."""

    def __init__(self, n_concepts):
        super().__init__()
        base = rs.CachedCBM("learned_decoder", n_concepts)
        self.gru, self.proj = base.decoder.gru, base.decoder.proj
        self.cbl, self.head = base.cbl, base.head

    def forward(self, x):
        out, _ = self.gru(x)
        cs = self.cbl(self.proj(out))
        return cs, self.head(cs)                         # [B, T, K], [B, T, 200]


def load_heads(n_c, dev):
    import gonogo_step2 as g2
    H = {}
    for s in SEEDS:
        ck = torch.load(os.path.join(rav.run_dir("learned_decoder", s), "best_acc.pth"), map_location="cpu",
                        weights_only=False)
        m = r3.make_model("learned_decoder", n_c); m.load_state_dict(ck["model_state"]); H[("main", s)] = m.to(dev).eval()
        ck = torch.load(os.path.join(g2.run_dir("learned_decoder", s), "best_acc.pth"), map_location="cpu",
                        weights_only=False)
        m = g2.AttCBM("learned_decoder", n_c); m.load_state_dict(ck["state"]); H[("improved", s)] = m.to(dev).eval()
        p = os.path.join(ROOT, "anytime", "runs", f"uniform_seed{s}", "best_mean.pth")
        if not os.path.isfile(p):
            raise SystemExit(f"{p} missing: run anytime_cbm.py first")
        ck = torch.load(p, map_location="cpu", weights_only=False)
        m = AnytimeCBM(n_c); m.load_state_dict(ck["model_state"]); H[("anytime", s)] = m.to(dev).eval()
    return H


@torch.no_grad()
def spikes(snn, x):
    functional.reset_net(snn.backbone)
    snn.backbone(x)
    sp = snn._hooked_lif._spike_seq.permute(1, 0, 2, 3, 4).float()          # [B, T, C, 14, 14]
    b, t, c = sp.shape[:3]
    spatial = sp.reshape(b, t, c, -1)
    return {"pooled": spatial.mean(-1), "spatial": spatial}


@torch.no_grad()
def head_probs(key, m, F):
    """-> final-step class probs [B, 200]; for the anytime model also per-step probs [B, T, 200]."""
    if key[0] == "anytime":
        _, lg = m(F["pooled"])
        p = torch.softmax(lg.float(), -1)
        return p[:, -1], p
    _, lg = m(F["spatial"] if key[0] == "improved" else F["pooled"])
    return torch.softmax(lg.float(), -1), None


# ============================================================================ part A: run
def run(dev, n):
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    z = np.load(os.path.join(rs.CACHE_DIR, "test.npz"))
    paths, cids = [str(p) for p in z["image_path"]], z["cids"]
    idx = np.arange(len(cids)) if n is None else np.sort(np.random.default_rng(2026).choice(len(cids), n, replace=False))
    n_c = z["attrs"].shape[1]
    H = load_heads(n_c, dev)
    snn = SpikingResformerCBM(backbone=build_spiking_backbone(), n_concepts=n_c, n_classes=200,
                              readout_type="spike_rate", backbone_dim=1536).to(dev).eval()
    gen = torch.Generator().manual_seed(NOISE_SEED)
    R = {key: {"clean_pred": [], "clean_conf": [], "steps_p": []} for key in H}
    for key in H:
        for lv, (eps, D, ks) in LEVELS.items():
            R[key][f"{lv}_draw_pred"] = []
            for k in ks:
                R[key][f"{lv}_k{k}_A"] = []; R[key][f"{lv}_k{k}_B"] = []
    t0, bs = time.time(), 16
    for s in range(0, len(idx), bs):
        b = idx[s:s + bs]
        x = torch.stack([EVAL_TF(Image.open(os.path.join(IMAGES_DIR, paths[i])).convert("RGB")) for i in b])
        F = spikes(snn, x.to(dev))
        for key, m in H.items():
            p4, pt = head_probs(key, m, F)
            R[key]["clean_pred"].append(p4.argmax(1).cpu().numpy()); R[key]["clean_conf"].append(p4.max(1).values.cpu().numpy())
            if pt is not None:
                R[key]["steps_p"].append(pt.half().cpu().numpy())
        for lv, (eps, D, ks) in LEVELS.items():
            noise = [torch.randn(x.shape, generator=gen) for _ in range(D)]
            P = {key: [] for key in H}
            for d in range(D):
                F = spikes(snn, (x * (1 + eps * noise[d])).to(dev))
                for key, m in H.items():
                    P[key].append(head_probs(key, m, F)[0])
            for key in H:
                Pk = torch.stack(P[key])                                     # [D, B, 200]
                R[key][f"{lv}_draw_pred"].append(Pk.argmax(-1).T.cpu().numpy().astype(np.int16))   # [B, D]
                for k in ks:
                    R[key][f"{lv}_k{k}_A"].append(Pk[:k].mean(0).argmax(1).cpu().numpy())
                    R[key][f"{lv}_k{k}_B"].append(Pk[k:2 * k].mean(0).argmax(1).cpu().numpy())
        if (s // bs) % 10 == 0:
            el = (time.time() - t0) / 60
            print(f"  {min(s + bs, len(idx))}/{len(idx)} images, {el:.1f} min "
                  f"(est. total {el * len(idx) / min(s + bs, len(idx)):.0f} min)", flush=True)
    for key in H:
        arr = {f: np.concatenate(v) for f, v in R[key].items() if v}
        np.savez_compressed(safe(os.path.join(OUT, "outputs", f"{key[0]}_seed{key[1]}.npz")), idx=idx, **arr)
    json.dump({"n": int(len(idx)), "levels": {k: [v[0], v[1], list(v[2])] for k, v in LEVELS.items()},
               "minutes": (time.time() - t0) / 60, "torch": torch.__version__,
               "gpu": torch.cuda.get_device_name(0) if dev != "cpu" else None},
              open(safe(os.path.join(OUT, "outputs", "meta.json")), "w"), indent=1)


# ============================================================================ part B + report
def aurc(conf, correct):
    """Area under risk-coverage: sort by confidence (high first), mean of running error rate."""
    o = np.argsort(-conf, kind="stable")
    err = 1.0 - correct[o].astype(np.float64)
    return float(np.mean(np.cumsum(err) / np.arange(1, len(err) + 1)))


def auroc(score, pos):
    """AUROC of 'score' for the positive class (rank-based, ties averaged)."""
    from scipy.stats import rankdata
    r = rankdata(score); n1 = int(pos.sum()); n0 = len(pos) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def scores_anytime(z):
    P = z["steps_p"].astype(np.float32)                                     # [N, T, 200]
    yhat = P[:, -1].argmax(1)
    pk = np.take_along_axis(P, np.repeat(yhat[:, None, None], P.shape[1], axis=1), axis=2)[..., 0]   # [N, T]
    maxprob = P[:, -1].max(1)
    temporal = pk.mean(1)
    agree = (P.argmax(2) == yhat[:, None]).sum(1) + maxprob                 # count, ties broken by maxprob (< 1)
    return yhat, {"maxprob": maxprob, "temporal": temporal, "agreement": agree}


def ms(v):
    return f"{np.mean(v):.2f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.2f}"


def report():
    cids = np.load(os.path.join(rs.CACHE_DIR, "test.npz"))["cids"]
    meta = json.load(open(os.path.join(OUT, "outputs", "meta.json")))
    md = [f"# Track 5: noise averaging and temporal uncertainty ({meta['n']} test images, {meta.get('gpu')})", "",
          "Instability = two INDEPENDENT k-averaged predictions disagree (disjoint noise draws). Mean ± std over seeds "
          "0-2. Averaging k draws costs k backbone passes per image.", ""]
    J = {"A": {}, "B": {}}
    md += ["## A. Noise averaging (T5.1)", "",
           "| Model | eps | k | Disagree A vs B % | Changed vs clean % | Accuracy (A) % | Clean accuracy % |",
           "|---|---|---|---|---|---|---|"]
    Z = {}
    for kind in ("main", "improved", "anytime"):
        for s in SEEDS:
            Z[(kind, s)] = np.load(os.path.join(OUT, "outputs", f"{kind}_seed{s}.npz"))
    for kind in ("main", "improved", "anytime"):
        for lv, (eps, D, ks) in LEVELS.items():
            for k in ks:
                dis, chg, acc, cacc = [], [], [], []
                for s in SEEDS:
                    z = Z[(kind, s)]; y = cids[z["idx"]]
                    A, B, c = z[f"{lv}_k{k}_A"], z[f"{lv}_k{k}_B"], z["clean_pred"]
                    dis.append((A != B).mean() * 100); chg.append((A != c).mean() * 100)
                    acc.append((A == y).mean() * 100); cacc.append((c == y).mean() * 100)
                J["A"][f"{kind}/{lv}/k{k}"] = {"disagree": float(np.mean(dis)), "changed_vs_clean": float(np.mean(chg)),
                                               "acc": float(np.mean(acc)), "clean_acc": float(np.mean(cacc))}
                md.append(f"| {LABEL[kind]} | {lv} | {k} | {ms(dis)} | {ms(chg)} | {ms(acc)} | {ms(cacc)} |")
    md += ["", "Single-draw flip rate for reference (eps 1e-06, k = 1, 'Changed vs clean') is comparable to "
           "stability_broad's per-draw number (main: 21.7%).", ""]
    # ---- part B
    md += ["## B. Temporal uncertainty for selective prediction (T5.3, anytime model, clean pass)", "",
           "| Score | AURC (lower = better), mean ± std over seeds | AURC - maxprob, per seed | AUROC for flip (eps 1e-06) |",
           "|---|---|---|---|"]
    per = {sc: [] for sc in ("maxprob", "temporal", "agreement")}
    data = []
    for s in SEEDS:
        z = Z[("anytime", s)]; y = cids[z["idx"]]
        yhat, sc = scores_anytime(z)
        correct = yhat == y
        D = z["1e-06_draw_pred"]
        flip = (D != z["clean_pred"][:, None]).any(1)
        data.append((sc, correct, flip))
        for k in per:
            per[k].append({"aurc": aurc(sc[k], correct), "flip_auroc": auroc(-sc[k], flip)})
    base = [p["aurc"] for p in per["maxprob"]]
    rng = np.random.default_rng(BOOT_SEED); n = len(data[0][1])
    for k in ("maxprob", "temporal", "agreement"):
        a = [p["aurc"] for p in per[k]]
        diffs = [x - b for x, b in zip(a, base)]
        fa = np.mean([p["flip_auroc"] for p in per[k]])
        J["B"][k] = {"aurc": a, "minus_maxprob": diffs, "flip_auroc": float(fa)}
        md.append(f"| {k} | {ms(a)} | {', '.join(f'{d:+.4f}' for d in diffs)} | {fa:.3f} |")
    md.append("")
    for k in ("temporal", "agreement"):
        bs = []
        for _ in range(N_BOOT // 10):                                      # 1,000 resamples (AURC sorts each time)
            ii = rng.integers(0, n, n)
            bs.append(np.mean([aurc(sc[k][ii], cor[ii]) - aurc(sc["maxprob"][ii], cor[ii]) for sc, cor, _ in data]))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        claim = hi < 0 and all(d < 0 for d in J["B"][k]["minus_maxprob"])
        J["B"][k].update({"boot_ci": [float(lo), float(hi)], "claim": bool(claim)})
        md.append(f"- {k} - maxprob: AURC {np.mean(J['B'][k]['minus_maxprob']):+.4f}, 95% CI [{lo:+.4f}, {hi:+.4f}] "
                  f"(1,000 paired image resamples, seeds averaged) -> **{'CLAIM: beats max-probability' if claim else 'no gain (rule not met)'}**")
    md += ["", "Rule (pre-registered): a temporal score is a claim only if the CI is entirely below 0 and it is lower "
           "on every seed."]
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
    ap.add_argument("--n", type=int, default=None, help="quick check on n test images (writes stability_avg_dry/)")
    ap.add_argument("--report", action="store_true")
    main(ap.parse_args())
