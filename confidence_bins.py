"""confidence_bins.py -- R3-E (round 4): is the SNN instability concentrated in low-confidence predictions?

Reuses R3-B outputs only (no feature extraction): the 5 STANDARD heads (noise_aug/heads), the P0 test features
re-extracted in R3-B (noise_aug/eval/test_snn_P0.npy), the P0/P1/P2 predictions (noise_aug/eval/e3.npz, T5.8 harness)
and the eps 1e-6 noise predictions (noise_aug/eval/e2.npz, T5.7 harness, 1,000 images, 2 draws).
  confidence c = max softmax of the head on P0 features; bins [0,0.3) [0.3,0.5) [0.5,0.7) [0.7,1.0]
  change: class P0 != P1, class P0 != P2 (5,794 images), class changed in >= 1 noise draw (1,000 images)
  per bin: pairs (image x seed), share, change rate with 95 % bootstrap CI over images (2,000 resamples, seed
  20260826, all seeds of an image kept; rate = changes / pairs inside each resample); share of all changes from
  c < 0.5; change rate for c >= 0.9.
RULE (EXPERIMENTS.md "R3-E", applied as in the 2026-11-06 note): sentence "the instability is concentrated in
low-confidence predictions" iff (i) lowest non-empty bin rate >= 3 x top-bin rate with non-overlapping CIs AND
(ii) rates non-increasing across bins (tolerance 2 pt); checked per measurement; "in general" only if all pass.

USAGE (inside New folder\\SpikingResformer-cbm; GPU or CPU, ~1 min):  python confidence_bins.py
"""
import json, os, sys, warnings

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

import numpy as np
import torch

import run_aug_views as rav
import run_seeds as rs
import run_seeds_round3 as r3
from train_cbm import DEVICE

OUT = os.path.join(ROOT, "confidence_bins")
rav.OUT_ROOT = OUT
NA = os.path.join(ROOT, "noise_aug")
SEEDS = (0, 1, 2, 3, 4)
EDGES = (0.0, 0.3, 0.5, 0.7, 1.0000001)
BINS = ("[0, 0.3)", "[0.3, 0.5)", "[0.5, 0.7)", "[0.7, 1.0]")
BOOT_SEED, N_BOOT = 20260826, 2000


def safe(p):
    return rav._safe_path(p)


@torch.no_grad()
def confidence(seed, X):
    ck = torch.load(os.path.join(NA, "heads", f"standard_seed{seed}.pth"), map_location="cpu", weights_only=False)
    m = r3.make_model("learned_decoder", 112); m.load_state_dict(ck["model_state"]); m = m.to(DEVICE).eval()
    c, p = [], []
    for i in range(0, len(X), 512):
        pr = m(torch.from_numpy(np.asarray(X[i:i + 512], np.float32)).to(DEVICE))[1].float().softmax(1)
        c.append(pr.max(1).values.cpu().numpy()); p.append(pr.argmax(1).cpu().numpy())
    return np.concatenate(c), np.concatenate(p)


def analyse(conf, chg):
    """conf, chg: [seeds, N]. -> dict with per-bin stats, CIs and rule."""
    S, N = conf.shape
    b = np.digitize(conf, EDGES[1:-1])                               # 0..3
    pairs = np.stack([(b == k).sum(0) for k in range(4)], 1)          # [N, 4]
    chs = np.stack([((b == k) & chg).sum(0) for k in range(4)], 1)
    hi = conf >= 0.9
    p9, c9 = hi.sum(0), (hi & chg).sum(0)
    rng = np.random.default_rng(BOOT_SEED)
    bs_r, bs_9 = [], []
    for _ in range(N_BOOT):
        ii = rng.integers(0, N, N)
        P, C = pairs[ii].sum(0), chs[ii].sum(0)
        bs_r.append(np.where(P > 0, C / np.maximum(P, 1), np.nan)); bs_9.append(c9[ii].sum() / max(p9[ii].sum(), 1))
    bs_r = np.array(bs_r) * 100
    P, C = pairs.sum(0), chs.sum(0)
    rate = np.where(P > 0, C / np.maximum(P, 1) * 100, np.nan)
    lo, up = np.nanpercentile(bs_r, 2.5, 0), np.nanpercentile(bs_r, 97.5, 0)
    ne = [k for k in range(4) if P[k] > 0]
    low, top = ne[0], ne[-1]
    ratio = rate[low] / rate[top] if rate[top] > 0 else float("inf")
    i_ok = bool(ratio >= 3 and lo[low] > up[top])
    ii_ok = bool(all(rate[ne[j + 1]] <= rate[ne[j]] + 2 for j in range(len(ne) - 1)))
    return {"pairs": P.tolist(), "share_pct": (P / P.sum() * 100).tolist(), "changes": C.tolist(),
            "rate_pct": rate.tolist(), "ci_low": lo.tolist(), "ci_high": up.tolist(),
            "share_of_changes_below_0.5_pct": float(C[:2].sum() / max(C.sum(), 1) * 100),
            "overall_rate_pct": float(C.sum() / P.sum() * 100),
            "rate_c_ge_0.9_pct": float(c9.sum() / max(p9.sum(), 1) * 100), "pairs_c_ge_0.9": int(p9.sum()),
            "ci_c_ge_0.9": [float(np.percentile(bs_9, 2.5) * 100), float(np.percentile(bs_9, 97.5) * 100)],
            "lowest_bin": BINS[low], "top_bin": BINS[top], "ratio_low_top": float(ratio),
            "rule_i": i_ok, "rule_ii": ii_ok, "sentence_allowed": i_ok and ii_ok}


def main():
    os.makedirs(OUT, exist_ok=True)
    before = rav.fingerprint_protected()
    print(f"[Guard] fingerprinted {len(before)} existing files; writes confined to {OUT}")
    X = np.load(os.path.join(NA, "eval", "test_snn_P0.npy"), mmap_mode="r")
    e3, e2 = np.load(os.path.join(NA, "eval", "e3.npz")), np.load(os.path.join(NA, "eval", "e2.npz"))
    conf, chk = [], []
    for s in SEEDS:
        c, p = confidence(s, X)
        chk.append(float((p == e3[f"standard_{s}_P0"]).mean()))
        conf.append(c)
    conf = np.stack(conf)
    print(f"[Check] argmax on P0 features equals the stored e3 P0 predictions: {[round(v, 4) for v in chk]}")
    idx = e2["idx"]
    M = {"precision P0 vs P1 (5,794 images)": np.stack([e3[f"standard_{s}_P1"] != e3[f"standard_{s}_P0"] for s in SEEDS]),
         "precision P0 vs P2 (5,794 images)": np.stack([e3[f"standard_{s}_P2"] != e3[f"standard_{s}_P0"] for s in SEEDS]),
         "noise eps 1e-6, >= 1 of 2 draws (1,000 images)": np.stack(
             [(e2[f"standard_{s}_d0"] != e2[f"standard_{s}_clean"]) | (e2[f"standard_{s}_d1"] != e2[f"standard_{s}_clean"])
              for s in SEEDS])}
    CF = {k: (conf[:, idx] if k.startswith("noise") else conf) for k in M}
    J = {"check_argmax_equals_e3_P0": chk, "bins": BINS}
    md = ["# R3-E: is the instability concentrated in low-confidence predictions? (5 STANDARD heads of R3-B)", "",
          "Confidence = max softmax on P0 features. Change rates pooled over seeds, 95 % bootstrap CI over images "
          "(2,000 resamples).", ""]
    for name, chg in M.items():
        r = analyse(CF[name], chg); J[name] = r
        md += [f"## {name}: overall change rate {r['overall_rate_pct']:.1f} %", "",
               "| Confidence bin | pairs | share % | change rate % [95 % CI] |", "|---|---|---|---|"]
        for k in range(4):
            md.append(f"| {BINS[k]} | {r['pairs'][k]} | {r['share_pct'][k]:.1f} | " +
                      (f"{r['rate_pct'][k]:.1f} [{r['ci_low'][k]:.1f}, {r['ci_high'][k]:.1f}]" if r['pairs'][k] else "-") + " |")
        md += ["", f"- Share of all changes from c < 0.5: {r['share_of_changes_below_0.5_pct']:.1f} %",
               f"- Change rate for c >= 0.9: {r['rate_c_ge_0.9_pct']:.1f} % [{r['ci_c_ge_0.9'][0]:.1f}, "
               f"{r['ci_c_ge_0.9'][1]:.1f}] ({r['pairs_c_ge_0.9']} pairs)",
               f"- Rule: (i) lowest {r['lowest_bin']} / top {r['top_bin']} = {r['ratio_low_top']:.2f}x (needs >= 3 and "
               f"non-overlapping CIs) ->{'met' if r['rule_i'] else 'NOT met'}; (ii) non-increasing "
               f"(2 pt) -> {'met' if r['rule_ii'] else 'NOT met'} => sentence "
               f"**{'ALLOWED' if r['sentence_allowed'] else 'NOT allowed'}** for this measurement", ""]
    allp = all(J[k]["sentence_allowed"] for k in M)
    J["sentence_allowed_all"] = allp
    md += [f"**R3-E: \"the instability is concentrated in low-confidence predictions\": "
           f"{'ALLOWED (all three measurements)' if allp else 'allowed only for: ' + (', '.join(k for k in M if J[k]['sentence_allowed']) or 'none')}**"]
    open(safe(os.path.join(OUT, "report.md")), "w", encoding="utf-8").write("\n".join(md) + "\n")
    json.dump(J, open(safe(os.path.join(OUT, "report.json")), "w"), indent=1, default=float)
    print("\n".join(md))
    rav._guard_report(before)


if __name__ == "__main__":
    main()
