"""cross_hardware.py -- R3-C (round 4): the same heads on SNN features from a different GPU (Kaggle Tesla T4).

Input: cub_t4_features_ti.npz (Govardhan; pooled SNN-Ti features [N, 4, 1536] of the CUB held-out (899) and test
(5,794) images, EVAL_TF, extracted on a Tesla T4, torch 2.11.0+cu130), placed in this folder.
Laptop reference: test = P0 features re-extracted in R3-B (noise_aug/eval/test_snn_P0.npy); held-out = stored cache.
Image order is checked against the laptop caches first (abort on mismatch).

Per head (STANDARD and NOISE-AUG of R3-B, seeds 0-4): accuracy and concept AUC (train_cbm.evaluate) on laptop and T4
features; share of test predictions whose class differs between laptop P0 and T4 features. Also the feature
agreement (per-image correlation, relative L2) between the two GPUs.

RULE (EXPERIMENTS.md "R3-C", unchanged): NOISE-AUG changes >= 30 % fewer predictions (relative, pooled over seeds)
than STANDARD between laptop and T4 features, paired bootstrap 95 % CI of the difference excluding 0 (10,000
resamples over images, seed 20260826), AND T4 accuracy of NOISE-AUG within 0.5 pt of STANDARD (CI lower bound of
the difference > -0.5). Otherwise descriptive.

USAGE (inside New folder\\SpikingResformer-cbm; GPU or CPU, ~1-2 min):  python cross_hardware.py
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
from train_cbm import DEVICE, evaluate

OUT = os.path.join(ROOT, "cross_hardware")
rav.OUT_ROOT = OUT
NA = os.path.join(ROOT, "noise_aug")
T4_PATH = os.path.join(ROOT, "cub_t4_features_ti.npz")
SEEDS = (0, 1, 2, 3, 4)
KINDS = ("standard", "noiseaug")
BOOT_SEED, N_BOOT = 20260826, 10_000


def safe(p):
    return rav._safe_path(p)


def load_head(kind, seed):
    ck = torch.load(os.path.join(NA, "heads", f"{kind}_seed{seed}.pth"), map_location="cpu", weights_only=False)
    m = r3.make_model("learned_decoder", 112); m.load_state_dict(ck["model_state"])
    return m.to(DEVICE).eval()


@torch.no_grad()
def predict(m, X):
    out = []
    for i in range(0, len(X), 512):
        out.append(m(torch.from_numpy(np.asarray(X[i:i + 512], np.float32)).to(DEVICE))[1].argmax(1).cpu().numpy())
    return np.concatenate(out)


def score(m, X, a, y):
    auc, acc, _ = evaluate(m, rs._batches(*rav._dev(np.asarray(X, np.float32), a, y)), DEVICE)
    return float(auc), float(acc)


def boot(d):
    rng = np.random.default_rng(BOOT_SEED); n = len(d)
    m = np.concatenate([d[rng.integers(0, n, (1000, n))].mean(1) for _ in range(N_BOOT // 1000)])
    return float(d.mean() * 100), float(np.percentile(m, 2.5) * 100), float(np.percentile(m, 97.5) * 100)


def feat_agree(A, B):
    A = np.asarray(A, np.float32).reshape(len(A), -1); B = np.asarray(B, np.float32).reshape(len(B), -1)
    am, bm = A - A.mean(1, keepdims=True), B - B.mean(1, keepdims=True)
    corr = (am * bm).sum(1) / np.sqrt((am ** 2).sum(1) * (bm ** 2).sum(1) + 1e-12)
    rel = np.linalg.norm(A - B, axis=1) / (np.linalg.norm(B, axis=1) + 1e-12)
    return {"corr_min": float(corr.min()), "corr_mean": float(corr.mean()), "rel_l2_mean": float(rel.mean()),
            "identical_images": int((rel == 0).sum())}


def main():
    os.makedirs(OUT, exist_ok=True)
    before = rav.fingerprint_protected()
    print(f"[Guard] fingerprinted {len(before)} existing files; writes confined to {OUT}")
    t4 = np.load(T4_PATH, allow_pickle=False)
    meta_t4 = {k: str(t4[k]) for k in ("gpu", "device", "torch", "description")}
    zt, zh = np.load(os.path.join(rs.CACHE_DIR, "test.npz")), np.load(os.path.join(rs.CACHE_DIR, "held_out.npz"))
    for split, z in (("test", zt), ("held_out", zh)):
        if [str(p) for p in t4[f"image_path_{split}"]] != [str(p) for p in z["image_path"]]:
            raise SystemExit(f"[Check] T4 {split} image order differs from the laptop cache -- aborting, nothing scored")
    print("[Check] T4 image order identical to the laptop caches (held-out 899, test 5,794)")
    L = {"test": np.load(os.path.join(NA, "eval", "test_snn_P0.npy"), mmap_mode="r"), "held_out": zh["snn"]}
    T = {"test": t4["snn_test"], "held_out": t4["snn_held_out"]}
    agree = {s: feat_agree(T[s], L[s]) for s in L}
    print(f"[Features] T4 vs laptop: {json.dumps(agree)}")
    y, a = zt["cids"], zt["attrs"]
    R = {}
    for k in KINDS:
        for s in SEEDS:
            m = load_head(k, s)
            pl, pt = predict(m, L["test"]), predict(m, T["test"])
            aucL, accL = score(m, L["test"], a, y); aucT, accT = score(m, T["test"], a, y)
            _, hT = score(m, T["held_out"], zh["attrs"], zh["cids"])
            R[(k, s)] = {"pred_laptop": pl, "pred_t4": pt, "acc_laptop": accL, "acc_t4": accT, "auc_laptop": aucL,
                         "auc_t4": aucT, "held_out_acc_t4": hT}
            print(f"  {k} seed {s}: acc laptop {accL:.2f} / T4 {accT:.2f} | AUC {aucL:.4f} / {aucT:.4f} | "
                  f"changed {np.mean(pl != pt) * 100:.1f} %")
    ch = {k: np.stack([R[(k, s)]["pred_laptop"] != R[(k, s)]["pred_t4"] for s in SEEDS]).astype(float) for k in KINDS}
    cor = {k: np.stack([R[(k, s)]["pred_t4"] == y for s in SEEDS]).astype(float) for k in KINDS}
    rate = {k: ch[k].mean() * 100 for k in KINDS}
    d = boot(ch["noiseaug"].mean(0) - ch["standard"].mean(0))
    rel = 1 - rate["noiseaug"] / rate["standard"] if rate["standard"] > 0 else 0.0
    dacc = boot(cor["noiseaug"].mean(0) - cor["standard"].mean(0))
    ok_c, ok_a = bool(rel >= 0.30 and d[2] < 0), bool(dacc[1] > -0.5)
    ms = lambda v: f"{np.mean(v):.2f} ± {np.std(v, ddof=1):.2f}"
    md = [f"# R3-C: the same heads on features from a different GPU (laptop RTX 3050 vs {meta_t4['gpu']}, "
          f"torch {meta_t4['torch']})", "",
          "Feature agreement T4 vs laptop (per image): " +
          "; ".join(f"{s}: corr min {v['corr_min']:.4f}, mean {v['corr_mean']:.4f}, rel L2 {v['rel_l2_mean']:.3f}, "
                    f"identical images {v['identical_images']}" for s, v in agree.items()), "",
          "| Head (5 seeds) | Acc laptop | Acc T4 | AUC laptop | AUC T4 | Test predictions changed % (per seed) |",
          "|---|---|---|---|---|---|"]
    J = {"t4": meta_t4, "feature_agreement": agree, "per_head": {}}
    for k in KINDS:
        v = lambda f: [R[(k, s)][f] for s in SEEDS]
        md.append(f"| {k} | {ms(v('acc_laptop'))} | {ms(v('acc_t4'))} | {np.mean(v('auc_laptop')):.4f} | "
                  f"{np.mean(v('auc_t4')):.4f} | {rate[k]:.1f} (" + ", ".join(f"{c.mean() * 100:.1f}" for c in ch[k]) + ") |")
        J["per_head"][k] = {f: v(f) for f in ("acc_laptop", "acc_t4", "auc_laptop", "auc_t4", "held_out_acc_t4")}
        J["per_head"][k]["changed_pct"] = [float(c.mean() * 100) for c in ch[k]]
    md += ["", "## Rule (pre-registered)", "",
           f"- Changed predictions NOISE-AUG - STANDARD: {d[0]:+.1f} pt [{d[1]:+.1f}, {d[2]:+.1f}], relative reduction "
           f"{rel * 100:.0f} % (needs >= 30 % and CI excluding 0): {'met' if ok_c else 'NOT met'}",
           f"- T4 accuracy NOISE-AUG - STANDARD: {dacc[0]:+.2f} pt [{dacc[1]:+.2f}, {dacc[2]:+.2f}] (needs lower bound > -0.5): "
           f"{'met' if ok_a else 'NOT met'}", "",
           f"**R3-C: {'NOISE-AUG reduces cross-GPU changes (rule met)' if ok_c and ok_a else 'rule NOT met -> descriptive'}**",
           "", f"Measurement: on a different GPU, {rate['standard']:.1f} % of the STANDARD heads' test predictions "
           f"change class (pooled over 5 seeds)."]
    J.update({"changed_pct": rate, "diff": d, "relative_reduction": rel, "acc_diff_t4": dacc, "rule_changes": ok_c,
              "rule_accuracy": ok_a, "rule_met": ok_c and ok_a})
    open(safe(os.path.join(OUT, "report.md")), "w", encoding="utf-8").write("\n".join(md) + "\n")
    json.dump(J, open(safe(os.path.join(OUT, "report.json")), "w"), indent=1, default=float)
    np.savez_compressed(safe(os.path.join(OUT, "preds.npz")),
                        **{f"{k}_{s}_{w}": R[(k, s)][f"pred_{w}"] for k in KINDS for s in SEEDS for w in ("laptop", "t4")})
    print("\n".join(md))
    rav._guard_report(before)


if __name__ == "__main__":
    main()
