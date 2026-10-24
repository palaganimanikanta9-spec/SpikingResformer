"""
resnet50_improved.py -- ResNet-50 (linear) given the SAME two upgrades as the improved spiking CBM.

WHY: ResNet-50 (linear head, 62.50%, 3 seeds) is the most accurate baseline in the paper, but it was trained with the
main recipe (lambda_c = 1, mean pooling). The improved models (gonogo_step2: lambda_c = 3 + 8-head attention readout)
raised the spiking CBM to 61.16% and ResNet-34 + MLP to 60.29%. A reviewer will ask whether ResNet-50 gains as much.

WHAT: exactly the gonogo_step2 recipe and code (AttCBM, training loop, NEC = 5 with random-112), with ResNet-50's
layer4 map [2048, 7 x 7] instead of ResNet-34's [512, 7 x 7]; then improved_analyses' protocols (calibration,
intervention, full NEC curve) on the same models. Seeds 0-4. ResNet-50 keeps its linear head (252 k trainable
parameters + 16,392 for the readout), as in the paper's ResNet-50 row; it is NOT capacity-matched.

CACHE: ResNet-50 layer4 maps for the 8 train views and the EVAL_TF splits, float16, ~10.6 GB, written next to the
existing spatial cache (spatial_cache/*_r50.npy) and checked against the existing pooled ResNet-50 caches.

USAGE (inside New folder\\SpikingResformer-cbm, GPU):
  python resnet50_improved.py --build-cache     # ~25-35 min, resumable
  python resnet50_improved.py                   # 5 seeds + analyses + report, resumable
  python resnet50_improved.py --report
"""
import argparse, json, os, sys, time, warnings

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

import numpy as np
import torch

import gonogo_step2 as g2
import improved_analyses as ia
import run_aug_views as rav
import run_seeds_round3 as r3
import nec_sparse_head as nsh
from train_cbm import DEVICE

KIND = "ann50_linear"
OUT = os.path.join(ROOT, "resnet50_improved")
C50 = 2048

# ---- point gonogo_step2 / improved_analyses at ResNet-50 (in memory only) -------------------------------------------
g2.OUT = OUT
g2.LABEL[KIND] = "ResNet-50 (linear) + attention"
ia.OUT = OUT
ia.LABEL[KIND] = "ResNet-50 (linear) + attention"
_feats_init = g2.Feats.__init__


def _feats(self, kind):
    _feats_init(self, kind)
    if kind == KIND:
        self.bk = "r50"


g2.Feats.__init__ = _feats
_att_init = g2.AttCBM.__init__


def _att(self, kind, n_concepts):
    if kind == KIND:
        torch.nn.Module.__init__(self)
        self.kind = kind
        self.inner = r3.make_model(kind, n_concepts)
        self.att = g2.AttPool(C50)
    else:
        _att_init(self, kind, n_concepts)


g2.AttCBM.__init__ = _att


def build_cache():
    rows_all = rav.split_rows()
    rows_tr = rows_all["train_fit"]
    if not os.path.isfile(rav.PARAMS_PATH):
        raise SystemExit(f"[Stop] {rav.PARAMS_PATH} not found: run inside New folder\\SpikingResformer-cbm.")
    p = rav.load_or_draw_params(rows_tr, write=False)
    net = r3._resnet(50)[0]
    grab = {}
    net.layer4.register_forward_hook(lambda m, i, o: grab.__setitem__("l4", o))
    jobs = [(f"view{k}", rows_tr, p, k) for k in range(rav.K_VIEWS)] + \
           [(s, rows_all[s], None, 0) for s in ("train_fit", "held_out", "test")]
    for name, rows, pp, k in jobs:
        done = os.path.join(g2.CACHE, f"{name}_r50.done.json")
        if os.path.isfile(done):
            print(f"[Cache r50] {name}: done earlier, skipped"); continue
        n = len(rows)
        mm = np.lib.format.open_memmap(g2._guard(g2.cpath(name, "r50")), mode="w+", dtype=np.float16, shape=(n, C50, 49))
        loader = torch.utils.data.DataLoader(rav.ViewDataset(rows, pp, k), batch_size=32, shuffle=False, num_workers=0)
        t0 = time.time()
        with torch.no_grad():
            for imgs, idx in loader:
                idx = idx.numpy()
                net(imgs.to(DEVICE))
                mm[idx[0]:idx[-1] + 1] = grab["l4"].reshape(len(idx), C50, 49).half().cpu().numpy()
        mm.flush()
        m = 64
        mean = np.asarray(mm[:m]).astype(np.float32).mean(-1)
        if name.startswith("view"):
            ref = np.load(rav.view_path(int(name[4:]), "r50"), mmap_mode="r")[:m].astype(np.float32)
        else:
            d, key = rav.EVAL_SRC["r50"]; ref = np.load(os.path.join(d, f"{name}.npz"))[key][:m].astype(np.float32)
        rel = float(np.abs(mean - ref).max() / (np.abs(ref).max() + 1e-9))
        ok = rel < 5e-3
        json.dump({"n": n, "seconds": time.time() - t0, "max_rel": rel, "ok": ok}, open(g2._guard(done), "w"))
        print(f"[Cache r50] {name}: {n} images, {time.time() - t0:.0f} s, check max_rel {rel:.2e} ok {ok}"
              + ("" if ok else "  <-- WARNING: stop and report"))


def boot(d):
    rng = np.random.default_rng(20260826); n = len(d)
    m = np.concatenate([d[rng.integers(0, n, size=(1000, n))].mean(1) for _ in range(10)])
    return [float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def report(seeds):
    cids = np.load(os.path.join(rav.rs.CACHE_DIR, "test.npz"))["cids"]
    corr = lambda p: np.load(p)["pred"] == cids
    imp = [corr(os.path.join(g2.run_dir(KIND, s), "test_outputs_acc.npz")) for s in seeds]
    base = [corr(os.path.join(rav.RUNS_DIR, f"{KIND}_seed{s}", "test_outputs_acc.npz")) for s in (0, 1, 2)]
    snn = [corr(os.path.join(ROOT, "gonogo_step2", "runs", f"learned_decoder_seed{s}", "test_outputs_acc.npz")) for s in seeds]
    U = [json.load(open(os.path.join(OUT, "units", f"{KIND}_seed{s}.json"))) for s in seeds]
    acc = lambda L: float(np.mean([c.mean() * 100 for c in L]))
    gain = boot((np.array(imp[:3], float) - np.array(base, float)).mean(0) * 100)
    snn_gap = boot((np.array(snn, float) - np.array(imp, float)).mean(0) * 100)
    vs_rand = boot(np.mean([np.array(u["C"]["trained"]["test_correct5"], float) -
                            np.array(u["C"]["random112"]["test_correct5"], float) for u in U], 0) * 100)
    m = lambda key: float(np.mean([key(u) for u in U]))
    J = {"seeds": list(seeds), "base_acc_seeds012": acc(base), "improved_acc": acc(imp),
         "improved_acc_seeds012": acc(imp[:3]), "gain_seeds012": gain, "snn_improved_acc": acc(snn),
         "snn_minus_r50_improved": snn_gap, "concepts_minus_random112_nec5": vs_rand,
         "auc": m(lambda u: u["A"]["auc"]), "ece_raw": m(lambda u: u["A"]["ece_raw"]), "ece_cal": m(lambda u: u["A"]["ece_cal"]),
         "icrc25_raw": m(lambda u: u["B"]["raw"]["icrc"]["0.25"]),
         "icrc25_cal": m(lambda u: u["B"]["per_concept_platt"]["icrc"]["0.25"]),
         "anec5": m(lambda u: u["C"]["trained"]["5"]), "anec5_random": m(lambda u: u["C"]["random112"]["5"]),
         "anec_avg": m(lambda u: np.mean([u["C"]["trained"][str(k)] for k in nsh.NEC_TARGETS])),
         "anec_avg_random": m(lambda u: np.mean([u["C"]["random112"][str(k)] for k in nsh.NEC_TARGETS]))}
    f = lambda g: f"{g[0]:+.2f} [{g[1]:+.2f}, {g[2]:+.2f}]"
    md = ["# ResNet-50 (linear) with the improved recipe (lambda_c = 3 + attention readout)", "",
          "| | Value |", "|---|---|",
          f"| ResNet-50 main recipe (seeds 0-2) | {J['base_acc_seeds012']:.2f}% |",
          f"| ResNet-50 improved (seeds 0-4) | {J['improved_acc']:.2f}% |",
          f"| Gain on seeds 0-2 (paired, 95% CI) | {f(gain)} |",
          f"| SNN improved (seeds 0-4) | {J['snn_improved_acc']:.2f}% |",
          f"| SNN - ResNet-50, both improved (95% CI) | {f(snn_gap)} |",
          f"| Concept AUC / ECE raw -> calibrated | {J['auc']:.4f} / {J['ece_raw']:.4f} -> {J['ece_cal']:.4f} |",
          f"| ICRC@25% raw -> calibrated head | {J['icrc25_raw']:.2f} -> {J['icrc25_cal']:.2f} |",
          f"| ANEC-5 trained vs random-112 (gap, 95% CI) | {J['anec5']:.2f} vs {J['anec5_random']:.2f} ({f(vs_rand)}) |",
          f"| ANEC-avg trained vs random-112 | {J['anec_avg']:.2f} vs {J['anec_avg_random']:.2f} |", "",
          "ResNet-50 keeps its linear head (not capacity-matched to the 1.97 M budget of the SNN and ResNet-34 + MLP)."]
    open(g2._guard(os.path.join(OUT, "report.md")), "w", encoding="utf-8").write("\n".join(md) + "\n")
    json.dump(J, open(g2._guard(os.path.join(OUT, "report.json")), "w"), indent=1)
    print("\n".join(md))


def main(a):
    os.makedirs(OUT, exist_ok=True)
    if a.build_cache:
        build_cache(); return
    seeds = g2.SEEDS
    if not a.report:
        rows_all = rav.split_rows()
        n_concepts = rav.n_concepts_of(rows_all["train_fit"])
        lab = rav.train_labels(rows_all["train_fit"])
        sp = {}
        for s in ("held_out", "test"):
            z = np.load(os.path.join(rav.rs.CACHE_DIR, f"{s}.npz")); sp[s] = (z["attrs"], z["cids"])
        fe = g2.Feats(KIND)
        held = (fe.split("held_out"),) + sp["held_out"]
        test = (fe.split("test"),) + sp["test"]
        for s in seeds:
            g2.train(KIND, s, lab, held, test, n_concepts)
        ia_lab = ia.labels()
        for s in seeds:
            ia.unit(KIND, s, ia_lab, n_concepts)          # calibration, intervention, full NEC curve (incl. NEC 5)
    report(seeds)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-cache", action="store_true")
    ap.add_argument("--report", action="store_true")
    main(ap.parse_args())
