"""anytime_cbm.py -- Track 1 (CVPR plan): an ANYTIME spiking CBM on the cached CUB features.

IDEA
  The GRU decoder is causal: its hidden state after step t has seen only the spikes of steps 1..t, and the
  frozen backbone is causal in time too, so the cached per-step features x[:, :t] are exactly what a backbone
  stopped after t steps would produce. The existing GRU CBM is supervised ONLY at t = T = 4. Here the same
  architecture (same GRU, projection, concept layer and class head, shared across steps) is supervised at
  EVERY step, so that early steps already give usable concepts and classes, and an image can stop early
  (early exit) when the model is already confident.

VARIANTS (per-step loss weights w_t, t = 1..4; loss = sum_t w_t (lambda_c * BCE_t + CE_t) / sum_t w_t)
  final       (0, 0, 0, 1)  == the existing GRU recipe (sanity check: should reproduce aug_views GRU numbers)
  uniform     (1, 1, 1, 1)
  increasing  (1, 2, 3, 4)
  Everything else is run_aug_views.train_one unchanged: 8 cached augmented views (one drawn per image per
  epoch), AdamW 1e-3 / 1e-4, batch 32, 50 epochs, cosine LR, grad clip 5, concept dropout 0.25,
  lambda_c = 1, same seeds and RNG streams, held-out = the 899 images of make_train_val_split.

EPOCH SELECTION (fixed before running)
  rule "final": best held-out accuracy at t = 4.   rule "mean": best held-out accuracy averaged over t = 1..4.
  Headline rule: "final" for the final variant, "mean" for the anytime variants.
  Headline anytime variant: the one with the higher held-out mean-over-steps accuracy (mean over seeds),
  chosen on held-out data only; the test set is not used for any choice.

EARLY EXIT (T1.2)
  Exit at the first step whose max class probability >= tau (otherwise t = 4). Second rule: mean concept
  confidence mean_k |2 c_k - 1| >= tau. Operating point tau*: the threshold with the fewest mean steps on
  HELD-OUT whose held-out accuracy is at most 0.5 pt below the held-out t = 4 accuracy; then applied to test.

GATE G1 (pre-registered in EXPERIMENTS.md; checked on the headline anytime variant, 3 seeds, test set)
  (a) accuracy at t = 2 within 2.0 pt of the same model at t = 4   (static T = 2 baseline: -7.61)
  (b) early-exit operating point: <= 0.5 pt test accuracy loss AND <= 3.0 mean steps
  (c) accuracy at t = 4 not more than 1.0 pt below the existing GRU (58.60), i.e. >= 57.60
  PASS = (a) and (b) and (c).

STANDALONE: imports run_aug_views / run_seeds read-only; every write goes to anytime/ (or anytime_dry/);
existing files are fingerprinted before and checked after ("PROTECTED FILES UNCHANGED").

USAGE (repo root, project venv python, GPU):
  python anytime_cbm.py --dry-run     # 1 epoch, 5 batches, seed 0; writes only anytime_dry/
  python anytime_cbm.py               # full run (3 variants x 3 seeds), resumable per run
  python anytime_cbm.py --report      # rebuild anytime/report.md from finished runs
"""
import argparse, json, os, random, sys, time, warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_ROOT = os.path.join(ROOT, "anytime")
DRY = "--dry-run" in sys.argv
if DRY:
    OUT_ROOT = os.path.join(ROOT, "anytime_dry")

import run_aug_views as rav          # read-only reuse: view cache, eval caches, recipe constants, guard
import run_seeds as rs               # read-only reuse: CachedCBM (identical init), batching
from train_cbm import cosine_lr_schedule, DEVICE
from train_mlp_notime import _mean_auc, _mean_ece

rav.OUT_ROOT = OUT_ROOT              # redirect the write guard and the fingerprint exclusion IN MEMORY
T = rav.T_STEPS
SEEDS = (0, 1, 2)
LAMBDA_C = 1.0
VARIANTS = {"final": (0, 0, 0, 1), "uniform": (1, 1, 1, 1), "increasing": (1, 2, 3, 4)}
ANYTIME = ("uniform", "increasing")
RULES = ("final", "mean")
HEADLINE_RULE = {"final": "final", "uniform": "mean", "increasing": "mean"}
EXISTING_GRU_ACC = 58.60             # aug_views learned_decoder, ClassAcc-selected, mean of seeds 0-2
STATIC_T2_GAP = -7.61                # timesteps/: decoder retrained at T = 2, backbone frozen
TAUS = np.round(np.arange(0.0, 1.0001, 0.01), 2)
RUNS = os.path.join(OUT_ROOT, "runs")


def safe(p):
    return rav._safe_path(p)


def wjson(obj, p):
    with open(safe(p), "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)


# ============================================================================ model
class AnytimeCBM(nn.Module):
    """The existing GRU CBM (rs.CachedCBM 'learned_decoder', same modules, same init order), read out at
    every step: features_t = proj(GRU(x)[:, t]); concepts_t = cbl(features_t); logits_t = head(concepts_t).
    At t = T this is exactly TemporalDecoderReadout.forward_pooled."""

    def __init__(self, n_concepts):
        super().__init__()
        base = rs.CachedCBM("learned_decoder", n_concepts)
        self.gru, self.proj = base.decoder.gru, base.decoder.proj
        self.cbl, self.head = base.cbl, base.head

    def forward(self, x, concept_targets=None, p_drop=0.0):          # x [B, T, C]
        out, _ = self.gru(x)                                          # [B, T, H] (causal)
        cs = self.cbl(self.proj(out))                                 # [B, T, K]
        hi = cs
        if self.training and p_drop > 0.0 and concept_targets is not None:
            mask = (torch.rand_like(cs[:, 0]) < p_drop)[:, None, :].expand_as(cs)   # one mask per image
            hi = torch.where(mask, concept_targets[:, None, :].float().expand_as(cs), cs)
        return cs, self.head(hi)                                      # [B, T, K], [B, T, 200]

    def trainable_parameters(self):
        return [p for m in (self.gru, self.proj, self.cbl, self.head) for p in m.parameters()]


def step_loss(cs, logits, a, y, w):
    tot = 0.0
    for t in range(T):
        if w[t]:
            tot = tot + w[t] * (LAMBDA_C * F.binary_cross_entropy(cs[:, t], a)
                                + F.cross_entropy(logits[:, t], y))
    return tot / float(sum(w))


@torch.no_grad()
def outputs(model, x, bs=256):
    """x float32 numpy [N, T, C] -> concepts [T, N, K], class probs [T, N, 200] (numpy float32)."""
    model.eval()
    C, P = [], []
    for i in range(0, len(x), bs):
        xb = torch.from_numpy(np.ascontiguousarray(x[i:i + bs])).float().to(DEVICE)
        cs, lg = model(xb)
        C.append(cs.permute(1, 0, 2).cpu().numpy()); P.append(F.softmax(lg, -1).permute(1, 0, 2).cpu().numpy())
    return np.concatenate(C, 1), np.concatenate(P, 1)


def step_metrics(cs, probs, a, y, full=True):
    acc = [float((probs[t].argmax(1) == y).mean() * 100.0) for t in range(T)]
    if not full:
        return {"acc": acc}
    return {"acc": acc, "auc": [float(_mean_auc(cs[t], a)) for t in range(T)],
            "ece": [float(_mean_ece(cs[t], a)) for t in range(T)]}


# ============================================================================ training
def run_dir(v, s):
    return os.path.join(RUNS, f"{v}_seed{s}")


def is_done(v, s):
    return os.path.isfile(os.path.join(run_dir(v, s), "result.json"))


def train(v, seed, store, lab, held, n_concepts, epochs, max_batches=None):
    """Same RNG streams and order of operations as rav.train_one (so 'final' reproduces the existing runs)."""
    w = VARIANTS[v]
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    gen = torch.Generator().manual_seed(seed)
    vgen = torch.Generator().manual_seed(seed + rav.VIEW_DRAW_OFFSET)
    model = AnytimeCBM(n_concepts).to(DEVICE)
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=rav.LR, weight_decay=rav.WD)
    at = torch.from_numpy(lab[0]).float().to(DEVICE)
    yt = torch.from_numpy(lab[1]).long().to(DEVICE)
    hx, ha, hy = held
    best = {r: {"score": -1.0} for r in RULES}
    hist = {"epoch": [], "train_loss": [], "held_acc_per_step": [], "seconds": []}
    n, t0 = store.n, time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        cosine_lr_schedule(opt, epoch - 1, rav.EPOCHS, lr_max=rav.LR)
        vv = torch.randint(store.k, (n,), generator=vgen).numpy()
        xt = torch.from_numpy(store.gather(vv)).to(DEVICE).float()
        perm = torch.randperm(n, generator=gen).to(DEVICE)
        nb = n // rav.BATCH_SIZE if max_batches is None else min(max_batches, n // rav.BATCH_SIZE)
        losses = []
        for bi in range(nb):
            idx = perm[bi * rav.BATCH_SIZE:(bi + 1) * rav.BATCH_SIZE]
            opt.zero_grad()
            cs, lg = model(xt[idx], concept_targets=at[idx], p_drop=rav.CONCEPT_DROPOUT)
            loss = step_loss(cs, lg, at[idx], yt[idx], w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), max_norm=rav.GRAD_CLIP)
            opt.step()
            losses.append(loss.item())
        del xt
        hcs, hp = outputs(model, hx)
        acc = step_metrics(hcs, hp, ha, hy, full=False)["acc"]
        sc = {"final": acc[-1], "mean": float(np.mean(acc))}
        for r in RULES:
            if sc[r] > best[r]["score"]:
                best[r] = {"score": sc[r], "epoch": epoch, "held_acc_per_step": acc,
                           "state": {k: x.detach().cpu().clone() for k, x in model.state_dict().items()}}
        for k, val in (("epoch", epoch), ("train_loss", float(np.mean(losses))), ("held_acc_per_step", acc),
                       ("seconds", time.time() - t0)):
            hist[k].append(val)
        print(f"  {v} seed {seed} | Ep {epoch:2d}/{epochs} | loss {hist['train_loss'][-1]:.4f} | held-out acc "
              f"t1..t4 {' / '.join(f'{a:.1f}' for a in acc)} | {hist['seconds'][-1]/60:.1f} min")
    return model, best, hist


def finish(v, s, model, best, hist, held, test):
    rd = run_dir(v, s)
    res = {"variant": v, "weights": VARIANTS[v], "seed": s, "lambda_c": LAMBDA_C,
           "train_minutes": hist["seconds"][-1] / 60, "headline_rule": HEADLINE_RULE[v]}
    for r in RULES:
        model.load_state_dict(best[r]["state"])
        torch.save({"variant": v, "seed": s, "rule": r, "epoch": best[r]["epoch"], "model_state": best[r]["state"]},
                   safe(os.path.join(rd, f"best_{r}.pth")))
        hc, hp = outputs(model, held[0]); tc, tp = outputs(model, test[0])
        np.savez_compressed(safe(os.path.join(rd, f"outputs_{r}.npz")),
                            held_cs=hc.astype(np.float16), held_p=hp.astype(np.float16),
                            test_cs=tc.astype(np.float16), test_p=tp.astype(np.float16))
        res[r] = {"epoch": best[r]["epoch"], "held_acc_per_step": best[r]["held_acc_per_step"],
                  "test": step_metrics(tc, tp, test[1], test[2])}
    wjson(hist, os.path.join(rd, "history.json"))
    wjson(res, os.path.join(rd, "result.json"))                      # written last = run done
    h = res[HEADLINE_RULE[v]]["test"]
    print(f"  [Done] {v} seed {s} ({HEADLINE_RULE[v]}-selected): test acc t1..t4 "
          f"{' / '.join(f'{a:.2f}' for a in h['acc'])} | AUC t4 {h['auc'][-1]:.4f} | ECE t4 {h['ece'][-1]:.4f}")
    return res


# ============================================================================ early exit + report
def exit_curve(probs, cs, y, rule):
    """For each tau: (accuracy %, mean steps) when exiting at the first confident step."""
    conf = probs.max(-1) if rule == "maxprob" else np.abs(2.0 * cs.astype(np.float32) - 1.0).mean(-1)   # [T, N]
    pred = probs.argmax(-1)                                                                             # [T, N]
    out = []
    for tau in TAUS:
        ok = conf >= tau
        ok[-1] = True
        step = ok.argmax(0)                                                                             # first True
        p = pred[step, np.arange(len(y))]
        out.append((float((p == y).mean() * 100.0), float(step.mean() + 1)))
    return out


def operating_point(held_curve, held_t4_acc, test_curve):
    best = None
    for i, (acc, steps) in enumerate(held_curve):
        if acc >= held_t4_acc - 0.5 and (best is None or steps < held_curve[best][1]):
            best = i
    return {"tau": float(TAUS[best]), "held_acc": held_curve[best][0], "held_steps": held_curve[best][1],
            "test_acc": test_curve[best][0], "test_steps": test_curve[best][1]}


def labels(rows_all):
    out = {}
    for split in ("held_out", "test"):
        z = np.load(os.path.join(rav.EVAL_SRC["snn"][0], f"{split}.npz"))
        out[split] = (z["attrs"].astype(np.float32), z["cids"].astype(np.int64))
    return out


def ms(xs):
    return f"{np.mean(xs):.2f} ± {np.std(xs, ddof=1) if len(xs) > 1 else 0.0:.2f}"


def make_report(rows_all=None):
    rows_all = rows_all or rav.split_rows()
    lab = labels(rows_all)
    res = {(v, s): json.load(open(os.path.join(run_dir(v, s), "result.json"))) for v in VARIANTS for s in SEEDS
           if is_done(v, s)}
    if not res:
        print("[Report] no finished runs"); return
    md = ["# Anytime spiking CBM (Track 1): per-step supervision and early exit on CUB", "",
          f"Seeds {list(SEEDS)}; lambda_c = {LAMBDA_C}; same data, views, recipe as aug_views. Accuracy in %, "
          "mean ± std over seeds. t = number of backbone time steps used.", ""]
    md += ["## 1. Accuracy, concept AUC and ECE at each step (test, headline selection rule)", "",
           "| Variant | Rule | Seeds | acc t=1 | acc t=2 | acc t=3 | acc t=4 | t2 - t4 | AUC t=4 | ECE t=4 |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    J = {"per_variant": {}, "exit": {}, "gate": {}}
    for v in VARIANTS:
        r = HEADLINE_RULE[v]
        rs_ = [res[(v, s)] for s in SEEDS if (v, s) in res]
        if not rs_:
            continue
        A = np.array([x[r]["test"]["acc"] for x in rs_])
        auc = [x[r]["test"]["auc"][-1] for x in rs_]; ece = [x[r]["test"]["ece"][-1] for x in rs_]
        held_mean = float(np.mean([np.mean(x[r]["held_acc_per_step"]) for x in rs_]))
        J["per_variant"][v] = {"rule": r, "n": len(rs_), "acc_per_step": A.mean(0).tolist(),
                               "t2_minus_t4": float((A[:, 1] - A[:, 3]).mean()), "t4": float(A[:, 3].mean()),
                               "held_mean_over_steps": held_mean}
        md.append(f"| {v} {VARIANTS[v]} | {r} | {len(rs_)} | " + " | ".join(ms(A[:, t]) for t in range(T)) +
                  f" | {ms(A[:, 1] - A[:, 3])} | {np.mean(auc):.4f} | {np.mean(ece):.4f} |")
    md += ["", f"Reference: existing GRU (final-step only) {EXISTING_GRU_ACC:.2f}; static decoder retrained at T = 2 "
           f"is {STATIC_T2_GAP:+.2f} pt vs T = 4 (timesteps/). The 'final' row is a reproduction check of the existing "
           "recipe; its early steps were never trained, so they are expected to be poor.", ""]
    md += ["## 2. Early exit (test; tau chosen on held-out: fewest steps with <= 0.5 pt held-out loss vs t = 4)", "",
           "| Variant | Exit rule | tau (per seed) | Test acc t=4 | Test acc with exit | Loss (pt) | Mean steps | Steps saved |",
           "|---|---|---|---|---|---|---|---|"]
    for v in VARIANTS:
        r = HEADLINE_RULE[v]
        for rule in ("maxprob", "concepts"):
            ops, t4s = [], []
            for s in SEEDS:
                if (v, s) not in res:
                    continue
                z = np.load(os.path.join(run_dir(v, s), f"outputs_{r}.npz"))
                hp, hc, tp, tc = (z[k].astype(np.float32) for k in ("held_p", "held_cs", "test_p", "test_cs"))
                hy, ty = lab["held_out"][1], lab["test"][1]
                hc_ = exit_curve(hp, hc, hy, rule); tc_ = exit_curve(tp, tc, ty, rule)
                op = operating_point(hc_, float((hp[-1].argmax(1) == hy).mean() * 100), tc_)
                ops.append(op); t4s.append(float((tp[-1].argmax(1) == ty).mean() * 100))
                if rule == "maxprob":
                    wjson({"tau": TAUS.tolist(), "held": hc_, "test": tc_},
                          os.path.join(OUT_ROOT, "curves", f"{v}_seed{s}_{rule}.json"))
            if not ops:
                continue
            acc = [o["test_acc"] for o in ops]; st = [o["test_steps"] for o in ops]
            loss = [t - a for t, a in zip(t4s, acc)]
            J["exit"][f"{v}/{rule}"] = {"ops": ops, "t4": t4s, "loss_mean": float(np.mean(loss)),
                                        "steps_mean": float(np.mean(st))}
            taus = ", ".join("%.2f" % o["tau"] for o in ops)
            md.append(f"| {v} | {rule} | {taus} | {ms(t4s)} | {ms(acc)} | "
                      f"{np.mean(loss):+.2f} | {np.mean(st):.2f} | {100 * (1 - np.mean(st) / T):.0f}% |")
    # ---- gate G1
    cand = [v for v in ANYTIME if v in J["per_variant"] and J["per_variant"][v]["n"] == len(SEEDS)]
    md += ["", "## 3. Gate G1 (pre-registered)", ""]
    if cand:
        hv = max(cand, key=lambda v: J["per_variant"][v]["held_mean_over_steps"])
        pv, ex = J["per_variant"][hv], J["exit"].get(f"{hv}/maxprob")
        a = pv["t2_minus_t4"] >= -2.0
        b = ex is not None and ex["loss_mean"] <= 0.5 and ex["steps_mean"] <= 3.0
        c = pv["t4"] >= EXISTING_GRU_ACC - 1.0
        J["gate"] = {"variant": hv, "a": a, "b": b, "c": c, "pass": a and b and c}
        md += [f"Headline variant (chosen on held-out mean-over-steps accuracy): **{hv}**", "",
               f"- (a) t2 - t4 = {pv['t2_minus_t4']:+.2f} pt (need >= -2.0; static baseline {STATIC_T2_GAP:+.2f}): "
               f"**{'pass' if a else 'FAIL'}**",
               f"- (b) early exit (max prob): loss {ex['loss_mean']:+.2f} pt (need <= 0.5), mean steps "
               f"{ex['steps_mean']:.2f} (need <= 3.0): **{'pass' if b else 'FAIL'}**" if ex else "- (b) missing",
               f"- (c) t4 accuracy {pv['t4']:.2f} (need >= {EXISTING_GRU_ACC - 1.0:.2f}): **{'pass' if c else 'FAIL'}**",
               "", f"**G1: {'PASS' if (a and b and c) else 'FAIL'}**"]
    else:
        md.append("Not all anytime runs are finished; gate not evaluated.")
    if "final" in J["per_variant"]:
        md += ["", f"Reproduction check: 'final' variant t = 4 accuracy {J['per_variant']['final']['t4']:.2f} vs "
               f"existing GRU {EXISTING_GRU_ACC:.2f} (should agree within about 0.3 pt)."]
    open(safe(os.path.join(OUT_ROOT, "report.md")), "w", encoding="utf-8").write("\n".join(md) + "\n")
    wjson(J, os.path.join(OUT_ROOT, "report.json"))
    print("\n".join(md))


# ============================================================================ main
def main(args):
    os.makedirs(OUT_ROOT, exist_ok=True)
    if not args.report:
        sys.stdout = rav._Tee(os.path.join(OUT_ROOT, "log.txt"))
    print("=" * 72)
    print(f"  ANYTIME SPIKING CBM (Track 1)  [{time.strftime('%Y-%m-%d %H:%M:%S')}]  "
          f"{'dry-run' if DRY else 'report' if args.report else 'full run'}  device={DEVICE}")
    print("=" * 72)
    before = rav.fingerprint_protected()
    print(f"[Guard] fingerprinted {len(before)} existing files; writes confined to {OUT_ROOT}")
    rows_all = rav.split_rows()
    if args.report:
        make_report(rows_all); rav._guard_report(before); return
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    rav.require_cache()
    rows = rows_all["train_fit"]
    n_concepts = rav.n_concepts_of(rows)
    lab = rav.train_labels(rows)
    ev = rav.load_eval("snn", rows_all)
    held, test = ev["held_out"], ev["test"]
    held = (held[0].astype(np.float32), held[1].astype(np.float32), held[2].astype(np.int64))
    test = (test[0].astype(np.float32), test[1].astype(np.float32), test[2].astype(np.int64))
    store = rav.ViewStore("snn", [np.load(rav.view_path(0, "snn"), mmap_mode="r")] if DRY else None)
    seeds = (0,) if DRY else SEEDS
    variants = [v for v in (args.variants.split(",") if args.variants else VARIANTS)]
    for s in seeds:
        for v in variants:
            if is_done(v, s):
                print(f"[skip] {v} seed {s}: done"); continue
            print(f"\n[run] {v} {VARIANTS[v]} seed {s} -> {run_dir(v, s)}")
            model, best, hist = train(v, s, store, lab, held, n_concepts,
                                      epochs=1 if DRY else rav.EPOCHS, max_batches=5 if DRY else None)
            finish(v, s, model, best, hist, held, test)
    if not DRY:
        make_report(rows_all)
    rav._guard_report(before)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    p = argparse.ArgumentParser(description="Anytime spiking CBM: per-step supervision + early exit (CUB)")
    p.add_argument("--dry-run", action="store_true", help="1 epoch, 5 batches, seed 0 -> anytime_dry/")
    p.add_argument("--report", action="store_true", help="rebuild anytime/report.md from finished runs")
    p.add_argument("--variants", default="", help="comma list, default all: final,uniform,increasing")
    main(p.parse_args())
