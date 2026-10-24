"""
repro_manifest.py -- reproducibility package for the paper (reviewer: "exact checkpoints, environment versions,
scripts and configurations for each reported result").

Writes repro/ (nothing else is touched):
  environment.json         Python / PyTorch / CUDA / cuDNN / GPU and package versions of THIS machine
  requirements_frozen.txt  pip freeze
  MANIFEST.md              for every result in the paper: section, script, exact command, report file(s),
                           checkpoint folder; SHA-256 of every report and checkpoint; missing files flagged
  checkpoints.csv          every checkpoint (*.pth) of the listed runs with size and SHA-256
  reports/<folder>/...     copies of all report .md / .json files (small; per-image unit files are skipped)
  configs/<folder>/<run>/  result.json and history.json of every run (training config, selected epoch, metrics)
  scripts/                 copies of every script listed below
  checkpoints_paper.zip    (only with --pack) the best_acc checkpoints of every model in the paper, for a
                           GitHub release asset

USAGE (inside New folder\\SpikingResformer-cbm, after all runs):
  python repro_manifest.py            # manifest, reports, configs, scripts, hashes
  python repro_manifest.py --pack     # + checkpoints_paper.zip
Then copy repro/ into the git repository (Research\\SpikingResformer) and push; upload checkpoints_paper.zip as a
release asset (it is too large for a normal commit).
"""
import argparse, csv, hashlib, json, os, platform, shutil, subprocess, sys, zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "repro")

# (paper item, script, command, result folder)
CLAIMS = [
    ("Table II main results, 3 seeds, 8 augmented views", "run_aug_views.py", "python run_aug_views.py", "aug_views"),
    ("Five-seed accuracy equivalence (Sec. V-A)", "equivalence_5seed.py", "python equivalence_5seed.py", "equivalence_5seed"),
    ("Calibration, all models (Table II ECE, Sec. V-C)", "calibration_all_models.py", "python calibration_all_models.py", "calibration_all"),
    ("Intervention with retrained heads (Fig. 2b)", "calibration_all_models.py", "python calibration_all_models.py", "calibration_all"),
    ("Spike order, time-shuffled GRU (Table III)", "run_aug_views.py", "python run_aug_views.py", "aug_views"),
    ("Spike order under live augmentation (Sec. V-B)", "live_aug_order_test.py", "python live_aug_order_test.py", "live_aug_order"),
    ("ANN with live augmentation (Sec. V-B)", "live_aug_ann.py", "python live_aug_ann.py", "live_aug_ann"),
    ("Fewer time steps T=3, T=2 (Sec. V-B)", "timesteps_test.py", "python timesteps_test.py", "timesteps"),
    ("Patched neuron reproduces SpikingJelly (Sec. III-A)", "hook_check.py", "python hook_check.py", "hook_check"),
    ("NEC sparse head, VLG-CBM protocol (Table IV, Fig. 2c)", "nec_sparse_head.py", "python nec_sparse_head.py", "nec_sparse"),
    ("Size-matched random-112 control (Table IV)", "nec_random112.py", "python nec_random112.py", "nec_random112"),
    ("True-attribute oracle at NEC 5 (Sec. V-E)", "nec_oracle.py", "python nec_oracle.py", "nec_oracle"),
    ("Concept-loss weight go/no-go (Table V)", "gonogo_step1.py", "python gonogo_step1.py; python gonogo_step1.py --seeds 3,4", "gonogo_step1"),
    ("Attention readout (Table V, last row)", "gonogo_step2.py", "python gonogo_step2.py --build-cache; python gonogo_step2.py", "gonogo_step2"),
    ("Analyses repeated on the improved model (Sec. V-E)", "improved_analyses.py", "python improved_analyses.py", "improved_analyses"),
    ("Attention x lambda_c factorial ablation", "ablation_att_lambda.py", "python ablation_att_lambda.py", "ablation_att_lambda"),
    ("Calibration detail, image-level concepts, faithfulness", "concept_evidence.py", "python concept_evidence.py", "concept_evidence"),
    ("Per-image stability, broadened", "stability_broad.py", "python stability_broad.py; python stability_broad.py --device cpu --n 300", "stability_broad"),
    ("Per-image stability, original (seed 0)", "stability_test.py", "python stability_test.py", "stability"),
    ("Energy: operation counts (Table II, Sec. V-F)", "energy_audit_v2.py", "python energy_audit_v2.py", "energy_audit_v2"),
    ("Energy: memory traffic (Sec. V-F)", "energy_memory_audit.py", "python energy_memory_audit.py", "energy_memory"),
    ("Energy: one precision (Sec. V-F)", "energy_precision.py", "python energy_precision.py", "energy_precision"),
    ("ResNet-50 with the improved recipe", "resnet50_improved.py", "python resnet50_improved.py --build-cache; python resnet50_improved.py", "resnet50_improved"),
]
SHARED = ["train_cbm.py", "paths.py", "run_seeds.py", "run_seeds_extra.py", "run_seeds_round3.py", "train_mlp_notime.py",
          "calibration_platt.py", "calibration_ece.py", "ablation_calibrated_head.py", "accuracy_equivalence.py",
          "anec5_gap_test.py", "models/cbm.py", "models/decoder_readout.py", "models/spikingresformer.py"]
PAPER_CKPT_DIRS = ["aug_views/runs", "gonogo_step1/runs", "gonogo_step2/runs", "live_aug_order/runs", "live_aug_ann/runs",
                   "timesteps/runs", "ablation_att_lambda", "resnet50_improved/runs"]
SKIP_DIRS = {"units", "runs", "nec", "cache", "ckpts", "platt", "ablation", "gpu", "cpu", "__pycache__"}


def sha(p, n=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(n), b""):
            h.update(b)
    return h.hexdigest()


def env():
    import numpy, scipy, sklearn, torch
    e = {"python": sys.version.split()[0], "platform": platform.platform(), "torch": torch.__version__,
         "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
         "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
         "numpy": numpy.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__}
    for mod in ("timm", "spikingjelly", "PIL", "torchvision"):
        try:
            m = __import__(mod); e[mod] = getattr(m, "__version__", "installed")
        except ImportError:
            e[mod] = None
    return e


def copy(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copy2(src, dst)


def main(a):
    os.makedirs(OUT, exist_ok=True)
    json.dump(env(), open(os.path.join(OUT, "environment.json"), "w"), indent=1)
    try:
        fr = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, timeout=120).stdout
        open(os.path.join(OUT, "requirements_frozen.txt"), "w").write(fr)
    except Exception as ex:                                          # noqa: BLE001
        print(f"[pip freeze] skipped: {ex}")
    md = ["# Reproducibility manifest", "", f"Environment: see `environment.json` ({json.load(open(os.path.join(OUT, 'environment.json')))['gpu']}).",
          "Data: CUB-200-2011 (`CUB_DIR`, see `paths.py`), 112 Koh et al. attributes (`process_attributes.py`), split by "
          "`train_cbm.make_train_val_split` (seed 20260825). Backbone: SpikingResformer-Ti ImageNet checkpoint (`SRF_CKPT_PATH`).", "",
          "| Paper item | Script | Command | Reports (SHA-256, first 12) |", "|---|---|---|---|"]
    for item, script, cmd, folder in CLAIMS:
        d = os.path.join(ROOT, folder)
        reps = []
        if os.path.isdir(d):
            for dp, dn, fn in os.walk(d):
                dn[:] = [x for x in dn if x not in SKIP_DIRS]
                for f in fn:
                    if f.endswith((".md", ".json")) and os.path.getsize(os.path.join(dp, f)) < 5_000_000:
                        p = os.path.join(dp, f); rel = os.path.relpath(p, ROOT)
                        copy(p, os.path.join(OUT, "reports", rel)); reps.append(f"`{rel}` ({sha(p)[:12]})")
        if os.path.isfile(os.path.join(ROOT, script)):
            copy(os.path.join(ROOT, script), os.path.join(OUT, "scripts", script))
        md.append(f"| {item} | `{script}`{'' if os.path.isfile(os.path.join(ROOT, script)) else ' **MISSING**'} | `{cmd}` | "
                  f"{'<br>'.join(reps) if reps else '**no report found**'} |")
    for s in SHARED:
        if os.path.isfile(os.path.join(ROOT, s)):
            copy(os.path.join(ROOT, s), os.path.join(OUT, "scripts", s))
    rows, pack = [], []
    for cd in PAPER_CKPT_DIRS:
        d = os.path.join(ROOT, cd)
        if not os.path.isdir(d):
            continue
        for dp, dn, fn in os.walk(d):
            for f in fn:
                p = os.path.join(dp, f); rel = os.path.relpath(p, ROOT)
                if f in ("result.json", "history.json"):
                    copy(p, os.path.join(OUT, "configs", rel))
                if f.endswith(".pth"):
                    rows.append([rel.replace("\\", "/"), os.path.getsize(p), sha(p)])
                    if f == "best_acc.pth":
                        pack.append((p, rel))
    with open(os.path.join(OUT, "checkpoints.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["path", "bytes", "sha256"]); w.writerows(rows)
    md += ["", f"Checkpoints: {len(rows)} files listed with SHA-256 in `checkpoints.csv`; run configurations "
           f"(`result.json`, `history.json`) in `configs/`. Selected checkpoints (best held-out class accuracy, "
           f"{len(pack)} files, {sum(os.path.getsize(p) for p, _ in pack) / 1e6:.0f} MB) "
           + ("are in `checkpoints_paper.zip`." if a.pack else "can be packed with `--pack`.")]
    if a.pack:
        with zipfile.ZipFile(os.path.join(OUT, "checkpoints_paper.zip"), "w", zipfile.ZIP_DEFLATED) as z:
            for p, rel in pack:
                z.write(p, rel)
    open(os.path.join(OUT, "MANIFEST.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", action="store_true")
    main(ap.parse_args())
