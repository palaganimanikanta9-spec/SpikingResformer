# EXPERIMENTS.md: Registry, Gates, Status

Companion to `CVPR_PLAN.md`. One row per experiment. **Pre-registered rules:** decision thresholds below were written before running anything new; do not edit them after seeing results (add a dated note instead). Status values: `todo`, `running`, `done`, `killed`, `blocked`.

Conventions (from the project's `CLAUDE.md`): each experiment is a standalone script with its own output folder, a write guard, and a "protected files unchanged" check; never overwrite existing checkpoints or reports; epochs selected on held-out class accuracy (concept AUC as a second rule); official test split for final numbers only; reuse `train_cbm.make_train_val_split` (seed 20260825); report negative results.

Default evaluation protocol for every model/dataset: test accuracy, concept AUC, raw ECE and per-concept-Platt ECE, intervention curve (class-level), NEC-5 trained vs random-112, 3 seeds minimum (5 for headline models), paired bootstrap 10,000 resamples, TOST equivalence margin 1 pt.

---

## Track 1: Anytime Spiking CBM (core method)  [KILLED at G1, 2026-10-31]

**Outcome (reported by P. Manikanta, laptop GPU):** G1 FAILED on both criteria: step-2 accuracy is ~6 pt below step 4 (needed within 2); early exit saves 13% of steps (needed 25%). The reproduction check matched 58.60 exactly, so the code is correct. Cause: the frozen backbone was pretrained at T=4, so early-step features are weak. Per the pre-registered rule, the method claim is dropped. Report it in the supplement as a negative result. A possible rescue (train the backbone with per-step loss, i.e. T3 + T1 combined) is high-cost and not planned unless GPU hours allow after T2/T5.

*(Original design kept below for the record.)*

**Idea [hypothesis].** The GRU is causal, so the hidden state after step t can emit concepts and class logits using only spikes of steps 1..t. Train with a loss at every step (weighted, like TET-style temporal losses) so early steps are accurate. At test time, stop at the first step whose confidence passes a threshold. Because the frozen backbone is causal in time, running the first t steps is exactly the first t steps of the T=4 run (already verified in `timesteps/`).

| ID | Experiment | Script (new) | Output folder | Status |
|---|---|---|---|---|
| T1.1 | Per-step losses on cached CUB features: concept BCE + class CE at t=1..4, weights w_t (try uniform and increasing). Report accuracy/AUC/ECE per t vs the static decoder trained at that T | `anytime_cbm.py` | `anytime/` | todo |
| T1.2 | Early exit: exit rule on max class probability and on concept-confidence; sweep threshold; accuracy vs mean steps curve (3 seeds) | `anytime_cbm.py` (eval mode) | `anytime/` | todo |
| T1.3 | Fair ANN comparison: ANN CBM has no time axis. Compare against (a) full ANN, (b) shallower ANN with an intermediate-exit head (ResNet-18/34 truncations), at matched compute. Prevents "ANNs can early-exit too" | `anytime_ann_exit.py` | `anytime/` | todo |
| T1.4 | Dynamic-T energy: expected backbone energy and memory traffic for the measured exit-step distribution; recompute DRAM break-even with `energy_memory_reduction` logic | `anytime_energy.py` | `anytime/` | todo |
| T1.5 | Ablations: shared vs per-step heads; GRU vs attention readout; with/without temporal loss on final-step accuracy | `anytime_cbm.py` | `anytime/` | todo |

**Gate G1 (Nov 3):** PASS if, on CUB with 3 seeds, (a) per-step-trained model at t=2 is within 2.0 pt of its own t=4 accuracy (static baseline: -7.61), **and** (b) the early-exit operating point with <=0.5 pt accuracy loss uses <=3.0 mean steps (>=25% fewer backbone steps), **and** (c) final-step (t=4) accuracy is not more than 1.0 pt below the existing GRU (58.60). FAIL otherwise: drop the method claim, report the experiment as a negative result in the supplement.

---

## Track 2: Generality across datasets  [P0]

| ID | Experiment | Notes | Status |
|---|---|---|---|
| T2.0 | Measure feature-extraction speed on Kaggle (images/s at batch size 64); decide AwA2 subset size and number of views | Fill in `Compute log` below | todo |
| T2.1 | Prepare AwA2 (50 classes, 85 attributes): loader, class-level attribute matrix, train/val/test split with fixed seed, held-out calibration split | `prepare_awa2.py` | script written 2026-11-01, tested on CPU with fake data (split, no overlap, verify OK); **DONE on Kaggle 2026-11-01**: 14,209 images (7,815 train_fit / 1,420 held_out / 4,974 test), 50 classes, 85 attributes, `--per-class 300` (smallest classes: mole 100, blue+whale 174). `--verify` took 2,750 s (46 min) because it opens every file on the mounted dataset: do not use `--verify` again on a GPU session |
| T2.2 | Extract frozen SpikingResformer-Ti spike features (per time step) and ResNet-34 features, same views for both | `extract_features_awa2.py` | script written 2026-11-01; CPU wiring test on fake data OK (shapes, dtypes, no NaN, resumable). **Extraction ran on the Kaggle T4** (4 views; the re-run printed "skip" for eval_held_out, eval_test and views 0-3, so the first run finished; its images/s are in `awa2_data/cache/cache_meta.json`, not yet read). `--wiring-check` on the T4: corr 0.84-0.87, same as CPU = SNN numerics differ across machines (see Results log), not a bug. Features live only in the session's `/kaggle/working/awa2_data` until saved/downloaded |
| T2.3 | Base SNN+GRU vs ResNet-34+MLP, 3 seeds, full protocol | `awa2_cbm.py` (written 2026-11-01; tested on synthetic features: models learn, param matching within 0.01%, report builds; NOT yet run on the real AwA2 features). 4 models: SNN+GRU, ResNet-34+MLP (param-matched), SNN linear, ResNet-34 linear; 3 seeds; same recipe as CUB aug_views | **DONE 2026-11-01** (results in the Results log; T2.4 improved model + NEC-5 still to do) |
| T2.4 | Improved (lambda_c=3 + attention) and anytime (T1) models on AwA2, 3 seeds | | todo |
| T2.5 | Optional third dataset (smaller concept set, e.g. a subset of a dataset with attribute labels) | only if T2.1-T2.4 finished by Nov 5 | todo |

**Gate G2 (Nov 5):** PASS if on the second dataset the improved SNN is within 1.0 pt of the matched ANN (paired CI lower bound > -1 or point estimate >= ANN) **and** its concepts beat the random-layer baseline at NEC-5 (CI > 0). Partial pass (accuracy yes, concepts no, or vice versa) = report both honestly, claim only what passed. FAIL: narrow claims to CUB.

---

### T2.4 pre-registration (written 2026-11-01 BEFORE any improved-model run on AwA2; do not edit after seeing results)

**What is run** (`awa2_improved.py`, needs a spatial feature cache built once on a GPU: SNN 14x14 spike maps bit-packed, ResNet-34 layer4 7x7 maps; ~9 GB): the CUB "improved" recipe from `gonogo_step1/2` on AwA2: joint loss 3 x BCE + CE (lambda_c = 3), 8-head attention pooling over spatial positions (zero-initialised = mean pooling), same GRU / MLP decoders, concept layer and head, same views, optimiser and epochs as T2.3, epoch chosen on held-out class accuracy, **seeds 0-4**, parameter-matched ANN (matched including the attention parameters, +-0.5%).
Configs: `snn_att`, `ann_att` (the improved models, required); `snn_mean`, `ann_mean` (same lambda_c = 3, attention off; controls for the attention gain, run if GPU time allows).

**Gate G2 (fixed wording; evaluated on the improved models only):**
- (G2a) accuracy: SNN+att minus ResNet-34+att, paired bootstrap over test images, pooled over seeds: **95% CI lower bound > -1.0 pt OR point estimate >= 0**.
- (G2b) concepts: with the VLG-CBM sparse final layer at NEC = 5, SNN+att trained concepts minus a size-matched random layer (85 random directions of the same features), paired bootstrap, **95% CI lower bound > 0**.
- **G2 = PASS iff (G2a) and (G2b).** Partial pass: report each half and claim only what passed. FAIL: narrow claims to CUB.

**Secondary (descriptive; not claimable unless the CI excludes 0):** attention gain (snn_att - snn_mean) and ANN gain; ANN+att NEC-5 vs random; accuracy of every config; concept AUC and ECE raw/Platt; base-recipe equal-size time-averaged MLP control (`awa2_cbm.py`, kind `snn_mlp_avg`): SNN+GRU minus SNN-mean+MLP with the same 1.9M parameters is the only comparison that supports a statement about spike timing on AwA2.

**Interpretation notes fixed in advance:** AwA2 attributes are class-level, so concept AUC is expected to be near 1 for any model that identifies the class; AUC alone is not evidence of good concepts, only NEC-5 vs random is. The AwA2 images are extracted on one machine (Kaggle T4); SNN spike features are not reproducible across machines (see the 2026-11-01 wiring finding), so SNN and ANN features of one comparison must always come from the same session type.

## Track 3: Partial backbone fine-tuning  [P1, gated]

| ID | Experiment | Status |
|---|---|---|
| T3.0 | Cost probe: unfreeze last stage of SpikingResformer-Ti (surrogate-gradient training, T=4), 1 epoch on CUB, measure time and memory. Same for ResNet-34 last stage | todo |
| T3.1 | If affordable: 3 seeds each, SNN-CBM vs ResNet-34-CBM, same budget, lower LR for backbone, CBM losses as before | todo |
| T3.2 | Report accuracy gain vs frozen, and whether the SNN-vs-ANN comparison and the timing result still hold | todo |

**Go/no-go (Nov 3):** go only if the projected cost of T3.1 (both models, 3 seeds) fits inside the remaining GPU budget **after** T1 and T2 are covered. Otherwise `killed`, listed as future work. (The existing draft already lists fine-tuning as a limitation.)

---

## Track 4: Concept validity and insight  [P0]

| ID | Experiment | Script | Status |
|---|---|---|---|
| T4.1 | Train concepts on CUB per-image attribute labels (`image_attribute_labels.txt`, with certainty weighting), same CBM; report per-image concept AUC (current 0.744), accuracy, class-level AUC | `perimage_concepts.py` | todo |
| T4.2 | Per-image intervention: correct a fraction of concepts with per-image values; check if accuracy now rises (currently ~0 pt at 25%) | `perimage_concepts.py` | todo |
| T4.3 | Concept emergence over time: per-step probes on cached features; group concepts by CUB attribute type (color, shape, pattern, size); plot when each group reaches its final AUC | `concept_emergence.py` | todo |
| T4.4 | Re-run `concept_evidence.py` on GPU with the improved model (paper TODO) | existing | todo |

**Rule:** T4.1/T4.2 are reported either way. A positive per-image result upgrades the interpretability claim; a negative one stays in Limitations. T4.3 is an insight figure; include only if the pattern is clear (e.g. color earlier than shape), otherwise supplement.

---

## Track 5: Reliability and stability  [P0]

| ID | Experiment | Script | Status |
|---|---|---|---|
| T5.1 | Noise-averaging fix: k in {1, 4, 8} passes at 1e-6 noise (and a second noise level); changed-prediction rate and accuracy | `stability_avg.py` | todo |
| T5.2 | Stability on the **improved** model, all seeds (paper limitation) | `stability_broad.py` (existing, extend) | todo |
| T5.3 | Temporal-variance uncertainty: use variance of per-step concept/class probabilities as confidence; selective-prediction curve (risk vs coverage) vs max-probability | `temporal_uncertainty.py` | todo |
| T5.4 | Explain flips: for images with changed predictions, measure the fraction of neurons within epsilon of threshold; correlate with flip rate | `threshold_proximity.py` | todo |

**Rule:** T5.3 is a claim only if its risk-coverage curve beats max-probability with a paired CI over seeds; otherwise report as no gain.

### T5.1 outcome (reported by P. Manikanta, 2026-11-01) and T5.6 pre-registration

**T5.1 main test FAILED its pre-registered rule.** Spiking model averaged over 4 noisy passes 66.12% vs ResNet-34 averaged over 4 normal augmented copies (flip, zoom) 66.30%: difference -0.19 [-1.10, +0.71]. So noise averaging is ordinary test-time augmentation, not spike-specific. **No claim.**

**Exploratory observation (post hoc, NOT claimable):** with the SAME 4 augmented copies for both models, spiking 69.25% vs ResNet-34 66.30%, +2.95 [+2.04, +3.85], same sign over 5 seeds; gain from augmentation about 8 pt (SNN) vs 6 pt (ResNet-34); main model +1.25. Caveats written down before the confirmation run: (1) the large gains for both models (single pass 61.16 / 60.29 -> 69 / 66) probably come largely from matching the training-time augmentation at test time (heads were trained on augmented views, single-pass evaluation uses EVAL_TF), i.e. a train/test mismatch, so single-pass numbers stay the paper's headline; (2) the 5,794 test images were already used to find this pattern, so a repeat on the same images is a weak confirmation; (3) compute per prediction scales with the number of passes for BOTH models, so the energy ratio per pass is unchanged and memory traffic still counts against the SNN.

**T5.6 confirmation (rule fixed BEFORE running; do not edit after seeing results):**
- Models: improved recipe, SNN+GRU+attention vs ResNet-34+MLP+attention, the existing 5 seeds, no retraining.
- Procedure: probabilities averaged over k in {1, 2, 4, 8} augmented copies of every test image, TRAIN_TF with NEW augmentation seeds (none of the copies used so far), the identical augmented image fed to both models. Run k = 8 with two different augmentation seed sets.
- **Primary success rule:** at k = 8, SNN minus ResNet-34 accuracy has the 95% CI lower bound > 0 (paired bootstrap over test images, 10,000 resamples) pooled over seeds AND for each of the 5 seeds, for BOTH augmentation seed sets.
- Secondary, descriptive only: the accuracy-vs-k curves, and the difference in gains (k = 1 -> 8) between SNN and ResNet-34 with CI.
- If the primary rule passes: claim only "at equal numbers of test-time passes the spiking CBM is more accurate on CUB (improved recipe)". If it fails: no claim, supplement only.
- Independent replication (strongly preferred before the paper states it): the same rule on AwA2 with its own freshly extracted augmented eval copies of held_out/test; its rule must be written down before the AwA2 numbers are looked at. Cost: about 4,974 x 8 SNN forward passes (~13 min on a T4 at 50 img/s).
- Estimated cost of the CUB confirmation: about 1 GPU hour (reported by P. Manikanta).

---

## Track 6: Rigor and baselines  [P1]

| ID | Experiment | Script | Status |
|---|---|---|---|
| T6.1 | ResNet-50 with the improved recipe (lambda_c=3 + attention), 5 seeds | `resnet50_improved.py` (exists) | todo |
| T6.2 | Live-augmentation ANN: more seeds (existing ANN live run is noisy: 56.01 / 58.73 / 59.51) | `live_aug_ann.py` (exists) | todo |
| T6.3 | One additional CBM baseline on the same frozen features (e.g. sequential CBM already exists; add one more such as a concept-embedding-style head) | `extra_baseline.py` | todo |
| T6.4 | 4-bit membrane accuracy (energy analysis assumes it could reach DRAM parity) | `membrane_quant.py` | todo |
| T6.5 | Re-run `ablation_att_lambda.py` on GPU (paper TODO) | existing | todo |

---

## Track 7: Paper  [P0]

| ID | Task | Owner | Status |
|---|---|---|---|
| T7.1 | CVPR 2027 template, 8-page body, anonymous | | todo |
| T7.2 | Move lambda sweep, per-seed, NEC details, stability tables to supplement | | todo |
| T7.3 | Figures: Fig 1 method; accuracy-vs-steps (anytime); energy vs DRAM cost with dynamic T; concept emergence; risk-coverage | | todo |
| T7.4 | Number audit #1 (every number vs report), Nov 9 | | todo |
| T7.5 | Abstract + title for Nov 10 registration | | todo |
| T7.6 | Anonymization sweep (names, institution, repo URL, PDF metadata, supplement) | | todo |
| T7.7 | Number audit #2 by a different person, Nov 14 | | todo |
| T7.8 | Check OpenReview profiles, reviewer duty, LLM-use policy | | todo |

---

## Compute log (fill as measured)

| Date | Platform | Job | Measured time | Notes |
|---|---|---|---|---|
| 2026-10-31 | this laptop, CPU only | `train_cbm.py --dry-run --readout learned_decoder` (1 batch) | passed (loss 6.0022, finite) | Pipeline valid; real runs go to Kaggle. See `COMPUTE.md` |
| 2026-11-01 | Kaggle, Tesla T4 (2 x 15 GB listed; code uses one), torch 2.11.0+cu128 | `train_cbm.py --readout learned_decoder --epochs 1` (live backbone, 5,095 train images, batch 32) | 2.6 min training, 162 s incl. startup (~33 img/s end to end) | Full 50-epoch live run would be ~2.2 h; cached-feature heads are far cheaper. `--dry-run` SUCCESS |
| | | CUB cached-feature head training (s/epoch) | | |
| 2026-11-01 | Kaggle T4 | AwA2 feature extraction, SpikingResformer-Ti T=4, batch 64, 4 workers | 50-52 img/s (backbone forward only); ~45 img/s end to end | 6,394 eval images + 4 views x 7,815 = 37,654 forward passes, about 13 min in total |
| 2026-11-01 | Kaggle T4 | AwA2 feature extraction, ResNet-34, same batches | 630-754 img/s (forward only) | ~13x faster than the SNN; both run on the same augmented batch, so SNN speed sets the total |
| | | T3 probe: 1 epoch last-stage fine-tune (SNN / ResNet-34) | | |

## Results log (append, dated; do not edit past rows)

| Date | ID | Result | Gate effect |
|---|---|---|---|
| 2026-10-24 | T6.5 (done earlier) | `ablation_att_lambda/report.md` (3 seeds). SNN accuracy: attention gives +3.2 to +5.2 pt at every lambda_c (lc=1: 58.60 -> 61.84; lc=3: 57.70 -> 61.68). lambda_c mostly controls concept fidelity: mean-pool NEC-5 minus random-112 goes -1.39 (lc=1) -> +3.97 (lc=3); with attention +1.06 -> +4.80. Interaction attention x lc=3: +0.74 [-0.09, +1.56] (not significant). SNN minus ResNet-34 with attention: +0.68 (lc=1), +1.46 [+0.40, +2.51] (lc=3, 3 seeds) | **Paper text must change:** accuracy gain is from attention, not from lc=3; lc=3 buys concept fidelity at ~1 pt accuracy cost in mean-pool. Use 5-seed SNN-ANN gap (+0.87 [-0.10, +1.85], not significant), not the 3-seed +1.46 |
| 2026-10-31 | T1 | G1 FAILED (step 2 is ~6 pt below step 4; early exit saves 13% of steps). Reproduction matched 58.60 | Method claim dropped; T1 killed |
| 2026-11-01 | T1 (code + report review) | Script and report received (`project\SpikingResformer-cbm\anytime_cbm.py`, `anytime\report.md/json`) and read in full. **No bug found.** GRU is unidirectional (causal); loss applied at every step per `w_t`; concept-dropout mask shared across steps; exit tau chosen on held-out only; reproduction `final` variant = 58.60 exactly. Test accuracy t=1..4 (3 seeds): uniform 32.5 / 52.1 / 56.5 / 58.1; increasing 29.4 / 51.9 / 57.4 / 59.0; final-only 3.4 / 30.9 / 53.0 / 58.6. G1 on headline variant (uniform): (a) t2-t4 = -6.01 FAIL; (b) exit loss +0.28 but 3.49 mean steps FAIL; (c) 58.07 pass. Same verdict with `increasing` (t2-t4 -7.06, 3.36 steps). Best exit: increasing/maxprob, 16% steps saved at -0.38 pt. Context: static decoders retrained at T=2 / T=3 reached 50.99 / 56.26, so one anytime model (52.1 / 56.5) matches the separately trained ones within ~1 pt without losing t=4 accuracy; this is an observation, not a gate pass | G1 FAIL confirmed; T1 stays killed. Supplement: report as negative result plus the "one model replaces three static ones" observation. Do not retune thresholds or weights |
| 2026-10-24 (reported 10-31) | T5.2 | Improved model: ~35% of test images change predicted class under tiny noise, vs ~0.1% for ResNet-34 (reported; verify against `stability_broad/report.md` before quoting) | Reliability is now the main negative finding and the most important thing to fix or explain (T5) |

| 2026-11-01 | T2.1/T2.2 (scripts) | `prepare_awa2.py` and `extract_features_awa2.py` written. CPU wiring test on a 4-class fake dataset passes. **Wiring check against the existing CUB cache on CPU: per-image correlation 0.84-0.88 (mean 0.874, 16 images).** Not a bug: re-running the same images with 1e-6 input noise gives 0.91 against my own clean run, i.e. the spike-threshold sensitivity the paper reports; same code run twice is bit-identical. CPU speed 0.7 img/s (SNN), so AwA2 extraction must run on GPU | Extraction stays blocked until the Kaggle `--wiring-check` on GPU (expect > 0.99) and the real timing numbers are in |
| 2026-11-01 | Kaggle upload | Dataset creation failed with "Directory already exists: IEEE_Paper_LaTeX_Overleaf": `paper/` contained both that folder and `IEEE_Paper_LaTeX_Overleaf.zip`, and Kaggle unzips archives on upload. Removed the zip from the upload folder; made `kaggle_upload\srf-cbm-code_fixed.zip` (696 entries, no nested archives) | Upload the fixed zip / clean folder |

| 2026-11-01 | Kaggle first run (T4, 15 GB x2) | Bootstrap cell worked (datasets found under `/kaggle/input/datasets/govardhansatya/...`, 7 cache folders linked); GPU cell: torch 2.11.0+cu128, timm 0.9.16, `cuda True`, Tesla T4. `train_cbm.py --dry-run` FAILED: `SyntaxError: source code string cannot contain null bytes` at `import models.spikingresformer`. Cause: `models/__init__.py` and `models/submodules/__init__.py` were 0-byte files and Kaggle's upload turned them into NUL-filled files. Fix: both now contain one comment line (project + upload copy), fixed zip rebuilt (612 entries), and the notebook repairs any NUL/empty `__init__.py` after copying the code. Not yet re-run | Rerun the notebook cells 2-5 after re-uploading or after the repair cell; log 1-epoch seconds and the wiring check |

| 2026-11-01 | Kaggle T4 wiring (notebook0804e0ba7d) | `train_cbm.py --dry-run` SUCCESS (loss 6.0143). `run_aug_views.py --dry-run` backbone wiring: **ResNet-18/34/50 PASS** (rel L2 to cached: 5.6e-4 / 4.9e-4 / 8.1e-4) but **SNN FAIL (rel L2 0.449)**; `extract_features_awa2.py --wiring-check` on the T4 gives corr min 0.839, mean 0.874, same as CPU (0.84-0.88) | Reading: the image pipeline is identical (the three ANNs match to ~5e-4 on the same images), so the SNN mismatch is numerical: SNN spike features are not reproducible across hardware/software (rel L2 ~45%), ANN features are (~5e-4). Cause not isolated (candidates: TF32/convolution algorithms on the original GPU, library versions). It is another instance of the paper's instability finding. Consequences: (1) do not use the SNN row of the wiring check as a pass/fail; use the ANN rows; (2) never mix SNN features from different machines inside one comparison: extract AwA2 SNN and ResNet features on the same Kaggle T4; (3) existing CUB caches stay valid for CUB experiments; (4) new T5.5 below |
| 2026-11-01 | T5.5 (new, proposed) | Cross-platform deployment test: extract CUB test (and held-out) SNN features on the Kaggle T4 (1 view, EVAL_TF), score the already trained CUB models (GRU, improved) on them, and compare accuracy/concepts/predictions with the cached-feature scores; same for ResNet-34 (control) | Measures how much accuracy and per-image predictions move when the same model runs on another machine. Pre-registered reading: aggregate accuracy change within 1 pt = "aggregate stable"; report the fraction of images whose class changes either way |

| 2026-11-01 | T2.1/T2.2 verified (notebook0804e0ba7d (2)) | Clean second run on the T4: `prepare_awa2.py --verify` 189.8 s (the earlier 2,750 s was cold disk reads), extraction finished: eval_held_out snn (1420,4,1536) r34 (1420,512); eval_test snn (4974,4,1536) r34 (4974,512); train_fit_labels (7815,85); view0-3 for both backbones; no NaN in any file checked; mean SNN feature 0.0194-0.0195 (CUB cache mean ~0.0208, same scale); zip of `awa2_data` = 197 MB. Wiring check on T4: 0.839 / 0.874 (as before) | AwA2 features valid; next is `awa2_cbm.py` (T2.3). Download `awa2_features.zip` from Output to keep it |

| 2026-11-01 | **T2.3 AwA2 base-recipe result** (notebooka556cea094; ran on CPU: the notebook had no GPU, `cuda False`; 4.5 min per SNN+GRU run, 3.0 min per ResNet-34+MLP run) | 3 seeds, test n = 4,974, 50 classes, 85 class-level attributes, epoch chosen on held-out accuracy. **SNN+GRU 88.67 ± 0.23** (1,907,489 params) vs **ResNet-34+MLP 88.98 ± 0.30** (1,907,767 params, +0.01%). Paired gap **-0.31 pt, 95% CI [-1.11, +0.47]**; TOST at ±1 pt: equivalent, 90% CI [-0.99, +0.35] (barely inside). Concept AUC 0.9933 vs 0.9944; ECE raw 0.0190 vs 0.0172; after per-concept Platt 0.0070 vs 0.0066. Context rows: SNN time-averaged linear 86.00 (AUC 0.9621, ECE raw 0.0655), ResNet-34 linear 87.40 (AUC 0.9738). AUC-selected epochs give the same picture (88.78 vs 89.08). SNN+GRU minus SNN-linear +2.67 [+1.93, +3.40], but the linear model has 135k parameters vs 1.9M, so this is NOT evidence for temporal information; it needs the equal-size time-averaged MLP control | Gate G2 is NOT yet evaluated: it is defined for the improved model (lambda_c = 3 + attention) and needs NEC-5 vs random-112 (T2.4). For the base recipe the accuracy part is borderline: equivalent by TOST (90% CI), but the 95% CI lower bound is -1.11 (< -1), so by the literal G2 wording ("CI lower bound > -1 or point estimate >= ANN") it would not pass. Do not claim more than: "equivalent within ±1 pt by TOST on AwA2, as a 3-seed result" |

## Manikanta's delivery of 2026-11-02 (all 7 queue items; summarised from his reports; full reports and his merged log in `C:\SpikingResformer_work\from_manikanta_2026-11-02\for_govardhan_2026-11-02\`)

Machine: his laptop, NVIDIA RTX 3050 6 GB (capability 8.6), torch 2.6.0+cu124, cuDNN 9.1. Rules were fixed before each run (see his EXPERIMENTS.md). I read the reports for items 2, 3, 5, 6, 7 and the TTA control; I have NOT seen his scripts.

| Item | Result | Reading |
|---|---|---|
| 1 Reproduction check | 16 CUB held-out images vs the stored cache: default settings corr **1.0000** (bit-identical twice); TF32 off **0.874**; TF32 on **0.875** | The cache was built on this laptop at default precision (cuDNN TF32 on, matmul TF32 off). Any change of precision, or running on a Kaggle T4 / CPU (0.84-0.87), gives about 0.87. So the earlier "wiring failure" was numerical chaos, not our pipeline. Rule: keep the SNN features of one comparison on one machine and one precision |
| 2 T5.6 TTA confirmation (pre-registered) | Improved models, 5 seeds, 5,794 test images, 16 NEW augmented copies per image (sets A/B). Accuracy at k = 1/2/4/8, **SNN** A: 62.29 / 66.98 / 69.77 / 71.25, B: 62.79 / 67.03 / 69.60 / 70.96; **ResNet-34+MLP** A: 61.32 / 64.91 / 66.85 / 67.90, B: 60.42 / 64.13 / 66.21 / 67.60. At k=8 SNN minus ResNet-34: A **+3.35 [+2.47, +4.24]**, B **+3.36 [+2.46, +4.22]**, lower bound > 0 for all 5 seeds in both sets | **PASS.** Claim (only): at equal numbers of test-time passes the spiking CBM is more accurate on CUB, improved recipe. Single-pass numbers remain the headline. Gains of both models likely include a train/test augmentation mismatch. AwA2 replication recommended before the paper states it |
| 2b T5.5 tta_control (primary rule not met) | Noise averaging of the SNN (4 passes, eps 1e-4): 66.12 vs ResNet-34 with 4 augmented copies: 66.30; -0.19 [-1.10, +0.71]. SNN noise4 minus SNN clean +4.95 [+4.27, +5.61]; ResNet-34 noise4 minus clean +0.01 | Noise averaging alone is not spike-specific TTA. But it shows that the SNN gains ~5 pt from averaging over tiny input noise, the ResNet gains 0 |
| 3 T4.1 / T4.2 per-image concepts | SNN image-trained: accuracy 59.66, per-image concept AUC 0.7647 (class-trained 0.7443); 25% per-image correction gain **+1.72 [+1.21, +2.22]** (class-trained +0.41 [-0.13, +0.94]). ResNet-34 image-trained +1.67 [+1.21, +2.14] | Rule met, claim upgraded modestly. NOT spike-specific. Cost: AUC against class labels drops 0.917 -> 0.848 and the class-level 25% intervention falls 77.1 -> 67.2 |
| 4 T5.3 temporal uncertainty | AURC worse than max-prob: temporal +0.0066 [+0.0041, +0.0093]; agreement +0.0290 | Negative, no claim |
| 5 T5.7 noise dose-response | Class changed in >= 1 of 2 draws. SNN main: 0.0 / 0.1 / **9.8** / **34.1** / 42.7 / 43.9 / 45.4 % at eps 1e-9 ... 1e-3; improved: 0.0 / 0.1 / **11.6** / **35.5** / 44.6 / 45.0 / 45.1. ResNet-34 <= 0.4 % at every level. At eps 1e-7 about 66 % of float32 input values actually change; at 1e-6, 96 % | Figure OK (CIs separate from 1e-7; monotone). The SNN flips already at about one float32 step of input noise and plateaus near 45 % |
| 6 T4.3 concept emergence | Share of the final above-chance AUC reached at t=1 / t=2: color 77 / 91 %, shape 77 / 92 %, pattern 71 / 89 %, size 79 / 92 % | Groups do not clearly differ -> supplement only |
| 7 T6.1 ResNet-50, improved recipe | 63.61 % (5 seeds) vs SNN improved 61.16: **-2.45 [-3.42, -1.48]**; ResNet-50 keeps a linear head (not capacity-matched) | The paper must say ResNet-50 is about 2.5 pt more accurate, at about 6x the SNN's compute energy |
| T5.1 noise averaging | Improved SNN, eps 1e-6: disagreement of two INDEPENDENT predictions 27.2 % (k=1) -> 15.2 % (k=4) -> 11.5 % (k=8); accuracy 61.25 -> 64.93 -> 65.57 (clean 61.68). "Changed vs clean" stays 18.7 % at k=8 | Averaging cuts the run-to-run disagreement by about 60 % at k=8, at k times the compute; it is a mitigation, not a fix |
| T4.4 concept evidence (GPU, improved) | Calibration: SNN raw ECE 0.0441 -> 0.0124 after per-concept Platt (ResNet-34 0.0407 -> 0.0143). Concept accuracy vs per-image labels: SNN - ResNet-34 +0.03 [-0.06, +0.12] (improved). Delete top-3 concepts: class changes 56.9 % vs 3.2 % for random | Calibration works for both models; faithfulness holds |

**T5.9 result (analysis registered above before computing; accuracy = mean of sets A and B; energy ratio r = ResNet-34 pass / SNN pass):** at r = 5.66 (compute only) one SNN pass costs 0.18 ResNet-34 passes and SNN k=4 (0.71 pass) reaches 69.7 % while ResNet-34 k=1 (1 pass) reaches 60.9 %; k=8 costs 1.41 and is +10.2 above ANN k=1. At r = 2.65 (+ on-chip SRAM) SNN k=4 (1.51) is +8.8 above ANN k=1 and SNN k=8 (3.02) is +6.6 above ANN k=2. At r = 0.45 and 0.28 (+ DRAM, SNN costs more per pass) the picture is a **wash**: SNN k=1 is -2.0 below the largest affordable ANN (k=2), SNN k=2 is +0.5 above ANN k=4, larger k are not comparable (ANN headroom beyond k=8 unmeasured). Reading: the accuracy-per-energy advantage exists under compute-only and on-chip-memory accounting and disappears under DRAM accounting, consistent with the earlier energy findings. Point estimates only, first-order energies, no significance claim.

**Queue status:** items 1-7 DONE. Open: T5.8 cross-platform deployment test (score the trained CUB heads on features re-extracted at a different precision/machine), AwA2 replication of T5.6, and the T2.4 gate on AwA2.

## Manikanta round 2: pre-registration (written 2026-11-02 BEFORE any run; task text in `for_manikanta\TASKS_2026-11-02.md`)

All on CUB, his laptop, default precision unless stated; heads are the existing trained ones (no retraining); improved = 5 seeds, main = 3 seeds.

- **T5.8 cross-precision deployment** (`precision_deploy/`): extract held-out + test features under P0 default / P1 TF32 off / P2 TF32 on, SNN and ResNet-34; score existing heads; Platt fitted on P0 held-out and applied unchanged. Reading, fixed now: "aggregate stable" = accuracy change within ±1.0 pt for every seed and both settings; "per-image unstable" = more than 10 % of test images change class; "calibration does not transfer" = Platt ECE rises by more than 0.01 over P0. Report SNN and ResNet-34 side by side; no other claim.
- **T5.10 mechanism of the extra TTA gain** (`tta_mechanism/`): augmentation set A (seed 20261151), 16 copies, all 5,794 test images (or a fixed random 2,000, seed 2026, stated). g = correct(average of copies 1..8) - correct(copy 1); u = 1 - (share of the most frequent predicted class among the single-copy predictions of copies 9..16). Spearman rho(u, g), pooled over seeds, paired bootstrap over images (10,000). **Mechanism claim only if** rho_SNN has 95 % CI lower bound > 0 **and** rho_SNN - rho_ResNet34 has 95 % CI lower bound > 0. Otherwise descriptive (quartile table) only. Definitions of u and g are not to be changed after seeing results.
- **T5.11 standard 10-crop TTA** (`tta_tencrop/`): improved models, 5 seeds, all test images, Resize(256) + TenCrop(224), identical crops for both backbones, baseline Resize(256) + CenterCrop(224). **Pass** iff SNN minus ResNet-34 at 10 crops has pooled 95 % CI lower bound > 0 and lower bound > 0 for each seed. Claim only "also under standard 10-crop TTA".
- **T5.12 concepts under averaging** (optional, from T5.10 outputs): concept AUC and raw/Platt ECE of k = 8-averaged concept scores vs single copy; descriptive only.
- **Figure data** (`for_figures/`): CSV exports for the noise-dose, TTA, per-image correction and emergence figures.

**AwA2 replication of T5.6 (Govardhan, Kaggle; rule fixed now, run only after the T2.4 gate report is in):** improved models `snn_att`, `ann_att`, seeds 0-4; 8 NEW augmented copies (TRAIN_TF, seeds fixed now: set A 20261201, set B 20261202) of every AwA2 test image, the identical copy to both backbones, probabilities averaged over the first k = 8 copies (spatial features are extracted per copy and scored immediately; not stored). **Pass** iff SNN minus ResNet-34 at k = 8 has a pooled 95 % CI lower bound > 0 and lower bound > 0 for every seed in both sets. Claim only on pass; otherwise the CUB TTA result stays CUB-only.

## Manikanta round 2 results (2026-11-02; reports and scripts in `C:\SpikingResformer_work\from_manikanta_round2\`; rules were fixed above before running; I read the reports and the T5.10 script definitions, not the other scripts)

Machine: his laptop RTX 3050 6 GB, torch 2.6.0+cu124, default precision.

| Task | Result | Verdict (pre-registered) | Reading |
|---|---|---|---|
| T5.8 cross-precision deployment (11 min) | P0 reproduces the cache exactly. SNN features at P1 / P2: corr 0.864 / 0.866 (min 0.76), rel L2 0.45; ResNet-34 corr 1.0000 at all three. Trained heads, test: SNN main (3 seeds) accuracy change P1 +0.07 / -0.69 / -0.02, P2 +1.07 / -0.69 / +1.02; SNN improved (5 seeds) P1 -0.54 / -1.04 / -1.04 / +0.95 / +0.98, P2 -0.38 / 0.00 / -0.41 / +1.26 / +0.57. Predicted class differs from P0 for **31-33 %** of test images (SNN), **<= 0.1 %** (ResNet-34). Concept AUC change <= 0.0007, raw ECE and Platt ECE essentially unchanged (e.g. improved 0.0124 -> 0.0122 / 0.0123) | SNN (main and improved): **NOT aggregate stable** (some seed moves by more than 1.0 pt), **per-image unstable**, **calibration transfers**. ResNet-34: stable on all three | The mean over seeds is within +-0.5 pt (main: -0.21 / +0.47; improved: -0.14 / +0.21), so errors swap rather than accumulate, but a single trained model can move up to 1.3 pt and one third of the predictions change when the same images run at another precision. A precision change is about as disruptive as 1e-6 input noise (34 %). Calibration fitted once survives the change |
| T5.10 mechanism of the extra TTA gain (53 min) | Spearman rho(u, g): SNN **+0.107 [+0.092, +0.123]**, ResNet-34 **+0.104 [+0.089, +0.118]**; difference **+0.004 [-0.017, +0.024]**. Mean g: SNN +8.97, ResNet-34 +6.58; mean u 0.241 vs 0.230. Mean g by u bin, SNN: +3.24 (u = 0) / +9.94 / +13.54 / +10.87; ResNet-34: +1.88 / +8.33 / +9.82 / +10.19 | (a) yes, (b) no -> **NO mechanism claim** | Both models gain more on images whose single-copy predictions disagree, equally. The SNN gains more in every bin, including the bin where all copies agree (+3.24 vs +1.88), so the extra SNN gain is NOT explained by per-image instability as measured. The paper must not say the TTA advantage is caused by instability |
| T5.11 standard 10-crop TTA (27 min) | Improved, 5 seeds. Centre crop: SNN 65.36 ± 0.54, ResNet-34 63.43 ± 0.46. 10 crops: SNN **71.94 ± 0.46**, ResNet-34 **68.60 ± 0.62**; difference **+3.34 [+2.45, +4.20]**, per seed +3.05 [+1.85], +3.92 [+2.73], +2.83 [+1.61], +3.99 [+2.73], +2.92 [+1.66]. 10 crops minus centre crop: SNN +6.58 [+5.93, +7.25], ResNet-34 +5.16 [+4.57, +5.75] | **PASS** -> claim only: also under standard 10-crop TTA | The TTA advantage is not specific to our augmentation family. Descriptive and post hoc: single pass with Resize(256) + CenterCrop(224) gives SNN minus ResNet-34 = **+1.93 [+0.97, +2.87]**, whereas the headline single pass (Resize to 224x224, aspect ratio squashed) gives +0.87 [-0.10, +1.85]; both models are 3-4 pt higher with centre crop (SNN 61.16 -> 65.36, ResNet-34 60.29 -> 63.43). The sign of the SNN advantage is the same under every protocol and its size grows with the amount of averaging; the "tie" at the headline protocol is protocol-dependent |
| T5.12 concepts under averaging (in T5.10) | Concept AUC copy 1 -> mean of 8: SNN 0.9574 -> 0.9724, ResNet-34 0.9568 -> 0.9707. Raw ECE 0.0427 -> 0.0157 (SNN), 0.0391 -> 0.0173 (ResNet-34). Platt ECE (parameters fitted on single-copy scores) **rises** 0.0126 -> 0.0306 (SNN), 0.0153 -> 0.0309 (ResNet-34) | Descriptive | Averaged concept scores are better ranked and better calibrated raw, but the Platt parameters fitted for single passes no longer fit them: re-fit calibration on averaged scores if TTA is used |
| Figure CSVs | `for_figures/`: noise_dose, tta_curves, perimage_corrections, emergence | Done | For Bhargav |

**Consequences for the paper (recorded 2026-11-02):** (1) The numerical-reproducibility finding is now measured end to end: stored features reproduce exactly on the machine that built them and only at corr 0.86 elsewhere or at another precision; one third of the SNN's predictions change; a ResNet-34 does not change. (2) The SNN-vs-ResNet-34 result must be reported across evaluation protocols (headline single pass, centre-crop single pass, k-copy TTA, 10-crop TTA), with the single-pass headline kept as pre-declared; do not choose the protocol after the fact. (3) No mechanism claim for the TTA gain.

## AwA2 extra tests, pre-registration (written 2026-11-02 BEFORE any of these runs; Govardhan, Kaggle T4)

All use the improved AwA2 models trained by T2.4 (`snn_att`, `ann_att`, seeds 0-4, `results_improved/runs/*/best_acc.pth`); no retraining. Run only after the T2.4 gate report is in.

- **T2.5 AwA2 TTA replication of T5.6** (`awa2_tta.py`): rule as written above ("AwA2 replication of T5.6"): sets A (seed 20261201) and B (seed 20261202), 8 TRAIN_TF copies per test image (copy c of image i seeded base + c * 1,000,003 + i), identical copy to both backbones, class probabilities averaged over the first k = 1, 2, 4, 8 copies. **Pass** iff SNN minus ResNet-34 at k = 8: pooled 95 % CI lower bound > 0 AND lower bound > 0 for each of the 5 seeds, in both sets. Paired bootstrap over test images, 10,000 resamples.
- **T2.6 AwA2 accuracy at equal energy** (descriptive, from T2.5 output): the T5.9 procedure unchanged (r = 5.66 / 2.65 / 0.45 / 0.28; SNN cost k / r, ANN cost k; largest ANN k that fits; cost > 8 not comparable). No significance claim.
- **T2.7 AwA2 noise dose-response, replication of T5.7** (`awa2_noise.py`): 1,000 AwA2 test images (fixed random sample, seed 2026), eps in {1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3}, 2 draws per level, noise `x * (1 + eps * N(0, 1))` on the normalised input tensor, the same noise to both backbones, same 5 seeds. Flip = predicted class differs from the clean prediction in at least one of the 2 draws. Reported as % of (image, seed) pairs, 95 % CI by bootstrap over images (all seeds of an image kept, 2,000 resamples). **Replicated** iff the SNN flips more than ResNet-34 with separated 95 % CIs at every eps >= 1e-7 AND each curve is monotone within 1 pt; otherwise not replicated (report as is).
- **T2.8 attention-off controls** (optional; `snn_mean`, `ann_mean` at lambda_c 3) exactly as in T2.4's secondary list.

**AwA2 scripts and notebook ready (2026-11-02, nothing run on real AwA2 data yet):** `awa2_tta.py` (T2.5/T2.6) and `awa2_noise.py` (T2.7) written to the rules above. CPU wiring tests on the fake AwA2 folder with random stand-in heads: both run end to end and the reports build (numbers meaningless). Noise check: on 3 fake images the SNN spike maps change 0.52 % of bits at eps 1e-6 and 1.97 % at 1e-3 (0 % at 1e-9), the ResNet-34 layer4 maps change smoothly (relative 1.4e-6 at 1e-6), and the same input twice is bit-identical, so the noise does reach the network. Notebook `kaggle_upload\awa2_full.ipynb` embeds the four current scripts (`awa2_improved.py` with the GPU-tensor fix, `awa2_cbm.py` with 5-seed reporting, `awa2_tta.py`, `awa2_noise.py`) inside its first cell with hash checks, so no dataset re-upload or patching is needed. Order: setup, base 5 seeds, spatial cache, T2.4 + gate G2, (read G2), TTA, noise, save.

## AwA2 programme results (2026-11-02; Kaggle Tesla T4; notebook2a5d3767dd, `awa2_full.ipynb`; text saved at `C:\SpikingResformer_work\from_kaggle_notebook_text.txt`)

All rules were fixed before the runs (see "T2.4 pre-registration" and "AwA2 extra tests"). Test n = 4,974; 50 classes; 85 class-level attributes.

| Test | Result | Verdict (pre-registered) | Reading |
|---|---|---|---|
| T2.3 base recipe, 5 seeds | SNN+GRU **88.87 ± 0.33**, ResNet-34+MLP **88.56 ± 0.32** (1.91 M parameters each); gap **+0.30 [-0.45, +1.05]**, TOST equivalent within ±1 pt: yes. SNN time-averaged + MLP (no time order, 1.91 M) **88.91 ± 0.12**; GRU minus it **-0.05 [-0.47, +0.38]**. Concept AUC: GRU 0.9936, ResNet-34 0.9938, time-averaged MLP 0.9892. Raw ECE 0.0186 / 0.0165 / 0.0159, Platt ECE 0.0070 / 0.0071 / 0.0085 | Equivalent (TOST) | Accuracy parity on a second dataset. **No accuracy evidence for spike timing on AwA2** (GRU = equal-size time-averaged MLP); only a small, seed-consistent concept-AUC advantage of the GRU (+0.0044) |
| T2.4 improved recipe (lambda_c 3 + attention), 5 seeds, **gate G2** | SNN+att **88.02 ± 0.34**, ResNet-34+att **87.82 ± 0.29** (1.92 M). NEC-5: SNN trained concepts **88.03 ± 0.15** vs 85 random directions **86.35 ± 0.42**; ResNet-34 87.10 ± 0.22 vs 85.48 ± 0.35. (a) SNN minus ResNet-34 **+0.19 [-0.54, +0.93]** -> pass. (b) SNN trained minus random **+1.68 [+1.31, +2.06]** -> pass | **G2: PASS** (a and b) | Claims allowed on AwA2: accuracy parity with the matched ANN, and trained concepts beat a size-matched random layer at NEC-5 (modest: +1.7 pt, versus +5.5 on CUB). The improved recipe is 0.7-0.85 pt LOWER in accuracy than the base recipe on AwA2 (SNN 88.02 vs 88.87, ResNet-34 87.82 vs 88.56) and its raw ECE is higher (0.0219 vs 0.0186); whether attention helps here is unknown without the attention-off control (T2.8, not run) |
| T2.5 TTA replication of T5.6 | k = 1 / 2 / 4 / 8, SNN A: 88.83 / 89.98 / 90.67 / 91.16, B: 88.66 / 90.14 / 90.86 / 91.19; ResNet-34 A: 88.05 / 89.47 / 89.98 / 90.48, B: 88.35 / 89.47 / 90.11 / 90.48. At k = 8 SNN minus ResNet-34: A **+0.68 [+0.06, +1.29]**, B **+0.70 [+0.04, +1.33]**, but the per-seed lower bounds are > 0 only for 1 of 5 seeds in A and 1 of 5 in B | **NOT MET** (needs every seed in both sets) -> **no claim; the TTA advantage stays CUB-only** | Same direction and a pooled CI that barely excludes 0, but about 0.7 pt instead of 3.35 pt. Gain from k=1 to k=8: SNN +2.4, ResNet-34 +2.3 -> on AwA2 the SNN does NOT gain more from averaging than the ResNet. Both models are near the ceiling of this easier dataset |
| T2.6 accuracy at equal energy (descriptive) | Compute-only (r = 5.66): SNN k=8 (cost 1.41) 91.17 vs ResNet-34 k=1 88.20 (+2.97). On-chip (r = 2.65): SNN k=4 (1.51) +2.56 over ResNet-34 k=1; SNN k=8 (3.02) +1.70 over k=2. DRAM (r = 0.45 / 0.28): SNN k=1 -0.73 below ResNet-34 k=2, SNN k=2 +0.01 vs ResNet-34 k=4 | Descriptive | Same pattern as CUB (advantage under compute-only and on-chip accounting, a wash under DRAM), with much smaller gaps |
| T2.7 noise dose-response (1,000 images, 2 draws, 5 seeds) | Class changed in >= 1 draw. SNN: 0.0 / 0.0 / **2.8 [2.1, 3.6]** / **11.7 [10.1, 13.3]** / 14.2 / 14.4 / 13.9 % at eps 1e-9 ... 1e-3. ResNet-34: 0.0 at every level up to 1e-4, 0.1 at 1e-3 | **REPLICATED** (CIs separated at every eps >= 1e-7; both curves monotone within 1 pt) | The instability is a property of the spiking backbone, not of CUB. Level is lower than on CUB (34-45 %), plausibly because AwA2 predictions have larger margins (not tested) |

**Compute log (Kaggle T4):** SNN+att run 2.3 min, ResNet-34+att run 0.9 min (cached spatial features on the GPU); base runs 0.9 / 0.7 min; spatial cache build 41.5 img/s for views, about 11-14 img/s for the first and eval splits (cold disk), about 23 min in total; TTA 15.7 min (set A) + 21.1 min (set B); noise 5.9 min. Spatial-cache check against the pooled cache of T2.2: SNN correlation 0.9999997 (views) and 1.0 (held-out, test); ResNet-34 relative difference <= 4e-4 -> on the same machine the features reproduce exactly, consistent with the CUB reproduction finding.

**Open on AwA2:** T2.8 attention-off controls (about 17 min of GPU for 5 seeds of `snn_mean` and `ann_mean`) would tell whether attention or lambda_c is responsible for the accuracy drop of the improved recipe.

## Round 3 pre-registration: experiments aimed at a CVPR main-track story (written 2026-11-04 BEFORE any of these runs)

**Why.** The paper as it stands is a controlled study with a strong measurement (chaotic SNN features) but no method and a single frozen backbone. Round 3 tests three things that could change that: (1) a METHOD that fixes the measured instability, (2) an EXPLANATION of where it comes from, (3) GENERALITY across SNN sizes and hardware. Each can fail; failures are reported.

### R3-B  Noise-augmented head training ("stability-aware training") [method; Manikanta, CUB, his laptop]
Idea: the SNN features of one image are random draws around a mean (precision/noise changes spikes; corr 0.86). A head trained on ONE draw per image overfits that draw. Train on several draws.
- Pipeline: main recipe (GRU + CBL + head, pooled features, 8 cached augmented views, same hyper-parameters as the `aug_views` runs), 5 seeds, epoch chosen on held-out class accuracy on CLEAN held-out features.
- **STANDARD** head: trained on the clean cached features only (retrain it in the same new script, same seeds, to avoid pipeline confounds).
- **NOISE-AUG** head: for every training image and every one of its 8 views, the SNN features are extracted three more times with input noise `x * (1 + eps * N(0,1))`, eps = 1e-7, 1e-6, 1e-5 (one copy each; noise seeds fixed in the script and logged). Each epoch an image draws a view v (as before) and then a source uniformly from {clean, eps 1e-7, eps 1e-6, eps 1e-5}.
- Evaluation on the 5,794 test images: (E1) single-pass accuracy at the headline protocol (clean features); (E2) noise flip rate at eps = 1e-6 with the T5.7 harness (1,000 images, 2 draws); (E3) share of test predictions that change between P0 and P1/P2 features (the T5.8 harness, TF32 off / on); (E4) k = 8 TTA accuracy if time allows. ResNet-34 head as the reference for E2/E3.
- **METHOD CLAIM iff all three:** (a) E2 flip rate of NOISE-AUG is at least 30 % lower (relative) than STANDARD, with a paired bootstrap 95 % CI of the difference excluding 0; (b) E3 changed-prediction rate (P0 vs P1 and vs P2) at least 30 % lower (relative), CI excluding 0; (c) E1 accuracy not lower than STANDARD by more than 0.5 pt (non-inferiority: the 95 % CI lower bound of NOISE-AUG minus STANDARD is > -0.5). Bonus claim "also more accurate" only if E1 gain has a 95 % CI lower bound > 0 and is positive in at least 4 of 5 seeds. Otherwise: no method claim, report as a negative result.
- Limitation stated in advance: tested on the main (pooled) recipe; the attention (spatial) recipe is not covered.

### R3-A  Where does the chaos come from? [analysis; Manikanta, CUB]
- 100 fixed test images (seed 2026); hook the spike output of every LIF layer of the frozen backbone. For eps in {1e-7, 1e-6}: fraction of spike entries that differ between the clean and the perturbed pass, per layer, plus the share of images with any difference per layer. Also run the backbone in float64 on the same images (CPU or GPU) and report, per layer, the fraction of spikes that differ between the float64 reference and (i) fp32 default, (ii) fp32 with TF32 off, (iii) fp32 TF32 on.
- Descriptive. Claims allowed only if: "divergence grows with depth" needs Spearman rho(layer index, flip fraction) >= 0.8 at eps 1e-7; "every fp32 configuration is about equally far from the fp64 reference as from each other" needs the three fp64-distance curves to lie within a factor of 2 of the fp32-vs-fp32 curve at the last layer. Otherwise report the curves without the sentence.

### R3-C  Cross-hardware test of the heads [Govardhan provides Kaggle T4 features; Manikanta scores]
CUB held-out + test pooled SNN features extracted on the Kaggle Tesla T4 (same images, EVAL_TF; `cub_t4_features.py`, to be written); Manikanta scores his STANDARD and NOISE-AUG heads (and the existing heads) on them. Reading fixed now: same direction rule as R3-B (b), with "P0 vs T4" in place of "P0 vs P1/P2": the NOISE-AUG head changes at least 30 % fewer predictions between his laptop features and the T4 features (CI excluding 0), with accuracy within 0.5 pt of STANDARD. Descriptive otherwise.

### R3-D  Does the result hold for larger SNN backbones? [Govardhan, Kaggle; needs the S / M checkpoints, to be downloaded by Govardhan from the upstream Drive link]
CUB, base recipe (pooled features, 4 augmented views, 5 seeds), SpikingResformer-Ti, -S, -M (and -L if available), all extracted on the same Kaggle T4; ANN references: ResNet-34 + MLP and ResNet-50 (existing caches, parameter-matched MLP for ResNet-34). Reported: accuracy and concept AUC per size, SNN minus ResNet-34 and minus ResNet-50 (paired bootstrap), noise flip rate at eps 1e-6 per size (1,000 images). Allowed claims fixed now: "the instability persists across sizes" iff the SNN flip rate at 1e-6 is >= 10 % for every size and ResNet <= 0.5 %; "larger SNNs close the accuracy gap to ResNet-50" iff the S or M accuracy minus ResNet-50 has a 95 % CI lower bound > -1.0; both otherwise unclaimed. Compute-energy ratios per size are estimated with the same op-count rule as `energy_audit_v2` (only if the per-layer firing rates are measured for each size; else not reported).

### Decision rule for the paper's story (fixed now)
- R3-B passes (method claim): the paper becomes "measure, explain, fix": title and abstract centred on chaotic SNN features and stability-aware training, CBM results as the testbed.
- R3-B fails: the paper stays the controlled study with the reliability measurement as its headline; the CVPR submission is then a gamble that the authors may drop in favour of a workshop or journal.
- Story freeze moves from Nov 7 to **Nov 9**; registration (abstract) Nov 10 uses whichever story is true on Nov 9.

## Manikanta's queue (proposed 2026-11-01; do in this order; write the pass/fail rule in this file BEFORE each run)

| # | Task | Cost | Why |
|---|---|---|---|
| 1 | **Reproduction on his own machine:** `python extract_features_awa2.py --wiring-check`, then the same with TF32 off (`torch.backends.cudnn.allow_tf32=False; torch.backends.cuda.matmul.allow_tf32=False`). The CUB caches were very likely built on his laptop (paths contain `palag`), so correlation should be ~1.0 there; Kaggle T4 and CPU give 0.84-0.87 | ~10 min | Decides whether the SNN feature mismatch is hardware/library numerics (and if TF32 is the cause) or something in our pipeline. Also tells us which machine produced the cached CUB features |
| 2 | T5.6 confirmation (rule above) | ~1 GPU h | Already agreed |
| 3 | T4.1 / T4.2 per-image concepts (CUB `image_attribute_labels.txt`) | low | Biggest self-admitted weakness of the paper |
| 4 | T5.3 selective prediction: use the per-step probabilities saved in `anytime/runs/*/outputs_*.npz` (uniform variant, 3 seeds) and test whether disagreement across the 4 steps predicts errors better than max probability (risk-coverage, paired CI) | CPU, low | Free signal from the data we already have; claim only if CI > 0 |
| 5 | T5.7 noise dose-response: flip rate vs relative input noise 1e-9 ... 1e-3 for SNN vs ResNet-34 (1,000 test images, same noise draws) | ~30 min GPU | Shows the scale at which spikes flip; cheap and visual |
| 6 | T4.3 concept emergence: per-step linear probes on cached features, AUC vs step by attribute group (colour, shape, pattern, size) | low | Insight figure |
| 7 | T6.1 ResNet-50 with the improved recipe, 5 seeds (`resnet50_improved.py`) | low-medium | Removes an "unfair baseline" objection |

| 2026-11-02 | **T2.3 base recipe rerun on a Kaggle T4 GPU, seeds 0-4, plus the time-order control** (notebook23d36e614e; per-run lines read from the log, the official 5-seed report still to be regenerated after a bug fix: the report only used seeds 0-2 because `SEEDS` was `(0,1,2)`; now `(0,1,2,3,4)`) | Test accuracy per seed 0..4: **SNN+GRU** 88.92, 89.10, 88.98, 88.30, 89.04 (mean 88.87); **ResNet-34+MLP** 89.10, 88.60, 88.36, 88.30, 88.46 (mean 88.56); **SNN time-averaged + MLP, same 1.91M parameters, no time order** 89.00, 88.82, 88.82, 89.08, 88.84 (mean 88.91). Concept AUC about 0.9935 (GRU) vs 0.9938 (ResNet) vs 0.9892 (time-averaged MLP, consistent over seeds). The report printed for seeds 0-2: SNN+GRU 89.00 ± 0.09 vs ResNet-34+MLP 88.69 ± 0.38, gap +0.31 [-0.50, +1.09], TOST equivalent within ±1 pt: yes. GRU minus time-averaged MLP +0.11 [-0.35, +0.58], equivalent: yes | (1) Accuracy: SNN+GRU and ResNet-34+MLP are equivalent on AwA2 (same conclusion as the CPU run, but the sign of the gap flipped: CPU run -0.31, GPU run +0.31 on seeds 0-2, so run-to-run and machine-to-machine variation is about 0.3 pt; differences below ~0.5 pt are noise). (2) **No accuracy evidence for spike timing on AwA2**: the GRU equals the equal-size time-averaged MLP (88.87 vs 88.91); this does NOT replicate the CUB accuracy result (+2.1 over a time-averaged MLP). The GRU's concept AUC is higher by about 0.004 in every seed; that is the only trace of a timing effect. Report it as is |
| 2026-11-02 | T2.4 first GPU attempt failed with `TypeError: can't convert cuda:0 device type tensor to numpy` in `run_model` | The held-out features are a CUDA tensor during training and `run_model` assumed numpy; the CPU synthetic test could not catch it (CPU tensors convert silently). Fixed (accepts tensors; verified numpy vs tensor give identical outputs for both backbones). The spatial cache existed (4 views found), but its build output was not in the exported notebook, so its `check` lines and img/s have not been seen | Rerun after applying the patch cell; ask for the cache check lines |
| 2026-11-01 | T2.4 scripts ready (not run on AwA2) | `awa2_improved.py` (spatial-cache builder, attention + lambda_c 3 training, NEC-5 vs 85 random directions, gate G2 report) and `awa2_cbm.py` (+ `snn_mlp_avg` equal-size time-averaged control) tested on CPU: builder on fake images (SNN spatial mean vs pooled cache corr 1.0 on the same machine; r34 mismatch was because the fake pooled cache used random ResNet weights), full train/NEC/report chain on a synthetic spatial cache found and fixed one bug (ann vs r34 file key). Numbers from the synthetic test are meaningless. Notebook `kaggle_upload\awa2_improved.ipynb` (stops if no GPU). Side note: building the spatial cache on this laptop downloaded the standard torchvision ResNet-34 weights (83 MB) to the torch cache | Next: run the notebook on Kaggle; record minutes per run and img/s in the Compute log; fill the T2.4 gate from the printed report |
| 2026-11-01 | Reproduction diagnostic (CPU, this laptop) | `for_manikanta\reproduction_check.py` tested on CPU: default / again / TF32 off / TF32 on all give corr min 0.8408, mean 0.8739, rel L2 0.4439 vs the stored CUB cache; A and B bit-identical. Kaggle T4 gave rel L2 0.449 and corr 0.839/0.874 | CPU and T4 land at nearly the same distance from the cache (0.444 vs 0.449), which points at the CACHE (built on a different machine/environment) rather than at CPU or T4 being off. To be confirmed by queue item 1 on Manikanta's laptop |

### T5.9 pre-registration (written 2026-11-02 BEFORE computing; analysis of existing numbers only, no new runs)

**Question:** the TTA result (T5.6) compares the models at equal numbers of passes, but one SNN pass is cheaper than one ResNet-34 pass in energy. Which model is more accurate at equal ENERGY?
**Inputs (all fixed from earlier reports):** accuracy at k = 1, 2, 4, 8 test-time copies, improved models, mean over seeds, averaged over augmentation sets A and B (`from_manikanta_2026-11-02/.../tta_confirm/report.md`). Energy ratio r = (energy of one ResNet-34+MLP pass) / (energy of one SNN pass), four models taken as given from `energy_audit_v2` and `energy_memory`: **5.66** (compute only), **2.65** (+ 1 MB on-chip SRAM), **0.45** and **0.28** (+ DRAM at 1.3 / 2.6 nJ per 64 bit; values below 1 mean the SNN costs MORE). Cost in ResNet-34-pass units: ANN with k copies = k, SNN with k copies = k / r.
**Procedure:** for every r and every SNN k, find the largest measured ANN k_a with cost k_a <= SNN cost; report both accuracies and the difference. If the SNN cost is below 1 ANN pass, say so (no ANN run fits). If the SNN cost exceeds 8 (the largest measured ANN k), mark "not comparable" (the ANN has unmeasured headroom). **No significance claim** (point estimates; k grid is coarse; energies are first-order estimates). State all four r values, no selection.

## Roles (proposed Oct 31; confirm)

| Person | Takes |
|---|---|
| P. Manikanta (laptop GPU, active) | T5 stability fix, then T4 per-image concepts |
| G. Govardhan Satya | T2 on Kaggle (AwA2), CVPR template, coordination with the guide |
| K. Deekshith | Related work, literature table, references check |
| CH. S. S. Bhargav | Figures (`make_figures.py`), number audit #1 and #2 |
| All | OpenReview profile with institutional email by Nov 9; reviewer duty check |

### Note 2026-11-04 (Manikanta, BEFORE running R3-B): how the round-3 rules are applied
- R3-B (a)/(b): rates pooled over the 5 seeds (every image x seed); 95 % CI = paired bootstrap over test images (10,000 resamples, seed 20260826; all seeds of a drawn image kept together); "30 % lower" = 1 - rate(NOISE-AUG) / rate(STANDARD) on the pooled rates, together with CI upper bound of the difference < 0.
- R3-B (c) and the bonus: same paired bootstrap on per-image correctness averaged over seeds.
- Reference: ResNet-34 + MLP main heads (aug_views, seeds 0-2), reported in E2/E3, not part of the rule.
- E3: test features re-extracted at P0/P1/P2 (backbone only, heads at P0, as T5.8); saved for R3-C.
- Noise for extraction: per (eps, view, image) generator seed 20261104 + 1,000,003*eps_index + 10,007*view + image_index. NOISE-AUG source draw: separate generator seed + 5,000,011, so the view draws equal STANDARD's.
- R3-A fp32-vs-fp32 comparisons reported as the mean of the 3 pairs. Jobs run one at a time (R3-A after R3-B, not in parallel).

### R3-B RESULT (logged 2026-11-04, after the run; rule above unchanged)
**NO METHOD CLAIM.** (a) E2 flip rate at eps 1e-6: STANDARD 33.8 %, NOISE-AUG 32.6 % (ResNet-34 0.1 %), diff -1.2 pt [-2.4, -0.0], relative reduction 4 % (needed 30 %) -> not met. (b) E3 changed predictions P0->P1 31.5 -> 30.4 %, P0->P2 30.7 -> 29.6 % (diff -1.1 [-1.6, -0.6] each, 4 % relative) -> not met. (c) E1 met: NOISE-AUG 59.34 vs STANDARD 58.53, +0.81 [+0.47, +1.16], positive in 5/5 seeds. E4 (k = 8 TTA, set A): 67.53 vs 67.45 (+0.08).
STANDARD reproduces the aug_views runs exactly (seeds 0-2: 58.77 / 58.37 / 58.65). Extraction clean check corr 1.0000 on all 8 views; P0 check 1.0000.
Reading: training the head on noisy draws does not reduce per-image instability; the E1 gain meets the numbers of the "also more accurate" line, but that line was conditional on a method claim, so it is reported as a descriptive side result only (regularisation-like; it disappears under k = 8 TTA). RTX 3050 6 GB, torch 2.6.0+cu124; extraction 56 min, training ~0.7 min per head.

### R3-A RESULT (logged 2026-11-04, after the run; rule above unchanged)
100 test images, 38 spiking layers (last = the CBM hook layers.2.6.down.0), fp64 reference on the laptop GPU, 1.3 min.
- "divergence grows with depth": **NOT allowed** (Spearman 0.682 at eps 1e-7; 0.663 at 1e-6; needed 0.8). Descriptive: differences grow over the first ~15-20 layers (eps 1e-7: 0.0000 % at layer 1 -> 0.4 % at layer 13 -> 2.7 % at layer 20), then stay at a level that alternates with layer type (up/activation_in layers ~4-5 %, conv/down layers ~1 %); at the hook 0.57 % (1e-7), 1.98 % (1e-6).
- "every fp32 configuration is about equally far from the fp64 reference as from each other": **ALLOWED** (last-layer ratios 1.00 / 1.87 / 1.00 for P0 / P1 / P2 vs the fp32-pair mean 2.91 %). Note: TF32-off (P1) is the closest to fp64 (1.56 %) and the 1.87 ratio is near the limit.
- Descriptive: once an image differs at a layer it differs at every later layer (share of images with any difference rises to 31 % (1e-7) / 92 % (1e-6) by layer 7 and stays constant; at 1e-7 most inputs are unchanged after fp32 rounding). fp64 vs every fp32 setting: all 100 images differ from layer 2 on.
