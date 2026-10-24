# IEEE paper: Calibrated Concept Bottleneck Models on a Frozen Spiking Vision Backbone

Files

- `main.tex`: the paper (IEEEtran conference format, two columns).
- `refs.bib`: references (43 entries; checked against the original papers).
- `literature_survey.tex`: supplement with the literature search protocol and the closest prior work.
- `figs/`: the result figure (vector PDF). The model diagram is drawn in `main.tex` with TikZ.
- `make_figures.py`: regenerates `figs/`.
  - Every number in it is copied from a report in this repository; the source is named in each block.
  - The reliability diagram is recomputed from the saved test outputs.
  - Run: `python make_figures.py "<path to SpikingResformer-cbm>"`.
- `main.pdf`: the compiled paper.

Compile

- **Overleaf:** New Project > Upload Project > upload the zip. Then click Recompile; pdfLaTeX is the default compiler.
- **Locally:** `latexmk -pdf main.tex`.

Before submitting (status October 2026)

- [x] Authors, department, institution and e-mail (four authors, as in the department template).
- [ ] The guide's name in the Acknowledgment.
- [ ] Confirm the AI-use sentence in the Acknowledgment matches how AI was actually used.
- [ ] The target venue's page limit and template rules. The draft is currently 9 pages including references.
- [ ] Re-run `concept_evidence.py`, `stability_broad.py` and `ablation_att_lambda.py` on the GPU and update Sections V-D/V-E/V-G
      (the concept-validity numbers in Table VI were computed on a CPU from the same checkpoints).
- [x] Literature search and positioning table (Section II, Table I); supplement `literature_survey.tex`.

Where the numbers come from

All numbers come from the repository reports listed in `REVIEW_RESULTS.md` (section 7). The reports for these parts of the paper are:

- The per-image stability test (Section V-I): `stability_test.py` on all test images on the GPU, results in `stability/report.md`; broadened to all seeds, ResNet-34 + MLP, the improved models and CPU vs GPU by `stability_broad.py` (`stability_broad/report.md`).
- The patched-neuron check (Section III-A): `hook_check.py`, with results in `hook_check/report.md` and `hook_check/report.json`.
- The NEC comparison with VLG-CBM: `nec_sparse/nec_sparse_report.md`.
- The size-matched random baseline (Table IV, Section V-E): `nec_random112.py`, with results in `nec_random112/nec_random112_report.md`.
- The five-seed equivalence test (Section V-A): `equivalence_5seed.py`, with results in `equivalence_5seed/equivalence_5seed_report.md`.
- Energy at one precision for arithmetic and memory (Section V-F): `energy_precision.py`, with results in `energy_precision/report.md`.
- ANN live augmentation (Section V-B): `live_aug_ann.py`, with results in `live_aug_ann/report.md` (class-accuracy selection) and the concept-AUC-selection check reported in the paper.
- Concept-loss go/no-go (Section V-E, Table V): `gonogo_step1.py` and `nec_oracle.py`, with results in `gonogo_step1/report.md` (seeds 0-2), `report_seeds34.md` (confirmation) and `report_seeds01234.md` (pooled), and `nec_oracle/report.md`.
- Attention readout (Section V-F, last row of Table IV): `gonogo_step2.py`, with results in `gonogo_step2/report.md`. Note: Fig. energy_memory.pdf is no longer used in the paper (its numbers are in Table V).
- Analyses repeated on the improved model (Section V-F, last paragraph): `improved_analyses.py`, with results in `improved_analyses/report.md`.
- Calibration detail (per-concept, rare concepts, split-half Platt), per-image concept validity, intervention with per-image labels and faithfulness tests (Sections V-C to V-E, Table VI): `concept_evidence.py`, results in `concept_evidence/report.md`.
- Attention x concept-loss factorial ablation: `ablation_att_lambda.py`, results in `ablation_att_lambda/report.md`.
- Everything above, with environment versions, checkpoint hashes and configurations: `repro_manifest.py` writes `repro/MANIFEST.md`.
