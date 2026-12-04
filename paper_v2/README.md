# Updated IEEE paper and supplementary report (December 2026)

## Files

- `main.tex`, `main.pdf`: the paper, IEEE conference format (IEEEtran), 9 pages including references (the two state-of-the-art comparison tables and the 2025-2026 literature added in December 2026 took it from 8 to 9 pages).
- `supplement.tex`, `supplement.pdf`: the detailed supplementary report (13 pages): registry of every decision rule with its outcome, per-seed results, ablations, calibration, concept validity, grounding, gallery, AwA2, SUN Attribute, energy, the full reliability study, negative results, literature search and deviations.
- `refs.bib`: references (shared by both documents).
- `figs/`: figures (vector PDF; four gallery images as JPG). `fig_concepts.pdf` and `fig_reliability.pdf` are the main-paper figures; Fig. 1 is drawn in `main.tex` with TikZ.
- `make_figures_v2.py` and `data/`: regenerate the new figures. Every value is read from a saved report (copied into `data/`) or, for the AwA2 runs, typed from `EXPERIMENTS.md` with the source named next to it. Run: `python make_figures_v2.py` (needs matplotlib and a LaTeX installation, because the figures use LaTeX fonts).
- `base_*.pdf` in `figs/` are the three figures of the October paper, reused in the supplement.

## Compile

- Locally: `latexmk -pdf main.tex` and `latexmk -pdf supplement.tex`.
- Overleaf (project AID_Gp7_Manikanta): `main.tex`, `refs.bib` and the paper figures sit in the project root; the supplement sits in its own folder `supplement/` with its own copy of `refs.bib` and its figures in `supplement/figs/`, plus the compiled `Supplementary_Report.pdf`. The main document stays `main.tex`; to rebuild the supplement, set the main document (Settings > Compiler) to `supplement/supplement.tex`, recompile, replace the PDF, and set it back to `main.tex`.

## Authors

Five authors, in this order (same in the paper and the supplement): P. Manikanta, K. Deekshith, G. Govardhan Satya, CH. S. S. Bhargav, Smriti Govind. The Acknowledgment holds only the AI-use disclosure.

## Before submitting

- [ ] Confirm that the AI-use sentence in the Acknowledgment matches how AI was actually used.
- [ ] Check the target conference's page limit and rules. The paper is 9 pages including references; if the limit is 8, move Table VII or Table IV to the supplement.
- [ ] Check whether the conference accepts supplementary material. If it does not, replace the four mentions of "the supplement" in `main.tex` with the GitHub link.
- [x] Push the scripts and reports to GitHub, so that the code-availability sentence is true (December 2026: reports pushed as JSON, Markdown, CSV and figures; model weights and feature caches are not in the repository because of their size).
- [ ] If the venue is double-blind: remove names, e-mails, the GitHub link and the "base paper" wording.
- [ ] Optional: repeat the literature queries in Google Scholar, IEEE Xplore and Scopus (supplement, Section S12) and keep the hit counts.

## What changed from the October paper

- December 2026 (author list): five authors with P. Manikanta first and the guide, Smriti Govind, as fifth author, in both documents; the "[guide's name]" placeholder was removed from the Acknowledgment.
- December 2026: two state-of-the-art comparison tables (Table VI: published concept bottleneck models on CUB; Table VII: spiking models and explanations of spiking networks), a new Section V-G, and a related-work section that names 2025-2026 papers and the gap each leaves.

- Three datasets instead of one (CUB, AwA2, SUN Attribute) and ten seeds for the improved recipe.
- New sections: visual grounding (pointing game), per-image concept validity and corrections, class-probability calibration, and per-image reliability (noise, floating-point mode, another GPU, layer divergence, confidence, test-time averaging).
- Corrections of the October text: the concept-validity numbers now come from the GPU rerun; the survey sentence about CBM encoders was corrected (the survey lists MLP, CNN, CLIP-like, transformer, language and vision-language encoders and a miscellaneous class, with no spiking category); the energy SRAM column is described as an optimistic case rather than a "lower bound".
