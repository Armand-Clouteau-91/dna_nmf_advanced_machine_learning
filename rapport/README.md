# Report (Overleaf project)

- `main.tex`: the report (pdfLaTeX + BibTeX, the Overleaf defaults). Set `\draftfalse` at the top to hide the orange to-do boxes and the orange "to check" numbers.
- `refs.bib`: references.
- `figures/make_figures.py`: regenerates every figure from `data/cosmic_exome_subset.csv` (`python figures/make_figures.py`, run from this folder).
- `data/cosmic_exome_subset.csv`: 7 signatures of COSMIC v3.6, exome version, copied from `../data/COSMIC_v3.6_SBS_GRCh37_exome.txt` (rounded to 6 significant digits).

Orange numbers come from exploratory scripts and must be reproduced in notebook 01 before submission.
- `data/sim_02c_variants.csv`: per-simulation results of notebook 02c (four variants), copied from `resultats/02c/variantes_*.csv`; used for Figure 3.
- `data/tcga_tobacco_profiles.csv`: three columns of the masked variant on TCGA, for Figure 4, written by `figures/export_tcga_profiles.py` from `../resultats/03b/solutions/` (this script needs the whole project; the others do not).
