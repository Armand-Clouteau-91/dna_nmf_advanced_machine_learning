# Report (Overleaf project)

- `main.tex`: the report (pdfLaTeX + BibTeX, the Overleaf defaults). Final version; set `\drafttrue`
  at the top to bring back the to-do boxes used while drafting.
- `refs.bib`: references.
- `figures/make_figures.py`: regenerates Figures 2 and 3 from `data/` (`python figures/make_figures.py`,
  run from this folder). `figures/export_tcga_profiles.py` exports the columns of Figure 4 from the
  notebooks; `fig_tcga_tobacco.pdf` needs `data/tcga_tobacco_profiles.csv`, produced by notebook 03b.
- `data/cosmic_exome_subset.csv`: 7 signatures of COSMIC v3.6, exome version, copied from
  `../data/COSMIC_v3.6_SBS_GRCh37_exome.txt` (6 significant digits).
- `data/sim_02c_variants.csv`: per-simulation results of notebook 02c, copied from
  `../resultats/02c/variantes_*.csv`; used for Figure 3.

Every number in the text was checked against the notebooks and the files in `../resultats/`
on 20 December 2026. Figure 1 is drawn in TikZ inside `main.tex`.
