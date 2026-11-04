"""Copies into data/ the profiles of Figure 4, so that the Overleaf project stays self-contained.
Run from the rapport/ folder, with the project's environment:  python figures/export_tcga_profiles.py

Source: ../resultats/03b/solutions/C_K*.npz (masked variant, lowest-loss solution). Columns are
chosen by the rules of notebook 03c: tobacco = the column closest to SBS4 among those closer to SBS4
than to SBS45; second = the unmasked column closest to SBS45.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROJECT = ROOT.parent
sys.path.insert(0, str(PROJECT / "src"))
from signatures import CHANNELS, cosine_matrix

C = pd.read_csv(ROOT / "data" / "cosmic_exome_subset.csv", index_col=0).loc[CHANNELS]
S4, S45 = C[["SBS4"]].values, C[["SBS45"]].values


def solution(K):
    return dict(np.load(PROJECT / "resultats" / "03b" / "solutions" / f"C_K{K}.npz", allow_pickle=False))


def tobacco(sol):
    c4, c45 = cosine_matrix(sol["S"], S4)[:, 0], cosine_matrix(sol["S"], S45)[:, 0]
    return int(np.where(c4 > c45, c4, -1).argmax())


def second(sol):
    c = cosine_matrix(sol["S"], S45)[:, 0].copy()
    c[int(sol["k"])] = -1
    return int(c.argmax())


K6, K7 = solution(6), solution(7)
out = pd.DataFrame({
    "tobacco_K6": K6["S"][:, tobacco(K6)],
    "tobacco_K7": K7["S"][:, tobacco(K7)],
    "second_K7": K7["S"][:, second(K7)],
}, index=CHANNELS)
out.to_csv(ROOT / "data" / "tcga_tobacco_profiles.csv", float_format="%.6g")
print(pd.DataFrame({"SBS4": cosine_matrix(out.values, S4)[:, 0], "SBS45": cosine_matrix(out.values, S45)[:, 0]},
                   index=out.columns).round(3))
