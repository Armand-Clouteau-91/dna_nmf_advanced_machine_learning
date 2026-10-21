"""Outils communs du projet : chargement des données, ordre des 96 cases,
graphique standard en 96 barres, similarité cosinus.

Utilisation depuis un notebook du dossier notebooks/ :
    import sys; sys.path.append('../src')
    from signatures import *
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --- Les 96 cases, dans l'ordre standard COSMIC -------------------------------
SUBS = ['C>A', 'C>G', 'C>T', 'T>A', 'T>C', 'T>G']
BASES = ['A', 'C', 'G', 'T']
CHANNELS = [f'{a}[{s}]{b}' for s in SUBS for a in BASES for b in BASES]
# Couleurs utilisées par tout le domaine pour les 6 changements
SUB_COLORS = {'C>A': '#1EBFF0', 'C>G': '#050708', 'C>T': '#E62725',
              'T>A': '#CBCACB', 'T>C': '#A1CF64', 'T>G': '#EDC8C5'}


def load_data(data_dir='../data'):
    """Charge tout ce dont le projet a besoin.

    Renvoie un dictionnaire :
      M_tcga   : DataFrame 96 cases x 9 493 tumeurs (exomes TCGA), comptes
      info     : DataFrame une ligne par tumeur TCGA (type, patient, nb de mutations, tabac)
      M_pcawg  : DataFrame 96 cases x 2 780 génomes entiers (PCAWG)
      info_pcawg
      cosmic        : DataFrame 96 x 101 signatures COSMIC v3.6, version génome
      cosmic_exome  : idem, renormalisé pour les exomes (à utiliser avec TCGA)
      cosmic_v2     : ancien catalogue, 30 signatures (pour la couche 3)
    """
    d = Path(data_dir)
    M_tcga = pd.read_csv(d / 'tcga_exomes_sbs96.csv', index_col=0)
    info = pd.read_csv(d / 'tcga_exomes_echantillons.csv').set_index('colonne')
    M_pcawg = pd.read_csv(d / 'pcawg_genomes_sbs96.csv', index_col=0)
    info_pcawg = pd.read_csv(d / 'pcawg_genomes_echantillons.csv').set_index('colonne')

    def read_cosmic(name):
        s = pd.read_csv(d / name, sep='\t', index_col=0)
        return s.loc[CHANNELS]

    data = dict(
        M_tcga=M_tcga.loc[CHANNELS], info=info.loc[M_tcga.columns],
        M_pcawg=M_pcawg.loc[CHANNELS], info_pcawg=info_pcawg.loc[M_pcawg.columns],
        cosmic=read_cosmic('COSMIC_v3.6_SBS_GRCh37.txt'),
        cosmic_exome=read_cosmic('COSMIC_v3.6_SBS_GRCh37_exome.txt'),
        cosmic_v2=read_cosmic('COSMIC_v2_SBS_GRCh37.txt'),
    )
    return data


def cosine(a, b):
    """Similarité cosinus entre deux profils (1 = même forme, 0 = rien en commun)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def cosine_matrix(A, B):
    """Similarités cosinus entre les colonnes de A (96 x p) et celles de B (96 x q)."""
    A = np.asarray(A, float); B = np.asarray(B, float)
    A = A / (np.linalg.norm(A, axis=0, keepdims=True) + 1e-12)
    B = B / (np.linalg.norm(B, axis=0, keepdims=True) + 1e-12)
    return A.T @ B


def plot_96(profile, title='', ax=None, as_percent=True, ylabel=None):
    """Graphique standard d'un profil sur les 96 cases.

    profile : 96 valeurs dans l'ordre de CHANNELS (comptes ou probabilités).
    as_percent : convertit en pourcentage du total (pratique pour comparer des formes).
    """
    v = np.asarray(profile, float)
    if as_percent:
        v = 100 * v / (v.sum() + 1e-12)
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 2.6))
    colors = [SUB_COLORS[c[2:5]] for c in CHANNELS]
    ax.bar(range(96), v, color=colors, width=0.8)
    for k, s in enumerate(SUBS):
        ax.text(16 * k + 7.5, 1.02, s, transform=ax.get_xaxis_transform(),
                ha='center', va='bottom', fontsize=9, fontweight='bold', color=SUB_COLORS[s] if s != 'C>G' else '#333333')
        if k:
            ax.axvline(16 * k - 0.5, color='#dddddd', lw=0.8, zorder=0)
    ax.set_xlim(-0.6, 95.6)
    ax.set_xticks(range(96))
    ax.set_xticklabels([c[0] + c[2] + c[6] for c in CHANNELS], rotation=90, fontsize=5.5, family='monospace')
    ax.set_ylabel(ylabel or ('% des mutations' if as_percent else 'mutations'))
    ax.spines[['top', 'right']].set_visible(False)
    if title:
        ax.set_title(title, loc='left', fontsize=11, pad=16)
    return ax


def sub_shares(M):
    """Part de chacun des 6 changements (C>A, …) dans chaque colonne de M."""
    M = pd.DataFrame(M)
    groups = [c[2:5] for c in M.index]
    s = M.groupby(groups).sum().loc[SUBS]
    return s / s.sum(axis=0)
