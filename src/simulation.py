"""Simulation de tumeurs dont on connaît la bonne réponse (S_vrai et E_vrai).

Utilisation depuis un notebook du dossier notebooks/ :
    import sys; sys.path.append('../src')
    from simulation import simuler

    sim = simuler(D['cosmic_exome'], rare='SBS10a', n_poumon=n_p, n_melanome=n_m, graine=0)
"""
import numpy as np
import pandas as pd

SIGNATURES_BASE = ['SBS1', 'SBS2', 'SBS4', 'SBS5', 'SBS7a', 'SBS13', 'SBS45']
ARTEFACT = 'SBS45'

# Hypothèses de simulation, pas des mesures : paramètres de Dirichlet du mélange de causes
# d'une tumeur. Plus la valeur est grande, plus la cause pèse et varie peu d'une tumeur à l'autre.
MELANGES = {
    'poumon': {'SBS4': 4.0, 'SBS5': 2.0, 'SBS1': 0.5, 'SBS2': 0.5, 'SBS13': 0.5},
    'melanome': {'SBS7a': 8.0, 'SBS5': 1.0, 'SBS1': 0.3},
}


def simuler(cosmic, rare, n_poumon, n_melanome, graine=0, part_plaque=0.05,
            part_plaque_melanome=0.9, n_rare=30, part_rare_hyper=0.5, seuil_hyper=1000,
            melanges=MELANGES):
    """Simule une cohorte de la même taille que les vraies données.

    cosmic : catalogue (96 x signatures), version exome pour imiter TCGA
    rare : nom de la signature rare, portée par n_rare tumeurs
    n_poumon, n_melanome : vrais nombres de mutations, tirés avec remise groupe par groupe
    part_plaque : part des tumeurs touchées par l'artefact, surtout des mélanomes
    part_rare_hyper : part des tumeurs à signature rare qu'on rend hypermutées (n > seuil_hyper)
    melanges : paramètres de Dirichlet de chaque groupe

    Renvoie un dictionnaire : X (comptes 96 x tumeurs), S_vrai, E_vrai (K x tumeurs), info.
    """
    rng = np.random.default_rng(graine)
    n_poumon, n_melanome = np.asarray(n_poumon), np.asarray(n_melanome)
    signatures = SIGNATURES_BASE + [rare]
    S_vrai = cosmic[signatures]
    colonne = {s: k for k, s in enumerate(signatures)}

    groupe = np.array(['poumon'] * len(n_poumon) + ['melanome'] * len(n_melanome))
    T = len(groupe)
    n = np.concatenate([rng.choice(n_poumon, len(n_poumon)), rng.choice(n_melanome, len(n_melanome))])

    # Le mélange de causes de chaque tumeur, selon son groupe
    P = np.zeros((len(signatures), T))
    for g, melange in melanges.items():
        lignes = [colonne[s] for s in melange]
        P[np.ix_(lignes, np.flatnonzero(groupe == g))] = rng.dirichlet(
            list(melange.values()), size=(groupe == g).sum()).T

    # L'artefact : un groupe de tumeurs qui joue le rôle d'une plaque de séquençage
    n_plaque = round(part_plaque * T)
    n_plaque_mel = round(part_plaque_melanome * n_plaque)
    plaque = np.concatenate([
        rng.choice(np.flatnonzero(groupe == 'melanome'), n_plaque_mel, replace=False),
        rng.choice(np.flatnonzero(groupe == 'poumon'), n_plaque - n_plaque_mel, replace=False)])
    part = rng.beta(8, 2, size=n_plaque)
    P[:, plaque] *= 1 - part
    P[colonne[ARTEFACT], plaque] = part

    # La signature rare : peu de tumeurs, dont certaines deviennent hypermutées
    autres = np.setdiff1d(np.arange(T), plaque)
    porteuses = rng.choice(autres, n_rare, replace=False)
    part = rng.beta(4, 4, size=n_rare)
    P[:, porteuses] *= 1 - part
    P[colonne[rare], porteuses] = part
    n_hyper = round(part_rare_hyper * n_rare)
    reservoir = np.concatenate([n_poumon, n_melanome])
    n[porteuses[:n_hyper]] = rng.choice(reservoir[reservoir > seuil_hyper], n_hyper)

    # Les comptes observés : une loi de Poisson autour de S_vrai x E_vrai
    noms = [f'tumeur_{t:04d}' for t in range(T)]
    E_vrai = pd.DataFrame(P * n, index=signatures, columns=noms)
    X = pd.DataFrame(rng.poisson(S_vrai.values @ E_vrai.values), index=S_vrai.index, columns=noms)

    info = pd.DataFrame({'groupe': groupe, 'n_attendu': n, 'plaque': False, 'rare': False}, index=noms)
    info['plaque'] = info.index.isin([noms[t] for t in plaque])
    info['rare'] = info.index.isin([noms[t] for t in porteuses])
    return dict(X=X, S_vrai=S_vrai, E_vrai=E_vrai, info=info)
