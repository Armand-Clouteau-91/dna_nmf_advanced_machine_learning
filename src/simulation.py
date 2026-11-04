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

# Les plaques marquées dans les vraies données (type, plaque, tumeurs à artefact), 73 au total
PLAQUES_REELLES = [('Skin-Melanoma', 'A196', 29), ('Skin-Melanoma', 'A197', 24), ('Skin-Melanoma', 'A19A', 12),
                   ('Lung-AdenoCa', '1945', 5), ('Lung-AdenoCa', '2063', 3)]

# Le second artefact du notebook 04 : les plus grandes plaques hors de celles de SBS45, 73 tumeurs aussi
SECOND_ARTEFACT = 'SBS60'
PLAQUES_SECOND = [('Skin-Melanoma', 'A372', 20), ('Lung-SCC', 'A26M', 20), ('Lung-AdenoCa', '0746', 15),
                  ('Lung-AdenoCa', '2238', 10), ('Lung-SCC', '2244', 8)]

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


def simuler_plaques(cosmic, rare, etiquettes, graine=0, plaques_touchees=PLAQUES_REELLES, n_rare=30,
                    part_rare_hyper=0.5, seuil_hyper=1000, melanges=MELANGES, part_non_fumeurs_max=0.0,
                    second_artefact=None, plaques_second=PLAQUES_SECOND):
    """Simule une cohorte qui garde la vraie structure des plaques.

    etiquettes : table des vraies tumeurs, avec type_cancer, plaque et n_mutations. Chaque tumeur
        simulée garde un couple (type, plaque) réel, et son n est tiré parmi les n de ce couple :
        le nombre de mutations dépend donc de la plaque, comme dans les vraies données.
    plaques_touchees : (type, plaque, nombre de tumeurs à artefact). Liste vide = pas d'artefact.
    part_non_fumeurs_max : si positive, la part de poumons sans tabac varie d'une plaque à l'autre,
        de 0 à ce maximum. Sert à vérifier qu'un lien biologique n'est pas pris pour un artefact.
    second_artefact : signature d'un second artefact, posé sur plaques_second. None = un seul artefact.

    Renvoie un dictionnaire : X, S_vrai, E_vrai, info (une ligne par tumeur), plaques_touchees
    (celles de SBS45) et artefacts ({signature : ses plaques}).
    """
    rng = np.random.default_rng(graine)
    types = etiquettes['type_cancer'].values
    plaques = etiquettes['plaque'].values.astype(str)
    reels = etiquettes['n_mutations'].values
    T = len(types)
    groupe = np.where(types == 'Skin-Melanoma', 'melanome', 'poumon')
    signatures = SIGNATURES_BASE + ([second_artefact] if second_artefact else []) + [rare]
    S_vrai = cosmic[signatures]
    colonne = {s: k for k, s in enumerate(signatures)}

    # Le nombre de mutations est tiré dans la plaque de la tumeur
    n = np.zeros(T, dtype=int)
    for t, plaque in sorted(set(zip(types, plaques))):
        lignes = np.flatnonzero((types == t) & (plaques == plaque))
        n[lignes] = rng.choice(reels[lignes], len(lignes))

    # Le mélange de causes. En option, certains poumons n'ont presque pas de tabac,
    # dans une proportion propre à chaque plaque
    sans_tabac = np.zeros(T, dtype=bool)
    if part_non_fumeurs_max > 0:
        for plaque in np.unique(plaques[groupe == 'poumon']):
            lignes = np.flatnonzero((plaques == plaque) & (groupe == 'poumon'))
            sans_tabac[lignes] = rng.random(len(lignes)) < rng.uniform(0, part_non_fumeurs_max)

    P = np.zeros((len(signatures), T))
    cas = [(melanges['melanome'], groupe == 'melanome'),
           (melanges['poumon'], (groupe == 'poumon') & ~sans_tabac),
           ({**melanges['poumon'], 'SBS4': 0.2}, (groupe == 'poumon') & sans_tabac)]
    for melange, choix in cas:
        if choix.any():
            lignes = [colonne[s] for s in melange]
            P[np.ix_(lignes, np.flatnonzero(choix))] = rng.dirichlet(list(melange.values()), size=choix.sum()).T

    # L'artefact : dans les plaques touchées, seule une partie des tumeurs l'a
    a_artefact = np.zeros(T, dtype=bool)
    for t, plaque, nombre in plaques_touchees:
        lignes = np.flatnonzero((types == t) & (plaques == plaque))
        a_artefact[rng.choice(lignes, nombre, replace=False)] = True
    lignes = np.flatnonzero(a_artefact)
    part = rng.beta(8, 2, size=len(lignes))
    P[:, lignes] *= 1 - part
    P[colonne[ARTEFACT], lignes] = part

    # Le second artefact, de la même façon, sur d'autres plaques
    a_second = np.zeros(T, dtype=bool)
    if second_artefact:
        for t, plaque, nombre in plaques_second:
            lignes = np.flatnonzero((types == t) & (plaques == plaque))
            a_second[rng.choice(lignes, nombre, replace=False)] = True
        lignes = np.flatnonzero(a_second)
        part = rng.beta(8, 2, size=len(lignes))
        P[:, lignes] *= 1 - part
        P[colonne[second_artefact], lignes] = part

    # La signature rare, comme dans simuler()
    porteuses = rng.choice(np.flatnonzero(~a_artefact & ~a_second), n_rare, replace=False)
    part = rng.beta(4, 4, size=n_rare)
    P[:, porteuses] *= 1 - part
    P[colonne[rare], porteuses] = part
    n_hyper = round(part_rare_hyper * n_rare)
    n[porteuses[:n_hyper]] = rng.choice(reels[reels > seuil_hyper], n_hyper)
    est_rare = np.zeros(T, dtype=bool)
    est_rare[porteuses] = True

    noms = [f'tumeur_{t:04d}' for t in range(T)]
    E_vrai = pd.DataFrame(P * n, index=signatures, columns=noms)
    X = pd.DataFrame(rng.poisson(S_vrai.values @ E_vrai.values), index=S_vrai.index, columns=noms)
    info = pd.DataFrame({'type_cancer': types, 'plaque': plaques, 'groupe': groupe, 'n_attendu': n,
                         'artefact': a_artefact, 'second_artefact': a_second, 'rare': est_rare, 'sans_tabac': sans_tabac}, index=noms)
    artefacts = {ARTEFACT: sorted({str(p) for _, p, _ in plaques_touchees})}
    if second_artefact:
        artefacts[second_artefact] = sorted({str(p) for _, p, _ in plaques_second})
    return dict(X=X, S_vrai=S_vrai, E_vrai=E_vrai, info=info,
                plaques_touchees=artefacts[ARTEFACT], artefacts=artefacts)
