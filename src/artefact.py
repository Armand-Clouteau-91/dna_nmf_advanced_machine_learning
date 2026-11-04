"""Repérer une composante liée aux plaques de séquençage et les plaques touchées.

detecter_plaques() est la procédure du notebook 02b, detecter_plaques_queue() celle du 02c,
detecter_sequentiel() celle du 04.

La détection ne reçoit aucune information sur la forme de l'artefact : elle ne regarde que
le lien entre les expositions et les plaques. Procédure décidée dans notes.md :
Kruskal-Wallis par composante, puis Mann-Whitney par plaque, avec des permutations
stratifiées (les plaques ne sont mélangées qu'entre tumeurs du même type de cancer).
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from signatures import CHANNELS

# Hypothèses de construction de la signature synthétique, fixées avant tout résultat.
# Les publications donnent le mécanisme et le contexte, pas ces pourcentages.
# Costello et al., Nucleic Acids Research 2013 : C>A, oxydation pendant le découpage de l'ADN.
# Stewart et al., Science 2018, commentaire de Chen et al. 2017 : pic au contexte CCG>CAG.
PART_C_A = 0.90
RAPPORT_PIC_CCG = 5.0


def signature_8oxog():
    """Profil synthétique du dommage 8-oxoguanine, construit sans utiliser COSMIC."""
    bloc = np.array(['C>A' in c for c in CHANNELS])
    profil = np.where(bloc, PART_C_A / bloc.sum(), (1 - PART_C_A) / (~bloc).sum())
    pic = CHANNELS.index('C[C>A]G')
    poids = np.ones(bloc.sum())
    poids[np.flatnonzero(bloc).tolist().index(pic)] = RAPPORT_PIC_CCG
    profil[bloc] = PART_C_A * poids / poids.sum()
    return pd.Series(profil, index=CHANNELS, name='8-oxoG synthétique')


def benjamini_hochberg(p):
    """Renvoie les p-valeurs ajustées (q) de Benjamini-Hochberg."""
    p = np.asarray(p, float)
    ordre = np.argsort(p)
    q = p[ordre] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    resultat = np.empty(len(p))
    resultat[ordre] = np.minimum(q, 1.0)
    return resultat


def _strates(plaques, types, n_perm, rng):
    """Prépare une permutation par strate : un seul mélange des tumeurs, réutilisé par composante."""
    strates = []
    for t in pd.unique(types):
        lignes = np.flatnonzero(types == t)
        etiquettes, codes = np.unique(plaques[lignes], return_inverse=True)
        if len(etiquettes) < 2:
            continue
        N = len(lignes)
        G = np.zeros((N, len(etiquettes)))
        G[np.arange(N), codes] = 1
        perms = rng.permuted(np.tile(np.arange(N, dtype=np.int32), (n_perm, 1)), axis=1)
        strates.append(dict(type=t, lignes=lignes, etiquettes=etiquettes, G=G, perms=perms))
    return strates


def _kruskal_stratifie(v, strates, n_perm):
    """Somme par strate de la statistique H, observée et sous les permutations."""
    observe, permute = 0.0, np.zeros(n_perm)
    for s in strates:
        r = rankdata(v[s['lignes']])
        N = len(r)
        _, comptes = np.unique(r, return_counts=True)
        correction = 1 - (comptes ** 3 - comptes).sum() / (N ** 3 - N)
        if correction == 0:
            continue
        tailles = s['G'].sum(axis=0)
        constante = 12 / (N * (N + 1))
        h = lambda R: (constante * (R ** 2 / tailles).sum(axis=-1) - 3 * (N + 1)) / correction
        observe += h(r @ s['G'])
        permute += h(r[s['perms']] @ s['G'])
    return observe, permute


def _mann_whitney_plaques(v, strates, n_perm):
    """Une ligne par couple (type, plaque) : la plaque a-t-elle des valeurs plus hautes que les autres ?"""
    lignes = []
    for s in strates:
        r = rankdata(v[s['lignes']])
        observe = r @ s['G']
        permute = r[s['perms']] @ s['G']
        p = (1 + (permute >= observe).sum(axis=0)) / (n_perm + 1)
        for etiquette, taille, valeur in zip(s['etiquettes'], s['G'].sum(axis=0), p):
            lignes.append(dict(type=s['type'], plaque=etiquette, taille=int(taille), p=valeur))
    return pd.DataFrame(lignes)


def detecter_plaques(E, plaques, types, n_perm=10_000, alpha=0.05, graine=0, proportions=True):
    """Cherche la composante liée aux plaques, puis les plaques touchées.

    E : expositions (K x tumeurs) du passage 1
    plaques, types : plaque et type de cancer de chaque tumeur
    proportions : teste la part de chaque composante dans la tumeur. Sinon, les expositions
        brutes, sensibles aux plaques simplement plus mutées.

    Renvoie un dictionnaire :
      composantes : par composante, statistique, z (écart à la permutation) et p-valeurs
      composante  : indice de la candidate (le plus de plaques élevées parmi les significatives), ou None
      plaques_par_composante : nombre de plaques significativement élevées par composante
      plaques     : par couple (type, plaque), p et q de Benjamini-Hochberg (si candidate)
      touchees    : liste des plaques déclarées touchées
    """
    E = np.asarray(E, float)
    plaques, types = np.asarray(plaques), np.asarray(types)
    v = E / np.maximum(E.sum(axis=0), 1e-12) if proportions else E
    rng = np.random.default_rng(graine)
    strates = _strates(plaques, types, n_perm, rng)

    lignes = []
    for k in range(E.shape[0]):
        observe, permute = _kruskal_stratifie(v[k], strates, n_perm)
        lignes.append(dict(composante=k, H=observe,
                           z=(observe - permute.mean()) / max(permute.std(), 1e-12),
                           p=(1 + (permute >= observe).sum()) / (n_perm + 1)))
    composantes = pd.DataFrame(lignes)
    composantes['q'] = benjamini_hochberg(composantes['p'])

    # Par composante, les plaques significativement plus élevées que les autres de leur type
    tables, nombres = {}, []
    for k in range(E.shape[0]):
        table = _mann_whitney_plaques(v[k], strates, n_perm)
        table['q'] = benjamini_hochberg(table['p'])
        tables[k] = table
        nombres.append(int(table.loc[table['q'] <= alpha, 'plaque'].nunique()))

    # La candidate : la composante significative qui a le plus de plaques élevées, puis le plus grand z.
    # Kruskal-Wallis seul ne suffit pas : il est bilatéral, et un artefact fait aussi baisser
    # la part des autres causes dans ses plaques.
    candidates = composantes[(composantes['q'] <= alpha) & (np.array(nombres) > 0)]
    if candidates.empty:
        return dict(composantes=composantes, composante=None, plaques=None, touchees=[], plaques_par_composante=nombres)

    k = int(max(candidates['composante'], key=lambda c: (nombres[c], composantes.loc[c, 'z'])))
    table = tables[k]
    touchees = sorted(table.loc[table['q'] <= alpha, 'plaque'].unique())
    return dict(composantes=composantes, composante=k, plaques=table, touchees=touchees, plaques_par_composante=nombres)


def _queue_plaques(v, strates, n_perm, percentile):
    """Une ligne par couple (type, plaque) : la plaque a-t-elle trop de tumeurs très chargées ?

    Très chargée : au-dessus du percentile de la part de la composante dans le même type de cancer.
    Une plaque touchée en partie reste surtout normale, ce qu'un test sur les rangs voit mal.
    """
    lignes = []
    for s in strates:
        valeurs = v[s['lignes']]
        chargee = (valeurs > np.percentile(valeurs, percentile)).astype(float)
        observe = chargee @ s['G']
        permute = chargee[s['perms']] @ s['G']
        p = (1 + (permute >= observe).sum(axis=0)) / (n_perm + 1)
        for etiquette, taille, nombre, valeur in zip(s['etiquettes'], s['G'].sum(axis=0), observe, p):
            lignes.append(dict(type=s['type'], plaque=etiquette, taille=int(taille), chargees=int(nombre), p=valeur))
    return pd.DataFrame(lignes)


REGLES_OUVERTURE = {
    'BH 5 %': lambda t: t['q'] <= 0.05,
    'BH 20 %': lambda t: t['q'] <= 0.20,
    'p < 0,05': lambda t: t['p'] < 0.05,
}


def detecter_plaques_queue(E, plaques, types, n_perm=10_000, alpha=0.05, percentile=90, graine=0):
    """Détection du dernier tour : plus grand z, puis test de la queue haute par plaque.

    Toujours sur les proportions. La composante candidate est celle dont le z de Kruskal-Wallis
    est le plus grand parmi les significatives (Benjamini-Hochberg sur les K composantes).

    Renvoie un dictionnaire : composantes, composante (ou None), plaques (p et q par couple
    (type, plaque)) et ouvertures (plaques déclarées touchées, pour chaque règle).
    """
    E = np.asarray(E, float)
    plaques, types = np.asarray(plaques), np.asarray(types)
    v = E / np.maximum(E.sum(axis=0), 1e-12)
    strates = _strates(plaques, types, n_perm, np.random.default_rng(graine))

    lignes = []
    for k in range(E.shape[0]):
        observe, permute = _kruskal_stratifie(v[k], strates, n_perm)
        lignes.append(dict(composante=k, H=observe,
                           z=(observe - permute.mean()) / max(permute.std(), 1e-12),
                           p=(1 + (permute >= observe).sum()) / (n_perm + 1)))
    composantes = pd.DataFrame(lignes)
    composantes['q'] = benjamini_hochberg(composantes['p'])

    significatives = composantes[composantes['q'] <= alpha]
    if significatives.empty:
        return dict(composantes=composantes, composante=None, plaques=None,
                    ouvertures={nom: [] for nom in REGLES_OUVERTURE})

    k = int(significatives.loc[significatives['z'].idxmax(), 'composante'])
    table = _queue_plaques(v[k], strates, n_perm, percentile)
    table['q'] = benjamini_hochberg(table['p'])
    ouvertures = {nom: sorted(table.loc[regle(table), 'plaque'].unique()) for nom, regle in REGLES_OUVERTURE.items()}
    return dict(composantes=composantes, composante=k, plaques=table, ouvertures=ouvertures)


def _couples(table, alpha):
    """Les couples (type, plaque) significatifs d'une table de tests par plaque."""
    return set(zip(*[table.loc[table['q'] <= alpha, c] for c in ('type', 'plaque')]))


def detecter_sequentiel(E, plaques, types, masquees=(), n_perm=10_000, alpha=0.05, graine=0, garde_fou=False):
    """Un tour du masque séquentiel (notebook 04) : la meilleure candidate parmi les colonnes pas encore masquées.

    Les parts sont calculées sans les colonnes masquées : les parts somment à 1, donc une colonne
    d'artefact gardée dans le calcul ferait paraître les autres causes élevées sur les plaques propres.
    masquees : colonnes déjà masquées, ni testées ni comptées dans les parts.
    garde_fou : écarte les composantes qui sont l'écho d'une autre (voir la boucle plus bas).

    Renvoie un dictionnaire : composantes (K-W par colonne testée), plaques_par_composante, composante
    (ou None), touchees, plaques (table de la candidate), ecartees ({colonne écartée : colonne dont elle est l'écho}).
    """
    E = np.asarray(E, float)
    plaques, types = np.asarray(plaques), np.asarray(types)
    libres = [k for k in range(E.shape[0]) if k not in set(masquees)]
    v = np.zeros_like(E)
    v[libres] = E[libres] / np.maximum(E[libres].sum(axis=0), 1e-12)
    strates = _strates(plaques, types, n_perm, np.random.default_rng(graine))

    lignes = []
    for k in libres:
        observe, permute = _kruskal_stratifie(v[k], strates, n_perm)
        lignes.append(dict(composante=k, H=observe, z=(observe - permute.mean()) / max(permute.std(), 1e-12),
                           p=(1 + (permute >= observe).sum()) / (n_perm + 1)))
    composantes = pd.DataFrame(lignes)
    composantes['q'] = benjamini_hochberg(composantes['p'])
    z = dict(zip(composantes['composante'], composantes['z']))

    tables, nombres = {}, {}
    for k in libres:
        table = _mann_whitney_plaques(v[k], strates, n_perm)
        table['q'] = benjamini_hochberg(table['p'])
        tables[k] = table
        nombres[k] = int(table.loc[table['q'] <= alpha, 'plaque'].nunique())

    significatives = [int(k) for k, q in zip(composantes['composante'], composantes['q']) if q <= alpha and nombres[int(k)] > 0]
    significatives.sort(key=lambda k: (nombres[k], z[k]), reverse=True)  # du meilleur au moins bon

    # j est l'écho de i si sa part est plus basse sur au moins la moitié des plaques élevées de i.
    # Si chacune est l'écho de l'autre, seule la moins bien classée est écartée.
    ecartees = {}
    if garde_fou:
        hautes = {k: _couples(tables[k], alpha) for k in significatives}
        basses = {}
        for k in significatives:
            table = _mann_whitney_plaques(-v[k], strates, n_perm)
            table['q'] = benjamini_hochberg(table['p'])
            basses[k] = _couples(table, alpha)
        echo = lambda j, i: len(basses[j] & hautes[i]) >= len(hautes[i]) / 2
        for rang, j in enumerate(significatives):
            for i in significatives:
                if i != j and echo(j, i) and not (echo(i, j) and significatives.index(i) > rang):
                    ecartees[j] = i
                    break

    eligibles = [k for k in significatives if k not in ecartees]
    resultat = dict(composantes=composantes, plaques_par_composante=nombres, ecartees=ecartees,
                    significatives=significatives, composante=None, touchees=[], plaques=None)
    if eligibles:
        k = eligibles[0]
        table = tables[k]
        resultat.update(composante=k, plaques=table, touchees=sorted(table.loc[table['q'] <= alpha, 'plaque'].unique()))
    return resultat


def masque_plaques(plaques, touchees, k, K):
    """Matrice 0/1 de la taille de H : la composante k n'est permise que dans les plaques touchées."""
    plaques = np.asarray(plaques)
    masque = np.ones((K, len(plaques)))
    masque[k] = np.isin(plaques, list(touchees)).astype(float)
    return masque
