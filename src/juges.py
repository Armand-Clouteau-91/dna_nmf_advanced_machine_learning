"""Les juges du notebook 03b : sans vérité sur les vraies tumeurs, on regarde où les variantes concordent."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from artefact import _mann_whitney_plaques, _strates, benjamini_hochberg
from nmf import apparier
from signatures import cosine_matrix


def stabilite_initialisations(W_essais, pertes, marge=0.02):
    """Pour chaque composante de la meilleure initialisation : cosinus médian avec les initialisations proches.

    W_essais : (96, K, n_init). Proche : perte finale à moins de marge (2 %) de la meilleure.
    Renvoie (cosinus par composante, nombre d'initialisations proches, meilleure exclue).
    """
    pertes = np.asarray(pertes, float)
    meilleure = pertes.argmin()
    proches = [i for i in np.flatnonzero(pertes <= pertes[meilleure] * (1 + marge)) if i != meilleure]
    if not proches:
        return np.full(W_essais.shape[1], np.nan), 0
    cosinus = [apparier(W_essais[:, :, i], W_essais[:, :, meilleure])[1] for i in proches]
    return np.median(cosinus, axis=0), len(proches)


def rapprochement_cosmic(S, cosmic, n=3):
    """Pour chaque composante, les n signatures COSMIC les plus proches, pour voir les sosies."""
    C = cosine_matrix(S, cosmic.values)
    lignes = []
    for k in range(S.shape[1]):
        ordre = np.argsort(-C[k])[:n]
        lignes.append(dict(composante=k, **{f'proche_{r + 1}': f'{cosmic.columns[j]} ({C[k, j]:.2f})' for r, j in enumerate(ordre)}))
    return pd.DataFrame(lignes)


def predictions_cv(variables, y, n_plis=5, graine=0):
    """Probabilités hors échantillon d'une régression logistique : chaque tumeur est prédite sans avoir servi à l'apprentissage."""
    modele = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    plis = StratifiedKFold(n_plis, shuffle=True, random_state=graine)
    return cross_val_predict(modele, variables, y, cv=plis, method='predict_proba')[:, 1]


def auc_bootstrap(y, predictions, reference=None, n_boot=2000, graine=0):
    """AUC de chaque modèle avec intervalle à 95 %, et écart à la référence sur les mêmes tumeurs rééchantillonnées.

    predictions : {nom : probabilités hors échantillon}. L'intervalle ne compte ni l'incertitude de la NMF
    ni le réapprentissage de la régression.
    """
    y = np.asarray(y)
    rng = np.random.default_rng(graine)
    tirages = []
    while len(tirages) < n_boot:
        t = rng.integers(0, len(y), len(y))
        if 0 < y[t].sum() < len(y):   # il faut les deux classes pour une AUC
            tirages.append(t)
    aucs = {nom: np.array([roc_auc_score(y[t], p[t]) for t in tirages]) for nom, p in predictions.items()}
    lignes = []
    for nom, p in predictions.items():
        ligne = dict(modele=nom, auc=roc_auc_score(y, p), bas=np.percentile(aucs[nom], 2.5), haut=np.percentile(aucs[nom], 97.5))
        if reference is not None:
            ecart = aucs[nom] - aucs[reference]
            ligne.update(ecart=ligne['auc'] - roc_auc_score(y, predictions[reference]),
                         ecart_bas=np.percentile(ecart, 2.5), ecart_haut=np.percentile(ecart, 97.5))
        lignes.append(ligne)
    return pd.DataFrame(lignes)


def plaques_de_composante(H, plaques, types, k, n_perm=10_000, alpha=0.05, graine=0):
    """Plaques significativement élevées pour une composante donnée (étape 4 de la variante 2, sur k imposée)."""
    H, plaques, types = np.asarray(H, float), np.asarray(plaques), np.asarray(types)
    v = H / np.maximum(H.sum(axis=0), 1e-12)
    table = _mann_whitney_plaques(v[k], _strates(plaques, types, n_perm, np.random.default_rng(graine)), n_perm)
    table['q'] = benjamini_hochberg(table['p'])
    return sorted(table.loc[table['q'] <= alpha, 'plaque'].unique())
