"""NMF codée à la main : X ≈ W H, avec W (96 x K) et H (K x tumeurs) positives.

Dans les notebooks : W = S (les signatures), H = E (les expositions).

Les équations sont expliquées à la section 3 de notebooks/02_nmf_simulation.ipynb.
Vérification :
    python tests/test_nmf.py
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import xlogy

from signatures import cosine_matrix

EPS = 1e-12  # évite les divisions par zéro


# --- Les pertes ---------------------------------------------------------------
def perte_kl(X, W, H):
    """Divergence de Kullback-Leibler généralisée : somme de x log(x / m) - x + m, avec m = WH."""
    m = np.maximum(W @ H, EPS)
    return float(np.sum(xlogy(X, X) - xlogy(X, m) - X + m))


def perte_ls(X, W, H):
    """Moindres carrés : la moitié de la somme des (x - m)², avec m = WH."""
    return float(0.5 * np.sum((X - W @ H) ** 2))


# --- Les mises à jour multiplicatives (Lee et Seung, 2001) ---------------------
# Chaque fonction renvoie la nouvelle matrice, de la même taille que l'ancienne.
# Tailles : X (96, T), W (96, K), H (K, T). Les équations sont expliquées à la section 3
# de notebooks/02_nmf_simulation.ipynb.
def _maj_H_kl(X, W, H):
    R = X / np.maximum(W @ H, EPS)
    return H * (W.T @ R) / np.maximum(W.sum(axis=0, keepdims=True).T, EPS)


def _maj_W_kl(X, W, H):
    R = X / np.maximum(W @ H, EPS)
    return W * (R @ H.T) / np.maximum(H.sum(axis=1, keepdims=True).T, EPS)


def _maj_H_ls(X, W, H):
    return H * (W.T @ X) / np.maximum(W.T @ W @ H, EPS)


def _maj_W_ls(X, W, H):
    return W * (X @ H.T) / np.maximum(W @ H @ H.T, EPS)


PERTES = {'kl': (perte_kl, _maj_H_kl, _maj_W_kl), 'ls': (perte_ls, _maj_H_ls, _maj_W_ls)}


# --- L'algorithme -------------------------------------------------------------
def initialiser(X, K, graine=0):
    """W et H aléatoires strictement positives, à la bonne échelle.

    Strictement : une mise à jour multiplicative ne peut pas faire sortir une valeur de zéro.
    """
    rng = np.random.default_rng(graine)
    echelle = np.sqrt(X.mean() / K)
    W = rng.uniform(0.1, 1.0, (X.shape[0], K)) * echelle
    H = rng.uniform(0.1, 1.0, (K, X.shape[1])) * echelle
    return W, H


def normaliser(W, H):
    """Met chaque colonne de W en loi de probabilité et reporte l'échelle sur H. WH ne change pas."""
    s = W.sum(axis=0)
    s = np.where(s > 0, s, EPS)
    return W / s, H * s[:, None]


def nmf(X, K=None, perte='kl', n_iter_max=2000, tol=1e-6, graine=0,
        W_init=None, H_init=None, W_fixe=None, H_masque=None, W_figees=None, W_depart=None):
    """Apprend W et H par mises à jour multiplicatives alternées.

    tol : on s'arrête quand la perte baisse de moins de tol, en valeur relative.
          tol=None fait toutes les itérations.
    W_fixe : si donnée, W ne bouge pas et on n'apprend que H (attribution).
    H_masque : matrice 0/1 de la taille de H. H part de 0 là où le masque vaut 0, et une
          mise à jour multiplicative laisse ces zéros à 0.
    W_figees : {colonne : profil}, ces colonnes de W ne bougent jamais.
    W_depart : {colonne : profil}, ces colonnes partent de ce profil, puis restent libres.

    Renvoie un dictionnaire : W, H, pertes (une valeur par itération), n_iter.
    """
    X = np.asarray(X, float)
    f_perte, maj_H, maj_W = PERTES[perte]

    if W_fixe is not None:
        W = np.asarray(W_fixe, float)
        H = X.sum(axis=0, keepdims=True) / W.shape[1] * np.ones((W.shape[1], 1)) + EPS
    elif W_init is not None:
        W, H = np.array(W_init, float), np.array(H_init, float)
    else:
        W, H = initialiser(X, K, graine)

    figees = {k: np.asarray(p, float) / np.sum(p) for k, p in (W_figees or {}).items()}
    for k, profil in (W_depart or {}).items():
        W[:, k] = np.asarray(profil, float) / np.sum(profil) * W[:, k].sum()
    for k, profil in figees.items():
        W[:, k] = profil
    if H_masque is not None:
        H = H * np.asarray(H_masque, float)

    pertes = [f_perte(X, W, H)]
    for _ in range(n_iter_max):
        H = maj_H(X, W, H)
        if W_fixe is None:
            W = maj_W(X, W, H)
            for k, profil in figees.items():
                W[:, k] = profil
        pertes.append(f_perte(X, W, H))
        if tol is not None and pertes[-2] - pertes[-1] < tol * abs(pertes[-2]):
            break

    if W_fixe is None:
        W, H = normaliser(W, H)
    return dict(W=W, H=H, pertes=np.array(pertes), n_iter=len(pertes) - 1)


def meilleure_nmf(X, K, n_init=5, graine=0, **options):
    """Lance plusieurs initialisations et garde celle dont la perte finale est la plus basse."""
    essais = [nmf(X, K, graine=graine + i, **options) for i in range(n_init)]
    meilleur = min(essais, key=lambda r: r['pertes'][-1])
    return {**meilleur, 'essais': essais}


def attribution(X, W, perte='kl', n_iter_max=5000, tol=1e-8, H_masque=None):
    """W fixée, on n'apprend que H. Problème convexe : l'initialisation ne compte pas."""
    return nmf(X, perte=perte, n_iter_max=n_iter_max, tol=tol, W_fixe=W, H_masque=H_masque)['H']


# --- L'évaluation -------------------------------------------------------------
def apparier(S_trouve, S_vrai):
    """Associe chaque vraie signature à une composante trouvée, sans doublon.

    Renvoie (ordre, cosinus) : S_trouve[:, ordre[k]] est la composante associée à la k-ième
    vraie signature, et cosinus[k] leur similarité. Maximise la somme des cosinus.
    """
    C = cosine_matrix(S_vrai, S_trouve)
    lignes, colonnes = linear_sum_assignment(-C)
    return colonnes[np.argsort(lignes)], C[np.sort(lignes), colonnes[np.argsort(lignes)]]
