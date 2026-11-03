"""Critères de choix du nombre de signatures K (notebooks 03a et 03b)."""
import numpy as np
from scipy.special import gammaln, xlogy

from nmf import EPS, apparier, attribution, initialiser, meilleure_nmf, normaliser
from preparation import plafonner


def log_vraisemblance_poisson(X, W, H):
    """Log-vraisemblance de X (comptes bruts) si chaque case suit une loi de Poisson de moyenne m = W @ H."""
    # La moyenne prédite de chaque case. Le plancher EPS évite log(0) quand le modèle prédit 0.
    m = np.maximum(W @ H, EPS)
    # Pour une case : log P(x) = x log(m) - m - log(x!). On somme sur les cases, supposées indépendantes.
    # xlogy(x, m) vaut 0 quand x = 0, et gammaln(x + 1) = log(x!).
    return float(np.sum(xlogy(X, m) - m - gammaln(X + 1)))


def nombre_parametres(K, n_cases, n_tumeurs):
    """Nombre de paramètres libres de M = W @ H, avec W normalisée (src/nmf.py, normaliser)."""
    # W : chaque colonne est une loi de probabilité. Sa somme vaut 1, donc n_cases - 1 valeurs sont libres.
    params_W = (n_cases - 1) * K
    # H : une exposition par composante et par tumeur, sans contrainte de somme.
    params_H = K * n_tumeurs
    return params_W + params_H


def bic(X, W, H):
    """BIC = -2 log-vraisemblance + p log(n), à calculer sur M_brut. Plus c'est bas, mieux c'est."""
    n_cases, n_tumeurs = X.shape
    p = nombre_parametres(W.shape[1], n_cases, n_tumeurs)
    # n = nombre de cases. Ce choix se discute, car p grandit avec le nombre de tumeurs : le notebook 03a le teste.
    return -2 * log_vraisemblance_poisson(X, W, H) + p * np.log(X.size)


def _kl_ponderee(X, P, m):
    return float(np.sum(P * (xlogy(X, X) - xlogy(X, m) - X + m)))


def nmf_ponderee(X, P, K, n_iter_max=2000, tol=1e-6, graine=0):
    """NMF KL avec un poids par case (P). Une case de poids 0 n'influence ni W ni H ; WH la prédit.

    Généralise la slide 65 du cours, qui donne pour KL un poids par ligne et par colonne seulement.
    """
    X, P = np.asarray(X, float), np.asarray(P, float)
    W, H = initialiser(X, K, graine)
    pertes = [_kl_ponderee(X, P, np.maximum(W @ H, EPS))]
    for _ in range(n_iter_max):
        H = H * (W.T @ (P * X / np.maximum(W @ H, EPS))) / np.maximum(W.T @ P, EPS)
        W = W * ((P * X / np.maximum(W @ H, EPS)) @ H.T) / np.maximum(P @ H.T, EPS)
        pertes.append(_kl_ponderee(X, P, np.maximum(W @ H, EPS)))
        if pertes[-2] - pertes[-1] < tol * abs(pertes[-2]):
            break
    W, H = normaliser(W, H)
    return dict(W=W, H=H, pertes=np.array(pertes), n_iter=len(pertes) - 1)


def validation_croisee(X, K, n_plis=5, n_init=3, graine=0):
    """Erreur moyenne (KL par case) sur des cases cachées : chaque case est cachée dans un pli sur n_plis."""
    X = np.asarray(X, float)
    rng = np.random.default_rng(graine)
    plis = rng.permutation(X.size).reshape(X.shape) % n_plis
    erreurs = []
    for pli in range(n_plis):
        P = (plis != pli).astype(float)
        essais = [nmf_ponderee(X, P, K, graine=graine + 1000 * pli + i) for i in range(n_init)]
        r = min(essais, key=lambda e: e['pertes'][-1])
        erreurs.append(_kl_ponderee(X, 1 - P, np.maximum(r['W'] @ r['H'], EPS)) / (1 - P).sum())
    return float(np.mean(erreurs))


def stabilite_bootstrap(X, K, n_boot=10, n_init=3, graine=0):
    """Tumeurs rééchantillonnées : la composante la moins stable, en cosinus médian avec la NMF de référence."""
    X = np.asarray(X, float)
    rng = np.random.default_rng(graine)
    W_ref = meilleure_nmf(X, K, n_init=n_init, graine=graine)['W']
    cosinus = []
    for b in range(n_boot):
        tirage = rng.integers(0, X.shape[1], X.shape[1])
        W = meilleure_nmf(X[:, tirage], K, n_init=n_init, graine=graine + 1000 * (b + 1))['W']
        cosinus.append(apparier(W, W_ref)[1])
    return float(np.median(cosinus, axis=0).min())


def bic_deux_temps(X, K, seuil=1000, n_init=5, graine=0):
    """X : table des comptes bruts. Temps 1 sur les comptes plafonnés, temps 2 sur les bruts ; perte du temps 1 et BIC sur les bruts."""
    r = meilleure_nmf(plafonner(X, seuil)[0].values, K, n_init=n_init, graine=graine)
    return dict(perte=float(r['pertes'][-1]), bic=bic(X.values, r['W'], attribution(X.values, r['W'])))


def coude(Ks, pertes):
    """Le K le plus éloigné de la droite qui joint les deux bouts de la courbe de perte (référence naïve)."""
    x = (np.asarray(Ks, float) - Ks[0]) / (Ks[-1] - Ks[0])
    y = (np.asarray(pertes, float) - pertes[-1]) / max(pertes[0] - pertes[-1], EPS)
    return int(Ks[np.argmax(1 - x - y)])
