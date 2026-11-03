"""Vérifications de src/choix_k.py. Depuis la racine du projet : python tests/test_choix_k.py"""
import sys
from pathlib import Path

import numpy as np
from scipy.special import gammaln
from scipy.stats import poisson

sys.path.append(str(Path(__file__).resolve().parent.parent / 'src'))
from choix_k import coude, log_vraisemblance_poisson, nmf_ponderee, nombre_parametres, stabilite_bootstrap, validation_croisee
from nmf import nmf, perte_kl


def _exemple():
    rng = np.random.default_rng(0)
    W, H = rng.dirichlet(np.ones(6), size=2).T, rng.gamma(2.0, 20.0, size=(2, 5))
    return rng.poisson(W @ H), W, H


def test_log_vraisemblance_egale_scipy():
    X, W, H = _exemple()
    assert np.isclose(log_vraisemblance_poisson(X, W, H), poisson.logpmf(X, W @ H).sum())


def test_log_vraisemblance_et_perte_kl_ne_different_que_d_une_constante():
    # Le lien à savoir défendre : minimiser la perte KL revient à maximiser la vraisemblance de Poisson.
    X, W, H = _exemple()
    constante = (X * np.log(np.where(X > 0, X, 1)) - X - gammaln(X + 1)).sum()
    assert np.isclose(log_vraisemblance_poisson(X, W, H), -perte_kl(X, W, H) + constante)


def test_nombre_parametres():
    assert nombre_parametres(8, 96, 1344) == 95 * 8 + 8 * 1344


def test_plafond_equivaut_a_un_poids_par_tumeur():
    # Slide 65, poids par colonne q_j : plafonner une tumeur par q_j revient à pondérer sa perte KL par q_j,
    # à condition de remettre son exposition à la même échelle (H plafonné = q_j x H).
    X, W, H = _exemple()
    q = np.array([1.0, 0.5, 0.2, 1.0, 0.1])
    pertes_ponderees = sum(q[j] * perte_kl(X[:, [j]], W, H[:, [j]]) for j in range(X.shape[1]))
    assert np.isclose(perte_kl(X * q, W, H * q), pertes_ponderees)


def _bas_rang(K=3, T=60, graine=0):
    rng = np.random.default_rng(graine)
    W, H = rng.dirichlet(np.full(30, 0.2), size=K).T, rng.gamma(1.0, 200.0, size=(K, T))
    return rng.poisson(W @ H).astype(float)


def test_poids_tous_a_un_redonne_la_nmf():
    X = _bas_rang()
    a, b = nmf_ponderee(X, np.ones_like(X), 3, n_iter_max=50, tol=1e-30, graine=1), nmf(X, 3, n_iter_max=50, tol=1e-30, graine=1)
    assert np.allclose(a['W'], b['W']) and np.allclose(a['H'], b['H'])


def test_perte_ponderee_ne_remonte_jamais():
    X = _bas_rang()
    P = (np.random.default_rng(0).random(X.shape) > 0.2).astype(float)
    assert np.all(np.diff(nmf_ponderee(X, P, 3, n_iter_max=100, tol=1e-30)['pertes']) <= 1e-8)


def test_une_case_cachee_n_influence_rien():
    X = _bas_rang()
    P = np.ones_like(X)
    P[3, 5] = 0
    autre = X.copy()
    autre[3, 5] = 10_000
    a, b = nmf_ponderee(X, P, 3, n_iter_max=30, tol=1e-30), nmf_ponderee(autre, P, 3, n_iter_max=30, tol=1e-30)
    assert np.allclose(a['W'], b['W']) and np.allclose(a['H'], b['H'])


def test_validation_croisee_preferee_au_vrai_rang():
    X = _bas_rang()
    erreurs = {K: validation_croisee(X, K, n_init=2) for K in (1, 3, 8)}
    assert erreurs[3] < erreurs[1] and erreurs[3] < erreurs[8]


def test_stabilite_baisse_au_dela_du_vrai_rang():
    X = _bas_rang()
    assert stabilite_bootstrap(X, 3, n_boot=4, n_init=2) > stabilite_bootstrap(X, 8, n_boot=4, n_init=2)


def test_coude():
    assert coude([1, 2, 3, 4, 5, 6], [100, 40, 12, 10, 9, 8]) == 3


if __name__ == '__main__':
    tests = [(nom, f) for nom, f in list(globals().items()) if nom.startswith('test_')]
    echecs = 0
    for nom, f in tests:
        try:
            f()
            print(f'OK      {nom}')
        except AssertionError:
            echecs += 1
            print(f'ÉCHEC   {nom}')
    print(f'\n{len(tests) - echecs} réussis, {echecs} en échec')
    sys.exit(1 if echecs else 0)
