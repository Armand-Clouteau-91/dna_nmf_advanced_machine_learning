"""Vérifications de src/nmf.py sur de petites données où la réponse est connue.

Depuis la racine du projet : python tests/test_nmf.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent / 'src'))
from nmf import attribution, initialiser, nmf, perte_kl, perte_ls

# Tolérance relative : seule une remontée due aux arrondis de la machine est acceptée
TOLERANCE = 1e-9


def donnees(graine=0, K=3, T=40):
    """Des comptes de Poisson autour d'un vrai produit W H."""
    rng = np.random.default_rng(graine)
    W = rng.dirichlet(np.ones(96) * 0.3, size=K).T
    H = rng.gamma(1.0, 200.0, size=(K, T))
    return rng.poisson(W @ H).astype(float), W, H


def test_perte_nulle_si_reconstruction_parfaite():
    _, W, H = donnees()
    assert perte_kl(W @ H, W, H) < 1e-6
    assert perte_ls(W @ H, W, H) < 1e-6


def _verifier_perte_descend(perte):
    X, _, _ = donnees()
    pertes = nmf(X, 3, perte=perte, n_iter_max=300, tol=None)['pertes']
    remontees = np.diff(pertes) / np.maximum(np.abs(pertes[:-1]), 1e-12)
    assert remontees.max() <= TOLERANCE, f'la perte remonte : {remontees.max():.2e}'
    assert pertes[-1] < pertes[0], 'la perte ne baisse pas'


def test_perte_kl_ne_remonte_jamais():
    _verifier_perte_descend('kl')


def test_perte_ls_ne_remonte_jamais():
    _verifier_perte_descend('ls')


def test_w_et_h_restent_positives():
    X, _, _ = donnees()
    for perte in ['kl', 'ls']:
        r = nmf(X, 3, perte=perte, n_iter_max=100)
        assert (r['W'] >= 0).all() and (r['H'] >= 0).all()
        assert np.allclose(r['W'].sum(axis=0), 1), 'chaque colonne de W doit sommer à 1'


def test_normalisation_garde_la_reconstruction():
    X, _, _ = donnees()
    W, H = initialiser(X, 3)
    r = nmf(X, perte='kl', n_iter_max=1, tol=None, W_init=W, H_init=H)
    assert abs(perte_kl(X, r['W'], r['H']) - r['pertes'][-1]) < 1e-6 * r['pertes'][-1]


def test_attribution_garde_w_fixee():
    X, W, _ = donnees()
    avant = W.copy()
    H = attribution(X, W)
    assert np.array_equal(W, avant) and H.shape == (3, X.shape[1])


def test_attribution_suit_l_echelle():
    # Le temps 2 : diviser une tumeur par 10 divise ses expositions par 10
    X, W, _ = donnees()
    H_brut = attribution(X, W, tol=1e-12)
    H_reduit = attribution(X / 10, W, tol=1e-12)
    assert np.allclose(H_brut, H_reduit * 10, rtol=1e-3, atol=1e-2)


def _masque(X, K=3):
    rng = np.random.default_rng(1)
    masque = np.ones((K, X.shape[1]))
    masque[0] = rng.random(X.shape[1]) < 0.3
    return masque


def test_masque_garde_les_zeros_a_zero():
    X, W, _ = donnees()
    masque = _masque(X)
    for perte in ['kl', 'ls']:
        r = nmf(X, 3, perte=perte, n_iter_max=300, tol=None, H_masque=masque)
        assert (r['H'][masque == 0] == 0).all(), 'une valeur masquée a bougé'
        assert (r['H'][masque == 1] > 0).any(), 'les valeurs libres doivent vivre'
    H = attribution(X, W, H_masque=masque)
    assert (H[masque == 0] == 0).all(), 'une valeur masquée a bougé en attribution'


def test_colonnes_figees_ne_bougent_pas():
    X, W, _ = donnees()
    profil = W[:, 1] / W[:, 1].sum()
    r = nmf(X, 3, n_iter_max=100, tol=None, W_figees={1: W[:, 1]})
    assert np.allclose(r['W'][:, 1], profil, atol=1e-12), 'la colonne figée a bougé'


def test_colonne_de_depart_reste_libre():
    X, W, _ = donnees()
    profil = W[:, 1] / W[:, 1].sum()
    tres_court = nmf(X, 3, n_iter_max=1, tol=None, W_depart={1: W[:, 1]})
    long = nmf(X, 3, n_iter_max=200, tol=None, W_depart={1: W[:, 1]})
    assert np.abs(long['W'][:, 1] - profil).max() > 1e-6, 'la colonne de départ doit pouvoir bouger'
    assert tres_court['pertes'][1] < tres_court['pertes'][0]


def test_perte_ne_remonte_pas_avec_contraintes():
    X, W, _ = donnees()
    for perte in ['kl', 'ls']:
        pertes = nmf(X, 3, perte=perte, n_iter_max=200, tol=None, H_masque=_masque(X), W_figees={1: W[:, 1]})['pertes']
        remontees = np.diff(pertes) / np.maximum(np.abs(pertes[:-1]), 1e-12)
        assert remontees.max() <= TOLERANCE, f'la perte remonte : {remontees.max():.2e}'


if __name__ == '__main__':
    tests = [(nom, f) for nom, f in list(globals().items()) if nom.startswith('test_')]
    echecs = 0
    for nom, f in tests:
        try:
            f()
            print(f'OK      {nom}')
        except AssertionError as e:
            echecs += 1
            print(f'ÉCHEC   {nom} ({e})')
    print(f'\n{len(tests) - echecs} réussis, {echecs} en échec')
    sys.exit(1 if echecs else 0)
