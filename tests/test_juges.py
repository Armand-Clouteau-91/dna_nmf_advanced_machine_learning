"""Vérifications de src/juges.py. Depuis la racine du projet : python tests/test_juges.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent / 'src'))
from juges import auc_bootstrap, plaques_de_composante, predictions_cv, rapprochement_cosmic, stabilite_initialisations


def test_stabilite_voit_une_composante_instable():
    rng = np.random.default_rng(0)
    A, B, C = rng.dirichlet(np.ones(96), size=3)
    W = np.stack([np.c_[A, B], np.c_[A, C], np.c_[A, B]], axis=2)
    cosinus, proches = stabilite_initialisations(W, [100, 100.5, 500])
    assert proches == 1 and np.isclose(cosinus[0], 1) and cosinus[1] < 0.9


def test_stabilite_sans_initialisation_proche():
    W = np.random.default_rng(0).dirichlet(np.ones(96), size=2).T[:, :, None].repeat(2, axis=2)
    cosinus, proches = stabilite_initialisations(W, [100, 500])
    assert proches == 0 and np.isnan(cosinus).all()


def test_rapprochement_retrouve_la_signature():
    rng = np.random.default_rng(0)
    cosmic = pd.DataFrame(rng.dirichlet(np.ones(96), size=3).T, columns=['a', 'b', 'c'])
    t = rapprochement_cosmic(cosmic[['c', 'a']].values, cosmic, n=1)
    assert t.proche_1.tolist() == ['c (1.00)', 'a (1.00)']


def test_auc_bootstrap_modele_parfait_contre_hasard():
    rng = np.random.default_rng(0)
    y = np.array([0] * 100 + [1] * 100)
    t = auc_bootstrap(y, dict(hasard=rng.random(200), parfait=y + 0.1 * rng.random(200)), reference='hasard', n_boot=200).set_index('modele')
    assert t.loc['parfait', 'auc'] == 1 and abs(t.loc['hasard', 'auc'] - 0.5) < 0.1
    assert t.loc['parfait', 'ecart_bas'] > 0.3 and t.loc['hasard', 'ecart'] == 0


def test_predictions_hors_echantillon_ne_trichent_pas():
    # Une variable pure bruit ne doit pas donner une AUC élevée hors échantillon.
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    p = predictions_cv(rng.normal(size=(300, 1)), y)
    assert abs(auc_bootstrap(y, dict(m=p), n_boot=50).auc[0] - 0.5) < 0.1


def test_plaques_de_composante_trouve_la_plaque():
    rng = np.random.default_rng(0)
    plaques = np.array(['A'] * 30 + ['B'] * 30 + ['C'] * 30)
    H = rng.gamma(2, 10, (2, 90))
    H[0, :30] *= 30
    assert plaques_de_composante(H, plaques, np.array(['t'] * 90), 0, n_perm=999) == ['A']


if __name__ == '__main__':
    for nom, f in list(globals().items()):
        if nom.startswith('test_'):
            f()
            print('ok', nom)
