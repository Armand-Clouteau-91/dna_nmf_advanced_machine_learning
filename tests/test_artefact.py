"""Vérifications de src/artefact.py sur des expositions fabriquées.

Depuis la racine du projet : python tests/test_artefact.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent / 'src'))
from artefact import benjamini_hochberg, detecter_plaques_queue, masque_plaques, signature_8oxog
from evaluation import apparier_presentes
from nmf import apparier


def _cohorte(graine=0, touchees=('p03', 'p07', 'p25')):
    """Deux types de 20 plaques de 20 tumeurs. Dans les plaques touchées, 40 % des tumeurs ont une composante forte."""
    rng = np.random.default_rng(graine)
    T = 800
    plaques = np.array([f'p{i // 20:02d}' for i in range(T)])
    types = np.where(np.arange(T) < 400, 'a', 'b')
    E = rng.gamma(2.0, 50.0, size=(4, T))
    E[0] = rng.gamma(1.0, 2.0, size=T)
    for plaque in touchees:
        lignes = np.flatnonzero(plaques == plaque)[:8]
        E[0, lignes] = rng.gamma(20.0, 40.0, size=8)
    return E, plaques, types


def test_benjamini_hochberg():
    q = benjamini_hochberg([0.01, 0.04, 0.03, 0.2])
    assert np.allclose(q, [0.04, 0.0533333, 0.0533333, 0.2])


def test_plaque_touchee_en_partie_est_retrouvee():
    E, plaques, types = _cohorte()
    det = detecter_plaques_queue(E, plaques, types, n_perm=2000)
    assert det['composante'] == 0, 'la composante liée à la plaque doit être choisie'
    assert {'p03', 'p07', 'p25'} <= set(det['ouvertures']['BH 5 %'])
    assert len(det['ouvertures']['BH 5 %']) <= len(det['ouvertures']['p < 0,05'])


def test_limite_connue_une_seule_plaque_peut_ne_pas_passer_kruskal_wallis():
    # Limite décidée pour ce tour : la porte de Kruskal-Wallis bloque ce cas, même si la plaque se voit
    E, plaques, types = _cohorte(touchees=('p03',))
    det = detecter_plaques_queue(E, plaques, types, n_perm=2000)
    assert det['composante'] is None, 'cette limite a changé : à revoir dans le notebook 02c'


def test_sans_lien_aux_plaques_pas_de_candidate_le_plus_souvent():
    alertes = sum(detecter_plaques_queue(*_cohorte(g, touchees=()), n_perm=500, graine=g)['composante'] is not None for g in range(10))
    assert alertes <= 3, f'trop de fausses alertes : {alertes} sur 10'


def test_masque():
    m = masque_plaques(['a', 'b', 'a', 'c'], ['b'], 1, 3)
    assert m[1].tolist() == [0, 1, 0, 0] and m[0].sum() == 4 and m[2].sum() == 4


def test_signature_synthetique():
    s = signature_8oxog()
    assert np.isclose(s.sum(), 1) and s.idxmax() == 'C[C>A]G'


def test_une_colonne_vide_ne_capte_pas_la_bonne_composante():
    # 'vide' ressemble à 'tabac' mais n'a aucune mutation ; la troisième composante trouvée est en trop
    S_vrai = pd.DataFrame({'tabac': [0.7, 0.3, 0, 0], 'vide': [0.5, 0, 0.5, 0], 'autre': [0, 0, 0, 1.0]})
    E_vrai = pd.DataFrame([[10, 10], [0, 0], [5, 5]], index=S_vrai.columns)
    S = np.column_stack([[0.7, 0.3, 0, 0], [0, 0, 0, 1.0], [0, 1.0, 0, 0]])
    E = np.array([[10.0, 10.0], [5.0, 5.0], [0.0, 0.0]])
    assert apparier(S, S_vrai)[1][0] < 0.5
    cos, ecart, noms = apparier_presentes(S, E, dict(S_vrai=S_vrai, E_vrai=E_vrai))
    assert np.isclose(cos['tabac'], 1) and np.isclose(ecart, 0) and noms == {0: 'tabac', 1: 'autre', 2: 'en trop'}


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
