"""Vérifications de src/artefact.py sur des expositions fabriquées.

Depuis la racine du projet : python tests/test_artefact.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent / 'src'))
from artefact import benjamini_hochberg, detecter_plaques_queue, detecter_sequentiel, masque_plaques, signature_8oxog
from evaluation import apparier_presentes, lire_colonne, mesurer_masque
from nmf import apparier
from preparation import preparer_tcga
from signatures import load_data
from simulation import simuler_plaques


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


def _cohorte_echo(graine=0):
    """L'artefact sur 3 plaques : les parts somment à 1, donc la seconde colonne y paraît basse."""
    rng = np.random.default_rng(graine)
    plaques = np.repeat([f'p{i:02d}' for i in range(10)], 30)
    types = np.array(['a'] * len(plaques))
    artefact = np.where(np.isin(plaques, ['p00', 'p01', 'p02']) & (rng.random(len(plaques)) < 0.6), rng.uniform(100, 200, len(plaques)), rng.uniform(0, 2, len(plaques)))
    biologie = rng.uniform(40, 60, len(plaques))
    autre = rng.uniform(40, 60, len(plaques))
    return np.vstack([artefact, biologie, autre]), plaques, types


def test_sequentiel_part_calculee_sans_les_colonnes_masquees():
    E, plaques, types = _cohorte_echo()
    det = detecter_sequentiel(E, plaques, types, n_perm=999)
    assert det['composante'] == 0 and {'p00', 'p01', 'p02'} <= set(det['touchees'])
    assert 1 in det['composantes']['composante'].values
    # La colonne 0 masquée, plus rien n'est lié aux plaques : l'effet de composition a disparu
    suite = detecter_sequentiel(E, plaques, types, masquees=[0], n_perm=999)
    assert 0 not in suite['composantes']['composante'].values
    assert suite['composante'] is None


def test_garde_fou_dans_un_echo_mutuel_la_mieux_classee_reste():
    # L'artefact monte sur p00 et p01, l'autre colonne y baisse par simple effet des parts
    rng = np.random.default_rng(1)
    plaques = np.repeat([f'p{i:02d}' for i in range(6)], 40)
    types = np.array(['a'] * len(plaques))
    artefact = np.where(np.isin(plaques, ['p00', 'p01']), rng.uniform(100, 200, len(plaques)), rng.uniform(0, 2, len(plaques)))
    E = np.vstack([artefact, rng.uniform(40, 60, len(plaques))])
    sans = detecter_sequentiel(E, plaques, types, n_perm=999)
    assert set(sans['significatives']) == {0, 1}
    avec = detecter_sequentiel(E, plaques, types, n_perm=999, garde_fou=True)
    assert avec['composante'] == sans['significatives'][0] and set(avec['ecartees']) == {sans['significatives'][1]}


def test_garde_fou_ecarte_un_echo_a_sens_unique_meme_mieux_classe():
    # B a plus de plaques élevées que A, mais baisse sur celles de A. Les parts sont fixées directement :
    # celle de A ne bouge pas sur les plaques de B, c'est C qui paie. L'écho ne va que dans un sens.
    rng = np.random.default_rng(2)
    plaques = np.repeat([f'p{i:02d}' for i in range(6)], 60)
    types = np.array(['a'] * len(plaques))
    T = len(plaques)
    A = np.where(np.isin(plaques, ['p00', 'p01']) & (rng.random(T) < 0.3), rng.uniform(0.4, 0.5, T), rng.uniform(0.04, 0.06, T))
    B = rng.uniform(0.15, 0.25, T) * np.where(np.isin(plaques, ['p02', 'p03', 'p04']), 2.0, 1.0) * np.where(np.isin(plaques, ['p00', 'p01']), 0.5, 1.0)
    E = np.vstack([A, B, 1 - A - B])
    sans = detecter_sequentiel(E, plaques, types, n_perm=999)
    assert sans['composante'] == 1 and 0 in sans['significatives']
    avec = detecter_sequentiel(E, plaques, types, n_perm=999, garde_fou=True)
    assert avec['ecartees'].get(1) == 0 and avec['composante'] == 0


def test_second_artefact_sur_ses_plaques_sans_changer_le_cas_a_un_artefact():
    D = load_data(str(Path(__file__).resolve().parent.parent / 'data'))
    P = preparer_tcga(D['M_tcga'], D['info'], types=['Lung-AdenoCa', 'Lung-SCC', 'Skin-Melanoma'])
    reel = P['info'].copy()
    reel['plaque'] = reel['plaque'].astype(str)
    un = simuler_plaques(D['cosmic_exome'], 'SBS10a', reel, graine=3)
    deux = simuler_plaques(D['cosmic_exome'], 'SBS10a', reel, graine=3, second_artefact='SBS60')
    assert list(deux['S_vrai'].columns)[-2:] == ['SBS60', 'SBS10a'] and list(un['S_vrai'].columns)[-1] == 'SBS10a'
    assert deux['info']['second_artefact'].sum() == 73 and deux['info']['artefact'].sum() == 73
    assert not (deux['info']['artefact'] & deux['info']['second_artefact']).any()
    assert set(deux['info'].loc[deux['info']['second_artefact'], 'plaque']) == {'A372', 'A26M', '0746', '2238', '2244'}
    assert deux['E_vrai'].loc['SBS60', ~deux['info']['second_artefact'].values].sum() == 0


def test_moins_de_composantes_que_de_signatures():
    cosmic = load_data(str(Path(__file__).resolve().parent.parent / 'data'))['cosmic_exome']
    noms = ['SBS4', 'SBS7a', 'SBS60']
    sim = dict(S_vrai=cosmic[noms], E_vrai=pd.DataFrame(np.ones((3, 2)) * 10, index=noms), info=pd.DataFrame({'plaque': ['x', 'y']}), artefacts={'SBS60': ['x']})
    S = cosmic[['SBS4', 'SBS7a']].values
    cos, ecart, noms_k = apparier_presentes(S, np.ones((2, 2)), sim)
    assert set(cos) == set(noms) and cos['SBS4'] > 0.999 and noms_k == {0: 'SBS4', 1: 'SBS7a'}
    assert 'masse_hors_plaques' in mesurer_masque(sim, S, np.ones((2, 2)))


def test_lire_colonne_et_masse_comptent_l_artefact_coupe_en_deux():
    noms = ['SBS4', 'SBS45']
    cosmic = load_data(str(Path(__file__).resolve().parent.parent / 'data'))['cosmic_exome']
    S_vrai = cosmic[noms]
    info = pd.DataFrame({'plaque': ['x', 'y']})
    E_vrai = pd.DataFrame([[10.0, 10.0], [10.0, 0.0]], index=noms)
    sim = dict(S_vrai=S_vrai, E_vrai=E_vrai, info=info, artefacts={'SBS45': ['x']})
    S = np.column_stack([S_vrai['SBS4'], S_vrai['SBS45'], S_vrai['SBS45']])
    assert lire_colonne(S, 0, sim)['vraie_cause'] and not lire_colonne(S, 1, sim)['vraie_cause']
    assert not lire_colonne(S, 2, sim)['vraie_cause']  # en trop, mais un morceau d'artefact
    E = np.array([[10.0, 10.0], [5.0, 0.0], [0.0, 4.0]])
    ligne = mesurer_masque(sim, S, E)
    assert ligne['colonnes_forme_SBS45'] == 2
    assert abs(ligne['masse_hors_plaques'] - 4 / 29) < 1e-12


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
