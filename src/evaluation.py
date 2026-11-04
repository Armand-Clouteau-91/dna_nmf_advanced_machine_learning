"""La NMF en deux temps et sa comparaison à la bonne réponse, sur données simulées."""
import numpy as np
from scipy.optimize import linear_sum_assignment

from artefact import detecter_plaques, detecter_plaques_queue, detecter_sequentiel, masque_plaques
from nmf import apparier, attribution, meilleure_nmf
from preparation import plafonner
from signatures import cosine_matrix
from simulation import ARTEFACT, simuler


def deux_temps(X, K, seuil, n_init=5, graine=0, perte='kl'):
    """Temps 1 : NMF sur les comptes plafonnés, on garde S. Temps 2 : S fixée, E sur les comptes bruts.

    Renvoie un dictionnaire : S, E_t1 (expositions du temps 1, à l'échelle plafonnée),
    E_t2 (les vraies expositions estimées) et facteurs (le plafond appliqué à chaque tumeur).
    """
    X_plaf, facteurs = plafonner(X, seuil)
    r = meilleure_nmf(X_plaf.values, K, n_init=n_init, graine=graine, perte=perte)
    return dict(S=r['W'], E_t1=r['H'], E_t2=attribution(X.values, r['W'], perte=perte),
                facteurs=facteurs)


def erreurs_E(E, E_vrai):
    """Compare des expositions (K x tumeurs) déjà rangées dans le même ordre.

    ecart_proportions : part des mutations mal attribuées dans une tumeur, en moyenne sur
        les tumeurs (0 = mélange parfait, 1 = rien en commun). Chaque tumeur compte pareil.
    erreur_comptes : somme des erreurs absolues rapportée au total. Dominée par les grosses tumeurs.
    """
    E, E_vrai = np.asarray(E, float), np.asarray(E_vrai, float)
    p = E / np.maximum(E.sum(axis=0), 1e-12)
    q = E_vrai / E_vrai.sum(axis=0)
    return dict(ecart_proportions=float(0.5 * np.abs(p - q).sum(axis=0).mean()),
                erreur_comptes=float(np.abs(E - E_vrai).sum() / E_vrai.sum()))


def evaluer_seuil(sim, seuil, n_init=5, graine=0, perte='kl'):
    """Lance les deux temps sur une simulation et renvoie les mesures du critère de choix."""
    S_vrai, E_vrai = sim['S_vrai'], sim['E_vrai']
    r = deux_temps(sim['X'], S_vrai.shape[1], seuil, n_init=n_init, graine=graine, perte=perte)
    ordre, cosinus = apparier(r['S'], S_vrai)
    E = r['E_t2'][ordre]

    rare, porteuses = E_vrai.index[-1], sim['info']['rare'].values
    dominantes = [k for k, s in enumerate(E_vrai.index) if s not in (rare, ARTEFACT)]
    erreur_rare = np.abs(E[-1, porteuses] - E_vrai.values[-1, porteuses]).sum() / E_vrai.values[-1, porteuses].sum()
    return dict(cos_dominantes=float(cosinus[dominantes].mean()),
                cos_artefact=float(cosinus[E_vrai.index.get_loc(ARTEFACT)]),
                cos_rare=float(cosinus[-1]),
                erreur_exposition_rare=float(erreur_rare),
                **erreurs_E(E, E_vrai))


def experience(cosmic, rare, n_poumon, n_melanome, seuil, graine, n_init=5):
    """Une ligne de la grille : même simulation pour tous les seuils d'une même graine."""
    sim = simuler(cosmic, rare, n_poumon, n_melanome, graine=graine)
    return dict(rare=rare, seuil=seuil, graine=graine,
                **evaluer_seuil(sim, seuil, n_init=n_init, graine=1000 + graine))


# --- Notebook 02b : corriger l'artefact ---------------------------------------
def mesurer_variante(sim, S, E, k_masque=None):
    """Mesure une solution (S, E sur les comptes bruts) contre la bonne réponse.

    S peut avoir une colonne de moins que S_vrai : c'est la variante sans composante d'artefact.
    k_masque : colonne masquée, pour vérifier que c'est bien elle qui ressemble à l'artefact.
    """
    S_vrai, E_vrai, info = sim['S_vrai'], sim['E_vrai'], sim['info']
    noms = list(S_vrai.columns)
    sans_artefact = S.shape[1] < len(noms)
    reference = S_vrai.drop(columns=ARTEFACT) if sans_artefact else S_vrai
    ordre, cosinus = apparier(S, reference)
    cos_par_nom = dict(zip(reference.columns, cosinus))
    E_range = E[ordre]
    if sans_artefact:
        E_range = np.insert(E_range, noms.index(ARTEFACT), 0.0, axis=0)
    k = noms.index(ARTEFACT)
    hors_plaques = ~np.isin(info['plaque'].values, sim['plaques_touchees'])
    hors_tumeurs = ~info['artefact'].values
    return dict(cos_SBS4=cos_par_nom['SBS4'], cos_rare=cos_par_nom[noms[-1]],
                cos_artefact=cos_par_nom.get(ARTEFACT, np.nan),
                mutations_artefact_hors_plaques=float(E_range[k, hors_plaques].sum()),
                mutations_artefact_hors_tumeurs=float(E_range[k, hors_tumeurs].sum()),
                part_artefact_hors_plaques=float(E_range[k, hors_plaques].sum() / E_range.sum()),
                ecart_proportions=erreurs_E(E_range, E_vrai)['ecart_proportions'],
                masque_sur_artefact=np.nan if k_masque is None or sans_artefact else float(ordre[k] == k_masque))


def mesurer_detection(det, sim, petite=10):
    """Compare les plaques déclarées touchées aux vraies, en séparant les petites plaques."""
    info = sim['info']
    tailles = info['plaque'].value_counts()
    vraies, declarees = set(sim['plaques_touchees']), set(det['touchees'])
    fausses = declarees - vraies
    return dict(composante_trouvee=det['composante'] is not None,
                vraies_retrouvees=len(vraies & declarees), vraies_total=len(vraies),
                vraies_petites_total=sum(tailles[p] < petite for p in vraies),
                vraies_petites_retrouvees=sum(tailles[p] < petite for p in vraies & declarees),
                fausses=len(fausses), fausses_petites=sum(tailles[p] < petite for p in fausses),
                composantes_significatives=int((det['composantes']['q'] <= 0.05).sum()))


def _deux_temps_contraint(X, X_plaf, K, n_init, graine, H_masque=None, **options):
    r = meilleure_nmf(X_plaf.values, K, n_init=n_init, graine=graine, H_masque=H_masque, **options)
    return r['W'], attribution(X.values, r['W'], H_masque=H_masque)


def detecter_sur_simulation(sim, K=8, seuil=1000, n_init=30, graine=0, n_perm=10_000):
    """Passage 1 et détection seulement : sert aux contrôles sans artefact."""
    X_plaf, _ = plafonner(sim['X'], seuil)
    r = meilleure_nmf(X_plaf.values, K, n_init=n_init, graine=graine)
    info = sim['info']
    lignes = {}
    for nom, proportions in [('proportions', True), ('expositions brutes', False)]:
        det = detecter_plaques(r['H'], info['plaque'], info['type_cancer'], n_perm=n_perm, graine=graine, proportions=proportions)
        lignes[nom] = mesurer_detection(det, sim)
    return r, lignes


def comparer_variantes(sim, synthetique, K=8, seuil=1000, n_init=30, graine=0, n_perm=10_000, seuil_retrait=0.9,
                       seulement=None):
    """Lance les variantes sur une simulation.

    seulement : noms des variantes à calculer, parmi celles ci-dessous (None = toutes).
    Renvoie (lignes de variantes, lignes de détection). Les NMF d'une même simulation partagent
    leurs graines, pour que les écarts entre variantes puissent être appariés.
    """
    X, info = sim['X'], sim['info']
    X_plaf, _ = plafonner(X, seuil)
    plaques, types = info['plaque'].values, info['type_cancer'].values
    voulu = lambda nom: seulement is None or nom in seulement
    variantes, detections = {}, []

    # Référence, qui sert aussi de passage 1
    passage1 = meilleure_nmf(X_plaf.values, K, n_init=n_init, graine=graine)
    variantes['référence'] = passage1['W'], attribution(X.values, passage1['W']), None
    S_45 = sim['S_vrai'][[ARTEFACT]].values
    for test, proportions in [('expositions brutes', False), ('proportions', True)]:
        det = detecter_plaques(passage1['H'], plaques, types, n_perm=n_perm, graine=graine, proportions=proportions)
        cos_candidate = np.nan if det['composante'] is None else float(cosine_matrix(passage1[:, [det['composante']]], S_45)[0, 0])
        detections.append(dict(test=test, cos_candidate_SBS45=cos_candidate, **mesurer_detection(det, sim)))

    # A : retrait des tumeurs marquées avec le critère qui connaît SBS45
    garde = ~((X.sum(axis=0).values >= 50) & (cosine_matrix(X.values, S_45)[:, 0] >= seuil_retrait))
    for nom, k in [('A, K = 8', K), ('A, K = 7', K - 1)]:
        if voulu(nom):
            r = meilleure_nmf(X_plaf.loc[:, garde].values, k, n_init=n_init, graine=graine)
            variantes[nom] = r['W'], attribution(X.values, r['W']), None

    # C : masque par les plaques détectées (det vient du test sur les proportions), puis par les vraies
    k_det = det['composante'] if det['composante'] is not None else 0
    masque = masque_plaques(plaques, det['touchees'], k_det, K) if det['composante'] is not None else None
    k_masque = k_det if masque is not None else None
    if voulu('C'):
        variantes['C'] = (*_deux_temps_contraint(X, X_plaf, K, n_init, graine, masque), k_masque)
    if voulu('C-oracle'):
        vrai = masque_plaques(plaques, sim['plaques_touchees'], 0, K)
        variantes['C-oracle'] = (*_deux_temps_contraint(X, X_plaf, K, n_init, graine, vrai), 0)

    # C avec la signature synthétique, fixée puis en simple point de départ
    profil = np.asarray(synthetique, float)
    if voulu('C + synthétique fixée'):
        variantes['C + synthétique fixée'] = (*_deux_temps_contraint(X, X_plaf, K, n_init, graine, masque, W_figees={k_det: profil}), k_masque)
    if voulu('C + synthétique en départ'):
        variantes['C + synthétique en départ'] = (*_deux_temps_contraint(X, X_plaf, K, n_init, graine, masque, W_depart={k_det: profil}), k_masque)

    lignes = [dict(variante=nom, **mesurer_variante(sim, S, E, k)) for nom, (S, E, k) in variantes.items()]
    return lignes, detections


# --- Notebook 02c : dernier tour de réglage -----------------------------------
def _passage2_par_regle(X, X_plaf, passage1, reference, det, plaques, K, n_init, graine):
    """Lance le passage 2 pour chaque règle d'ouverture. Sans candidate ni plaque : la NMF libre.

    La colonne masquée part du profil candidat du passage 1. Deux règles qui ouvrent les
    mêmes plaques donnent le même calcul, qu'on ne refait pas.
    """
    k = det['composante']
    deja, resultats = {}, {}
    for regle, touchees in det['ouvertures'].items():
        cle = tuple(touchees)
        if k is None or not touchees:
            resultats[regle] = (*reference, None)
            continue
        if cle not in deja:
            masque = masque_plaques(plaques, touchees, k, K)
            deja[cle] = (*_deux_temps_contraint(X, X_plaf, K, n_init, graine, masque,
                                                W_depart={k: passage1['W'][:, k]}), k)
        resultats[regle] = deja[cle]
    return resultats


def _solutions_dernier_tour(sim, synthetique, K=8, seuil=1000, n_init=30, graine=0, n_perm=10_000, seuil_retrait=0.9):
    """Calcule toutes les variantes du dernier tour. Renvoie ({nom: (S, E, k_masque)}, détection du tour)."""
    X, info = sim['X'], sim['info']
    X_plaf, _ = plafonner(X, seuil)
    plaques, types = info['plaque'].values, info['type_cancer'].values
    S_45 = sim['S_vrai'][[ARTEFACT]].values

    passage1 = meilleure_nmf(X_plaf.values, K, n_init=n_init, graine=graine)
    reference = (passage1['W'], attribution(X.values, passage1['W']))
    variantes = {'référence': (*reference, None)}

    det = detecter_plaques_queue(passage1['H'], plaques, types, n_perm=n_perm, graine=graine)
    for regle, resultat in _passage2_par_regle(X, X_plaf, passage1, reference, det, plaques, K, n_init, graine).items():
        variantes[f'C, {regle}'] = resultat

    garde = ~((X.sum(axis=0).values >= 50) & (cosine_matrix(X.values, S_45)[:, 0] >= seuil_retrait))
    r = meilleure_nmf(X_plaf.loc[:, garde].values, K - 1, n_init=n_init, graine=graine)
    variantes['A, K = 7'] = (r['W'], attribution(X.values, r['W']), None)

    vrai = masque_plaques(plaques, sim['plaques_touchees'], 0, K)
    variantes['C-oracle'] = (*_deux_temps_contraint(X, X_plaf, K, n_init, graine, vrai), 0)

    # La procédure du 02b, sur ces nouvelles graines, avec et sans la synthétique en départ
    det_02b = detecter_plaques(passage1['H'], plaques, types, n_perm=n_perm, graine=graine)
    k_02b = det_02b['composante']
    if k_02b is None:
        variantes['C du 02b'] = variantes['C + synthétique en départ'] = (*reference, None)
    else:
        masque = masque_plaques(plaques, det_02b['touchees'], k_02b, K)
        variantes['C du 02b'] = (*_deux_temps_contraint(X, X_plaf, K, n_init, graine, masque), k_02b)
        variantes['C + synthétique en départ'] = (*_deux_temps_contraint(
            X, X_plaf, K, n_init, graine, masque, W_depart={k_02b: np.asarray(synthetique, float)}), k_02b)

    return variantes, det


def dernier_tour(sim, synthetique, K=8, seuil=1000, n_init=30, graine=0, n_perm=10_000, seuil_retrait=0.9):
    """Toutes les variantes du dernier tour sur une simulation. Renvoie (variantes, détections)."""
    variantes, det = _solutions_dernier_tour(sim, synthetique, K, seuil, n_init, graine, n_perm, seuil_retrait)
    passage1 = variantes['référence'][0]
    S_45 = sim['S_vrai'][[ARTEFACT]].values
    lignes = [dict(variante=nom, **mesurer_variante(sim, S, E, k)) for nom, (S, E, k) in variantes.items()]
    cos_candidate = np.nan if det['composante'] is None else float(cosine_matrix(passage1[:, [det['composante']]], S_45)[0, 0])
    detections = [dict(regle=regle, cos_candidate_SBS45=cos_candidate,
                       **mesurer_detection(dict(composante=det['composante'], touchees=touchees, composantes=det['composantes']), sim))
                  for regle, touchees in det['ouvertures'].items()]
    return lignes, detections


def verifier_appariement(sim, synthetique, K=8, seuil=1000, n_init=30, graine=0, n_perm=10_000, seuil_retrait=0.9):
    """Pour chaque variante et chaque signature : cosinus apparié et meilleur cosinus, toutes composantes confondues.

    Un grand écart signalerait que l'appariement un à un a donné la bonne composante à une autre signature.
    """
    variantes, _ = _solutions_dernier_tour(sim, synthetique, K, seuil, n_init, graine, n_perm, seuil_retrait)
    lignes = []
    for nom, (S, _, _) in variantes.items():
        vrai = sim['S_vrai'].drop(columns=ARTEFACT) if S.shape[1] < sim['S_vrai'].shape[1] else sim['S_vrai']
        ordre, cosinus = apparier(S, vrai)
        C = cosine_matrix(vrai, S)
        for i, signature in enumerate(vrai.columns):
            meilleure = C[i].argmax()
            donnee_a = vrai.columns[np.flatnonzero(ordre == meilleure)[0]] if meilleure in ordre else 'en trop'
            lignes.append(dict(variante=nom, signature=signature, cos_apparie=float(cosinus[i]), cos_meilleur=float(C[i, meilleure]), meilleure_donnee_a=donnee_a))
    return lignes


def _apparier_complet(S, S_vrai):
    """Comme apparier(), mais marche aussi avec moins de composantes que de signatures. Renvoie {signature : colonne}."""
    C = cosine_matrix(S_vrai.values, S)
    lignes, colonnes = linear_sum_assignment(-C)
    return {S_vrai.columns[i]: int(k) for i, k in zip(lignes, colonnes)}


def apparier_presentes(S, E, sim):
    """Apparie S aux seules signatures qui ont des mutations simulées, et compare les proportions.

    Sans artefact, S_vrai garde une colonne SBS45 à 0 mutation : l'apparier peut lui donner la composante
    du tabac, qui lui ressemble, et laisser à SBS4 une composante sans rapport. Les composantes en trop
    sont comparées à 0 : leurs mutations comptent comme mal attribuées.
    Renvoie ({signature: cosinus}, écart sur les proportions, nom associé à chaque composante).
    """
    S_vrai, E_vrai = sim['S_vrai'], sim['E_vrai']
    presentes = [s for s in S_vrai.columns if E_vrai.loc[s].sum() > 0]
    colonne = _apparier_complet(S, S_vrai[presentes])
    C = cosine_matrix(S_vrai[presentes].values, S)
    # Moins de composantes que de signatures : une signature sans composante garde son meilleur cosinus
    cosinus = {s: C[i, colonne[s]] if s in colonne else C[i].max() for i, s in enumerate(presentes)}
    reste = [k for k in range(S.shape[1]) if k not in colonne.values()]
    E_range = np.vstack([E[colonne[s]] if s in colonne else np.zeros(E.shape[1]) for s in presentes] + [E[k] for k in reste])
    E_vrai_range = np.vstack([E_vrai.loc[presentes].values, np.zeros((len(reste), E.shape[1]))])
    noms = {**{k: s for s, k in colonne.items()}, **{k: 'en trop' for k in reste}}
    return cosinus, erreurs_E(E_range, E_vrai_range)['ecart_proportions'], noms


def controle_dernier_tour(sim, synthetique, K=8, seuil=1000, n_init=30, graine=0, n_perm=10_000):
    """Contrôle sans artefact : fausses plaques de chaque règle et de la variante désignée, et effet du masque créé."""
    X, info = sim['X'], sim['info']
    X_plaf, _ = plafonner(X, seuil)
    plaques, types = info['plaque'].values, info['type_cancer'].values
    passage1 = meilleure_nmf(X_plaf.values, K, n_init=n_init, graine=graine)
    reference = (passage1['W'], attribution(X.values, passage1['W']))
    det = detecter_plaques_queue(passage1['H'], plaques, types, n_perm=n_perm, graine=graine)
    passage2 = _passage2_par_regle(X, X_plaf, passage1, reference, det, plaques, K, n_init, graine)
    solutions = {regle: (*passage2[regle], dict(composante=det['composante'], touchees=touchees, composantes=det['composantes']))
                 for regle, touchees in det['ouvertures'].items()}

    # La variante désignée : détection du 02b, et la colonne masquée part du profil synthétique
    det_02b = detecter_plaques(passage1['H'], plaques, types, n_perm=n_perm, graine=graine)
    k_02b = det_02b['composante']
    if k_02b is None:
        synth = (*reference, None)
    else:
        synth = (*_deux_temps_contraint(X, X_plaf, K, n_init, graine, masque_plaques(plaques, det_02b['touchees'], k_02b, K),
                                        W_depart={k_02b: np.asarray(synthetique, float)}), k_02b)
    solutions['C + synthétique en départ'] = (*synth, dict(composante=k_02b, touchees=det_02b['touchees'], composantes=det_02b['composantes']))

    rare = sim['S_vrai'].columns[-1]
    cos_ref, ecart_ref, _ = apparier_presentes(*reference, sim)
    lignes = []
    for regle, (S, E, k, d) in solutions.items():
        cos, ecart, noms = apparier_presentes(S, E, sim)
        lignes.append(dict(regle=regle, **mesurer_detection(d, sim), masque_sur=None if k is None else noms[k],
                           cos_SBS4=cos['SBS4'], cos_SBS4_reference=cos_ref['SBS4'], cos_rare=cos[rare], cos_rare_reference=cos_ref[rare],
                           cos_moyen=float(np.mean(list(cos.values()))), cos_moyen_reference=float(np.mean(list(cos_ref.values()))),
                           ecart=ecart, ecart_reference=ecart_ref))
    return lignes


def lire_colonne(W, k, sim):
    """Ce que contient la colonne k au moment où on la masque, d'après les signatures présentes.

    Mesurée à ce moment-là : une colonne libre peut ensuite reprendre la cause masquée.
    Renvoie apparie, plus_proche, cos_plus_proche, cos_SBS45 et vraie_cause : la colonne est appariée à une
    signature qui n'est pas un artefact, ou la plus proche n'en est pas un, à au moins 0,8.
    """
    S_vrai, E_vrai = sim['S_vrai'], sim['E_vrai']
    presentes = [s for s in S_vrai.columns if E_vrai.loc[s].sum() > 0]
    apparie = {c: s for s, c in _apparier_complet(W, S_vrai[presentes]).items()}.get(k, 'en trop')
    cos = cosine_matrix(W[:, [k]], S_vrai[presentes].values)[0]
    proche = presentes[int(cos.argmax())]
    artefacts = set(sim['artefacts'])
    vraie = (apparie != 'en trop' and apparie not in artefacts) or (proche not in artefacts and cos.max() >= 0.8)
    cos_45 = float(cosine_matrix(W[:, [k]], S_vrai[[ARTEFACT]].values)[0, 0])
    return dict(apparie=apparie, plus_proche=proche, cos_plus_proche=float(cos.max()), cos_SBS45=cos_45, vraie_cause=bool(vraie))


def masque_sequentiel(X, X_plaf, plaques, types, passage1, sim=None, n_init=30, graine=0, n_perm=10_000,
                      garde_fou=False, max_tours=3):
    """Le masque séquentiel du notebook 04 : un masque par tour, jusqu'à ce que plus rien ne soit significatif.

    passage1 : la NMF libre (W, H). X, X_plaf : DataFrames des comptes bruts et plafonnés.
    sim : si donnée, chaque tour note ce que contient la colonne masquée.
    Renvoie un dictionnaire : W, E (temps 2 sur les comptes bruts), H_masque, masquees et tours (une ligne par tour).
    """
    K = passage1['W'].shape[1]
    masque = np.ones((K, len(plaques)))
    resultat, masquees, tours = passage1, [], []
    for tour in range(1, max_tours + 1):
        det = detecter_sequentiel(resultat['H'], plaques, types, masquees, n_perm=n_perm, graine=graine, garde_fou=garde_fou)
        ligne = dict(tour=tour, composante=det['composante'], plaques=det['touchees'], significatives=det['significatives'],
                     ecartees=det['ecartees'])
        k = det['composante']
        if k is None:
            tours.append(ligne)
            break
        if sim is not None:
            ligne.update(lire_colonne(resultat['W'], k, sim))
        tours.append(ligne)
        masque[k] = np.isin(plaques, det['touchees']).astype(float)
        masquees.append(k)
        depart = {j: resultat['W'][:, j].copy() for j in masquees}
        resultat = meilleure_nmf(X_plaf.values, K, n_init=n_init, graine=graine, H_masque=masque, W_depart=depart)
    E = attribution(X.values, resultat['W'], H_masque=masque)
    return dict(W=resultat['W'], E=E, H_masque=masque, masquees=masquees, tours=tours)


def mesurer_masque(sim, S, E, seuil_forme=0.9):
    """Les indicateurs du notebook 04 : une solution contre la bonne réponse, avec un ou deux artefacts.

    La masse d'artefact hors plaques compte la colonne appariée et toute colonne à au moins seuil_forme
    de l'artefact : un artefact coupé en deux n'échappe pas à la mesure. masse_apparie_* est celle du 02c.
    """
    cos, ecart, _ = apparier_presentes(S, E, sim)
    S_vrai, plaques = sim['S_vrai'], sim['info']['plaque'].values.astype(str)
    presentes = list(cos)
    colonne = _apparier_complet(S, S_vrai[presentes])
    ligne = {f'cos_{s}': c for s, c in cos.items()}
    ligne.update(ecart_proportions=ecart, cos_moyen=float(np.mean(list(cos.values()))))
    total = E.sum()
    masse = masse_apparie = 0.0
    for artefact, ses_plaques in sim['artefacts'].items():
        if artefact not in presentes:
            continue
        hors = ~np.isin(plaques, ses_plaques)
        forme = cosine_matrix(S, S_vrai[[artefact]].values)[:, 0] >= seuil_forme
        if artefact in colonne:
            forme[colonne[artefact]] = True
        ligne[f'colonnes_forme_{artefact}'] = int(forme.sum())
        ligne[f'masse_{artefact}'] = float(E[forme][:, hors].sum() / total)
        masse += ligne[f'masse_{artefact}']
        masse_apparie += float(E[colonne[artefact], hors].sum() / total) if artefact in colonne else 0.0
    ligne.update(masse_hors_plaques=masse, masse_apparie_hors_plaques=masse_apparie)
    return ligne
