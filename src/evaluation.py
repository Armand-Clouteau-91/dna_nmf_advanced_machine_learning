"""La NMF en deux temps et sa comparaison à la bonne réponse, sur données simulées."""
import numpy as np

from artefact import detecter_plaques, masque_plaques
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
        cos_candidate = np.nan if det['composante'] is None else float(cosine_matrix(passage1['W'][:, [det['composante']]], S_45)[0, 0])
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
