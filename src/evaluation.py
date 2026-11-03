"""La NMF en deux temps et sa comparaison à la bonne réponse, sur données simulées."""
import numpy as np

from nmf import apparier, attribution, meilleure_nmf
from preparation import plafonner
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
