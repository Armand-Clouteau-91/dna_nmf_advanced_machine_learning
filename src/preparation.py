"""Préparation des tumeurs TCGA avant la NMF. Les fichiers de data/ ne sont jamais modifiés.

Utilisation depuis un notebook du dossier notebooks/ :
    import sys; sys.path.append('../src')
    from signatures import load_data
    from preparation import preparer_tcga

    D = load_data('../data')
    P = preparer_tcga(D['M_tcga'], D['info'], types=['Lung-AdenoCa', 'Lung-SCC', 'Skin-Melanoma'])
"""
import pandas as pd

# « DLBC » contient 512 gliomes de bas grade : tous leurs sites sources sont ceux de
# l'étude TCGA « Brain Lower Grade Glioma » (table des codes GDC, contrôle du 3 nov. 2026).
CORRECTIONS_TYPES = {'DLBC': 'CNS-LGG'}
HISTOLOGIES = {'Lung-AdenoCa': 'adénocarcinome', 'Lung-SCC': 'épidermoïde'}
CODES_PRIMAIRES = ['01', '03']  # tumeur solide primaire, cancer du sang primaire


def corriger_types(info):
    """Renvoie une copie de info avec les types corrigés et l'histologie des poumons."""
    info = info.copy()
    info['type_cancer'] = info['type_cancer'].replace(CORRECTIONS_TYPES)
    info['histologie'] = info['type_cancer'].map(HISTOLOGIES)
    return info


def ajouter_code_barres(info):
    """Ajoute les variables lues dans le code-barres, par exemple TCGA-AB-2802-03B-01W-0728-08."""
    info = info.copy()
    parties = info['echantillon'].str.split('-')
    info['site'] = parties.str[1]
    info['code_echantillon'] = parties.str[3].str[:2]
    info['analyte'] = parties.str[4].str[-1]
    info['plaque'] = parties.str[5]
    info['centre'] = parties.str[6]
    return info


def un_echantillon_par_patient(info):
    """Garde un échantillon par patient : le primaire d'abord, puis le plus de mutations.

    La priorité au primaire évite de choisir d'après le résultat : préférer d'emblée
    la tumeur la plus mutée favoriserait les récidives hypermutées.
    """
    non_primaire = (~info['code_echantillon'].isin(CODES_PRIMAIRES)).astype(int)
    ordre = info.assign(_non_primaire=non_primaire).sort_values(
        ['_non_primaire', 'n_mutations'], ascending=[True, False], kind='stable')
    gardes = ordre.index[~ordre['patient'].duplicated()]
    return info.loc[info.index.isin(gardes)]


def plafonner(M, seuil=1000):
    """Ramène chaque tumeur au-dessus du seuil à ce total, en gardant ses proportions.

    Renvoie (M plafonnée, facteur par tumeur). Le facteur vaut 1 sous le seuil, et
    seuil / n au-dessus. seuil=None laisse M inchangée, pour comparer au cas brut.
    """
    n = M.sum(axis=0)
    facteurs = pd.Series(1.0, index=M.columns) if seuil is None else (seuil / n).clip(upper=1.0)
    return M * facteurs, facteurs


def preparer_tcga(M, info, types=None, n_min=20, seuil=1000):
    """Enchaîne la préparation et renvoie un dictionnaire.

      M_brut   : comptes d'origine des tumeurs gardées (pour calculer les vraies expositions)
      M_plaf   : comptes plafonnés (pour apprendre les signatures)
      facteurs : facteur appliqué à chaque tumeur
      info     : table des tumeurs gardées, avec les variables ajoutées
      journal  : nombre de tumeurs après chaque étape

    types : types de cancer à garder, avec les noms corrigés (None = tous).
    Les tumeurs à artefact sont gardées volontairement : la NMF doit pouvoir les isoler.
    """
    info = ajouter_code_barres(corriger_types(info))
    journal = {'départ': len(info)}

    info = un_echantillon_par_patient(info)
    journal['un échantillon par patient'] = len(info)

    if types is not None:
        info = info[info['type_cancer'].isin(types)]
        journal['types choisis'] = len(info)

    info = info[info['n_mutations'] >= n_min]
    journal[f'au moins {n_min} mutations'] = len(info)

    M_brut = M[info.index]
    M_plaf, facteurs = plafonner(M_brut, seuil)
    return dict(M_brut=M_brut, M_plaf=M_plaf, facteurs=facteurs, info=info,
                journal=pd.Series(journal, name='tumeurs'))
