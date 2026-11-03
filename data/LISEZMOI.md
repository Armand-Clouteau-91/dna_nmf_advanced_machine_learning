# Données du projet AML : signatures mutationnelles

Préparé le 16 octobre 2026, complété le 3 novembre. Les fichiers ont une ligne par case de mutation (96) et une colonne par tumeur. Avant la NMF, TCGA doit passer par `preparer_tcga()` (`src/preparation.py`).

## Fichiers

| Fichier | Contenu |
| --- | --- |
| `tcga_exomes_sbs96.csv` | 96 cases × 9 493 tumeurs TCGA (exomes), 32 types de cancer. Comptes de mutations. |
| `tcga_exomes_echantillons.csv` | Une ligne par tumeur TCGA : type de cancer, identifiant patient, nombre de mutations, statut tabac et paquets-années (poumons seulement). |
| `pcawg_genomes_sbs96.csv` | 96 cases × 2 780 génomes entiers PCAWG, 37 types de cancer. Beaucoup plus de mutations par tumeur : utile pour la réplication et pour la couche 2 (masquage, puissance du test). |
| `pcawg_genomes_echantillons.csv` | Une ligne par génome PCAWG : type de cancer, nombre de mutations. |
| `COSMIC_v3.6_SBS_GRCh37.txt` | Catalogue COSMIC actuel (101 signatures), version génome. |
| `COSMIC_v3.6_SBS_GRCh37_exome.txt` | Le même, renormalisé pour les exomes : **à utiliser avec TCGA**. |
| `COSMIC_v2_SBS_GRCh37*.txt` | Ancien catalogue (30 signatures), pour la validation historique (couche 3). |
| `scripts/build.py` | Le script qui a construit ces fichiers. **Absent du dossier au 3 novembre.** |
| `scripts/check.py` | Les vérifications décrites plus bas. **Absent du dossier au 3 novembre.** |

Les lignes sont dans l'ordre standard COSMIC (C>A, C>G, C>T, T>A, T>C, T>G ; contexte A..T avant et après), notées comme `A[C>A]A`. Les colonnes des matrices s'appellent `TypeCancer::identifiant` et correspondent à la colonne `colonne` des tables d'échantillons.

## Structure des données et rôle de chaque variable

Structure contrôlée le 3 novembre 2026 avec `load_data()`.

### Rôle de chaque jeu dans le projet

| Rôle | Ce qu'on utilise | Comment |
| --- | --- | --- |
| **Entrée du modèle (NMF, couche 1)** | Matrice M de TCGA préparée, et rien d'autre | Temps 1 : la NMF apprend S sur `M_plaf`. Temps 2 : S fixée, on calcule les vraies expositions E sur `M_brut`. |
| **Nommer les résultats** | COSMIC v3.6 exome | Après la NMF, on compare chaque profil trouvé au catalogue (cosinus). |
| **Expliquer et vérifier** | `statut_tabac`, `paquets_annees`, `type_cancer`, plaque, centre | Jamais donnés à la NMF, comparés aux expositions après coup. |
| **Préparer et découper** | `n_mutations`, `patient` | Filtre, plafond de poids, plis de validation croisée groupés par patient. |
| **Entrée fixe de l'attribution (couche 2)** | COSMIC v3.6 exome | S est fixée au catalogue, on n'apprend que E. |
| **Réplication et couche 2 (optionnelles)** | Matrice et table PCAWG, COSMIC v3.6 génome | Refaire l'analyse sur un second jeu, et servir de cas « beaucoup de mutations » pour le masquage et la puissance du test. Jamais mélangé à TCGA. |
| **Bonus (couche 3)** | COSMIC v2 | Validation avec l'ancien catalogue. |

### Matrice TCGA : `tcga_exomes_sbs96.csv` (`M_tcga`)

- **Format :** 96 lignes (index `case`, par exemple `A[C>A]A`) × 9 493 colonnes (`TypeCancer::code-barres`).
- **Valeurs :** comptes entiers positifs ou nuls, sans valeur manquante. Aucune tumeur à zéro mutation.
- **Rôle :** entrée du modèle.

### Table TCGA : `tcga_exomes_echantillons.csv` (`info`)

Une ligne par tumeur. La colonne `colonne` sert d'index et correspond aux colonnes de la matrice.

| Variable | Contenu | Remplie | Rôle |
| --- | --- | --- | --- |
| `type_cancer` | 32 types. **« DLBC » contient en réalité des gliomes de bas grade** | 9 493 | Vérifier, interpréter, choisir un sous-ensemble |
| `echantillon` | Code-barres TCGA complet | 9 493 | Source des variables dérivées ci-dessous |
| `patient` | Les 12 premiers caractères du code-barres | 9 493 | Grouper par patient |
| `n_mutations` | Somme de la colonne de M (égalité contrôlée) | 9 493 | Filtrer, plafonner le poids |
| `statut_tabac` | Non-fumeur 78, fumeur actuel 237, ancien fumeur 569 (arrêt ≤ 15 ans 369, > 15 ans 191, durée inconnue 9) | 884, poumons seulement | Vérifier |
| `paquets_annees` | Médiane 40, de 0,2 à 200 | 696, poumons seulement | Vérifier |

**Contrôle des étiquettes (3 novembre) :** les sites sources des 32 types ont été comparés à la table officielle des codes GDC. Seul « DLBC » est faux (512 gliomes de bas grade sur 512). Ce contrôle porte sur l'étude TCGA d'origine, pas sur l'histologie de chaque tumeur. Le code de site `NA` (7 tumeurs UCS) est un vrai code : pandas le lit comme une valeur manquante si on recharge ces codes depuis un CSV.

La fonction `preparer_tcga()` de `src/preparation.py` corrige « DLBC » en `CNS-LGG`, garde un échantillon par patient (le primaire en priorité), filtre les tumeurs sous 20 mutations, ajoute les variables ci-dessous et renvoie les comptes bruts (`M_brut`) et plafonnés (`M_plaf`), sans modifier ces fichiers. Tout TCGA : 9 493 → 9 455 → 8 459 tumeurs. Le seuil du plafond (1 000 par défaut) est provisoire.

**Variables ajoutées à partir du code-barres** (exemple `TCGA-AB-2802-03B-01W-0728-08`) :

| Partie | Exemple | Sens | Rôle |
| --- | --- | --- | --- |
| Site source | `AB` | Hôpital d'origine | Contrôler l'étiquette de type |
| Type d'échantillon | `03` | 01 primaire (9 003), 06 métastase (325), 03 sang (139), 02 récidive (16), 05 nouveau primaire (10) | Vérifier |
| Analyte | `W` (dans `01W`) | D (ADN) ou W (ADN amplifié) | Vérifier les artefacts |
| Plaque | `0728` | Lot de préparation | Vérifier les artefacts |
| Centre | `08` | Centre de séquençage | Vérifier les artefacts |

**Variable ajoutée à partir du type :** `histologie` des poumons (`Lung-AdenoCa` ou `Lung-SCC`), à contrôler dans l'analyse du tabac.

### Génomes PCAWG : `pcawg_genomes_sbs96.csv` et `pcawg_genomes_echantillons.csv`

- **Matrice :** 96 × 2 780 génomes, comptes de 21 à 2 432 617 mutations, médiane 5 260.
- **Table :** `type_cancer` (37 types, noms différents de TCGA), `echantillon`, `patient`, `n_mutations`.
- **Limites :** pas de statut tabac ni de code-barres TCGA. Les identifiants sont de la forme `SP117655`, donc on ne peut pas repérer ici les patients communs avec TCGA.
- **Rôle :** réplication et couche 2, jamais fusionné avec TCGA.

### Catalogues COSMIC

| Fichier | Taille | Colonnes | À utiliser avec |
| --- | --- | --- | --- |
| `COSMIC_v3.6_SBS_GRCh37_exome.txt` | 96 × 101 | `SBS1`, `SBS2`… | **TCGA** |
| `COSMIC_v3.6_SBS_GRCh37.txt` | 96 × 101 | `SBS1`, `SBS2`… | PCAWG |
| `COSMIC_v2_SBS_GRCh37_exome.txt` | 96 × 30 | `Signature_1`… | TCGA (couche 3), non chargé par `load_data()` |
| `COSMIC_v2_SBS_GRCh37.txt` | 96 × 30 | `Signature_1`… | PCAWG (couche 3). `load_data()` le renvoie sous `cosmic_v2` |

Chaque colonne somme à 1, sans valeur négative ni manquante. Les noms des signatures sont les seules étiquettes de cause, et leur sens vient de la littérature, pas de ces fichiers.

### Ce que les données ne contiennent pas

Ni gène, ni position de la mutation, ni âge, ni sexe, ni traitement, ni stade. Le statut tabac n'existe que pour les poumons : on ne sait rien du tabac pour les autres cancers.

## Statut tabac (poumons TCGA)

884 des 955 tumeurs du poumon ont un statut : 78 non-fumeurs, 237 fumeurs actuels, 569 anciens fumeurs. Codage TCGA d'origine : 1 = non-fumeur, 2 = fumeur actuel, 3 = arrêt depuis plus de 15 ans, 4 = arrêt depuis 15 ans ou moins, 5 = arrêt, durée inconnue.

## Vérifications faites

- **Le signal tabac est bien là, mais il faut le comparer aux références simples.** En ajustant un petit catalogue COSMIC sur 870 poumons, la part médiane de SBS4 (tabac) est de 0,08 chez les non-fumeurs contre environ 0,35 à 0,39 chez les fumeurs et anciens fumeurs. Une régression logistique « fumeur ~ part de SBS4 » atteint une AUC de 0,75 ± 0,13 (validation croisée en 5 plis). À titre de repère, sans validation croisée donc sans comparaison directe : part de C>A 0,74, nombre total de mutations 0,82. Le statut est aussi lié à l'histologie (58 des 73 non-fumeurs sont des adénocarcinomes).
- **La NMF tourne.** Sur 1 288 poumons et mélanomes, une NMF à 4 composantes (Kullback-Leibler) retrouve la signature UV (SBS7a, similarité cosinus 0,97) et une composante APOBEC (SBS13/SBS2).
- **Un premier piège, utile pour le projet.** La composante riche en C>A ressemble davantage à SBS45, une signature d'artefact de séquençage (cosinus 0,99), qu'à SBS4, le tabac (0,80). Elle est liée au tabac (AUC 0,70) mais présente aussi dans les mélanomes. Avec seulement 4 composantes, la NMF peut mélanger le tabac et un artefact. Le 3 novembre, on a aussi trouvé 114 tumeurs de profil proche de SBS45 (n ≥ 50, cosinus ≥ 0,9), toutes du centre 08, dont 65 mélanomes sur 3 plaques. Cela suggère un véritable artefact, sans le prouver : SBS38, liée aux UV de façon indirecte, ressemble aussi à ce bloc C>A dans les mélanomes. Ça montre pourquoi le choix du nombre de signatures et la validation sont le cœur de la couche 1.

## Sources

- Matrices TCGA et PCAWG : Alexandrov et al., « The repertoire of mutational signatures in human cancer », *Nature* 2020, telles que distribuées dans le dépôt GitHub `steverozen/PCAWG7` (dossier `data-raw/spectra`). Citer l'article dans le rapport.
- Statut tabac : tables cliniques TCGA LUAD et LUSC du dépôt GitHub `cBioPortal/datahub` (`luad_tcga`, `lusc_tcga`).
- Signatures COSMIC v3.6 et v2 : fichiers de référence du package Python SigProfilerAssignment 1.1.5.
