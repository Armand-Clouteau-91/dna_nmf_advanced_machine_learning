# Données du projet AML : signatures mutationnelles

Préparé le 16 octobre 2026. Tout est prêt à l'emploi : une ligne par case de mutation (96), une colonne par tumeur.

## Fichiers

| Fichier | Contenu |
| --- | --- |
| `tcga_exomes_sbs96.csv` | 96 cases × 9 493 tumeurs TCGA (exomes), 32 types de cancer. Comptes de mutations. |
| `tcga_exomes_echantillons.csv` | Une ligne par tumeur TCGA : type de cancer, identifiant patient, nombre de mutations, statut tabac et paquets-années (poumons seulement). |
| `pcawg_genomes_sbs96.csv` | 96 cases × 2 780 génomes entiers PCAWG, 37 types de cancer. Beaucoup plus de mutations par tumeur : idéal pour le masquage. |
| `pcawg_genomes_echantillons.csv` | Une ligne par génome PCAWG : type de cancer, nombre de mutations. |
| `COSMIC_v3.6_SBS_GRCh37.txt` | Catalogue COSMIC actuel (101 signatures), version génome. |
| `COSMIC_v3.6_SBS_GRCh37_exome.txt` | Le même, renormalisé pour les exomes : **à utiliser avec TCGA**. |
| `COSMIC_v2_SBS_GRCh37*.txt` | Ancien catalogue (30 signatures), pour la validation historique (couche 3). |
| `scripts/build.py` | Le script qui a construit ces fichiers. |
| `scripts/check.py` | Les vérifications décrites plus bas. |

Les lignes sont dans l'ordre standard COSMIC (C>A, C>G, C>T, T>A, T>C, T>G ; contexte A..T avant et après), notées comme `A[C>A]A`. Les colonnes des matrices s'appellent `TypeCancer::identifiant` et correspondent à la colonne `colonne` des tables d'échantillons.

## Statut tabac (poumons TCGA)

884 des 955 tumeurs du poumon ont un statut : 78 non-fumeurs, 237 fumeurs actuels, 569 anciens fumeurs. Codage TCGA d'origine : 1 = non-fumeur, 2 = fumeur actuel, 3 = arrêt depuis plus de 15 ans, 4 = arrêt depuis 15 ans ou moins, 5 = arrêt, durée inconnue.

## Vérifications faites

- **Le signal tabac est bien là.** En ajustant un petit catalogue COSMIC sur 870 poumons, la part médiane de SBS4 (tabac) est de 0,08 chez les non-fumeurs contre environ 0,35 à 0,39 chez les fumeurs et anciens fumeurs. Une régression logistique « fumeur ~ part de SBS4 » atteint une AUC de 0,75 ± 0,13 (validation croisée en 5 plis).
- **La NMF tourne.** Sur 1 288 poumons et mélanomes, une NMF à 4 composantes (Kullback-Leibler) retrouve la signature UV (SBS7a, similarité cosinus 0,97) et une composante APOBEC (SBS13/SBS2).
- **Un premier piège, utile pour le projet.** La composante riche en C>A ressemble davantage à SBS45, une signature d'artefact de séquençage (cosinus 0,99), qu'à SBS4, le tabac (0,80). Elle est liée au tabac (AUC 0,70) mais présente aussi dans les mélanomes. Avec seulement 4 composantes, la NMF mélange probablement le tabac et un artefact. Ça montre pourquoi le choix du nombre de signatures et la validation sont le cœur de la couche 1.

## Sources

- Matrices TCGA et PCAWG : Alexandrov et al., « The repertoire of mutational signatures in human cancer », *Nature* 2020, telles que distribuées dans le dépôt GitHub `steverozen/PCAWG7` (dossier `data-raw/spectra`). Citer l'article dans le rapport.
- Statut tabac : tables cliniques TCGA LUAD et LUSC du dépôt GitHub `cBioPortal/datahub` (`luad_tcga`, `lusc_tcga`).
- Signatures COSMIC v3.6 et v2 : fichiers de référence du package Python SigProfilerAssignment 1.1.5.
