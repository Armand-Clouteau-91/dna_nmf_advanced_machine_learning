# Projet AML : signatures mutationnelles

## Installation

1. Python 3.10 ou plus récent.
2. Dans ce dossier : `pip install -r requirements.txt`
3. Lancer Jupyter depuis ce dossier (`jupyter lab` ou `jupyter notebook`), puis ouvrir `notebooks/01_exploration.ipynb`.

Sur Google Colab : téléverser tout le dossier dans Google Drive, monter le Drive, puis se placer dans `notebooks/` avant d'exécuter les cellules (les chemins sont relatifs : `../data`, `../src`).

## Organisation

| Dossier | Contenu |
| --- | --- |
| `data/` | Les données d'origine, à ne jamais modifier (structure et rôle des variables : `data/LISEZMOI.md`) |
| `src/signatures.py` | Fonctions communes : chargement des données, graphique en 96 barres, similarité cosinus |
| `src/preparation.py` | Préparation de TCGA avant la NMF : `preparer_tcga()` (types corrigés, code-barres, un échantillon par patient, filtre, plafond) |
| `src/simulation.py`, `src/nmf.py`, `src/evaluation.py` | Simulation, NMF à la main, évaluation en deux temps |
| `tests/` | `python tests/test_nmf.py` vérifie la NMF |
| `notebooks/` | Un notebook par étape : 01 exploration, puis 02 NMF sur données simulées, 03 NMF sur TCGA… |
| `figures/` | Les figures du rapport |
| `resultats/` | Les résultats par graine des calculs longs |
| `rapport/` | Le rapport |

Le notebook 01 est livré déjà exécuté : tu peux lire les résultats sans rien lancer. Certaines de ses interprétations restent à corriger (liste dans `notes.md`).

## Où trouver quoi

| Fichier | Contenu |
| --- | --- |
| `CLAUDE.md` | Le contexte du projet, le plan, les pièges et les règles de travail |
| `notes.md` | L'avancement, les décisions, les résultats vérifiés et les questions ouvertes |
| `data/LISEZMOI.md` | Les fichiers de données, leurs variables, leur rôle et leurs sources |
| `LISEZMOI.md` | Ce fichier : installation et organisation |

Le projet claude.ai ne lit pas ces fichiers tout seul : il faut y déposer les versions à jour.
