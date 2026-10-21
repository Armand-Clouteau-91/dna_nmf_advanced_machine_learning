# Projet AML : signatures mutationnelles

## Installation

1. Python 3.10 ou plus récent.
2. Dans ce dossier : `pip install -r requirements.txt`
3. Lancer Jupyter depuis ce dossier (`jupyter lab` ou `jupyter notebook`), puis ouvrir `notebooks/01_exploration.ipynb`.

Sur Google Colab : téléverser tout le dossier dans Google Drive, monter le Drive, puis se placer dans `notebooks/` avant d'exécuter les cellules (les chemins sont relatifs : `../data`, `../src`).

## Organisation

| Dossier | Contenu |
| --- | --- |
| `data/` | Les données prêtes à l'emploi (voir `data/LISEZMOI.md`) |
| `src/signatures.py` | Fonctions communes : chargement des données, graphique en 96 barres, similarité cosinus |
| `notebooks/` | Un notebook par étape : 01 exploration, puis 02 NMF sur données simulées, 03 NMF sur TCGA… |
| `figures/` | Les figures du rapport |
| `rapport/` | Le rapport |

Le notebook 01 est livré déjà exécuté : tu peux lire les résultats sans rien lancer.
