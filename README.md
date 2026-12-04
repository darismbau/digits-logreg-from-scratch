# Reconnaître des chiffres manuscrits : régression logistique from scratch

Projet de Mathématiques pour les data sciences, ENSISA 2A IR, J. Dion, 2026-2027.
Auteurs : Daris MBAU, Yan THENLOT, Loic CLAUDE.

On classe les 1797 images 8 × 8 du jeu `digits` de scikit-learn (chiffres de 0 à 9) avec une
régression logistique multi-classes (softmax) programmée nous-mêmes et entraînée avec la descente
de gradient du TD1. On la compare ensuite à `LogisticRegression` de scikit-learn.

## Installer
Python 3 avec numpy, matplotlib et scikit-learn :
```
pip install -r requirements.txt
```
Les données sont fournies avec scikit-learn : rien à télécharger.

## Lancer (depuis ce dossier, dans cet ordre)
```
python src/projet.py                   # environ 2 s
python src/analyse.py                  # environ 20 s (utilise W.npy créé par projet.py)
python src/complement_comparaisons.py  # environ 10 s
```
Les chiffres s'affichent dans le terminal et les figures sont créées automatiquement dans le
dossier `figures/`.

## Les fichiers
| Fichier | Rôle |
|---|---|
| `src/modele.py` | fonctions communes : préparation des données et modèle (softmax, entropie croisée, gradient, apprentissage, prédiction) |
| `src/my_descent.py` | classe `GradientDescent` du TD1, utilisée telle quelle |
| `src/projet.py` | notre modèle contre scikit-learn : taux de réussite et matrices de confusion (figures 1 à 3) |
| `src/analyse.py` | 8 études : pas, itérations, standardisation, poids appris, erreurs, ridge, nombre d'images, découpage (figures 4 à 11) |
| `src/complement_comparaisons.py` | même pénalité que scikit-learn (on retrouve ses poids) et version "un contre tous" |

## Résultats (450 images de test)
| Modèle | Taux de réussite |
|---|---|
| Notre modèle (softmax, from scratch) | 96,9 % |
| scikit-learn (`LogisticRegression` par défaut) | 96,9 % |
| Notre modèle + ridge, comme scikit-learn | 97,1 % |
| Variante "un contre tous" | 96,4 % |
