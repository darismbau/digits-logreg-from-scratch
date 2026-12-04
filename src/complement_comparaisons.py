# Projet de mathematiques pour les data sciences (ENSISA, 2A IR, J. Dion, 2026-2027)
# Auteurs : Daris MBAU, Yan THENLOT, Loic CLAUDE
#
# complement_comparaisons.py : deux comparaisons en complement.
# A) notre modele avec la meme penalite ridge que scikit-learn : on retrouve presque ses poids.
# B) l'autre facon de faire du multi-classes, "un contre tous" (10 sigmoides independantes).
# Lancer depuis la racine du dossier : python src/complement_comparaisons.py
import numpy as np
from sklearn.linear_model import LogisticRegression
from modele import *

brut_train, brut_test, y_train, y_test = decouper()       # memes donnees que projet.py
X_train, X_test = standardiser(brut_train, brut_test)
Y_train, N = classes_en_colonnes(y_train), len(X_train)

# A) scikit-learn par defaut = softmax + ridge avec C = 1, ce qui correspond a lam = 1 / (2 C N) dans notre gradient
W = entrainer(X_train, Y_train, 0.5, 20000, lam=1 / (2 * N))
sk = LogisticRegression(max_iter=5000).fit(X_train[:, 1:], y_train)
print('A) softmax + ridge from scratch : train %.4f | test %.4f' % (taux_reussite(W, X_train, y_train), taux_reussite(W, X_test, y_test)))
print('A) scikit-learn (defaut)        : train %.4f | test %.4f' % (sk.score(X_train[:, 1:], y_train), sk.score(X_test[:, 1:], y_test)))
print('A) plus grand ecart entre nos poids et ceux de scikit-learn : %.4f (plus gros poids : %.2f)' % (np.abs(W[:, 1:] - sk.coef_).max(), np.abs(sk.coef_).max()))


# B) un contre tous : chaque chiffre a sa sigmoide ("est-ce un 3 ?"), les 10 probas ne font pas forcement 1
def sigmoide(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))         # sigma(z), entre 0 et 1 (cours 4)


def gradient_un_contre_tous(W):
    return (sigmoide(X_train @ W.T) - Y_train).T @ X_train / N   # meme forme : (prediction - realite) x entree


W_uct = GradientDescent(gradient_un_contre_tous, 0.5, 1000).descent(np.zeros((10, 65)))
predit = np.argmax(X_test @ W_uct.T, axis=1)              # chiffre de plus grand logit = plus grande sigmoide
print('B) un contre tous from scratch : test %.4f | softmax from scratch (projet.py) : test %.4f'
      % (np.mean(predit == y_test), taux_reussite(entrainer(X_train, Y_train), X_test, y_test)))
