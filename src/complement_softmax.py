# COMPLEMENT (travail attendu 4) : la meme regression logistique avec softmax au lieu de 10 sigmoides.
# C'est le modele que scikit-learn utilise par defaut. A relier au cours 5 (regression logistique).
# Lancer depuis la racine du depot : python src/complement_softmax.py
import numpy as np
from sklearn.linear_model import LogisticRegression
from my_descent import GradientDescent
from modele import decouper, standardiser, classes_en_colonnes

brut_train, brut_test, y_train, y_test = decouper()       # memes donnees que projet.py
X_train, X_test = standardiser(brut_train, brut_test)
Y_train, N = classes_en_colonnes(y_train), len(X_train)


def softmax(Z):
    E = np.exp(Z - Z.max(axis=1, keepdims=True))          # exp de chaque score (on enleve le max pour eviter exp(enorme))
    return E / E.sum(axis=1, keepdims=True)               # chaque ligne fait 1 : une vraie loi sur les 10 chiffres


def gradient_softmax(W, lam=0):
    G = (softmax(X_train @ W.T) - Y_train).T @ X_train / N    # meme formule qu'avant, seule l'activation change
    G[:, 1:] += 2 * lam * W[:, 1:]                        # penalite ridge
    return G


def taux(W, X, y):
    return np.mean(np.argmax(X @ W.T, axis=1) == y)       # proportion d'images bien classees


# 1) softmax seul, memes reglages que projet.py
W = GradientDescent(gradient_softmax, 0.5, 1000).descent(np.zeros((10, 65)))
print('softmax from scratch       : train %.4f | test %.4f' % (taux(W, X_train, y_train), taux(W, X_test, y_test)))

# 2) softmax + ridge avec le meme lambda que scikit-learn (C = 1 correspond a lam = 1 / (2 C N))
W = GradientDescent(lambda W: gradient_softmax(W, 1 / (2 * N)), 0.5, 20000).descent(np.zeros((10, 65)))
sk = LogisticRegression(max_iter=5000).fit(X_train[:, 1:], y_train)
print('softmax + ridge from scratch: train %.4f | test %.4f' % (taux(W, X_train, y_train), taux(W, X_test, y_test)))
print('scikit-learn (defaut)       : train %.4f | test %.4f' % (sk.score(X_train[:, 1:], y_train), sk.score(X_test[:, 1:], y_test)))
print('plus grand ecart entre nos poids et ceux de scikit-learn : %.4f (plus gros poids : %.2f)' % (np.abs(W[:, 1:] - sk.coef_).max(), np.abs(sk.coef_).max()))
print('images de test ou les deux repondent pareil : %.4f' % np.mean(np.argmax(X_test @ W.T, axis=1) == sk.predict(X_test[:, 1:])))
