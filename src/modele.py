# Projet de mathematiques pour les data sciences (ENSISA, 2A IR, J. Dion, 2026-2027)
# Auteurs : Daris MBAU, Yan THENLOT, Loic CLAUDE
#
# modele.py : les fonctions communes, utilisees par les autres scripts.
#  - les donnees : chargement des 1797 images, decoupage entrainement / test, standardisation, one-hot ;
#  - le modele : regression logistique multi-classes (10 sommes ponderees puis softmax),
#    son erreur (entropie croisee), son gradient, l'apprentissage par descente de gradient, la prediction.
# Ce fichier ne se lance pas seul : les autres scripts l'importent.
import numpy as np                                        # calculs sur les tableaux
from sklearn.datasets import load_digits                  # les 1797 images 8 x 8
from sklearn.model_selection import train_test_split      # decoupage entrainement / test
from sklearn.preprocessing import StandardScaler          # standardisation (cours 3)
from my_descent import GradientDescent                    # la descente de gradient du TD1

digits = load_digits()                                    # digits.data : (1797, 64), digits.target : chiffre de 0 a 9


# ----------------------------- DONNEES -----------------------------

def decouper(graine=0):
    # 75 % des images pour l'entrainement, 25 % pour le test, memes proportions de chaque chiffre (stratify)
    return train_test_split(digits.data, digits.target, test_size=0.25, random_state=graine, stratify=digits.target)


def ajouter_un(X):
    return np.column_stack([np.ones(len(X)), X])          # colonne de 1 devant : le biais b devient le poids numero 0


def standardiser(brut_train, brut_test):
    echelle = StandardScaler().fit(brut_train)            # moyenne et ecart-type appris sur l'ENTRAINEMENT seulement
    return ajouter_un(echelle.transform(brut_train)), ajouter_un(echelle.transform(brut_test))


def classes_en_colonnes(y):
    return np.eye(10)[y]                                  # ligne i : 1 dans la colonne du bon chiffre, 0 ailleurs


# ----------------------------- MODELE -----------------------------

def softmax(Z):
    E = np.exp(Z - Z.max(axis=1, keepdims=True))          # exp de chaque logit (on enleve le max : meme resultat, pas d'exp(enorme))
    return E / E.sum(axis=1, keepdims=True)               # chaque ligne fait 1 : une loi de proba sur les 10 chiffres (cours 5)


def probas(W, X):
    return softmax(X @ W.T)                               # case (i, k) : proba que l'image i soit le chiffre k


def entropie_croisee(W, X, Y):
    return -np.sum(Y * np.log(probas(W, X) + 1e-15)) / len(X)   # cours 5 : -ln(proba de la bonne classe), moyenne par image


def gradient(W, X, Y, lam=0):
    G = (probas(W, X) - Y).T @ X / len(X)                 # cours 5 : (prediction - realite) x entree, pour les 10 chiffres
    G[:, 1:] += 2 * lam * W[:, 1:]                        # penalite ridge lam * ||W||^2 (cours 3), pas sur le biais
    return G


def entrainer(X, Y, pas=0.5, nb_iterations=1000, lam=0, W_depart=None):
    if W_depart is None:
        W_depart = np.zeros((10, X.shape[1]))             # depart : tous les poids a 0
    descente = GradientDescent(lambda W: gradient(W, X, Y, lam), pas, nb_iterations)
    return descente.descent(W_depart)                     # W <- W - pas * gradient, nb_iterations fois


def predire(W, X):
    return np.argmax(probas(W, X), axis=1)                # le chiffre qui a la plus grande proba


def taux_reussite(W, X, y):
    return np.mean(predire(W, X) == y)                    # proportion d'images bien classees
