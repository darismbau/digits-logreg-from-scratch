# PROJET, travail attendu 3 et 4 : analyse des resultats (parametres, coefficients, erreurs) et regularisation.
# Lancer depuis la racine du depot : python src/analyse.py   (une figure par question, enregistree dans figures/)
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from modele import *

os.makedirs('figures', exist_ok=True)
brut_train, brut_test, y_train, y_test = decouper()       # memes donnees que projet.py
X_train, X_test = standardiser(brut_train, brut_test)
Y_train, Y_test = classes_en_colonnes(y_train), classes_en_colonnes(y_test)


def suivre(X, Y, pas, nb_blocs, taille_bloc=10, lam=0):
    # entraine par blocs de quelques iterations et garde W apres chaque bloc (pour tracer des courbes)
    W, historique = np.zeros((10, X.shape[1])), []
    for bloc in range(nb_blocs):
        W = entrainer(X, Y, pas, taille_bloc, lam, W)     # on repart du W precedent
        historique.append(W)
    return historique


def enregistrer(nom):
    plt.savefig('figures/' + nom + '.png', dpi=150, bbox_inches='tight')


# ============================ A) INFLUENCE DU PAS ============================
plt.figure(figsize=(6, 4))
for pas in [0.01, 0.1, 0.5, 10, 100]:
    historique = suivre(X_train, Y_train, pas, 300, taille_bloc=1)
    erreurs = [entropie_croisee(W, X_train, Y_train) for W in historique]
    plt.plot(range(1, 301), erreurs, label='pas = ' + str(pas))
    print('A) pas', pas, ': entropie croisee apres 300 iterations =', round(erreurs[-1], 4), '| taux de test', round(taux_reussite(historique[-1], X_test, y_test), 4))
plt.axhline(np.log(10), color='gray', linestyle=':')         # erreur de depart : ln 10 (les 10 chiffres a 1/10)
plt.yscale('log'), plt.xlabel('iterations'), plt.ylabel('entropie croisee (entrainement)')
plt.title('Influence du pas'), plt.legend()
enregistrer('4_pas')

# ============================ B) NOMBRE D'ITERATIONS : ENTRAINEMENT CONTRE TEST ============================
historique = suivre(X_train, Y_train, 0.5, 300, taille_bloc=50)     # 15 000 iterations
iterations = range(50, 15001, 50)
ce_train = [entropie_croisee(W, X_train, Y_train) for W in historique]
ce_test = [entropie_croisee(W, X_test, Y_test) for W in historique]
meilleur = int(np.argmin(ce_test))
print('B) entropie croisee de test minimale a', iterations[meilleur], 'iterations :', round(ce_test[meilleur], 3))
print('B) a 15000 iterations : train', round(ce_train[-1], 3), '| test', round(ce_test[-1], 3))
plt.figure(figsize=(6, 4))
plt.plot(iterations, ce_train, label='entrainement'), plt.plot(iterations, ce_test, label='test')
plt.axvline(iterations[meilleur], color='gray', linestyle=':')
plt.xscale('log'), plt.xlabel('iterations'), plt.ylabel('entropie croisee (par image)')
plt.title('Entrainement contre test'), plt.legend()
enregistrer('5_train_test')

plt.figure(figsize=(6, 4))
plt.plot(iterations, [taux_reussite(W, X_train, y_train) for W in historique], label='entrainement')
plt.plot(iterations, [taux_reussite(W, X_test, y_test) for W in historique], label='test')
plt.xscale('log'), plt.xlabel('iterations'), plt.ylabel('taux de reussite'), plt.ylim(0.9, 1.005)
plt.title('Taux de reussite au fil des iterations'), plt.legend()
enregistrer('6_taux_iterations')

# ============================ C) AVEC OU SANS STANDARDISATION ============================
B_train, B_test = ajouter_un(brut_train), ajouter_un(brut_test)     # pixels bruts de 0 a 16
plt.figure(figsize=(6, 4))
for nom, X, Xt, pas in [('standardise, pas 0.5', X_train, X_test, 0.5), ('brut, pas 0.5', B_train, B_test, 0.5), ('brut, pas 0.01', B_train, B_test, 0.01)]:
    h = suivre(X, Y_train, pas, 100)
    plt.plot(range(10, 1001, 10), [entropie_croisee(W, X, Y_train) for W in h], label=nom)
    print('C)', nom, ': entropie croisee', round(entropie_croisee(h[-1], X, Y_train), 3), '| test', round(taux_reussite(h[-1], Xt, y_test), 4))
plt.yscale('log'), plt.xlabel('iterations'), plt.ylabel('entropie croisee (entrainement)')
plt.title('Avec ou sans standardisation'), plt.legend()
enregistrer('7_standardisation')

# ============================ D) INTERPRETATION DES COEFFICIENTS ============================
W = np.load('W.npy')                                      # les poids appris par projet.py
plt.figure(figsize=(10, 4.4))
for k in range(10):
    plt.subplot(2, 5, k + 1)
    plt.imshow(W[k, 1:].reshape(8, 8), cmap='bwr', vmin=-np.abs(W[:, 1:]).max(), vmax=np.abs(W[:, 1:]).max())
    plt.axis('off'), plt.title('chiffre ' + str(k))
plt.suptitle('Poids appris (rouge : le pixel vote pour, bleu : contre)')
enregistrer('8_coefficients')

# ============================ E) LES ERREURS ============================
P = probas(W, X_test)
predit = predire(W, X_test)
rates = np.where(predit != y_test)[0]                     # numeros des images de test mal classees
print('E) erreurs :', len(rates), 'sur', len(y_test), '| paires (vrai, predit) :', sorted(zip(y_test[rates].tolist(), predit[rates].tolist())))
plt.figure(figsize=(10, 3.2))
for n, i in enumerate(rates[:16]):
    plt.subplot(2, 8, n + 1)
    plt.imshow(brut_test[i].reshape(8, 8), cmap='gray_r'), plt.axis('off')
    plt.title('vrai %d, predit %d' % (y_test[i], predit[i]), fontsize=8)
plt.suptitle('Images de test mal classees')
enregistrer('9_erreurs')

# ============================ F) REGULARISATION RIDGE (facultatif) ============================
lambdas = [0, 0.0001, 0.001, 0.01, 0.1, 1]
resultats = [entrainer(X_train, Y_train, 0.5, 5000, lam) for lam in lambdas]
for lam, Wl in zip(lambdas, resultats):
    print('F) lambda', lam, ': train', round(taux_reussite(Wl, X_train, y_train), 4), '| test', round(taux_reussite(Wl, X_test, y_test), 4),
          '| entropie croisee test', round(entropie_croisee(Wl, X_test, Y_test), 3), '| plus gros poids', round(np.abs(Wl[:, 1:]).max(), 2))
plt.figure(figsize=(6, 4))
plt.plot(range(len(lambdas)), [taux_reussite(Wl, X_train, y_train) for Wl in resultats], 'o-', label='entrainement')
plt.plot(range(len(lambdas)), [taux_reussite(Wl, X_test, y_test) for Wl in resultats], 'o-', label='test')
plt.xticks(range(len(lambdas)), lambdas), plt.xlabel('lambda'), plt.ylabel('taux de reussite')
plt.title('Regularisation ridge (5000 iterations)'), plt.legend()
enregistrer('10_ridge')

# ============================ G) NOMBRE D'IMAGES D'ENTRAINEMENT ============================
tailles = [50, 100, 200, 400, 800, len(X_train)]
plt.figure(figsize=(6, 4))
taux_train, taux_test = [], []
for n in tailles:
    Wn = entrainer(X_train[:n], Y_train[:n])              # on n'utilise que les n premieres images
    taux_train.append(taux_reussite(Wn, X_train[:n], y_train[:n])), taux_test.append(taux_reussite(Wn, X_test, y_test))
    print('G) N =', n, ': train', round(taux_train[-1], 4), '| test', round(taux_test[-1], 4))
plt.plot(tailles, taux_train, 'o-', label='entrainement'), plt.plot(tailles, taux_test, 'o-', label='test')
plt.xscale('log'), plt.xlabel("nombre d'images d'entrainement"), plt.ylabel('taux de reussite')
plt.title('Plus de donnees = meilleure generalisation'), plt.legend()
enregistrer('11_taille')

# ============================ H) EFFET DU DECOUPAGE ============================
scratch, sklearn = [], []
for graine in range(20):                                  # 20 decoupages differents
    bt, bs, yt, ys = decouper(graine)
    Xt, Xs = standardiser(bt, bs)
    scratch.append(taux_reussite(entrainer(Xt, classes_en_colonnes(yt)), Xs, ys))
    sklearn.append(LogisticRegression(max_iter=5000).fit(Xt[:, 1:], yt).score(Xs[:, 1:], ys))
print('H) 20 decoupages, taux de test : from scratch %.4f (+/- %.4f) | scikit-learn %.4f (+/- %.4f)' % (np.mean(scratch), np.std(scratch), np.mean(sklearn), np.std(sklearn)))
print('H) from scratch : de', round(min(scratch), 4), 'a', round(max(scratch), 4))
plt.show()
