# PROJET, travail attendu 1 et 2 : regression logistique multi-classes from scratch, puis comparaison avec scikit-learn.
# Lancer depuis la racine du depot : python src/projet.py   (les figures sont enregistrees dans le dossier figures/)
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression       # la regression logistique de scikit-learn
from sklearn.multiclass import OneVsRestClassifier        # pour demander a scikit-learn le meme modele "un contre tous"
from sklearn.metrics import confusion_matrix              # tableau vrai chiffre / chiffre predit
from modele import *

os.makedirs('figures', exist_ok=True)                     # dossier des figures (pour le poster)


def tracer_confusion(y_vrai, y_predit, titre, fichier):
    M = confusion_matrix(y_vrai, y_predit)                # case (i, j) : nombre de chiffres i predits j
    plt.figure(figsize=(5, 5))
    plt.imshow(M, cmap='Blues')
    for i in range(10):
        for j in range(10):
            if M[i, j] > 0:
                plt.text(j, i, M[i, j], ha='center', va='center', color='white' if M[i, j] > 20 else 'black')
    plt.xticks(range(10)), plt.yticks(range(10))
    plt.xlabel('chiffre predit'), plt.ylabel('vrai chiffre'), plt.title(titre)
    plt.savefig(fichier, dpi=150, bbox_inches='tight')


# ============================ 1) DONNEES ============================
print('Images :', digits.data.shape, '| pixels de', digits.data.min(), 'a', digits.data.max())

plt.figure(figsize=(10, 1.5))                             # figure 1 : un exemple de chaque chiffre
for k in range(10):
    plt.subplot(1, 10, k + 1)
    plt.imshow(digits.images[k], cmap='gray_r'), plt.axis('off'), plt.title(digits.target[k])
plt.savefig('figures/1_exemples.png', dpi=150, bbox_inches='tight')

brut_train, brut_test, y_train, y_test = decouper()       # decoupage entrainement / test
X_train, X_test = standardiser(brut_train, brut_test)     # standardisation + colonne de 1
Y_train = classes_en_colonnes(y_train)                    # matrice (N, 10) de 0 et de 1
print('Entrainement :', X_train.shape, '| Test :', X_test.shape)

# ============================ 2) FROM SCRATCH ============================
W_depart = np.zeros((10, 65))                             # 10 chiffres x (64 pixels + 1 biais) = 650 parametres
print('Entropie croisee au depart :', round(entropie_croisee(W_depart, X_train, Y_train), 3), 'bits par image')
W = entrainer(X_train, Y_train, pas=0.5, nb_iterations=1000)   # >>> notre descente de gradient
print('Entropie croisee a la fin  :', round(entropie_croisee(W, X_train, Y_train), 3), 'bits par image')
predit_scratch = predire(W, X_test)

# ============================ 3) SCIKIT-LEARN ============================
# memes donnees (sans la colonne de 1 : scikit-learn gere le biais tout seul)
sk = LogisticRegression(max_iter=5000).fit(X_train[:, 1:], y_train)                            # reglage par defaut
sk_uct = OneVsRestClassifier(LogisticRegression(max_iter=5000)).fit(X_train[:, 1:], y_train)   # "un contre tous", comme nous

# ============================ 4) COMPARAISON ============================
print('\nTaux de reussite          entrainement    test')
print('from scratch                 %.4f      %.4f' % (taux_reussite(W, X_train, y_train), taux_reussite(W, X_test, y_test)))
print('scikit-learn (defaut)        %.4f      %.4f' % (sk.score(X_train[:, 1:], y_train), sk.score(X_test[:, 1:], y_test)))
print('scikit-learn (un contre tous) %.4f     %.4f' % (sk_uct.score(X_train[:, 1:], y_train), sk_uct.score(X_test[:, 1:], y_test)))
print('Images de test ou from scratch et scikit-learn repondent pareil : %.4f' % np.mean(predit_scratch == sk.predict(X_test[:, 1:])))
print('Images de test mal classees : from scratch', np.sum(predit_scratch != y_test), '| scikit-learn', np.sum(sk.predict(X_test[:, 1:]) != y_test), 'sur', len(y_test))

tracer_confusion(y_test, predit_scratch, 'From scratch (test)', 'figures/2_confusion_scratch.png')
tracer_confusion(y_test, sk.predict(X_test[:, 1:]), 'scikit-learn (test)', 'figures/3_confusion_sklearn.png')
np.save('W.npy', W)                                       # on garde les poids pour analyse.py
plt.show()
