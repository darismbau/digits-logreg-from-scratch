# Projet de mathematiques pour les data sciences (ENSISA, 2A IR, J. Dion, 2026-2027)
# Auteurs du projet : Daris MBAU, Yan THENLOT, Loic CLAUDE
#
# my_descent.py : la classe GradientDescent du TD1, fournie par le prof (version corrigee),
# utilisee telle quelle pour l'apprentissage de notre modele.
import numpy as np


class GradientDescent:

    def __init__(self, gradient, learning_rate, max_iterations=1000, epsilon=1e-6):
        """
        - gradient : la fonction gradient de la fonction de cout.
        - learning_rate : le pas (delta) pour la mise a jour.
        - max_iterations : nombre maximal d'iterations.
        - epsilon : seuil d'arret sur la norme du gradient.
        """
        self.gradient = gradient
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.epsilon = epsilon
        self.num_iterations = 0

    def descent(self, initial_point):
        current_point = initial_point
        for i in range(self.max_iterations):
            current_gradient = self.gradient(current_point)
            if np.linalg.norm(current_gradient) < self.epsilon:
                break
            current_point = self.update(current_point, current_gradient)
            self.num_iterations = i + 1
        return current_point

    def update(self, point, gradient_value):
        return point - self.learning_rate * gradient_value
