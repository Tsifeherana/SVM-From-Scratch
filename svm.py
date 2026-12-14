"""
svm.py — SVM linéaire codé from scratch.

Algorithme : machine à vecteurs de support (SVM) linéaire, entraînée par
descente de sous-gradient sur la perte charnière (hinge loss), par mini-lots.

Le modèle cherche un hyperplan score(x) = w·x + b qui sépare les fraudes
(étiquette +1) des transactions normales (étiquette -1) avec la plus
grande marge possible. La fonction objectif minimisée est :

    (lambda/2) * ||w||^2  +  moyenne des pertes charnière pondérées
    perte charnière d'un exemple : max(0, 1 - y * score(x))

- Le terme (lambda/2)||w||^2 pousse la marge à être large (régularisation).
- La perte charnière vaut 0 quand l'exemple est du bon côté avec une marge
  d'au moins 1 ; elle grandit linéairement sinon.
- Les fraudes reçoivent un poids plus fort (poids_fraude) car elles sont
  rares : sans cela, le modèle prédirait « normal » partout.

Aucune bibliothèque de machine learning n'est utilisée : seulement numpy
pour le calcul matriciel.
"""

import numpy as np


class SVMLineaire:
    """SVM linéaire entraîné par descente de sous-gradient (mini-lots)."""

    def __init__(self, lam=1e-5, lr0=0.05, epochs=10, batch_size=4096,
                 poids_fraude=50.0, seed=0):
        self.lam = lam                # force de la régularisation (marge)
        self.lr0 = lr0                # pas d'apprentissage initial
        self.epochs = epochs          # nombre de passages sur les données
        self.batch_size = batch_size  # taille des mini-lots
        self.poids_fraude = poids_fraude
        self.seed = seed
        self.w = None                 # poids de l'hyperplan
        self.b = 0.0                  # biais
        self.historique_perte = []    # perte moyenne à chaque époque

    # ------------------------------------------------------------------
    def _perte(self, X, y, poids):
        """Fonction objectif : régularisation + perte charnière moyenne."""
        marges = y * (X @ self.w + self.b)
        charniere = np.maximum(0.0, 1.0 - marges)
        return 0.5 * self.lam * float(self.w @ self.w) \
            + float(np.average(charniere, weights=poids))

    # ------------------------------------------------------------------
    def fit(self, X, y):
        """Entraîne le modèle. X : (n, d) float, y : +1 (fraude) / -1."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, d = X.shape
        rng = np.random.default_rng(self.seed)

        # Poids de classe : une fraude compte poids_fraude fois plus,
        # puis on normalise pour garder une moyenne de 1.
        poids = np.where(y == 1, self.poids_fraude, 1.0)
        poids = poids / poids.mean()

        self.w = np.zeros(d)
        self.b = 0.0
        self.historique_perte = []

        for epoque in range(self.epochs):
            # Le pas diminue au fil des époques pour stabiliser la fin.
            lr = self.lr0 / (1.0 + epoque)
            ordre = rng.permutation(n)
            for debut in range(0, n, self.batch_size):
                idx = ordre[debut:debut + self.batch_size]
                xb, yb, pb = X[idx], y[idx], poids[idx]

                # Exemples qui violent la marge : y * score < 1.
                marges = yb * (xb @ self.w + self.b)
                actifs = marges < 1.0

                # Sous-gradient de la fonction objectif sur le mini-lot.
                grad_w = self.lam * self.w
                grad_b = 0.0
                if actifs.any():
                    coef = pb[actifs] * yb[actifs]          # (k,)
                    grad_w = grad_w - (coef[:, None] * xb[actifs]).mean(axis=0)
                    grad_b = -float(coef.mean())

                # Pas de descente.
                self.w -= lr * grad_w
                self.b -= lr * grad_b

            perte = self._perte(X, y, poids)
            self.historique_perte.append(perte)
            print(f"  époque {epoque + 1}/{self.epochs} — perte = {perte:.4f}")

        return self

    # ------------------------------------------------------------------
    def decision_function(self, X):
        """Score signé : positif = côté fraude, négatif = côté normal."""
        return np.asarray(X, dtype=float) @ self.w + self.b

    def predict(self, X, seuil=0.0):
        """Prédiction : +1 (fraude probable) si score >= seuil, sinon -1."""
        return np.where(self.decision_function(X) >= seuil, 1, -1)

    # ------------------------------------------------------------------
    def save(self, chemin, **extra):
        """Sauvegarde poids et biais (et métadonnées) dans un fichier .npz."""
        np.savez(chemin, w=self.w, b=self.b, **extra)

    @classmethod
    def load(cls, chemin):
        """Recharge un modèle sauvegardé ; retourne (modèle, métadonnées)."""
        data = np.load(chemin)
        modele = cls()
        modele.w = data["w"]
        modele.b = float(data["b"])
        meta = {k: data[k] for k in data.files if k not in ("w", "b")}
        return modele, meta

