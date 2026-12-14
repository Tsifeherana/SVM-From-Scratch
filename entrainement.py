"""
entrainement.py — Pipeline complet, de A à Z, en un seul script.

    python entrainement.py

Étapes : chargement PaySim -> feature engineering -> séparation
stratifiée entraînement/validation/test -> normalisation -> entraînement
du SVM from scratch (svm.py) -> choix du seuil sur la validation ->
évaluation finale sur le test (evaluation.py) -> sauvegarde du modèle
dans modele_svm.npz (utilisé ensuite par app_gradio.py).

Le notebook svm_from_scratch.ipynb fait exactement la même chose,
bloc par bloc, avec les explications et les graphiques.
"""

import os
import numpy as np
import pandas as pd

from svm import SVMLineaire
import evaluation as ev

# Chemin du CSV : data.csv, dans le même dossier que ce script.
CANDIDATS = [
    "data.csv",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "data.csv"),
]
FEATURES = ["amount", "oldbalanceOrg", "newbalanceOrig",
            "oldbalanceDest", "newbalanceDest",
            "errorBalanceOrig", "errorBalanceDest", "type_num"]
# Colonnes monétaires : transformation log signée. type_num reste 0/1.
COLONNES_LOG = 7


def trouver_csv():
    for chemin in CANDIDATS:
        if os.path.exists(chemin):
            return chemin
    raise FileNotFoundError(
        "data.csv introuvable. Placez data.csv dans le même dossier "
        "que entrainement.py, puis relancez depuis ce dossier.")


def charger_et_preparer(chemin):
    """Charge PaySim, filtre et crée les variables. Retourne X, y."""
    df = pd.read_csv(chemin, usecols=[
        "type", "amount", "oldbalanceOrg", "newbalanceOrig",
        "oldbalanceDest", "newbalanceDest", "isFraud"])
    print(f"Lignes totales : {len(df):,}".replace(",", " "))

    # Les fraudes n'existent que dans TRANSFER et CASH_OUT.
    df = df[df["type"].isin(["TRANSFER", "CASH_OUT"])].copy()

    # Feature engineering : les écarts de solde.
    # Zéro si l'argent se conserve, énorme si le compte est vidé.
    df["errorBalanceOrig"] = df["newbalanceOrig"] + df["amount"] \
        - df["oldbalanceOrg"]
    df["errorBalanceDest"] = df["oldbalanceDest"] + df["amount"] \
        - df["newbalanceDest"]
    df["type_num"] = (df["type"] == "TRANSFER").astype(int)

    print(f"Lignes gardées : {len(df):,}".replace(",", " "))
    print(f"Fraudes gardées : {int(df['isFraud'].sum()):,}".replace(",", " "))

    X = df[FEATURES].to_numpy(dtype=float)
    y = np.where(df["isFraud"].to_numpy() == 1, 1, -1)  # +1 fraude, -1 normal
    return X, y


def transformer_log(X):
    """Log signé sur les colonnes monétaires : sign(x) * log(1 + |x|).

    Écrase les très grandes valeurs (soldes en millions) sans changer
    l'ordre ni le signe, pour que le SVM linéaire puisse travailler.
    """
    X = X.copy()
    X[:, :COLONNES_LOG] = np.sign(X[:, :COLONNES_LOG]) \
        * np.log1p(np.abs(X[:, :COLONNES_LOG]))
    return X


def separer_stratifie(X, y, part_test, seed):
    """Coupe X, y en deux en gardant la même proportion de fraudes."""
    rng = np.random.default_rng(seed)
    idx_fraude = np.where(y == 1)[0]
    idx_normal = np.where(y == -1)[0]
    rng.shuffle(idx_fraude)
    rng.shuffle(idx_normal)
    n_f = round(part_test * len(idx_fraude))
    n_n = round(part_test * len(idx_normal))
    idx_test = np.concatenate([idx_fraude[:n_f], idx_normal[:n_n]])
    idx_train = np.concatenate([idx_fraude[n_f:], idx_normal[n_n:]])
    return (X[idx_train], y[idx_train]), (X[idx_test], y[idx_test])


def main():
    chemin = trouver_csv()
    X, y = charger_et_preparer(chemin)
    X = transformer_log(X)

    # 70 % entraînement / 30 % test, puis 15 % de l'entraînement
    # mis de côté comme validation pour choisir le seuil d'alerte.
    (X_train, y_train), (X_test, y_test) = separer_stratifie(X, y, 0.30, 42)
    (X_app, y_app), (X_val, y_val) = separer_stratifie(
        X_train, y_train, 0.15, 123)
    print(f"Apprentissage : {len(y_app):,} lignes, "
          f"{int((y_app == 1).sum()):,} fraudes".replace(",", " "))
    print(f"Validation    : {len(y_val):,} lignes, "
          f"{int((y_val == 1).sum()):,} fraudes".replace(",", " "))
    print(f"Test          : {len(y_test):,} lignes, "
          f"{int((y_test == 1).sum()):,} fraudes".replace(",", " "))

    # Normalisation : moyenne et écart-type calculés sur l'apprentissage
    # seulement, appliqués ensuite à la validation et au test.
    mu = X_app.mean(axis=0)
    sigma = X_app.std(axis=0)
    sigma[sigma == 0] = 1.0
    X_app_n = (X_app - mu) / sigma
    X_val_n = (X_val - mu) / sigma
    X_test_n = (X_test - mu) / sigma

    # Entraînement du SVM from scratch.
    print("Entraînement du SVM linéaire from scratch...")
    modele = SVMLineaire(lam=1e-5, lr0=0.05, epochs=10,
                         batch_size=4096, poids_fraude=50.0, seed=0)
    modele.fit(X_app_n, y_app)

    # Seuil d'alerte choisi sur la validation (meilleur F1), pas sur le test.
    scores_val = modele.decision_function(X_val_n)
    seuil, f1_val = ev.choisir_seuil(y_val, scores_val)
    print(f"Seuil choisi sur la validation : {seuil:.3f} "
          f"(F1 validation = {f1_val:.4f})")

    # Évaluation finale : une seule passe sur le test, jamais touché avant.
    scores_test = modele.decision_function(X_test_n)
    res = ev.evaluer(y_test, scores_test, seuil)
    ev.afficher_resultats(res, "Résultats sur le test (seuil de validation) :")
    print(f"  AUC-PR    : {ev.auc_pr(y_test, scores_test):.4f}")

    # Sauvegarde pour l'inférence Gradio.
    modele.save("modele_svm.npz", mu=mu, sigma=sigma, seuil=seuil,
                features=np.array(FEATURES))
    print("Modèle sauvegardé dans modele_svm.npz")
    return res


if __name__ == "__main__":
    main()

