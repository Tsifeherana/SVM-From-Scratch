"""
evaluation.py — Évaluation codée à la main + graphiques matplotlib.

Tout est calculé par comptage direct, sans scikit-learn :
- matrice de confusion (VP, FP, VN, FN)
- précision, rappel, F1
- courbe précision-rappel et son aire (AUC-PR)
- choix du seuil d'alerte sur un ensemble de validation
"""

import numpy as np
import matplotlib.pyplot as plt


# ----------------------------------------------------------------------
# Métriques de base
# ----------------------------------------------------------------------
def matrice_confusion(y_vrai, y_pred):
    """Compte VP, FP, VN, FN. Étiquettes : +1 = fraude, -1 = normal."""
    vp = int(((y_pred == 1) & (y_vrai == 1)).sum())    # fraude détectée
    fp = int(((y_pred == 1) & (y_vrai == -1)).sum())   # fausse alerte
    vn = int(((y_pred == -1) & (y_vrai == -1)).sum())  # normal reconnu
    fn = int(((y_pred == -1) & (y_vrai == 1)).sum())   # fraude manquée
    return vp, fp, vn, fn


def precision_rappel_f1(vp, fp, fn):
    """Précision = VP/(VP+FP) ; rappel = VP/(VP+FN) ; F1 = moyenne harmonique."""
    precision = vp / (vp + fp) if vp + fp > 0 else 0.0
    rappel = vp / (vp + fn) if vp + fn > 0 else 0.0
    f1 = 2 * precision * rappel / (precision + rappel) \
        if precision + rappel > 0 else 0.0
    return precision, rappel, f1


def evaluer(y_vrai, scores, seuil):
    """Évalue au seuil donné et retourne un dictionnaire de résultats."""
    y_pred = np.where(scores >= seuil, 1, -1)
    vp, fp, vn, fn = matrice_confusion(y_vrai, y_pred)
    precision, rappel, f1 = precision_rappel_f1(vp, fp, fn)
    return {"VP": vp, "FP": fp, "VN": vn, "FN": fn,
            "precision": precision, "rappel": rappel, "F1": f1,
            "seuil": seuil}


def afficher_resultats(res, titre="Résultats"):
    print(titre)
    print(f"  VP (fraudes détectées)  : {res['VP']}")
    print(f"  FN (fraudes manquées)   : {res['FN']}")
    print(f"  FP (fausses alertes)    : {res['FP']}")
    print(f"  VN (normales reconnues) : {res['VN']}")
    print(f"  Précision : {res['precision']:.4f}")
    print(f"  Rappel    : {res['rappel']:.4f}")
    print(f"  F1        : {res['F1']:.4f}")


# ----------------------------------------------------------------------
# Courbe précision-rappel et choix du seuil
# ----------------------------------------------------------------------
def courbe_precision_rappel(y_vrai, scores):
    """Trie les scores du plus grand au plus petit et avance seuil par seuil.

    Retourne (rappels, precisions, seuils) : à chaque seuil candidat,
    la précision et le rappel obtenus si on alerte au-dessus du seuil.
    """
    ordre = np.argsort(-scores)
    y_trie = (y_vrai[ordre] == 1).astype(float)
    vp_cum = np.cumsum(y_trie)              # fraudes attrapées jusqu'ici
    fp_cum = np.cumsum(1.0 - y_trie)        # fausses alertes jusqu'ici
    precisions = vp_cum / (vp_cum + fp_cum)
    rappels = vp_cum / y_trie.sum()
    seuils = scores[ordre]
    return rappels, precisions, seuils


def auc_pr(y_vrai, scores):
    """Aire sous la courbe précision-rappel (intégration trapézoïdale)."""
    rappels, precisions, _ = courbe_precision_rappel(y_vrai, scores)
    # np.trapz a été renommé np.trapezoid dans NumPy 2.0.
    integrer = getattr(np, "trapezoid", None) or np.trapz
    return float(integrer(precisions, rappels))


def choisir_seuil(y_validation, scores_validation):
    """Seuil qui maximise le F1 sur la validation (jamais sur le test)."""
    rappels, precisions, seuils = courbe_precision_rappel(
        y_validation, scores_validation)
    f1 = 2 * precisions * rappels / np.maximum(precisions + rappels, 1e-12)
    i = int(np.argmax(f1))
    return float(seuils[i]), float(f1[i])


# ----------------------------------------------------------------------
# Graphiques
# ----------------------------------------------------------------------
def graphe_perte(historique):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, len(historique) + 1), historique, marker="o")
    ax.set_xlabel("Époque")
    ax.set_ylabel("Perte (objectif)")
    ax.set_title("Entraînement : la perte diminue à chaque époque")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def graphe_matrice_confusion(res):
    matrice = np.array([[res["VN"], res["FP"]],
                        [res["FN"], res["VP"]]])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    image = ax.imshow(matrice, cmap="Blues")
    ax.set_xticks([0, 1], ["Prédit normal", "Prédit fraude"])
    ax.set_yticks([0, 1], ["Réel normal", "Réel fraude"])
    for i in range(2):
        for j in range(2):
            couleur = "white" if matrice[i, j] > matrice.max() / 2 else "black"
            ax.text(j, i, f"{matrice[i, j]:,}".replace(",", " "),
                    ha="center", va="center", color=couleur, fontsize=13)
    ax.set_title("Matrice de confusion (ensemble de test)")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    return fig


def graphe_courbe_pr(y_vrai, scores, seuil):
    rappels, precisions, _ = courbe_precision_rappel(y_vrai, scores)
    res = evaluer(y_vrai, scores, seuil)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(rappels, precisions, label=f"Courbe PR (AUC-PR = {auc_pr(y_vrai, scores):.4f})")
    ax.scatter([res["rappel"]], [res["precision"]], color="red", zorder=5,
               label=f"Seuil choisi (P={res['precision']:.3f}, R={res['rappel']:.3f})")
    ax.set_xlabel("Rappel (part des fraudes détectées)")
    ax.set_ylabel("Précision (part des alertes justes)")
    ax.set_title("Courbe précision-rappel (ensemble de test)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


def graphe_distribution_scores(y_vrai, scores, seuil):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bornes = np.percentile(scores, [0.1, 99.9])
    bins = np.linspace(bornes[0], bornes[1], 60)
    ax.hist(scores[y_vrai == -1], bins=bins, alpha=0.6,
            label="Transactions normales", density=True)
    ax.hist(scores[y_vrai == 1], bins=bins, alpha=0.6,
            label="Fraudes", density=True)
    ax.axvline(seuil, color="red", linestyle="--",
               label=f"Seuil d'alerte = {seuil:.2f}")
    ax.set_xlabel("Score du SVM")
    ax.set_ylabel("Densité")
    ax.set_title("Distribution des scores : les fraudes sont à droite")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig

