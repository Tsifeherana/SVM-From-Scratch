"""
app_gradio.py — Inférence interactive avec Gradio.

    pip install gradio
    python app_gradio.py

Ouvre une page web locale : on saisit une transaction (type, montant,
soldes avant/après), l'application calcule les écarts de solde, applique
la même préparation que pendant l'entraînement (log signé + normalisation)
puis le score du SVM sauvegardé dans modele_svm.npz, et affiche le verdict.

Il faut d'abord avoir entraîné le modèle (notebook ou entrainement.py)
pour que modele_svm.npz existe à côté de ce fichier.
"""

import numpy as np
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from svm import SVMLineaire
from entrainement import transformer_log

modele, meta = SVMLineaire.load("modele_svm.npz")
MU = meta["mu"]
SIGMA = meta["sigma"]
SEUIL = float(meta["seuil"])
NOMS = ["montant", "solde émetteur avant", "solde émetteur après",
        "solde destinataire avant", "solde destinataire après",
        "écart émetteur", "écart destinataire", "type"]


def graphique(score, contributions, x=None):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 8),
                                   gridspec_kw={"width_ratios": [1, 1.2, 2.2]})
    couleur = "#C0392B" if score >= SEUIL else "#1A2B4A"
    ax1.barh(["score"], [score], color=couleur, height=0.45)
    ax1.axvline(SEUIL, color="#C0392B", linestyle="--", linewidth=2,
                label=f"seuil = {SEUIL:.2f}")
    ax1.axvline(0, color="black", linewidth=0.8)
    ax1.set_title(f"Score du SVM : {score:.2f}", fontsize=16)
    ax1.legend()
    couleurs = ["#C0392B" if c > 0 else "#1A2B4A" for c in contributions]
    ax2.barh(NOMS[::-1], contributions[::-1], color=couleurs[::-1])
    ax2.axvline(0, color="black", linewidth=0.8)
    ax2.set_title("Contribution de chaque variable au score (w_j x x_j)", fontsize=16)
    # Position de la transaction par rapport à la frontière et à la marge :
    # schéma 2D, l'étoile est placée selon le score (distance signée à la frontière).
    rng = np.random.default_rng(0)
    normales = rng.normal([-1.7, -1.2], 0.5, (70, 2))
    fraudes = rng.normal([1.7, 1.2], 0.5, (70, 2))
    ax3.scatter(normales[:, 0], normales[:, 1], color="#1A2B4A", s=22, label="Normales")
    ax3.scatter(fraudes[:, 0], fraudes[:, 1], color="#C0392B", s=22, label="Fraudes")
    xs = np.linspace(-3.4, 3.4, 10)
    ax3.plot(xs, -0.7 * xs, "k-", linewidth=2, label="Frontière")
    ax3.plot(xs, -0.7 * xs + 1.05, "k--", linewidth=1)
    ax3.plot(xs, -0.7 * xs - 1.05, "k--", linewidth=1)
    ax3.annotate("", xy=(0.42, 0.76), xytext=(-0.42, -0.76),
                 arrowprops=dict(arrowstyle="<->", color="#C0392B", lw=2))
    ax3.text(0.12, 0.05, "marge", color="#C0392B", fontweight="bold", rotation=61)
    # Étoile : position le long de la direction perpendiculaire à la frontière,
    # proportionnelle à l'écart du score au seuil.
    d = np.clip((score - SEUIL) / 6.0, -2.2, 2.2)
    ax3.scatter([0.57 * d], [0.82 * d], color="orange", s=600, marker="*",
                edgecolors="black", zorder=5, label="Cette transaction")
    ax3.set_xticks([]); ax3.set_yticks([])
    ax3.set_title("Hyperplan et marge maximale", fontsize=20)
    ax3.legend(fontsize=14)
    fig.tight_layout()
    # Image haute résolution : dans Gradio, un clic sur l'image l'agrandit
    # en plein écran (fonction zoom).
    fig.savefig("/tmp/inference_svm.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return "/tmp/inference_svm.png"


def predire(type_operation, amount, oldbalanceOrg, oldbalanceDest, scenario):
    # Soldes après calculés automatiquement, pas saisis à la main.
    if scenario.startswith("Fraude"):
        # Compte vidé : l'émetteur tombe à 0, le destinataire ne reçoit rien.
        newbalanceOrig = 0
        newbalanceDest = 0
    else:
        newbalanceOrig = oldbalanceOrg - amount
        newbalanceDest = (oldbalanceDest + amount
                          if type_operation == "TRANSFER" else 0)
    # Même feature engineering que pendant l'entraînement.
    error_balance_orig = newbalanceOrig + amount - oldbalanceOrg
    error_balance_dest = oldbalanceDest + amount - newbalanceDest
    type_num = 1 if type_operation == "TRANSFER" else 0

    x = np.array([[amount, oldbalanceOrg, newbalanceOrig,
                   oldbalanceDest, newbalanceDest,
                   error_balance_orig, error_balance_dest, type_num]],
                 dtype=float)
    x = transformer_log(x)
    x = (x - MU) / SIGMA

    # Contrôles de cohérence : on signale les cas illogiques, sans bloquer.
    alertes = []
    if amount <= 0:
        alertes.append("montant nul ou négatif")
    if min(oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest) < 0:
        alertes.append("solde négatif")
    if amount > oldbalanceOrg and newbalanceOrig > 0:
        alertes.append("montant supérieur au solde émetteur, mais solde après non nul")
    if newbalanceOrig > oldbalanceOrg:
        alertes.append("le solde émetteur augmente après un envoi")
    if type_operation == "TRANSFER" and newbalanceDest < oldbalanceDest:
        alertes.append("le solde destinataire diminue après une réception")

    score = float(modele.decision_function(x)[0])
    contributions = modele.w * x[0]
    if score >= SEUIL:
        verdict = "FRAUDE PROBABLE — bloquer et vérifier"
    else:
        verdict = "Transaction normale"
    texte = (f"{verdict}\n"
            f"Score du SVM : {score:.2f} (seuil d'alerte : {SEUIL:.2f})\n"
            f"Solde émetteur après (calculé) : {newbalanceOrig:,.0f}\n"
             f"Solde destinataire après (calculé) : {newbalanceDest:,.0f}\n"
             f"Écart de solde émetteur : {error_balance_orig:,.0f}\n"
            f"Écart de solde destinataire : {error_balance_dest:,.0f}"
            .replace(",", " "))
    if alertes:
        texte += "\nAttention, cas incohérent : " + " ; ".join(alertes) + "."
    return texte, graphique(score, contributions, x[0])


with gr.Blocks(title="Détection de fraude — SVM from scratch") as demo:
    gr.Markdown("# Détection de fraude — SVM from scratch")
    gr.Markdown(
        "Essayez une transaction normale (soldes calculés automatiquement), "
        "puis le scénario fraude : le compte est vidé, les écarts de solde "
        "explosent, le score dépasse le seuil.")
    type_operation = gr.Radio(["TRANSFER", "CASH_OUT"], value="TRANSFER",
                              label="Type d'opération")
    amount = gr.Number(value=50000, label="Montant")
    oldbalanceOrg = gr.Number(value=80000, label="Solde émetteur avant")
    # Pas de destinataire pour un CASH_OUT : le champ se masque.
    oldbalanceDest = gr.Number(value=10000, label="Solde destinataire avant",
                               visible=True)
    scenario = gr.Radio(["Normal (soldes calculés automatiquement)",
                         "Fraude (compte vidé)"],
                        value="Normal (soldes calculés automatiquement)",
                        label="Scénario")
    bouton = gr.Button("Prédire", variant="primary")
    verdict = gr.Textbox(label="Verdict du SVM", lines=7)
    image = gr.Image(label="Visualisation de l'inférence (cliquez pour agrandir)")

    def basculer_destinataire(type_op):
        return gr.update(visible=(type_op == "TRANSFER"),
                         value=10000 if type_op == "TRANSFER" else 0)

    type_operation.change(basculer_destinataire, inputs=type_operation,
                          outputs=oldbalanceDest)
    bouton.click(predire,
                 inputs=[type_operation, amount, oldbalanceOrg,
                         oldbalanceDest, scenario],
                 outputs=[verdict, image])
    gr.Examples(
        examples=[
            ["TRANSFER", 50000, 80000, 10000, "Normal (soldes calculés automatiquement)"],
            ["TRANSFER", 50000, 80000, 0, "Fraude (compte vidé)"],
            ["CASH_OUT", 200000, 200000, 0, "Fraude (compte vidé)"],
        ],
        inputs=[type_operation, amount, oldbalanceOrg, oldbalanceDest, scenario],
    )


if __name__ == "__main__":
    demo.launch()

