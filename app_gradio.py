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

from svm import SVMLineaire
from entrainement import transformer_log

modele, meta = SVMLineaire.load("modele_svm.npz")
MU = meta["mu"]
SIGMA = meta["sigma"]
SEUIL = float(meta["seuil"])


def predire(type_operation, amount, oldbalanceOrg, newbalanceOrig,
            oldbalanceDest, newbalanceDest):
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

    score = float(modele.decision_function(x)[0])
    if score >= SEUIL:
        verdict = "🚨 FRAUDE PROBABLE — bloquer et vérifier"
    else:
        verdict = "✅ Transaction normale"
    return (f"{verdict}\n"
            f"Score du SVM : {score:.2f} (seuil d'alerte : {SEUIL:.2f})\n"
            f"Écart de solde émetteur : {error_balance_orig:,.0f}\n"
            f"Écart de solde destinataire : {error_balance_dest:,.0f}"
            .replace(",", " "))


demo = gr.Interface(
    fn=predire,
    inputs=[
        gr.Radio(["TRANSFER", "CASH_OUT"], value="TRANSFER",
                 label="Type d'opération"),
        gr.Number(value=50000, label="Montant"),
        gr.Number(value=80000, label="Solde émetteur avant"),
        gr.Number(value=30000, label="Solde émetteur après"),
        gr.Number(value=10000, label="Solde destinataire avant"),
        gr.Number(value=60000, label="Solde destinataire après"),
    ],
    outputs=gr.Textbox(label="Verdict du SVM", lines=5),
    title="Détection de fraude — SVM from scratch",
    description=(
        "Essayez une transaction normale (soldes cohérents), puis une fraude : "
        "montant 50 000, émetteur 80 000 avant et 0 après, "
        "destinataire 0 avant et 0 après. Les écarts de solde explosent, "
        "le score dépasse le seuil."),
    examples=[
        ["TRANSFER", 50000, 80000, 30000, 10000, 60000],   # normale
        ["TRANSFER", 50000, 80000, 0, 0, 0],               # fraude
        ["CASH_OUT", 200000, 200000, 0, 0, 0],             # retrait total
    ],
)

if __name__ == "__main__":
    demo.launch()

