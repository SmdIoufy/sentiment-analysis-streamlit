
import pickle
import re
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "b_lstm_model.keras"
TOKENIZER_PATH = BASE_DIR / "model" / "tokenizer.pkl"

MAX_LENGTH = 74
BATCH_SIZE = 32


# --------------------------------------------------
# Nettoyage : identique à la fonction du notebook
# --------------------------------------------------

def nettoyer(texte):
    texte = str(texte).lower()
    texte = texte.replace('’', "'")
    texte = re.sub(r"&\s*(lt|gt|amp|quot);?", " ", texte)
    texte = re.sub(r"http\S+|www\.\S+", " ", texte)
    texte = re.sub(r"@\w+", " ", texte)
    texte = re.sub(r"[^\w\s']", " ", texte)
    texte = re.sub(r"\s+", " ", texte).strip()
    texte = re.sub(r"\b(qu|[ldnjmtsc])\s+(?=\w)", r"\1'", texte)
    return texte


# --------------------------------------------------
# Chargement des ressources
# --------------------------------------------------

@st.cache_resource
def charger_modele():
    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_resource
def charger_tokenizer():
    with open(TOKENIZER_PATH, "rb") as fichier:
        return pickle.load(fichier)


# --------------------------------------------------
# Prédiction
# --------------------------------------------------

def predire_sentiment(texte, modele, tokenizer):
    texte_nettoye = nettoyer(texte)

    sequences = tokenizer.texts_to_sequences([texte_nettoye])

    sequences_pad = pad_sequences(
        sequences,
        maxlen=MAX_LENGTH
    )

    # Le modèle sauvegardé attend un lot de 32 séquences.
    # On répète la séquence pour respecter sa dimension d'entrée.
    lot = np.repeat(sequences_pad, repeats=BATCH_SIZE, axis=0)

    prediction = modele.predict(lot, verbose=0)
    probabilite_negative = float(prediction[0][0])

    if probabilite_negative >= 0.5:
        sentiment = "Négatif"
        confiance = probabilite_negative
    else:
        sentiment = "Positif"
        confiance = 1.0 - probabilite_negative

    return sentiment, confiance, texte_nettoye


# --------------------------------------------------
# Interface Streamlit
# --------------------------------------------------

st.set_page_config(
    page_title="Analyse de sentiments",
    page_icon="💬",
    layout="centered"
)

st.title("💬 Analyse de sentiments")
st.write(
    "Analyse le sentiment d'un tweet en français "
    "à l'aide d'un modèle BiLSTM entraîné."
)

texte = st.text_area(
    "Saisis ton tweet :",
    placeholder="Exemple : J'adore cette application, elle est géniale !",
    height=140
)

if st.button("Analyser le sentiment", type="primary"):
    if not texte.strip():
        st.warning("Veuillez saisir un tweet avant de lancer l'analyse.")
    else:
        try:
            with st.spinner("Analyse en cours..."):
                modele = charger_modele()
                tokenizer = charger_tokenizer()

                sentiment, confiance, texte_nettoye = predire_sentiment(
                    texte,
                    modele,
                    tokenizer
                )

            st.subheader("Résultat")

            if sentiment == "Positif":
                st.success(f"Sentiment détecté : {sentiment}")
            else:
                st.error(f"Sentiment détecté : {sentiment}")

            st.metric(
                "Confiance associée à la classe prédite",
                f"{confiance:.1%}"
            )

            with st.expander("Voir le texte après nettoyage"):
                st.write(texte_nettoye or "(texte vide après nettoyage)")

        except FileNotFoundError as erreur:
            st.error(
                "Fichier introuvable. Vérifie la présence du modèle "
                "et du tokenizer dans le dossier model/."
            )
            st.exception(erreur)

        except Exception as erreur:
            st.error("Une erreur est survenue pendant l'analyse.")
            st.exception(erreur)
