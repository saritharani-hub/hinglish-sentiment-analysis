
from pathlib import Path
import pickle
import json

import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import pandas as pd


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "best_gru_model.pth"
VOCAB_PATH = DATA_DIR / "vocabulary.pkl"
CONFIG_PATH = DATA_DIR / "sequence_config.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# 2. GRU MODEL ARCHITECTURE
# ============================================================

class HinglishGRU(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim,
        hidden_dim,
        num_classes,
        pad_id=0,
        dropout=0.3
    ):

        super().__init__()

        self.pad_id = pad_id

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=pad_id
        )

        self.gru = nn.GRU(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            bidirectional=True
        )

        self.dropout = nn.Dropout(dropout)

        self.fc = nn.Linear(
            hidden_dim * 2,
            num_classes
        )

    def forward(self, x):

        lengths = (x != self.pad_id).sum(dim=1)
        lengths = lengths.clamp(min=1).cpu()

        embedded = self.embedding(x)

        packed = nn.utils.rnn.pack_padded_sequence(
            embedded,
            lengths,
            batch_first=True,
            enforce_sorted=False
        )

        _, hidden = self.gru(packed)

        forward_hidden = hidden[-2]
        backward_hidden = hidden[-1]

        combined = torch.cat(
            (forward_hidden, backward_hidden),
            dim=1
        )

        combined = self.dropout(combined)

        return self.fc(combined)


# ============================================================
# 3. LOAD MODEL AND VOCABULARY
# ============================================================

@st.cache_resource
def load_model():

    with open(VOCAB_PATH, "rb") as file:
        vocabulary = pickle.load(file)

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = json.load(file)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model = HinglishGRU(
        vocab_size=checkpoint["vocab_size"],
        embedding_dim=checkpoint["embedding_dim"],
        hidden_dim=checkpoint["hidden_dim"],
        num_classes=checkpoint["num_classes"],
        pad_id=checkpoint["pad_id"],
        dropout=checkpoint["dropout"]
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model, vocabulary, config


# ============================================================
# 4. TEXT PREPROCESSING
# ============================================================

def preprocess_text(text, vocabulary, config):

    tokens = str(text).lower().split()

    unk_id = config["unk_id"]
    pad_id = config["pad_id"]
    max_length = config["max_sequence_length"]

    sequence = [
        vocabulary.get(token, unk_id)
        for token in tokens
    ]

    sequence = sequence[:max_length]

    sequence += [pad_id] * (
        max_length - len(sequence)
    )

    return torch.tensor(
        [sequence],
        dtype=torch.long
    ).to(DEVICE)


# ============================================================
# 5. PREDICTION
# ============================================================

def predict_sentiment(text, model, vocabulary, config):

    input_tensor = preprocess_text(
        text,
        vocabulary,
        config
    )

    with torch.no_grad():

        outputs = model(input_tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

    probabilities = probabilities.cpu().numpy()[0]

    predicted_class = int(np.argmax(probabilities))

    label_mapping = config["label_mapping"]

    predicted_label = label_mapping[
        str(predicted_class)
    ]

    confidence = float(
        probabilities[predicted_class]
    )

    return predicted_label, confidence, probabilities


# ============================================================
# 6. STREAMLIT INTERFACE
# ============================================================

st.set_page_config(
    page_title="Hinglish Sentiment Analysis",
    page_icon="💬",
    layout="wide"
)

st.title("💬 Hinglish Sentiment Analysis")

st.subheader(
    "Sentiment Classification using Bidirectional GRU"
)

st.write(
    "Enter a Hinglish sentence to identify whether "
    "its sentiment is Negative, Neutral or Positive."
)

st.info(
    "Model: Bidirectional GRU | "
    "Vocabulary: 7506 | "
    "Classes: 3"
)

# Check required files

required_files = [
    MODEL_PATH,
    VOCAB_PATH,
    CONFIG_PATH
]

missing_files = [
    path.name for path in required_files
    if not path.exists()
]

if missing_files:

    st.error(
        "Required files are missing: "
        + ", ".join(missing_files)
    )

    st.stop()


# Load trained model

try:

    model, vocabulary, config = load_model()

    st.success("Trained GRU model loaded successfully.")

except Exception as error:

    st.error(f"Model loading failed: {error}")

    st.stop()


# ============================================================
# 7. USER INPUT
# ============================================================

st.markdown("---")

st.header("1. Enter Hinglish Text")

user_text = st.text_area(
    "Enter your sentence:",
    placeholder="Example: Bahut accha video hai, mujhe bahut pasand aaya!",
    height=120
)

if st.button("Analyze Sentiment", type="primary"):

    if not user_text.strip():

        st.warning("Please enter a sentence first.")

    else:

        predicted_label, confidence, probabilities = (
            predict_sentiment(
                user_text,
                model,
                vocabulary,
                config
            )
        )

        # ====================================================
        # 8. DISPLAY RESULTS
        # ====================================================

        st.markdown("---")

        st.header("2. Prediction Results")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Predicted Sentiment",
                predicted_label
            )

        with col2:

            st.metric(
                "Prediction Confidence",
                f"{confidence * 100:.2f}%"
            )

        if predicted_label == "Positive":

            st.success("😊 Positive sentiment detected!")

        elif predicted_label == "Negative":

            st.error("😞 Negative sentiment detected!")

        else:

            st.info("😐 Neutral sentiment detected.")

        # ====================================================
        # 9. CLASS PROBABILITIES
        # ====================================================

        st.subheader("Class Probabilities")

        labels = [
            config["label_mapping"][str(i)]
            for i in range(3)
        ]

        probability_df = pd.DataFrame({
            "Sentiment": labels,
            "Probability": probabilities
        })

        probability_df["Percentage"] = (
            probability_df["Probability"] * 100
        )

        for _, row in probability_df.iterrows():

            st.write(
                f"**{row['Sentiment']}** - "
                f"{row['Percentage']:.2f}%"
            )

            st.progress(
                float(row["Probability"])
            )

        st.markdown("---")

        st.caption(
            "Prediction confidence represents the model's "
            "softmax score and is not necessarily a calibrated "
            "probability."
        )


# ============================================================
# 10. FOOTER
# ============================================================

st.markdown("---")

st.caption(
    "Hinglish Sentiment Analysis | "
    "Bidirectional GRU Deep Learning Model"
)
