
from pathlib import Path
import json
import pickle
from collections import Counter

import numpy as np
import pandas as pd

# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR = BASE_DIR / "data" / "processed"

DATA_FILE = PROCESSED_DIR / "hinglish_processed.csv"

VOCAB_FILE = OUTPUT_DIR / "vocabulary.pkl"
SEQUENCE_FILE = OUTPUT_DIR / "sequence_data.npz"
CONFIG_FILE = OUTPUT_DIR / "sequence_config.json"

# ============================================================
# CONFIGURATION
# ============================================================

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"

PAD_ID = 0
UNK_ID = 1

MAX_VOCAB_SIZE = 10000
MAX_SEQUENCE_LENGTH = 50

RANDOM_STATE = 42

# ============================================================
# TOKENIZATION
# ============================================================

def tokenize(text):

    return str(text).lower().split()

# ============================================================
# BUILD VOCABULARY FROM TRAINING DATA ONLY
# ============================================================

def build_vocabulary(train_texts):

    counter = Counter()

    for text in train_texts:
        counter.update(tokenize(text))

    vocabulary = {
        PAD_TOKEN: PAD_ID,
        UNK_TOKEN: UNK_ID
    }

    for word, count in counter.most_common(MAX_VOCAB_SIZE - 2):

        if word not in vocabulary:
            vocabulary[word] = len(vocabulary)

    print("Vocabulary size:", len(vocabulary))

    return vocabulary

# ============================================================
# CONVERT TEXT TO INTEGER SEQUENCE
# ============================================================

def text_to_sequence(text, vocabulary):

    tokens = tokenize(text)

    sequence = [
        vocabulary.get(token, UNK_ID)
        for token in tokens
    ]

    return sequence

# ============================================================
# PAD OR TRUNCATE SEQUENCES
# ============================================================

def pad_sequence(sequence, max_length):

    if len(sequence) >= max_length:
        return sequence[:max_length]

    return sequence + [PAD_ID] * (
        max_length - len(sequence)
    )

# ============================================================
# PREPARE DATA SPLITS
# ============================================================

def prepare_split(dataframe, vocabulary):

    sequences = []
    labels = []

    for _, row in dataframe.iterrows():

        sequence = text_to_sequence(
            row["text"],
            vocabulary
        )

        sequence = pad_sequence(
            sequence,
            MAX_SEQUENCE_LENGTH
        )

        sequences.append(sequence)
        labels.append(int(row["label"]))

    return (
        np.asarray(sequences, dtype=np.int64),
        np.asarray(labels, dtype=np.int64)
    )

# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("HINGLISH TOKENIZATION AND SEQUENCE PREPARATION")
    print("=" * 65)

    if not DATA_FILE.exists():
        raise FileNotFoundError(DATA_FILE)

    df = pd.read_csv(DATA_FILE)

    # Ensure split order is reproducible.
    train_df = df[df["split"] == "train"].copy()
    validation_df = df[df["split"] == "validation"].copy()
    test_df = df[df["split"] == "test"].copy()

    print("\nDataset sizes:")
    print("Training:", len(train_df))
    print("Validation:", len(validation_df))
    print("Testing:", len(test_df))

    # Vocabulary is built only from training text.
    vocabulary = build_vocabulary(
        train_df["text"].tolist()
    )

    # Prepare all three splits using the same vocabulary.
    X_train, y_train = prepare_split(
        train_df,
        vocabulary
    )

    X_val, y_val = prepare_split(
        validation_df,
        vocabulary
    )

    X_test, y_test = prepare_split(
        test_df,
        vocabulary
    )

    # Save vocabulary.
    with open(VOCAB_FILE, "wb") as file:
        pickle.dump(vocabulary, file)

    # Save sequence arrays.
    np.savez_compressed(
        SEQUENCE_FILE,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test
    )

    # Save configuration.
    config = {
        "max_vocab_size": MAX_VOCAB_SIZE,
        "actual_vocab_size": len(vocabulary),
        "max_sequence_length": MAX_SEQUENCE_LENGTH,
        "pad_id": PAD_ID,
        "unk_id": UNK_ID,
        "label_mapping": {
            "0": "Negative",
            "1": "Neutral",
            "2": "Positive"
        }
    }

    with open(CONFIG_FILE, "w", encoding="utf-8") as file:
        json.dump(config, file, indent=4)

    print("\nSequence shapes:")
    print("X_train:", X_train.shape)
    print("X_val:", X_val.shape)
    print("X_test:", X_test.shape)

    print("\nVocabulary size:", len(vocabulary))
    print("Maximum sequence length:", MAX_SEQUENCE_LENGTH)

    print("\nExample sentence:")
    print(train_df.iloc[0]["text"])

    print("\nExample encoded sequence:")
    print(X_train[0].tolist())

    print("\nSaved files:")
    print(VOCAB_FILE)
    print(SEQUENCE_FILE)
    print(CONFIG_FILE)

    print("\n" + "=" * 65)
    print("SEQUENCE PREPARATION COMPLETED")
    print("=" * 65)

if __name__ == "__main__":
    main()