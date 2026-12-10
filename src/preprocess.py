
from pathlib import Path
import re
import json

import pandas as pd
from sklearn.model_selection import train_test_split

# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_FILE = BASE_DIR / "data" / "raw" / "IIITH_Codemixed.txt"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

LABEL_MAPPING = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}

# ============================================================
# TEXT CLEANING
# ============================================================

def clean_text(text):

    text = str(text).lower()

    # Replace tabs and newlines with spaces.
    text = re.sub(r"[\t\n\r]+", " ", text)

    # Remove URLs.
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # Remove repeated whitespace.
    text = re.sub(r"\s+", " ", text)

    return text.strip()

# ============================================================
# LOAD DATASET
# ============================================================

def load_dataset():

    if not RAW_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {RAW_FILE}"
        )

    df = pd.read_csv(
        RAW_FILE,
        sep="\t",
        header=None,
        names=["id", "text", "label_1", "label_2"],
        encoding="utf-8"
    )

    print("Original dataset shape:", df.shape)

    return df

# ============================================================
# VALIDATE DATASET
# ============================================================

def validate_dataset(df):

    print("\nChecking annotation agreement...")

    agreement = (df["label_1"] == df["label_2"]).mean()

    print(f"Annotation agreement: {agreement * 100:.2f}%")

    if agreement < 1.0:
        raise ValueError(
            "Annotation disagreement detected. "
            "Resolve disagreements before training."
        )

    if df.isnull().any().any():
        raise ValueError(
            "Missing values detected. Inspect the dataset."
        )

    invalid_labels = set(df["label_1"].unique()) - set(LABEL_MAPPING)

    if invalid_labels:
        raise ValueError(
            f"Unexpected sentiment labels: {invalid_labels}"
        )

    return df

# ============================================================
# PREPROCESS TEXT
# ============================================================

def preprocess_data(df):

    df = df.copy()

    df["text"] = df["text"].apply(clean_text)

    df = df[df["text"].str.len() > 0].copy()

    # Use the first annotation after verifying agreement.
    df["label"] = df["label_1"].astype(int)

    df["sentiment"] = df["label"].map(LABEL_MAPPING)

    # Remove exact duplicate records.
    before = len(df)

    df = df.drop_duplicates(
        subset=["text", "label"]
    ).reset_index(drop=True)

    print("\nDuplicate records removed:", before - len(df))

    return df

# ============================================================
# STRATIFIED DATA SPLIT
# ============================================================

def create_splits(df):

    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=df["label"]
    )

    validation_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=temp_df["label"]
    )

    train_df = train_df.copy()
    validation_df = validation_df.copy()
    test_df = test_df.copy()

    train_df["split"] = "train"
    validation_df["split"] = "validation"
    test_df["split"] = "test"

    final_df = pd.concat(
        [train_df, validation_df, test_df],
        ignore_index=True
    )

    return final_df

# ============================================================
# SAVE PROCESSED DATA
# ============================================================

def save_outputs(df):

    output_file = PROCESSED_DIR / "hinglish_processed.csv"

    df.to_csv(
        output_file,
        index=False,
        encoding="utf-8"
    )

    mapping_file = PROCESSED_DIR / "label_mapping.json"

    with open(mapping_file, "w", encoding="utf-8") as file:
        json.dump(
            LABEL_MAPPING,
            file,
            indent=4
        )

    print("\nSaved processed dataset:", output_file)
    print("Saved label mapping:", mapping_file)

# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("HINGLISH SENTIMENT DATA PREPROCESSING")
    print("=" * 65)

    df = load_dataset()

    df = validate_dataset(df)

    print("\nOriginal label distribution:")
    print(df["label_1"].value_counts().sort_index())

    df = preprocess_data(df)

    print("\nCleaned dataset shape:", df.shape)

    final_df = create_splits(df)

    print("\nDataset split sizes:")
    print(final_df["split"].value_counts())

    print("\nSentiment distribution by split:")
    print(
        pd.crosstab(
            final_df["split"],
            final_df["sentiment"]
        )
    )

    save_outputs(final_df)

    print("\n" + "=" * 65)
    print("PREPROCESSING COMPLETED SUCCESSFULLY")
    print("=" * 65)

if __name__ == "__main__":
    main()