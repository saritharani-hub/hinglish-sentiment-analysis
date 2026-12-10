
from pathlib import Path
import json
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

SEQUENCE_FILE = DATA_DIR / "sequence_data.npz"
CONFIG_FILE = DATA_DIR / "sequence_config.json"

MODEL_PATH = MODEL_DIR / "best_lstm_model.pth"

RANDOM_SEED = 42
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 0.001
PATIENCE = 5

EMBEDDING_DIM = 128
HIDDEN_DIM = 128
NUM_CLASSES = 3
DROPOUT = 0.3

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# ============================================================
# 2. LOAD PREPARED SEQUENCES
# ============================================================

print("=" * 65)
print("HINGLISH SENTIMENT ANALYSIS - LSTM TRAINING")
print("=" * 65)

print("\nDevice:", DEVICE)

if not SEQUENCE_FILE.exists():
    raise FileNotFoundError(SEQUENCE_FILE)

if not CONFIG_FILE.exists():
    raise FileNotFoundError(CONFIG_FILE)

data = np.load(SEQUENCE_FILE)

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

X_test = data["X_test"]
y_test = data["y_test"]

with open(CONFIG_FILE, "r", encoding="utf-8") as file:
    config = json.load(file)

VOCAB_SIZE = config["actual_vocab_size"]
PAD_ID = config["pad_id"]

LABEL_NAMES = [
    config["label_mapping"][str(i)]
    for i in range(NUM_CLASSES)
]

print("\nDataset loaded successfully.")

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))

print("Vocabulary size:", VOCAB_SIZE)
print("Sequence length:", X_train.shape[1])

# ============================================================
# 3. CONVERT DATA TO PYTORCH TENSORS
# ============================================================

X_train = torch.tensor(X_train, dtype=torch.long)
y_train = torch.tensor(y_train, dtype=torch.long)

X_val = torch.tensor(X_val, dtype=torch.long)
y_val = torch.tensor(y_val, dtype=torch.long)

X_test = torch.tensor(X_test, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)

train_dataset = TensorDataset(X_train, y_train)
val_dataset = TensorDataset(X_val, y_val)
test_dataset = TensorDataset(X_test, y_test)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# ============================================================
# 4. BIDIRECTIONAL LSTM MODEL
# ============================================================

class HinglishLSTM(nn.Module):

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

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=pad_id
        )

        self.lstm = nn.LSTM(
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

        lengths = (x != PAD_ID).sum(dim=1)
        lengths = lengths.clamp(min=1).cpu()

        embedded = self.embedding(x)

        packed = nn.utils.rnn.pack_padded_sequence(
            embedded,
            lengths,
            batch_first=True,
            enforce_sorted=False
        )

        _, (hidden, _) = self.lstm(packed)

        forward_hidden = hidden[-2]
        backward_hidden = hidden[-1]

        combined = torch.cat(
            (forward_hidden, backward_hidden),
            dim=1
        )

        combined = self.dropout(combined)

        output = self.fc(combined)

        return output

model = HinglishLSTM(
    vocab_size=VOCAB_SIZE,
    embedding_dim=EMBEDDING_DIM,
    hidden_dim=HIDDEN_DIM,
    num_classes=NUM_CLASSES,
    pad_id=PAD_ID,
    dropout=DROPOUT
).to(DEVICE)

print("\nLSTM model created successfully.")

print(model)

# ============================================================
# 5. CLASS-WEIGHTED LOSS
# ============================================================

class_counts = np.bincount(
    y_train.numpy(),
    minlength=NUM_CLASSES
)

class_weights = len(y_train) / (
    NUM_CLASSES * class_counts
)

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32
).to(DEVICE)

print("\nTraining class distribution:")

for index, name in enumerate(LABEL_NAMES):
    print(
        f"{name}: {class_counts[index]} "
        f"| Weight: {class_weights[index].item():.4f}"
    )

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

# ============================================================
# 6. OPTIMIZER
# ============================================================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.01
)

# ============================================================
# 7. TRAINING AND VALIDATION FUNCTIONS
# ============================================================

def train_one_epoch():

    model.train()

    total_loss = 0
    predictions = []
    actual_labels = []

    for inputs, labels in train_loader:

        inputs = inputs.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(inputs)

        loss = criterion(outputs, labels)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        total_loss += loss.item()

        predicted = outputs.argmax(dim=1)

        predictions.extend(
            predicted.detach().cpu().numpy()
        )

        actual_labels.extend(
            labels.detach().cpu().numpy()
        )

    average_loss = total_loss / len(train_loader)

    accuracy = accuracy_score(
        actual_labels,
        predictions
    )

    return average_loss, accuracy

def validate():

    model.eval()

    total_loss = 0
    predictions = []
    actual_labels = []

    with torch.no_grad():

        for inputs, labels in val_loader:

            inputs = inputs.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(inputs)

            loss = criterion(outputs, labels)

            total_loss += loss.item()

            predicted = outputs.argmax(dim=1)

            predictions.extend(
                predicted.cpu().numpy()
            )

            actual_labels.extend(
                labels.cpu().numpy()
            )

    average_loss = total_loss / len(val_loader)

    accuracy = accuracy_score(
        actual_labels,
        predictions
    )

    macro_f1 = f1_score(
        actual_labels,
        predictions,
        average="macro",
        zero_division=0
    )

    return average_loss, accuracy, macro_f1

# ============================================================
# 8. MODEL TRAINING
# ============================================================

print("\n" + "=" * 65)
print("STARTING LSTM TRAINING")
print("=" * 65)

best_val_loss = float("inf")
epochs_without_improvement = 0

history = []

for epoch in range(EPOCHS):

    train_loss, train_accuracy = train_one_epoch()

    val_loss, val_accuracy, val_f1 = validate()

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "validation_loss": val_loss,
        "validation_accuracy": val_accuracy,
        "validation_macro_f1": val_f1
    })

    print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")

    print(f"Training Loss:       {train_loss:.4f}")
    print(f"Training Accuracy:   {train_accuracy:.4f}")
    print(f"Validation Loss:     {val_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.4f}")
    print(f"Validation Macro F1: {val_f1:.4f}")

    if val_loss < best_val_loss:

        best_val_loss = val_loss
        epochs_without_improvement = 0

        torch.save({
            "model_state_dict": model.state_dict(),
            "vocab_size": VOCAB_SIZE,
            "embedding_dim": EMBEDDING_DIM,
            "hidden_dim": HIDDEN_DIM,
            "num_classes": NUM_CLASSES,
            "pad_id": PAD_ID,
            "dropout": DROPOUT,
            "label_names": LABEL_NAMES
        }, MODEL_PATH)

        print("Best model saved:", MODEL_PATH)

    else:

        epochs_without_improvement += 1

        print(
            "No validation improvement:",
            epochs_without_improvement
        )

    if epochs_without_improvement >= PATIENCE:

        print("\nEarly stopping triggered.")
        break

# ============================================================
# 9. SAVE TRAINING HISTORY
# ============================================================

history_df = pd.DataFrame(history)

history_path = RESULT_DIR / "lstm_training_history.csv"

history_df.to_csv(
    history_path,
    index=False
)

print("\nTraining history saved:", history_path)

# ============================================================
# 10. LOAD BEST MODEL
# ============================================================

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("\nBest LSTM model loaded successfully.")

# ============================================================
# 11. TEST SET EVALUATION
# ============================================================

test_predictions = []
test_actual = []

with torch.no_grad():

    for inputs, labels in test_loader:

        inputs = inputs.to(DEVICE)

        outputs = model(inputs)

        predicted = outputs.argmax(dim=1)

        test_predictions.extend(
            predicted.cpu().numpy()
        )

        test_actual.extend(
            labels.numpy()
        )

test_accuracy = accuracy_score(
    test_actual,
    test_predictions
)

test_macro_f1 = f1_score(
    test_actual,
    test_predictions,
    average="macro",
    zero_division=0
)

print("\n" + "=" * 65)
print("LSTM TEST SET PERFORMANCE")
print("=" * 65)

print(f"Accuracy:  {test_accuracy:.4f}")
print(f"Macro F1:  {test_macro_f1:.4f}")

print("\nClassification Report:")

report = classification_report(
    test_actual,
    test_predictions,
    labels=list(range(NUM_CLASSES)),
    target_names=LABEL_NAMES,
    zero_division=0
)

print(report)

report_path = RESULT_DIR / "lstm_classification_report.txt"

with open(report_path, "w", encoding="utf-8") as file:
    file.write(report)

cm = confusion_matrix(
    test_actual,
    test_predictions,
    labels=list(range(NUM_CLASSES))
)

cm_df = pd.DataFrame(
    cm,
    index=LABEL_NAMES,
    columns=LABEL_NAMES
)

cm_path = RESULT_DIR / "lstm_confusion_matrix.csv"

cm_df.to_csv(cm_path)

# ============================================================
# 12. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("LSTM TRAINING COMPLETED SUCCESSFULLY")
print("=" * 65)

print("Best model:", MODEL_PATH)
print("Training history:", history_path)
print("Classification report:", report_path)
print("Confusion matrix:", cm_path)

print("\nFinal Test Accuracy:", round(test_accuracy, 4))
print("Final Test Macro F1:", round(test_macro_f1, 4))

print("=" * 65)