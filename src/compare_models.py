
from pathlib import Path
import re

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"

MODELS = ["LSTM", "GRU"]
CLASSES = ["Negative", "Neutral", "Positive"]


# ============================================================
# 2. READ CLASSIFICATION REPORTS
# ============================================================

def read_classification_report(model_name):

    report_file = RESULTS_DIR / (
        f"{model_name.lower()}_classification_report.txt"
    )

    text = report_file.read_text(encoding="utf-8")

    accuracy_match = re.search(
        r"accuracy\s+([\d.]+)",
        text
    )

    macro_match = re.search(
        r"macro avg\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)",
        text
    )

    weighted_match = re.search(
        r"weighted avg\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)",
        text
    )

    if not accuracy_match or not macro_match or not weighted_match:
        raise ValueError(
            f"Could not parse classification report: {report_file}"
        )

    # Extract class-wise metrics
    class_metrics = {}

    for class_name in CLASSES:

        pattern = (
            rf"^\s*{class_name}\s+"
            rf"([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)"
        )

        match = re.search(pattern, text, re.MULTILINE)

        if match:
            class_metrics[class_name] = {
                "precision": float(match.group(1)),
                "recall": float(match.group(2)),
                "f1_score": float(match.group(3)),
                "support": int(match.group(4))
            }

    return {
        "Model": model_name,
        "Accuracy": float(accuracy_match.group(1)),
        "Macro_Precision": float(macro_match.group(1)),
        "Macro_Recall": float(macro_match.group(2)),
        "Macro_F1": float(macro_match.group(3)),
        "Weighted_F1": float(weighted_match.group(3)),
        "Class_Metrics": class_metrics
    }


# ============================================================
# 3. LOAD MODEL RESULTS
# ============================================================

print("=" * 65)
print("HINGLISH SENTIMENT ANALYSIS - MODEL COMPARISON")
print("=" * 65)

model_results = [
    read_classification_report(model)
    for model in MODELS
]

comparison_df = pd.DataFrame([
    {
        key: value
        for key, value in result.items()
        if key != "Class_Metrics"
    }
    for result in model_results
])

print("\nMODEL PERFORMANCE COMPARISON")
print(comparison_df.to_string(index=False))


# ============================================================
# 4. SAVE COMPARISON CSV
# ============================================================

comparison_file = RESULTS_DIR / "model_comparison.csv"

comparison_df.to_csv(comparison_file, index=False)

print("\nSaved:", comparison_file)


# ============================================================
# 5. CLASS-WISE COMPARISON
# ============================================================

class_rows = []

for result in model_results:

    for class_name, metrics in result["Class_Metrics"].items():

        class_rows.append({
            "Model": result["Model"],
            "Sentiment": class_name,
            **metrics
        })

class_df = pd.DataFrame(class_rows)

class_file = RESULTS_DIR / "class_wise_model_comparison.csv"

class_df.to_csv(class_file, index=False)

print("Saved:", class_file)


# ============================================================
# 6. ACCURACY AND MACRO F1 CHART
# ============================================================

metrics_to_plot = [
    "Accuracy",
    "Macro_F1"
]

labels = ["Accuracy", "Macro F1"]

x = np.arange(len(labels))
width = 0.35

fig, ax = plt.subplots(figsize=(9, 6))

for i, model in enumerate(MODELS):

    values = comparison_df[
        comparison_df["Model"] == model
    ][metrics_to_plot].values[0]

    bars = ax.bar(
        x + (i - 0.5) * width,
        values,
        width,
        label=model
    )

    ax.bar_label(
        bars,
        fmt="%.3f",
        padding=3
    )

ax.set_title("LSTM vs GRU - Accuracy and Macro F1")
ax.set_ylabel("Score")
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylim(0, 1)
ax.legend()
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()

chart_file = RESULTS_DIR / "model_performance_comparison.png"

plt.savefig(chart_file, dpi=300)
plt.close()

print("Saved:", chart_file)


# ============================================================
# 7. PRECISION, RECALL AND F1 COMPARISON
# ============================================================

fig, ax = plt.subplots(figsize=(10, 6))

metric_names = [
    "Macro_Precision",
    "Macro_Recall",
    "Macro_F1"
]

x = np.arange(len(metric_names))
width = 0.35

for i, model in enumerate(MODELS):

    values = comparison_df[
        comparison_df["Model"] == model
    ][metric_names].values[0]

    bars = ax.bar(
        x + (i - 0.5) * width,
        values,
        width,
        label=model
    )

    ax.bar_label(
        bars,
        fmt="%.3f",
        padding=3
    )

ax.set_title("LSTM vs GRU - Macro Metrics")
ax.set_ylabel("Score")
ax.set_xticks(x)
ax.set_xticklabels(
    ["Precision", "Recall", "F1-score"]
)
ax.set_ylim(0, 1)
ax.legend()
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()

macro_chart = RESULTS_DIR / "macro_metrics_comparison.png"

plt.savefig(macro_chart, dpi=300)
plt.close()

print("Saved:", macro_chart)


# ============================================================
# 8. CONFUSION MATRIX COMPARISON
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for ax, model in zip(axes, MODELS):

    matrix_file = RESULTS_DIR / (
        f"{model.lower()}_confusion_matrix.csv"
    )

    matrix_df = pd.read_csv(
        matrix_file,
        index_col=0
    )

    matrix = matrix_df.values

    image = ax.imshow(
        matrix,
        cmap="Blues"
    )

    ax.set_title(f"{model} Confusion Matrix")
    ax.set_xlabel("Predicted Sentiment")
    ax.set_ylabel("Actual Sentiment")

    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))

    ax.set_xticklabels(CLASSES, rotation=25)
    ax.set_yticklabels(CLASSES)

    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):

            ax.text(
                col,
                row,
                str(matrix[row, col]),
                ha="center",
                va="center",
                color="black"
            )

    fig.colorbar(image, ax=ax)

plt.tight_layout()

confusion_file = RESULTS_DIR / "lstm_gru_confusion_comparison.png"

plt.savefig(confusion_file, dpi=300)
plt.close()

print("Saved:", confusion_file)


# ============================================================
# 9. TRAINING HISTORY COMPARISON
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for model in MODELS:

    history_file = RESULTS_DIR / (
        f"{model.lower()}_training_history.csv"
    )

    history = pd.read_csv(history_file)

    axes[0].plot(
        history["epoch"],
        history["train_loss"],
        marker="o",
        label=f"{model} Training"
    )

    axes[0].plot(
        history["epoch"],
        history["validation_loss"],
        marker="s",
        linestyle="--",
        label=f"{model} Validation"
    )

    axes[1].plot(
        history["epoch"],
        history["validation_accuracy"],
        marker="o",
        label=f"{model} Validation Accuracy"
    )

    axes[1].plot(
        history["epoch"],
        history["validation_macro_f1"],
        marker="s",
        linestyle="--",
        label=f"{model} Validation Macro F1"
    )

axes[0].set_title("Training and Validation Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].set_title("Validation Performance")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Score")
axes[1].set_ylim(0, 1)
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()

history_chart = RESULTS_DIR / "training_history_comparison.png"

plt.savefig(history_chart, dpi=300)
plt.close()

print("Saved:", history_chart)


# ============================================================
# 10. FINAL SUMMARY
# ============================================================

best_accuracy = comparison_df.loc[
    comparison_df["Accuracy"].idxmax(),
    "Model"
]

best_f1 = comparison_df.loc[
    comparison_df["Macro_F1"].idxmax(),
    "Model"
]

print("\n" + "=" * 65)
print("FINAL MODEL COMPARISON SUMMARY")
print("=" * 65)

print("Best Accuracy Model:", best_accuracy)
print("Best Macro F1 Model:", best_f1)

print("\nComparison completed successfully.")

print("\nGenerated files:")
print("- model_comparison.csv")
print("- class_wise_model_comparison.csv")
print("- model_performance_comparison.png")
print("- macro_metrics_comparison.png")
print("- lstm_gru_confusion_comparison.png")
print("- training_history_comparison.png")

print("=" * 65)
