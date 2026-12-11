"""Metrics, threshold tuning and plots (figures are saved to /figures)."""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)

from deep_learning.paths import FIGURE_DIR


def find_best_threshold_on_val(y_val, y_val_probs):
    """Tune the decision threshold on VALIDATION only (maximize Class-1 F1)."""
    best_thresh, best_f1 = 0.50, -1.0
    for thresh in np.arange(0.20, 0.81, 0.01):
        preds = (y_val_probs >= thresh).astype(int)
        _, _, f1, _ = precision_recall_fscore_support(
            y_val, preds, labels=[0, 1], zero_division=0
        )
        if f1[1] > best_f1:
            best_f1, best_thresh = f1[1], float(thresh)
    return best_thresh, best_f1


def compute_metrics(y_true, y_probs, threshold=0.50):
    y_pred = (y_probs >= threshold).astype(int)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_probs)),
        "macro_f1": float(np.mean(f1)),
        "precision_class0": float(prec[0]),
        "recall_class0": float(rec[0]),
        "f1_class0": float(f1[0]),
        "precision_class1": float(prec[1]),
        "recall_class1": float(rec[1]),
        "f1_class1": float(f1[1]),
        "threshold": float(threshold),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]),
        "report_str": classification_report(
            y_true, y_pred, target_names=["No CHD (0)", "CHD (1)"], zero_division=0
        ),
    }


def plot_training_curves(history, model_name, output_dir=FIGURE_DIR):
    output_dir.mkdir(parents=True, exist_ok=True)
    hist = history.history
    epochs = range(1, len(hist["loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, (key, title, ylabel) in zip(axes, [
        ("loss", "Loss", "Binary Cross-Entropy"),
        ("accuracy", "Accuracy", "Accuracy"),
        ("auc", "ROC-AUC", "AUC"),
    ]):
        ax.plot(epochs, hist[key], label=f"Train {title}", linewidth=2)
        ax.plot(epochs, hist[f"val_{key}"], label=f"Val {title}", linewidth=2, linestyle="--")
        ax.set_title(f"{model_name} - {title}")
        ax.set_xlabel("Epochs")
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid(alpha=0.3)
    plt.tight_layout()
    safe = (model_name.lower().replace(" ", "_").replace("(", "")
            .replace(")", "").replace(",", ""))
    plt.savefig(output_dir / f"curves_{safe}.png", dpi=200)
    plt.show()


def plot_confusion_matrices(cm_dict, output_dir=FIGURE_DIR):
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(cm_dict), figsize=(5.5 * len(cm_dict), 4.5))
    if len(cm_dict) == 1:
        axes = [axes]
    for ax, (name, cm) in zip(axes, cm_dict.items()):
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
            xticklabels=["Pred 0 (No CHD)", "Pred 1 (CHD)"],
            yticklabels=["True 0 (No CHD)", "True 1 (CHD)"],
        )
        ax.set_title(f"{name}\nConfusion Matrix")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrices_comparison.png", dpi=200)
    plt.show()


def plot_roc_comparison(roc_data_dict, output_dir=FIGURE_DIR):
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7.5, 6))
    for name, (y_true, y_probs) in roc_data_dict.items():
        fpr, tpr, _ = roc_curve(y_true, y_probs)
        plt.plot(fpr, tpr, linewidth=2.2,
                 label=f"{name} (AUC = {roc_auc_score(y_true, y_probs):.4f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Random Classifier (AUC = 0.50)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate (Recall)")
    plt.title("ROC Curve Comparison on Framingham Test Set")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "roc_comparison.png", dpi=200)
    plt.show()
