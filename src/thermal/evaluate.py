"""Test-set metrics and report files: accuracy, precision, recall, F1, confusion matrix, curves."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader  # noqa: E402

from thermal.synth import CLASSES  # noqa: E402


@torch.no_grad()
def predict_all(model, dataset, device) -> tuple[list[int], list[int]]:
    model.eval()
    preds, targets = [], []
    for x, y in DataLoader(dataset, batch_size=128):
        preds += model(x.to(device)).argmax(1).tolist()
        targets += y.tolist()
    return targets, preds


def evaluate_split(model, dataset, device) -> dict:
    y_true, y_pred = predict_all(model, dataset, device)
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    per_class = classification_report(
        y_true, y_pred, labels=range(len(CLASSES)), target_names=CLASSES, output_dict=True, zero_division=0
    )
    # "Anomaly detection" view: any abnormal class vs normal. Recall here = share of abnormal
    # thermograms that are flagged, the number that matters most for a screening tool.
    abnormal_true = [t != 0 for t in y_true]
    abnormal_pred = [q != 0 for q in y_pred]
    ap, ar, af, _ = precision_recall_fscore_support(abnormal_true, abnormal_pred, average="binary", zero_division=0)
    return {
        "test_size": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": p,
        "recall_macro": r,
        "f1_macro": f,
        "abnormal_vs_normal": {"precision": ap, "recall": ar, "f1": af},
        "per_class": {c: per_class[c] for c in CLASSES},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=range(len(CLASSES))).tolist(),
    }


def save_reports(out: Path, metrics: dict, history: list[dict]) -> None:
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "history.json").write_text(json.dumps(history, indent=2))

    cm = np.array(metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=30)
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Réel")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_title("Matrice de confusion (test)")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    epochs = [h["epoch"] for h in history]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.5))
    a1.plot(epochs, [h["train_loss"] for h in history], label="train")
    a1.plot(epochs, [h["val_loss"] for h in history], label="validation")
    a1.set_title("Perte (cross-entropy)")
    a1.set_xlabel("époque")
    a1.legend()
    a2.plot(epochs, [h["train_f1"] for h in history], label="train")
    a2.plot(epochs, [h["val_f1"] for h in history], label="validation")
    a2.set_title("F1 macro")
    a2.set_xlabel("époque")
    a2.legend()
    fig.tight_layout()
    fig.savefig(out / "training_curves.png", dpi=150)
    plt.close(fig)
