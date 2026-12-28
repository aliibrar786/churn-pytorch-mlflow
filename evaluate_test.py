"""Evaluate the locked, held-out test set once and save the final report."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import (accuracy_score, classification_report,
                             ConfusionMatrixDisplay, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

from data import get_test_loader
from model import ChurnNet
from train import get_predictions

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_model.pt"
PLOTS = ROOT / "plots"
RESULT_PATH = PLOTS / "metrics.json"


def main():
    if RESULT_PATH.exists():
        print("Held-out results already exist; not scoring the test set again.")
        print(RESULT_PATH.read_text())
        return
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model = ChurnNet(checkpoint["input_dim"], **checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    y, probabilities, loss = get_predictions(model, get_test_loader())
    predicted = (probabilities >= 0.5).astype(int)
    matrix = confusion_matrix(y, predicted, labels=[0, 1])
    metrics = {"test_rows": int(len(y)), "threshold": 0.5, "loss": float(loss),
               "roc_auc": float(roc_auc_score(y, probabilities)),
               "accuracy": float(accuracy_score(y, predicted)),
               "precision": float(precision_score(y, predicted, zero_division=0)),
               "recall": float(recall_score(y, predicted, zero_division=0)),
               "f1": float(f1_score(y, predicted, zero_division=0)),
               "confusion_matrix": matrix.tolist()}
    PLOTS.mkdir(exist_ok=True)
    report = classification_report(y, predicted, labels=[0, 1],
                                   target_names=["Stayed", "Churned"], zero_division=0)
    (PLOTS / "classification_report.txt").write_text(report)
    display = ConfusionMatrixDisplay(matrix, display_labels=["Stayed", "Churned"])
    display.plot(cmap="Blues", colorbar=False)
    plt.title("Held-out Test Confusion Matrix")
    plt.tight_layout()
    plt.savefig(PLOTS / "confusion_matrix.png", dpi=180)
    plt.close()
    history = json.loads((ROOT / "models" / "training_history.json").read_text())
    epochs = [row["epoch"] for row in history]
    plt.plot(epochs, [row["train_loss"] for row in history], label="Training")
    plt.plot(epochs, [row["val_loss"] for row in history], label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Binary cross-entropy loss")
    plt.title("Final Training and Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS / "loss_curve.png", dpi=180)
    plt.close()
    RESULT_PATH.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(report)


if __name__ == "__main__":
    main()
