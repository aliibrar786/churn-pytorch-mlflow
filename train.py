"""Train a neural network and keep the best validation ROC-AUC weights."""
import copy

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score
from torch import nn

# Set device at the start, before creating or moving model and tensors.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
torch.manual_seed(SEED)
if DEVICE.type == "cpu":
    torch.set_num_threads(2)


def get_predictions(model, loader):
    model.eval()
    device = next(model.parameters()).device
    criterion = nn.BCEWithLogitsLoss()
    probabilities, targets = [], []
    loss_sum, count = 0.0, 0
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device).reshape(-1, 1)
            logits = model(X)
            loss_sum += criterion(logits, y).item() * len(X)
            count += len(X)
            probabilities.extend(torch.sigmoid(logits).cpu().numpy().ravel())
            targets.extend(y.cpu().numpy().ravel())
    return np.asarray(targets), np.asarray(probabilities), loss_sum / count


def evaluate(model, loader):
    y, probabilities, loss = get_predictions(model, loader)
    predicted = (probabilities >= 0.5).astype(int)
    return {"loss": float(loss), "roc_auc": float(roc_auc_score(y, probabilities)),
            "f1": float(f1_score(y, predicted, zero_division=0))}


def train_model(model, train_loader, val_loader, lr=1e-3, epochs=30):
    model.to(DEVICE)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    best_val_auc = -1.0
    best_weights = None
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, count = 0.0, 0
        for X, y in train_loader:
            X, y = X.to(DEVICE), y.to(DEVICE).reshape(-1, 1)
            optimizer.zero_grad()
            loss = criterion(model(X), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(X)
            count += len(X)
        metrics = evaluate(model, val_loader)
        history.append({"epoch": epoch, "train_loss": total_loss / count,
                        "val_loss": metrics["loss"], "val_roc_auc": metrics["roc_auc"],
                        "val_f1": metrics["f1"]})
        if metrics["roc_auc"] > best_val_auc:
            best_val_auc = metrics["roc_auc"]
            best_weights = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_weights)
    return history, best_val_auc
