"""Tune hyperparameters on validation data; retrain and register the best model."""
import argparse
import json
from pathlib import Path

import mlflow
import optuna
import torch

from data import get_loaders, save_preprocessor
from model import ChurnNet
from tracking import log_final, log_history, start_run
from train import evaluate, train_model

# Choose CUDA when available, otherwise use CPU (Lecture 16, slide 70).
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
torch.manual_seed(SEED)
ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_model.pt"
EPOCHS = 30


def build_model(params, input_dim):
    return ChurnNet(input_dim, hidden_size=params["hidden_size"],
                    num_layers=params["num_layers"], dropout=params["dropout"]).to(DEVICE)


def objective(trial):
    params = {
        "lr": trial.suggest_float("lr", 1e-4, 5e-3, log=True),
        "hidden_size": trial.suggest_categorical("hidden_size", [32, 64, 128]),
        "num_layers": trial.suggest_int("num_layers", 1, 3),
        "dropout": trial.suggest_float("dropout", 0.1, 0.5, step=0.1),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),
    }
    torch.manual_seed(SEED)
    train_loader, val_loader, input_dim = get_loaders(params["batch_size"])
    model = build_model(params, input_dim)
    with start_run(f"trial-{trial.number:02d}", {**params, "epochs": EPOCHS, "seed": SEED,
                                                 "device": str(DEVICE)}) as run:
        history, best_auc = train_model(model, train_loader, val_loader,
                                        lr=params["lr"], epochs=EPOCHS)
        log_history(history)
        best_metrics = evaluate(model, val_loader)
        mlflow.log_metrics({"best_val_roc_auc": best_auc,
                            "best_val_f1": best_metrics["f1"],
                            "best_val_loss": best_metrics["loss"]})
        trial.set_user_attr("mlflow_run_id", run.info.run_id)
    return best_auc


def run_study(n_trials=20, epochs=30):
    global EPOCHS
    EPOCHS = epochs
    print(f"Using {DEVICE}. Starting {n_trials} validation-only trials.")
    sampler = optuna.samplers.TPESampler(seed=SEED)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)
    params = study.best_params.copy()
    torch.manual_seed(SEED)
    train_loader, val_loader, input_dim = get_loaders(params["batch_size"])
    model = build_model(params, input_dim)

    with start_run("final-best-model", {**params, "epochs": epochs, "seed": SEED,
                                       "device": str(DEVICE),
                                       "source_trial": study.best_trial.number}) as run:
        history, best_auc = train_model(model, train_loader, val_loader,
                                        lr=params["lr"], epochs=epochs)
        log_history(history)
        metrics = evaluate(model, val_loader)
        mlflow.log_metric("best_val_roc_auc", best_auc)
        model = model.to("cpu").eval()
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        config = {key: params[key] for key in ["hidden_size", "num_layers", "dropout"]}
        torch.save({"input_dim": input_dim, "config": config,
                    "state_dict": model.state_dict()}, MODEL_PATH)
        preprocessor_path = save_preprocessor()
        history_path = MODEL_PATH.parent / "training_history.json"
        history_path.write_text(json.dumps(history, indent=2))
        summary_path = MODEL_PATH.parent / "tuning_summary.json"
        summary = {"trials": n_trials, "epochs": epochs, "best_trial": study.best_trial.number,
                   "best_trial_validation_auc": study.best_value, "best_params": params,
                   "final_validation_metrics": metrics, "run_id": run.info.run_id}
        summary_path.write_text(json.dumps(summary, indent=2))
        mlflow.log_artifact(str(MODEL_PATH))
        mlflow.log_artifact(str(preprocessor_path))
        mlflow.log_artifact(str(history_path))
        mlflow.log_artifact(str(summary_path))
        model_info = log_final(model, {f"final_val_{key}": value
                                       for key, value in metrics.items()})
        print("Registered model:", model_info.model_uri)
        print("Best parameters:", params)
        print("Best final validation ROC-AUC:", round(best_auc, 4))
    return study


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    if args.trials < 1 or args.epochs < 1:
        parser.error("trials and epochs must be positive")
    run_study(args.trials, args.epochs)
